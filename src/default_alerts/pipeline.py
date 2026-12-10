"""End-to-end orchestrator and CLI.

Stage 1 preprocess -> Stage 2 filter/cluster/gate -> Stage 3 extract -> suppress ->
Stage 4a selective LLM refine -> Stage 4b rank. Suggestions are proposals only; nothing is
ever enabled automatically.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

from . import llm_refine, ranking
from .loaders import (
    list_store_ids,
    load_alert_catalog,
    load_expected,
    load_store_chats,
    load_store_context,
)
from .nlp_extract import extract_candidates
from .nlp_filter import filter_and_cluster
from .preprocessing import preprocess_chat
from .schemas import (
    AlertCatalog,
    StoreChatHistory,
    StoreContext,
    SuggestionResult,
)


def run_pipeline(
    store: StoreContext,
    history: StoreChatHistory,
    catalog: AlertCatalog,
    use_llm: bool | None = None,
    llm: Any | None = None,
) -> SuggestionResult:
    """Run all stages on already-loaded inputs."""
    pre = preprocess_chat(history)
    stage2 = filter_and_cluster(pre, store, catalog.min_distinct_days)
    candidates = extract_candidates(stage2, pre, store, catalog)
    candidates = ranking.suppress_existing(candidates, store)  # don't pay LLM tokens for these

    baseline_text = json.dumps(
        [m.model_dump(mode="json", by_alias=True) for m in history.messages], ensure_ascii=False
    )
    refined, usage = llm_refine.refine(
        candidates, store, catalog, baseline_text, use_llm=use_llm, llm=llm
    )
    chat_end = (
        date.fromisoformat(max(m.date for m in pre.seller_messages + pre.mea_messages))
        if history.messages else date.today()
    )
    suggestions = ranking.rank(refined, store, catalog, chat_end)
    return SuggestionResult(store_id=store.store_id, suggestions=suggestions, token_usage=usage)


def run_store(
    store_id: str,
    data_dir: Path | str | None = None,
    use_llm: bool | None = None,
    llm: Any | None = None,
) -> SuggestionResult:
    """Load a store (via ``loaders``) and run the pipeline."""
    return run_pipeline(
        load_store_context(store_id, data_dir),
        load_store_chats(store_id, data_dir),
        load_alert_catalog(),
        use_llm=use_llm,
        llm=llm,
    )


def _sig(kind: Any, settings: dict[str, Any], needs_pick: bool) -> tuple[str, str, bool]:
    return (str(getattr(kind, "value", kind)), json.dumps(settings, sort_keys=True), bool(needs_pick))


def evaluate_all(
    data_dir: Path | str | None = None, use_llm: bool | None = False
) -> dict[str, Any]:
    """Run every store and compare against ``expected/``.

    Returns store-level exact-match accuracy (kind + settings + needsPick sets equal),
    suggestion-level precision/recall, the noise rate on empty-expected stores, the cap check
    and the average token reduction versus sending full chats.
    """
    rows: list[dict[str, Any]] = []
    tp = fp = fn = 0
    for sid in list_store_ids(data_dir):
        result = run_store(sid, data_dir, use_llm=use_llm)
        exp = load_expected(sid, data_dir)
        got = {_sig(s.kind, s.settings, s.needs_pick) for s in result.suggestions}
        want = {_sig(e.kind, e.settings, e.needs_pick) for e in exp.suggestions}
        tp, fp, fn = tp + len(got & want), fp + len(got - want), fn + len(want - got)
        rows.append({
            "store_id": sid, "exact": got == want, "expected_empty": not want,
            "n_suggestions": len(result.suggestions), "missing": sorted(want - got),
            "extra": sorted(got - want), "reduction": result.token_usage.reduction,
            "sent_tokens": result.token_usage.sent_tokens,
            "baseline_tokens": result.token_usage.baseline_tokens,
        })
    empties = [r for r in rows if r["expected_empty"]]
    return {
        "stores": rows,
        "store_accuracy": sum(r["exact"] for r in rows) / len(rows) if rows else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "empty_stores": len(empties),
        "empty_noise_rate": (sum(r["n_suggestions"] > 0 for r in empties) / len(empties)) if empties else 0.0,
        "avg_token_reduction": sum(r["reduction"] for r in rows) / len(rows) if rows else 0.0,
        "max_suggestions_seen": max((r["n_suggestions"] for r in rows), default=0),
    }


def format_summary(report: dict[str, Any]) -> str:
    """Human-readable summary of ``evaluate_all`` output."""
    lines = ["store      exact  #sug  tokens(sent/full)  reduction"]
    for r in report["stores"]:
        flag = "OK " if r["exact"] else "BAD"
        lines.append(
            f"{r['store_id']:<10} {flag}    {r['n_suggestions']:<4}  "
            f"{r['sent_tokens']:>5}/{r['baseline_tokens']:<6}      {r['reduction']:6.1%}"
        )
        if not r["exact"]:
            lines.append(f"           missing={r['missing']} extra={r['extra']}")
    lines += [
        "",
        f"Store accuracy (exact kind+settings+needsPick): {report['store_accuracy']:.1%}",
        f"Suggestion precision / recall:                  {report['precision']:.1%} / {report['recall']:.1%}",
        f"Noise on empty stores ({report['empty_stores']} stores):             {report['empty_noise_rate']:.1%}",
        f"Average token reduction vs full chat:           {report['avg_token_reduction']:.1%}",
        f"Max suggestions for any store:                  {report['max_suggestions_seen']}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI: ``default-alerts [--store ID | --all] [--data-dir DIR] [--use-llm]``."""
    parser = argparse.ArgumentParser(prog="default-alerts", description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--store", help="run one store and print its suggestions as JSON")
    group.add_argument("--all", action="store_true", help="evaluate every store (default)")
    parser.add_argument("--data-dir", help="directory with stores/, chats/, expected/")
    parser.add_argument("--use-llm", action="store_true",
                        help="call ChatOpenAI (needs OPENAI_API_KEY); default is offline")
    args = parser.parse_args(argv)
    use_llm = True if args.use_llm else False

    if args.store:
        result = run_store(args.store, args.data_dir, use_llm=use_llm)
        print(json.dumps(result.model_dump(mode="json", by_alias=True), ensure_ascii=False, indent=2))
        return 0
    print(format_summary(evaluate_all(args.data_dir, use_llm=use_llm)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
