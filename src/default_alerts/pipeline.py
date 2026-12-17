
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
    load_chat_csv,
    load_env_file,
    load_alert_catalog,
    load_expected,
    load_store_chats,
    load_store_context,
)
from .explicit_requests import extract_explicit, merge_with_habits
from .nlp_extract import extract_candidates
from .nlp_filter import filter_and_cluster
from .preprocessing import preprocess_chat
from .schemas import (
    AlertCatalog,
    HabitGate,
    StoreChatHistory,
    StoreContext,
    SuggestionResult,
    UnresolvedRequest,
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
    stage2 = filter_and_cluster(pre, store, catalog.gate)
    candidates = extract_candidates(stage2, pre, store, catalog)
    explicit, unresolved = extract_explicit(pre, store, catalog)  # one clear request is enough
    candidates = merge_with_habits(candidates, explicit)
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
    return SuggestionResult(
        store_id=store.store_id, suggestions=suggestions, token_usage=usage,
        unresolved_requests=[UnresolvedRequest(kind=u.kind, quote=u.quote, reason=u.reason) for u in unresolved])


def with_gate(catalog: AlertCatalog, mode: str | None = None, count: int | None = None) -> AlertCatalog:
    """Return ``catalog`` with the habit gate overridden (``mode``: days/frequency, ``count``: threshold)."""
    if mode is None and count is None:
        return catalog
    g = catalog.gate
    mode = mode or g.mode
    gate = HabitGate(mode=mode, minOccurrences=count if (mode == "frequency" and count) else g.min_occurrences,
                     minDistinctDays=count if (mode == "days" and count) else g.min_distinct_days)  # type: ignore[arg-type]
    return catalog.model_copy(update={"habit_gate": gate, "min_distinct_days": gate.min_distinct_days})


def run_store(
    store_id: str,
    data_dir: Path | str | None = None,
    use_llm: bool | None = None,
    llm: Any | None = None,
    catalog: AlertCatalog | None = None,
) -> SuggestionResult:
    """Load a store (via ``loaders``) and run the pipeline."""
    return run_pipeline(
        load_store_context(store_id, data_dir),
        load_store_chats(store_id, data_dir),
        catalog or load_alert_catalog(),
        use_llm=use_llm,
        llm=llm,
    )


def _sig(kind: Any, settings: dict[str, Any], needs_pick: bool) -> tuple[str, str, bool]:
    return (str(getattr(kind, "value", kind)), json.dumps(settings, sort_keys=True), bool(needs_pick))


def evaluate_all(
    data_dir: Path | str | None = None, use_llm: bool | None = False, catalog: AlertCatalog | None = None
) -> dict[str, Any]:
    """Run every store and compare against ``expected/``.

    Returns store-level exact-match accuracy (kind + settings + needsPick sets equal),
    suggestion-level precision/recall, the noise rate on empty-expected stores, the cap check
    and the average token reduction versus sending full chats.
    """
    rows: list[dict[str, Any]] = []
    tp = fp = fn = 0
    catalog = catalog or load_alert_catalog()
    for sid in list_store_ids(data_dir):
        result = run_store(sid, data_dir, use_llm=use_llm, catalog=catalog)
        exp = load_expected(sid, data_dir, catalog.gate.mode)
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


def format_summary(report: dict[str, Any], gate: HabitGate | None = None) -> str:
    """Human-readable summary of ``evaluate_all`` output."""
    lines = []
    if gate:
        lines.append(f"Habit gate: {gate.mode} (>= {gate.threshold} {'messages' if gate.mode == 'frequency' else 'distinct days'})")
    lines.append("store      exact  #sug  tokens(sent/full)  reduction")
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


def run_discovery(
    data_dir: Path | str | None = None, min_days: int | None = None, catalog: AlertCatalog | None = None
) -> tuple[list[Any], dict[str, int]]:
    """Find recurring seller needs not covered by any catalog kind, across all stores."""
    from .discovery import discover_store, merge_themes

    catalog = catalog or load_alert_catalog()
    days: Any = min_days or catalog.gate
    per_store: dict[str, list[dict[str, Any]]] = {}
    totals = {"clauses": 0, "covered": 0, "dropped": 0, "uncovered": 0}
    for sid in list_store_ids(data_dir):
        pre = preprocess_chat(load_store_chats(sid, data_dir))
        clusters, stats = discover_store(pre, load_store_context(sid, data_dir), days)
        per_store[sid] = clusters
        for k, v in stats.items():
            totals[k] += v
    return merge_themes(per_store), totals


def main(argv: list[str] | None = None) -> int:
    """CLI: ``default-alerts [--store ID | --all] [--data-dir DIR] [--use-llm]``."""
    parser = argparse.ArgumentParser(prog="default-alerts", description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--store", help="run one store and print its suggestions as JSON")
    group.add_argument("--all", action="store_true", help="evaluate every store (default)")
    group.add_argument("--csv", help="run on a message,response CSV file (no timestamps; uses the "
                                     "frequency gate) and print the suggestions as JSON")
    group.add_argument("--check-llm", action="store_true",
                       help="make one tiny call to the configured LLM provider and report the result")
    group.add_argument("--discover", action="store_true",
                       help="list recurring needs no alert kind covers, then finalize which can be alerts "
                            "(LLM with --use-llm, offline heuristic otherwise)")
    parser.add_argument("--submit", action="store_true",
                        help="with --store: build alert-creation requests (dry run, nothing is sent)")
    parser.add_argument("--send", action="store_true",
                        help="with --submit: really POST to ALERTS_API_URL (creates LIVE alerts)")
    parser.add_argument("--approve", help="with --send: comma-separated suggestion indexes the "
                                          "seller approved, e.g. 0,2")
    parser.add_argument("--gate", choices=["frequency", "days"],
                        help="habit gate: count messages (frequency) or distinct days (default: alert_kinds.json)")
    parser.add_argument("--min-count", type=int,
                        help="threshold for the gate: messages (frequency) or days (days)")
    parser.add_argument("--store-file", help="with --csv: StoreContext JSON (items, customers, alerts)")
    parser.add_argument("--min-days", type=int, help="distinct-day gate for --discover (default: catalog)")
    parser.add_argument("--json", action="store_true", help="JSON output for --discover")
    parser.add_argument("--data-dir", help="directory with stores/, chats/, expected/")
    parser.add_argument("--use-llm", action="store_true",
                        help="call ChatOpenAI (needs OPENAI_API_KEY); default is offline")
    args = parser.parse_args(argv)
    if (args.submit or args.send or args.approve) and not args.store:
        parser.error("--submit/--send/--approve need a store, e.g. --store store_25 --submit")
    if (args.send or args.approve) and not args.submit:
        parser.error("--send/--approve only work together with --submit")
    load_env_file()  # picks up OPENAI_API_KEY etc. from .env (real env vars take priority)
    use_llm = True if args.use_llm else False
    if args.check_llm:
        from .llm_refine import check_llm

        info = check_llm()
        for key, value in info.items():
            print(f"{key:18} {value}")
        print("\nRESULT:", "LLM call works" if info["ok"] else "LLM call FAILED (the pipeline would fall back offline)")
        return 0 if info["ok"] else 1
    catalog = with_gate(load_alert_catalog(), args.gate or ("frequency" if args.csv else None), args.min_count)

    if args.csv:
        history = load_chat_csv(args.csv)
        store = (StoreContext.model_validate(json.loads(Path(args.store_file).read_text(encoding="utf-8")))
                 if args.store_file else StoreContext(store_id="csv_store", store_name="CSV"))
        result = run_pipeline(store, history, catalog, use_llm=use_llm)
        print(json.dumps(result.model_dump(mode="json", by_alias=True), ensure_ascii=False, indent=2))
        return 0

    if args.discover:
        from .discovery import finalize_themes, format_finalized, format_themes

        themes, stats = run_discovery(args.data_dir, args.min_days, catalog)
        baseline = json.dumps([
            [m.text for m in load_store_chats(sid, args.data_dir).messages]
            for sid in list_store_ids(args.data_dir)], ensure_ascii=False)
        final, usage = finalize_themes(themes, catalog, baseline, use_llm=use_llm)
        if args.json:
            print(json.dumps({"stats": stats, "themes": [t.model_dump() for t in themes],
                              "final": [f.model_dump() for f in final],
                              "token_usage": usage.model_dump()}, ensure_ascii=False, indent=2))
        else:
            print(format_themes(themes, stats))
            print("=" * 72)
            print(format_finalized(final, usage))
        return 0
    if args.store:
        result = run_store(args.store, args.data_dir, use_llm=use_llm, catalog=catalog)
        if args.submit:
            from .backend import HttpAlertClient, submit_suggestions

            approved = {int(x) for x in args.approve.split(",") if x.strip()} if args.approve else set()
            if args.send and not approved:
                print("error: --send creates live alerts; list the seller-approved suggestion "
                      "indexes with --approve 0,1", file=sys.stderr)
                return 2
            try:
                client = HttpAlertClient() if args.send else None
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            report = submit_suggestions(result, catalog,
                                        load_store_context(args.store, args.data_dir), client,
                                        approved=approved)
            mode = "SENT (live alerts created)" if args.send else "DRY RUN (nothing sent)"
            print(f"# {mode}: {len(report.requests)} request(s), {len(report.skipped)} skipped",
                  file=sys.stderr)
            print(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2))
            return 0 if all(r.ok for r in report.results) else 1
        print(json.dumps(result.model_dump(mode="json", by_alias=True), ensure_ascii=False, indent=2))
        return 0
    print(format_summary(evaluate_all(args.data_dir, use_llm=use_llm, catalog=catalog), catalog.gate))
    return 0


if __name__ == "__main__":
    sys.exit(main())
