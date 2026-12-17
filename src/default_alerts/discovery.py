
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from .nlp_extract import assign_kind
from .nlp_filter import (
    ACK_RE,
    GREETING_RE,
    _entity_token_vocab,
    cluster_texts,
    intent_hints,
    is_report_request,
    mask_text,
    split_clauses,
)
from .schemas import HabitGate, PreprocessedChat, StoreContext, as_gate

# label -> (regex on clean text, alert idea, feasibility note)
THEMES: list[tuple[str, re.Pattern[str], str, str]] = [
    ("report_digest", re.compile(r"$^"), "Scheduled sales/summary digest alert",
     "Feasible: scheduled job over data MEA already has"),
    ("delivery_delay", re.compile(r"\b(late|delay|der se|der ho|pahuncha|pahunch|kab tak|abhi tak)\b"),
     "Delayed-delivery alert (order not delivered within X days)", "Needs order ETA / dispatch date"),
    ("returns_refunds", re.compile(r"\b(return|refund|wapas|vapas|exchange)\b"),
     "Return / refund request alert", "Needs a returns event in MEA"),
    ("complaints", re.compile(r"\b(complaint|shikayat|problem|issue|galat|kharab|damaged|toota|feedback)\b"),
     "Customer complaint / feedback alert", "Needs customer feedback events"),
    ("price_rate", re.compile(r"\b(rate|price|bhav|mrp|daam|discount|offer)\b"),
     "Price / rate change alert", "Needs a price feed or rate-change event"),
    ("invoice_docs", re.compile(r"\b(invoice|bill|receipt|gst|copy)\b"),
     "Invoice / bill ready or copy-request alert", "Feasible if invoices are generated inside MEA"),
    ("reminders", re.compile(r"\b(yaad|remind|reminder)\b"),
     "Follow-up reminder alert", "Needs a reminder scheduler"),
    ("app_support", re.compile(r"\b(app|password|login|printer|wifi|scanner|update|phone|storage|video|group)\b"),
     "Not an alert (support / how-to question)", "Better handled by help content"),
    ("shop_operations", re.compile(r"\b(chhutti|band|timing|khulegi|khulna|dukaan|shop|board|labels?|festival)\b"),
     "Shop closure / timing broadcast (not a seller alert)", "Not an alert for the seller"),
]

_NEG = re.compile(r"\b(phir se|dobara|again|abhi tak|still|kab tak|nahi aaya|late|problem|complaint|"
                  r"shikayat|galat|kharab|issue|pareshan|dikkat|nahi chal|bahut der)\b")
_URGENT = re.compile(r"\b(jaldi|urgent|turant|asap|abhi|aaj hi|immediately)\b")
_POS = re.compile(r"\b(thanks|shukriya|achha|accha|badiya|great|mast|perfect)\b")
_ANGRY = ("😡", "😠", "🤬", "😤", "😞", "😭")


class Theme(BaseModel):
    """A recurring seller need not covered by an existing alert kind."""

    label: str
    representative: str
    idea: str
    feasibility: str
    stores: list[str] = Field(default_factory=list)
    distinct_days: int = 0
    messages: int = 0
    sentiment: float = 0.0
    sentiment_label: str = "neutral"
    urgency: float = 0.0
    quotes: list[str] = Field(default_factory=list)

    @property
    def n_stores(self) -> int:
        """Number of stores where the theme recurs."""
        return len(self.stores)


def sentiment_of(raw: str, clean: str) -> tuple[float, bool]:
    """Rule-based (score, urgent) for one message; negative score = frustrated."""
    score = -float(len(_NEG.findall(clean)))
    score -= sum(raw.count(e) for e in _ANGRY)
    score -= 1.0 if raw.count("!") >= 2 else 0.0
    words = [w for w in re.findall(r"[A-Za-z]{3,}", raw)]
    if len(words) >= 2 and sum(w.isupper() for w in words) / len(words) >= 0.6:
        score -= 1.0
    score += 0.5 * len(_POS.findall(clean))
    return score, bool(_URGENT.search(clean))


def _label(text: str) -> tuple[str, str, str]:
    if is_report_request(text):
        return THEMES[0][0], THEMES[0][2], THEMES[0][3]
    for label, rx, idea, feas in THEMES[1:]:
        if rx.search(text):
            return label, idea, feas
    return "uncategorized", "Review manually: recurring request with no known alert", "Unknown"


def _sentiment_label(score: float) -> str:
    return "frustrated" if score <= -0.6 else "negative" if score <= -0.2 else "positive" if score >= 0.2 else "neutral"


def discover_store(
    pre: PreprocessedChat, store: StoreContext, min_days: HabitGate | int = 3
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Return recurring uncovered clusters for one store plus coverage stats.

    ``min_days`` is a :class:`HabitGate` or an int meaning N distinct days.
    """
    gate = as_gate(min_days)
    stats = {"clauses": 0, "covered": 0, "dropped": 0, "uncovered": 0}
    rows: list[dict[str, Any]] = []
    for msg in pre.seller_messages:
        for text in split_clauses(msg.clean_text):
            stats["clauses"] += 1
            if GREETING_RE.match(text) or ACK_RE.match(text):
                stats["dropped"] += 1
            elif not is_report_request(text) and assign_kind(text) is not None:
                stats["covered"] += 1
            else:
                score, urgent = sentiment_of(msg.raw_text, msg.clean_text)
                rows.append({"text": text, "date": msg.date, "msg": msg.msg_id, "raw": msg.raw_text,
                             "score": score, "urgent": urgent})
    stats["uncovered"] = len(rows)
    if not rows:
        return [], stats
    vocab = _entity_token_vocab(store)
    masked = [mask_text(r["text"], vocab) for r in rows]
    labels = cluster_texts([f"{m} {intent_hints(r['text'])}" for m, r in zip(masked, rows, strict=True)])
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, lab in enumerate(labels):
        groups[lab].append(idx)
    clusters = []
    for idxs in groups.values():
        days = sorted({rows[i]["date"] for i in idxs})
        if not gate.passes(days, {rows[i]["msg"] for i in idxs}):
            continue
        rep = Counter(masked[i] for i in idxs).most_common(1)[0][0]
        label, idea, feas = _label(rep)
        per_day: dict[str, str] = {}
        for i in idxs:
            per_day.setdefault(rows[i]["date"], rows[i]["raw"])
        clusters.append({
            "label": label, "idea": idea, "feasibility": feas, "rep": rep, "days": days,
            "messages": len({(rows[i]["date"], rows[i]["raw"]) for i in idxs}),
            "score": sum(rows[i]["score"] for i in idxs) / len(idxs),
            "urgency": sum(rows[i]["urgent"] for i in idxs) / len(idxs),
            "quotes": [per_day[d] for d in sorted(per_day)[:3]],
        })
    return clusters, stats


def merge_themes(per_store: dict[str, list[dict[str, Any]]]) -> list[Theme]:
    """Merge per-store clusters into cross-store themes ranked by breadth, recurrence, negativity."""
    themes: list[dict[str, Any]] = []
    for sid, clusters in per_store.items():
        for c in clusters:
            for t in themes:
                same = t["label"] == c["label"] != "uncategorized" or (
                    c["label"] == t["label"] == "uncategorized"
                    and fuzz.token_set_ratio(t["rep"], c["rep"]) >= 75)
                if same:
                    break
            else:
                t = {"label": c["label"], "idea": c["idea"], "feasibility": c["feasibility"],
                     "rep": c["rep"], "stores": [], "days": 0, "messages": 0, "score": [],
                     "urgency": [], "quotes": []}
                themes.append(t)
            t["stores"].append(sid)
            t["days"] += len(c["days"])
            t["messages"] += c["messages"]
            t["score"].append(c["score"])
            t["urgency"].append(c["urgency"])
            t["quotes"].extend(c["quotes"][:1] if len(t["quotes"]) >= 3 else c["quotes"])
    out = []
    for t in themes:
        avg = sum(t["score"]) / len(t["score"])
        out.append(Theme(
            label=t["label"], representative=t["rep"], idea=t["idea"], feasibility=t["feasibility"],
            stores=sorted(set(t["stores"])), distinct_days=t["days"], messages=t["messages"],
            sentiment=round(avg, 2), sentiment_label=_sentiment_label(avg),
            urgency=round(sum(t["urgency"]) / len(t["urgency"]), 2), quotes=t["quotes"][:3]))
    return sorted(out, key=lambda x: (-x.n_stores, -x.distinct_days, x.sentiment))


def format_themes(themes: list[Theme], stats: dict[str, int]) -> str:
    """Readable report for ``default-alerts --discover``."""
    total = max(stats.get("clauses", 0), 1)
    lines = [
        f"Seller clauses analysed: {stats.get('clauses', 0)}  |  covered by the 6 alert kinds: "
        f"{stats.get('covered', 0)} ({stats.get('covered', 0) / total:.0%})  |  greetings/acks dropped: "
        f"{stats.get('dropped', 0)}  |  uncovered: {stats.get('uncovered', 0)}",
        f"Recurring themes (>= min days) with no matching alert kind: {len(themes)}",
        "",
    ]
    for i, t in enumerate(themes, 1):
        lines += [
            f"{i}. {t.label}  - {t.n_stores} store(s), {t.distinct_days} store-days, {t.messages} messages, "
            f"sentiment {t.sentiment_label} ({t.sentiment:+.2f}), urgency {t.urgency:.0%}",
            f"   idea: {t.idea}",
            f"   feasibility: {t.feasibility}",
            f"   typical text: {t.representative}",
            *[f"   quote: {q}" for q in t.quotes],
            "",
        ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- LLM finalization

DISCOVERY_TOP_N = 10
_PRIORITY_RANK = {"high": 0, "medium": 1, "low": 2}


class ThemeVerdict(BaseModel):
    """Final decision on whether a theme can become an alert (LLM or offline heuristic)."""

    theme_id: int
    can_be_alert: bool
    alert_name: str = ""
    trigger: str = ""
    data_needed: list[str] = Field(default_factory=list)
    maps_to_existing_kind: str | None = None
    priority: str = "low"
    reason: str = ""


class DiscoveryResponse(BaseModel):
    """Structured LLM output for theme finalization."""

    verdicts: list[ThemeVerdict]


class FinalizedTheme(BaseModel):
    """A theme together with its final verdict."""

    theme: Theme
    verdict: ThemeVerdict
    source: str = "offline"


def _priority(theme: Theme) -> str:
    heat = 0.5 * theme.n_stores + theme.distinct_days / 20 + (1.0 if theme.sentiment <= -0.6 else 0.0) + theme.urgency
    return "high" if heat >= 4 else "medium" if heat >= 2 else "low"


def offline_verdict(idx: int, theme: Theme) -> ThemeVerdict:
    """Deterministic stand-in for the LLM based on the lexicon label."""
    ok = theme.label not in ("app_support", "shop_operations", "uncategorized")
    return ThemeVerdict(
        theme_id=idx, can_be_alert=ok,
        alert_name=theme.idea if ok else "",
        trigger=f"Event matching: {theme.representative}" if ok else "",
        data_needed=[theme.feasibility] if ok else [],
        priority=_priority(theme) if ok else "low",
        reason=(f"Recurs on {theme.distinct_days} store-days across {theme.n_stores} store(s)."
                if ok else "Looks like small talk, support or a one-off task rather than a recurring alertable need."),
    )


def _clean_verdict(v: ThemeVerdict, idx: int, theme: Theme, kinds: set[str]) -> ThemeVerdict:
    fallback = offline_verdict(idx, theme)
    reason = " ".join(v.reason.split())
    return ThemeVerdict(
        theme_id=idx,
        can_be_alert=v.can_be_alert,
        alert_name=" ".join(v.alert_name.split())[:60] if v.can_be_alert else "",
        trigger=" ".join(v.trigger.split())[:240] if v.can_be_alert else "",
        data_needed=[" ".join(d.split())[:120] for d in v.data_needed][:5] if v.can_be_alert else [],
        maps_to_existing_kind=v.maps_to_existing_kind if v.maps_to_existing_kind in kinds else None,
        priority=v.priority if v.priority in _PRIORITY_RANK else "low",
        reason=reason[:240] if reason else fallback.reason,
    )


def finalize_themes(
    themes: list[Theme],
    catalog: Any,
    baseline_text: str = "",
    use_llm: bool | None = None,
    llm: Any | None = None,
    top_n: int = DISCOVERY_TOP_N,
) -> tuple[list[FinalizedTheme], Any]:
    """Final stage: decide which themes can become alerts.

    Only the ``top_n`` ranked themes (stats plus <= 3 quotes each) and the catalog schema are
    sent. Output is validated (known kinds, bounded text, one verdict per id); missing or failed
    answers fall back to the offline heuristic. Returns ``(finalized, TokenUsage)``.
    """
    import json
    import logging
    import os

    from .llm_refine import _default_llm, catalog_json, estimate_tokens, invoke_structured
    from .prompts import DISCOVERY_SYSTEM_PROMPT, DISCOVERY_USER_PROMPT
    from .schemas import TokenUsage

    chosen = themes[:top_n]
    kinds = {s.kind.value for s in catalog.alert_kinds}
    cat_json = catalog_json(catalog)
    usage = TokenUsage(mode="none",
                       baseline_tokens=estimate_tokens(DISCOVERY_SYSTEM_PROMPT + cat_json + baseline_text))
    if not chosen:
        return [], usage
    payload = json.dumps([{
        "id": i, "label": t.label, "typicalText": t.representative, "stores": t.n_stores,
        "distinctDays": t.distinct_days, "messages": t.messages, "sentiment": t.sentiment_label,
        "urgency": t.urgency, "quotes": t.quotes} for i, t in enumerate(chosen)],
        ensure_ascii=False, separators=(",", ":"))
    user = DISCOVERY_USER_PROMPT.format(catalog_json=cat_json, themes_json=payload)

    live = (llm is not None) or (use_llm if use_llm is not None else bool(os.environ.get("OPENAI_API_KEY")))
    if live and llm is None and not os.environ.get("OPENAI_API_KEY"):
        live = False
    if live:
        try:
            parsed, p_toks, c_toks = invoke_structured(
                llm if llm is not None else _default_llm(), DiscoveryResponse, DISCOVERY_SYSTEM_PROMPT, user)
            by_id = {v.theme_id: v for v in parsed.verdicts if 0 <= v.theme_id < len(chosen)}
            out = [FinalizedTheme(
                theme=t, source="llm" if i in by_id else "offline",
                verdict=_clean_verdict(by_id[i], i, t, kinds) if i in by_id else offline_verdict(i, t))
                for i, t in enumerate(chosen)]
            usage = usage.model_copy(update={"mode": "live", "calls": 1, "prompt_tokens": p_toks,
                                             "completion_tokens": c_toks, "sent_tokens": p_toks + c_toks})
            return _order(out), usage
        except Exception as exc:  # network/auth/parse errors must not break discovery
            logging.getLogger(__name__).warning("LLM finalization failed (%s); using offline fallback", exc)
    out = [FinalizedTheme(theme=t, verdict=offline_verdict(i, t)) for i, t in enumerate(chosen)]
    p_toks = estimate_tokens(DISCOVERY_SYSTEM_PROMPT + user)
    c_toks = sum(estimate_tokens(f.verdict.reason + f.verdict.alert_name + f.verdict.trigger) + 30 for f in out)
    usage = usage.model_copy(update={"mode": "offline-estimate", "prompt_tokens": p_toks,
                                     "completion_tokens": c_toks, "sent_tokens": p_toks + c_toks})
    return _order(out), usage


def _order(items: list[FinalizedTheme]) -> list[FinalizedTheme]:
    """Alert candidates first, by priority; rejected themes last (stable within groups)."""
    return sorted(items, key=lambda f: (not f.verdict.can_be_alert, _PRIORITY_RANK.get(f.verdict.priority, 2)))


def format_finalized(items: list[FinalizedTheme], usage: Any) -> str:
    """Readable report of final verdicts."""
    accepted = [f for f in items if f.verdict.can_be_alert]
    lines = [f"Final decision ({usage.mode}): {len(accepted)} of {len(items)} themes can become alerts", ""]
    for f in items:
        v, t = f.verdict, f.theme
        mark = "ALERT" if v.can_be_alert else "NOT AN ALERT"
        lines.append(f"[{mark}] {t.label}  ({t.n_stores} store(s), {t.distinct_days} store-days, "
                     f"{t.sentiment_label})  priority={v.priority}  source={f.source}")
        if v.can_be_alert:
            lines.append(f"   name: {v.alert_name}")
            lines.append(f"   trigger: {v.trigger}")
            if v.data_needed:
                lines.append(f"   data needed: {'; '.join(v.data_needed)}")
            lines.append(f"   maps to existing kind: {v.maps_to_existing_kind or 'no (new kind)'}")
        lines.append(f"   why: {v.reason}")
        lines.append("")
    lines.append(f"tokens: sent~{usage.sent_tokens} vs full-chat baseline~{usage.baseline_tokens} "
                 f"(reduction {usage.reduction:.0%})")
    return "\n".join(lines)
