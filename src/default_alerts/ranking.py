"""Stage 4b — deterministic suppression, scoring and top-N capping (no LLM)."""

from __future__ import annotations

from datetime import date

from .llm_refine import RefinedCandidate
from .schemas import (
    IDENTITY_KEYS,
    AlertCatalog,
    Candidate,
    ExistingAlert,
    StoreContext,
    Suggestion,
)

W_DAYS, W_FREQ, W_RECENCY, W_CLARITY = 0.35, 0.20, 0.20, 0.25
DAYS_FULL = 6  # distinct days at which the "days" component saturates
COUNT_FULL = 8  # message count at which the "frequency" component saturates
RECENCY_WINDOW_DAYS = 30


def covers(existing: ExistingAlert, kind: str, settings: dict) -> bool:
    """True if ``existing`` already covers (kind, settings).

    Same kind and every identity setting (itemId/customerId/status) of the existing alert
    appears with the same value on the candidate; thresholds are ignored, so a generic alert
    covers a more specific suggestion.
    """
    if existing.kind != kind:
        return False
    return all(settings.get(k) == v for k, v in existing.settings.items() if k in IDENTITY_KEYS)


def is_suppressed(store: StoreContext, kind: str, settings: dict) -> bool:
    """True if an active, turned-off or declined alert already covers this suggestion."""
    pools: list[list[ExistingAlert]] = [store.alerts, store.turned_off, store.declined]
    return any(covers(a, kind, settings) for pool in pools for a in pool)


def suppress_existing(candidates: list[Candidate], store: StoreContext) -> list[Candidate]:
    """Drop candidates covered by existing/turned-off/declined alerts."""
    return [c for c in candidates if not is_suppressed(store, c.kind, c.settings)]


def score(candidate: Candidate, chat_end: date) -> float:
    """Confidence in [0, 1] from distinct days, frequency, recency and parameter clarity."""
    days = min(candidate.distinct_days / DAYS_FULL, 1.0)
    freq = min(candidate.count / COUNT_FULL, 1.0)
    age = (chat_end - date.fromisoformat(candidate.last_date)).days if candidate.last_date else 99
    recency = max(0.0, 1.0 - age / RECENCY_WINDOW_DAYS)
    clarity = 1.0 - (0.3 if candidate.needs_pick else 0.0) - 0.15 * len(candidate.defaulted)
    if candidate.source == "explicit":  # the seller asked outright: strong signal, ranked high
        return round(min(max(0.7 + 0.15 * recency + 0.15 * max(clarity, 0.0), 0.0), 1.0), 2)
    total = W_DAYS * days + W_FREQ * freq + W_RECENCY * recency + W_CLARITY * max(clarity, 0.0)
    return round(min(max(total, 0.0), 1.0), 2)


def rank(
    refined: list[RefinedCandidate],
    store: StoreContext,
    catalog: AlertCatalog,
    chat_end: date,
) -> list[Suggestion]:
    """Suppress, de-duplicate, score and cap suggestions (channel is always the catalog default)."""
    best: dict[tuple[str, str, bool], Suggestion] = {}
    for item in refined:
        c = item.candidate
        if is_suppressed(store, c.kind, c.settings):
            continue
        if catalog.check(c.kind.value, c.settings, tuple(c.pick_options)):
            continue
        sug = Suggestion(
            kind=c.kind,
            settings=dict(c.settings),
            channel=catalog.default_channel,  # type: ignore[arg-type]
            needsPick=c.needs_pick,
            pickOptions=c.pick_options,
            score=score(c, chat_end),
            reason=item.reason,
            evidence=item.evidence[:3],
            distinctDays=c.distinct_days,
            occurrences=max(c.count, 1),
            source=c.source,
            requestedChannels=c.channels,
        )
        key = (c.kind.value, repr(sorted(c.settings.items())), c.needs_pick)
        if key not in best or sug.score > best[key].score:
            best[key] = sug
    ordered = sorted(best.values(), key=lambda s: (-s.score, s.kind.value, repr(s.settings)))
    return ordered[: catalog.max_suggestions]
