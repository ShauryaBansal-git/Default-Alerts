from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from .nlp_extract import (
    _BELOW_RES,
    _ITEM_KINDS,
    _MIN_AMOUNT_RES,
    DEFAULT_OVERDUE_DAYS,
    LOW_STOCK_FRACTION,
    _days_in,
    _first_match,
    _first_status,
    assign_kind,
    build_indexes,
    infer_usual_stock,
)
from .nlp_filter import split_clauses
from .schemas import (
    AlertCatalog,
    AlertKind,
    Candidate,
    EvidenceRef,
    PreprocessedChat,
    StoreContext,
)

_TRIGGER = re.compile(
    r"\b(?:lagte hi|aate hi|hote hi|hone par|aane par|jab bhi|jaise hi|whenever|as soon as|"
    r"(?:aaye|aaya|aaje|aa jaye|aa jaaye|ho jaye|ho jaaye|jaye|jaaye|gir jaye|ho|hua|hoga)\s+(?:to|toh))\b"
)
_NOTIFY = re.compile(
    r"\b(?:batana|bata dena|bata do|batao|bataiye|batayiye|alert|notify|notification|inform|"
    r"whatsapp|email|mail|sms|msg|message|ping)\b"
)
_ALERT_ASK = re.compile(
    r"\balerts?\b.{0,25}\b(?:lagao|laga do|laga dijiye|set|create|bana|banao|on kar|on karo|chalu)\b|"
    r"\b(?:lagao|laga do|set|create|bana|banao)\b.{0,25}\balerts?\b"
)
_CHANNELS = (("APP", re.compile(r"\bapp\b")), ("WHATSAPP", re.compile(r"\bwhatsapp\b")),
             ("EMAIL", re.compile(r"\b(?:email|mail|gmail)\b")))


@dataclass
class UnresolvedRequest:
    """An explicit request that was understood but cannot become an alert yet."""

    kind: str
    quote: str
    reason: str


@dataclass
class _Acc:
    candidate: Candidate
    channels: set[str] = field(default_factory=set)
    msgs: set[int] = field(default_factory=set)


def is_explicit(text: str) -> bool:
    """True if the normalized clause asks to be notified / for an alert to be set up."""
    return bool((_TRIGGER.search(text) and _NOTIFY.search(text)) or _ALERT_ASK.search(text))


def detect_channels(text: str) -> list[str]:
    """Delivery channels the seller named (APP, WHATSAPP, EMAIL); empty if none."""
    return [name for name, rx in _CHANNELS if rx.search(text)]


def extract_explicit(
    pre: PreprocessedChat, store: StoreContext, catalog: AlertCatalog
) -> tuple[list[Candidate], list[UnresolvedRequest]]:
    """Find explicit alert requests in seller messages and turn them into candidates."""
    item_idx, cust_idx = build_indexes(store)
    items_by_id = {i.id: i for i in store.items}
    groups: dict[tuple[Any, ...], _Acc] = {}
    unresolved: list[UnresolvedRequest] = []

    for msg in pre.seller_messages:
        for clause in split_clauses(msg.clean_text):
            if not is_explicit(clause):
                continue
            assigned = assign_kind(clause)
            if assigned is None:
                continue
            kind, margin = assigned
            settings: dict[str, Any] = {}
            pick: dict[str, list[str]] = {}
            defaulted: list[str] = []

            res = (item_idx if kind in _ITEM_KINDS else cust_idx).resolve(clause)
            id_key = "itemId" if kind in _ITEM_KINDS else "customerId"
            if res.resolved:
                settings[id_key] = res.ids[0]
            elif res.ambiguous:
                pick[id_key] = list(res.ids)
            elif kind in _ITEM_KINDS:
                unresolved.append(UnresolvedRequest(kind.value, msg.raw_text, "item not found in the store"))
                continue

            if kind == AlertKind.ORDER_STATUS_CHANGE:
                status = _first_status(clause)
                if status is None:
                    unresolved.append(UnresolvedRequest(kind.value, msg.raw_text, "no order status stated"))
                    continue
                settings["status"] = status
            elif kind in (AlertKind.NEW_ORDER, AlertKind.PAYMENT_RECEIVED):
                amount = _first_match(_MIN_AMOUNT_RES, clause)
                if amount:
                    settings["minAmount"] = amount
            elif kind == AlertKind.OVERDUE_INVOICES:
                days = _days_in(clause)
                if days is None:
                    days, _ = DEFAULT_OVERDUE_DAYS, defaulted.append("days")
                settings["days"] = days
            elif kind == AlertKind.LOW_STOCK:
                below = _first_match(_BELOW_RES, clause)
                if below is None and res.resolved:
                    usual = infer_usual_stock(store, pre, items_by_id[res.ids[0]])
                    if usual:
                        below, _ = round(LOW_STOCK_FRACTION * usual), defaulted.append("below")
                if below is not None:
                    settings["below"] = below

            if catalog.check(kind.value, settings, tuple(pick)):
                unresolved.append(UnresolvedRequest(kind.value, msg.raw_text, "missing required setting"))
                continue
            key = (kind, tuple(sorted(settings.items())), tuple((k, tuple(v)) for k, v in pick.items()))
            acc = groups.get(key)
            if acc is None:
                acc = groups[key] = _Acc(Candidate(
                    kind=kind, settings=settings, needs_pick=bool(pick), pick_options=pick,
                    defaulted=defaulted, kind_margin=round(margin, 2), source="explicit"))
            acc.channels.update(detect_channels(msg.clean_text))  # whole message: "whatsapp aur email" is split into clauses
            if msg.msg_id not in acc.msgs:
                acc.msgs.add(msg.msg_id)
                acc.candidate.evidence_pool.append(
                    EvidenceRef(msg_id=msg.msg_id, date=msg.date, raw_text=msg.raw_text))

    out: list[Candidate] = []
    for acc in groups.values():
        c = acc.candidate
        c.dates = sorted({e.date for e in c.evidence_pool})
        c.count = len(acc.msgs)
        c.channels = [n for n, _ in _CHANNELS if n in acc.channels]
        out.append(c)
    return out, unresolved


def _key(c: Candidate) -> tuple[Any, ...]:
    return (c.kind, tuple(sorted(c.settings.items())), c.needs_pick,
            tuple((k, tuple(v)) for k, v in sorted(c.pick_options.items())))


def merge_with_habits(habits: list[Candidate], explicit: list[Candidate]) -> list[Candidate]:
    """Combine habit and explicit candidates; an alert that is both is kept once.

    The merged candidate keeps the union of days, messages and evidence, takes the requested
    channels, and is marked ``explicit`` (the seller asked for it *and* repeated it).
    """
    merged = {_key(c): c for c in habits}
    for e in explicit:
        h = merged.get(_key(e))
        if h is None:
            merged[_key(e)] = e
            continue
        pool = {ref.msg_id: ref for ref in [*h.evidence_pool, *e.evidence_pool]}
        h.evidence_pool = sorted(pool.values(), key=lambda r: (r.date, r.msg_id))
        h.dates = sorted({r.date for r in h.evidence_pool} | set(h.dates))
        h.count = len(pool)
        h.channels = [n for n, _ in _CHANNELS if n in {*h.channels, *e.channels}]
        h.source = "explicit"
    return list(merged.values())
