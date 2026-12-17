from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from rapidfuzz import fuzz, process

from .nlp_filter import GENERIC_NAME_TOKENS, STOPWORDS, Stage2Result
from .preprocessing import normalize_text
from .schemas import (
    AlertCatalog,
    AlertKind,
    Candidate,
    Clause,
    EvidenceRef,
    PreprocessedChat,
    StoreContext,
    StoreItem,
)

MATCH_THRESHOLD = 88  # min token_set_ratio for an entity mention
AMBIGUITY_MARGIN = 6  # entities within this many points of the best are ambiguous
TOKEN_SNAP = 85  # min ratio to snap a typo'd clause token to an entity-name token
DEFAULT_OVERDUE_DAYS = 30  # used (and flagged) when no day count is ever stated
LOW_STOCK_FRACTION = 0.2  # below = round(0.2 * usualStock) when not stated

# --------------------------------------------------------------------------- kind signals

_SIGNALS: list[tuple[AlertKind, re.Pattern[str], float]] = [
    # OUT_OF_STOCK
    (AlertKind.OUT_OF_STOCK, re.compile(r"\bkhatam\b"), 2.0),
    (AlertKind.OUT_OF_STOCK, re.compile(r"\b(stock|maal)\s+(zero|0|nahi|nhi)\b"), 3.0),
    (AlertKind.OUT_OF_STOCK, re.compile(r"\b(nahi|nhi)\s+(hai\s+)?(stock|maal)\b"), 3.0),
    (AlertKind.OUT_OF_STOCK, re.compile(r"\bstock\b.*\bkhatam\b|\bkhatam\b.*\bstock\b"), 1.0),
    (AlertKind.OUT_OF_STOCK, re.compile(r"\b(end|finish|finished|over|zero|nil)\b.{0,12}\b(hai|ho|hua|hogaya|gaya)\b"), 3.0),
    (AlertKind.OUT_OF_STOCK, re.compile(r"\bstock\s+(mein|me|men)\s+(nahi|nhi)\b"), 3.0),
    # LOW_STOCK
    (AlertKind.LOW_STOCK, re.compile(r"\bbacha\b"), 2.0),
    (AlertKind.LOW_STOCK, re.compile(r"\bkitna\b.{0,14}\b(stock|maal|bacha)\b"), 1.5),
    (AlertKind.LOW_STOCK, re.compile(r"\bstock\s+(kitna|check|kam|low|batao|bata|level)\b"), 3.0),
    (AlertKind.LOW_STOCK, re.compile(r"\b(stock|maal)\b.{0,24}\b(kam|niche|neeche|neche|below|low)\b"), 3.0),
    (AlertKind.LOW_STOCK, re.compile(r"\b(below|under|less than)\s+\d+"), 2.0),
    # PAYMENT_RECEIVED
    (AlertKind.PAYMENT_RECEIVED, re.compile(r"\b(payment|paisa|paise|amount|upi|transfer)\b"), 1.0),
    (AlertKind.PAYMENT_RECEIVED,
     re.compile(r"\b(paisa|paise|amount|upi|transfer)\b.{0,25}\b(aaya|aaye|aayi|mila|mile|bheje|bheja|bheji|bhej|received|credited|kiya)\b"), 3.0),
    (AlertKind.PAYMENT_RECEIVED,
     re.compile(r"\b(payment|paisa|paise|amount|upi)\b.{0,25}\b(aaya|aaye|aayi|aa|mila|mil|received|credited|kiya|bheja|bhej)\b"), 3.0),
    (AlertKind.PAYMENT_RECEIVED,
     re.compile(r"\b(aaya|aaye|mila|received)\b.{0,15}\b(payment|paisa|paise)\b"), 3.0),
    (AlertKind.PAYMENT_RECEIVED, re.compile(r"\bpaid\b"), 2.0),
    (AlertKind.PAYMENT_RECEIVED, re.compile(r"\b(payment|paisa|paise)\b.{0,15}\b(aate hi|aane par)\b"), 3.0),
    # OVERDUE_INVOICES
    (AlertKind.OVERDUE_INVOICES, re.compile(r"\b(udhaar|outstanding|balance)\b"), 2.0),
    # "pending shipments / orders / entries" are not unpaid invoices
    (AlertKind.OVERDUE_INVOICES, re.compile(
        r"(?<!shipments )(?<!shipment )(?<!orders )(?<!order )(?<!deliveries )(?<!entries )(?<!sync )"
        r"\bpending\b(?!\s+(?:shipments?|deliver\w*|entries|records?|orders?|sync|items?))"), 2.0),
    (AlertKind.OVERDUE_INVOICES, re.compile(r"\b(overdue|outstanding)\b"), 3.0),
    (AlertKind.OVERDUE_INVOICES, re.compile(r"\binvoices?\b"), 1.0),
    (AlertKind.OVERDUE_INVOICES, re.compile(r"\binvoices?\b.{0,25}\b(pending|overdue|days)\b"), 2.0),
    # NEW_ORDER
    (AlertKind.NEW_ORDER, re.compile(r"\b(naya|nayi|naye|new)\s+orders?\b"), 4.0),
    (AlertKind.NEW_ORDER, re.compile(r"\borders?\s+(aaya|aaye|aayi|mila|mile|aa)\b"), 3.0),
    (AlertKind.NEW_ORDER, re.compile(r"\b(koi|kitne)\s+orders?\b"), 2.0),
    (AlertKind.NEW_ORDER, re.compile(r"\borders?\b.{0,20}\b(lagte hi|aate hi|aane par|place hote hi|place ho)\b"), 3.0),
    (AlertKind.NEW_ORDER, re.compile(r"\borders?\b"), 1.0),
    # ORDER_STATUS_CHANGE
    (AlertKind.ORDER_STATUS_CHANGE,
     re.compile(r"\border\b.{0,25}\b(delivered|cancelled|dispatched|shipped|returned|confirmed|packed)\b"), 4.0),
    (AlertKind.ORDER_STATUS_CHANGE,
     re.compile(r"\b(delivered|cancelled|dispatched|shipped|returned)\b"), 2.0),
]
MIN_KIND_SCORE = 2.0
STRONG_KIND_SCORE = 3.0

_STATUS_RE = re.compile(r"\b(delivered|cancelled|dispatched|shipped|returned|confirmed|packed)\b")
_DAYS_RE = re.compile(r"\b(\d{1,3})\s*days?\b")
_WEEKS_RE = re.compile(r"\b(\d{1,2})\s*(?:weeks?|hafte|hafta)\b")
_MIN_AMOUNT_RES = [
    re.compile(r"\b(\d{3,7})\s*(?:rs\s*)?(?:(?:se|ke)\s+)?(?:upar|zyada|jyada|above|more|bada|badi)\b"),
    re.compile(r"\b(?:above|over|minimum|min|atleast|more than)\s*(?:rs\s*)?(\d{3,7})\b"),
    re.compile(r"\brs\s*(\d{3,7})\s*(?:(?:se|ke)\s+)?(?:upar|zyada|jyada|above)\b"),
]
_BELOW_RES = [
    re.compile(r"\b(\d{1,5})\s*(?:[a-z]+\s+)?se\s+(?:kam|niche|neeche|neche)\b"),
    re.compile(r"\b(?:below|under|less than)\s*(\d{1,5})\b"),
    re.compile(r"\b(\d{1,5})\s*(?:[a-z]+\s+)?(?:se\s+)?(?:below|kam hone|kam ho)\b"),
]


def score_kinds(text: str) -> dict[AlertKind, float]:
    """Sum lexical signal weights per alert kind for a normalized clause."""
    scores: dict[AlertKind, float] = defaultdict(float)
    for kind, rx, weight in _SIGNALS:
        if rx.search(text):
            scores[kind] += weight
    return dict(scores)


def strong_kind_signal(text: str) -> bool:
    """True if any kind scores strongly enough that the clause is surely actionable."""
    scores = score_kinds(text)
    return bool(scores) and max(scores.values()) >= STRONG_KIND_SCORE


def assign_kind(text: str) -> tuple[AlertKind, float] | None:
    """Return (kind, margin over runner-up) or ``None`` if no kind is convincing/unique."""
    scores = score_kinds(text)
    if not scores:
        return None
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_kind, best = ranked[0]
    runner = ranked[1][1] if len(ranked) > 1 else 0.0
    if best < MIN_KIND_SCORE or best - runner <= 0:
        return None
    return best_kind, best - runner


# --------------------------------------------------------------------------- entities


def skeleton(token: str) -> str:
    """Spelling-variance-tolerant form for fuzzy name matching (ee->i, oo->u, aa->a...)."""
    t = token.lower()
    for a, b in (("ee", "i"), ("ii", "i"), ("oo", "u"), ("aa", "a"), ("w", "v"), ("z", "j")):
        t = t.replace(a, b)
    return t


@dataclass(frozen=True)
class Resolution:
    """Entity resolution for one clause: a single id, an ambiguous id set, or nothing."""

    ids: tuple[str, ...] = ()

    @property
    def resolved(self) -> bool:
        return len(self.ids) == 1

    @property
    def ambiguous(self) -> bool:
        return len(self.ids) > 1


class EntityIndex:
    """Fuzzy index over item or customer names/aliases of one store."""

    def __init__(self, entities: list[tuple[str, list[str]]]) -> None:
        self.names: dict[str, list[str]] = {}
        vocab: set[str] = set()
        for ent_id, names in entities:
            skel = []
            for name in names:
                toks = [skeleton(t) for t in normalize_text(name).split()]
                toks = [t for t in toks if t not in STOPWORDS]
                if toks:
                    skel.append(" ".join(toks))
                    vocab.update(toks)
            self.names[ent_id] = skel
        self.vocab = sorted(vocab)

    def _snap(self, tok: str) -> str | None:
        if tok in self.vocab:
            return tok
        if len(tok) < 3 or tok in STOPWORDS:
            return None
        hit = process.extractOne(tok, self.vocab, scorer=fuzz.ratio, score_cutoff=TOKEN_SNAP)
        return hit[0] if hit else None

    def resolve(self, text: str) -> Resolution:
        """Find the store entity mentioned in ``text`` (see module docstring)."""
        runs: list[list[str]] = []
        current: list[str] = []
        for raw in text.split():
            snapped = self._snap(skeleton(raw))
            if snapped is not None:
                current.append(snapped)
            elif current:
                runs.append(current)
                current = []
        if current:
            runs.append(current)
        best: dict[str, float] = {}
        for run in runs:
            if all(t in GENERIC_NAME_TOKENS for t in run):
                continue
            window = " ".join(run)
            digit_tokens = [t for t in run if any(c.isdigit() for c in t)]
            for ent_id, names in self.names.items():
                for name in names:
                    if any(t not in name.split() for t in digit_tokens):
                        continue
                    score = fuzz.token_set_ratio(window, name)
                    if score > best.get(ent_id, 0.0):
                        best[ent_id] = score
        hits = {k: v for k, v in best.items() if v >= MATCH_THRESHOLD}
        if not hits:
            return Resolution()
        top = max(hits.values())
        close = sorted(k for k, v in hits.items() if top - v <= AMBIGUITY_MARGIN)
        return Resolution(tuple(close))


def _item_names(item: StoreItem) -> list[str]:
    return [item.name, *item.aliases]


def build_indexes(store: StoreContext) -> tuple[EntityIndex, EntityIndex]:
    """Return (item index, customer index) for a store."""
    items = EntityIndex([(i.id, _item_names(i)) for i in store.items])
    custs = EntityIndex([(c.id, [c.name, *c.aliases]) for c in store.customers])
    return items, custs


def infer_usual_stock(store: StoreContext, pre: PreprocessedChat, item: StoreItem) -> float | None:
    """``usualStock`` from the store, else the median stock level MEA replies report for it."""
    if item.usual_stock is not None:
        return item.usual_stock
    index = EntityIndex([(item.id, _item_names(item))])
    levels: list[int] = []
    for msg in pre.mea_messages:
        if index.resolve(msg.clean_text).resolved:
            m = re.search(r"\bstock\D{0,12}(\d{1,6})\b|\b(\d{1,6})\s*(?:[a-z]+\s+)?bacha\b", msg.clean_text)
            if m:
                levels.append(int(m.group(1) or m.group(2)))
    return float(statistics.median(levels)) if levels else None


# --------------------------------------------------------------------------- slots


def _first_status(text: str) -> str | None:
    m = _STATUS_RE.search(text)
    return m.group(1) if m else None


def _days_in(text: str) -> int | None:
    m = _DAYS_RE.search(text)
    if m:
        return int(m.group(1))
    m = _WEEKS_RE.search(text)
    return int(m.group(1)) * 7 if m else None


def _first_match(patterns: list[re.Pattern[str]], text: str) -> int | None:
    for rx in patterns:
        m = rx.search(text)
        if m:
            return int(m.group(1))
    return None


def _mode(values: list[int], min_count: int = 2) -> int | None:
    if not values:
        return None
    counts = Counter(values)
    value, count = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return value if count >= min_count else None


# --------------------------------------------------------------------------- candidates

_ITEM_KINDS = {AlertKind.LOW_STOCK, AlertKind.OUT_OF_STOCK}


@dataclass
class _Tagged:
    clause: Clause
    kind: AlertKind
    margin: float
    resolution: Resolution
    status: str | None


def _evidence(clauses: list[Clause]) -> list[EvidenceRef]:
    seen: dict[int, EvidenceRef] = {}
    for c in sorted(clauses, key=lambda c: (c.date, c.msg_id)):
        seen.setdefault(c.msg_id, EvidenceRef(msg_id=c.msg_id, date=c.date, raw_text=c.raw_text))
    return list(seen.values())


def extract_candidates(
    stage2: Stage2Result, pre: PreprocessedChat, store: StoreContext, catalog: AlertCatalog
) -> list[Candidate]:
    """Turn Stage 2 clauses into catalog-valid habit candidates (passing the habit gate)."""
    gate = catalog.gate
    item_idx, cust_idx = build_indexes(store)
    items_by_id = {i.id: i for i in store.items}

    multi_msgs: set[int] = set()
    per_msg_kinds: dict[int, set[AlertKind]] = defaultdict(set)
    tagged: list[_Tagged] = []
    for clause in stage2.clauses:
        assigned = assign_kind(clause.text)
        if assigned is None:
            continue
        kind, margin = assigned
        index = item_idx if kind in _ITEM_KINDS else cust_idx
        status = _first_status(clause.text) if kind == AlertKind.ORDER_STATUS_CHANGE else None
        tagged.append(_Tagged(clause, kind, margin, index.resolve(clause.text), status))
        per_msg_kinds[clause.msg_id].add(kind)
    multi_msgs = {m for m, ks in per_msg_kinds.items() if len(ks) > 1}

    by_kind: dict[AlertKind, list[_Tagged]] = defaultdict(list)
    for t in tagged:
        by_kind[t.kind].append(t)

    candidates: list[Candidate] = []
    for kind, group in by_kind.items():
        # sub-groups keyed by (status, entity-resolution); status only for ORDER_STATUS_CHANGE
        keyed: dict[tuple[str | None, tuple[str, ...]], list[_Tagged]] = defaultdict(list)
        for t in group:
            keyed[(t.status, t.resolution.ids)].append(t)

        promoted: set[int] = set()
        specific_groups: list[tuple[str | None, tuple[str, ...], list[_Tagged]]] = []
        for (status, ids), members in keyed.items():
            if not ids:
                continue
            if gate.passes({m.clause.date for m in members}, {m.clause.msg_id for m in members}):
                specific_groups.append((status, ids, members))
                promoted.update(id(m) for m in members)

        generic: dict[str | None, list[_Tagged]] = defaultdict(list)
        if kind not in _ITEM_KINDS:
            for t in group:
                if id(t) not in promoted:
                    generic[t.status].append(t)

        for status, ids, members in specific_groups:
            cand = _build(kind, members, ids, status, pre, store, items_by_id, multi_msgs)
            if cand:
                candidates.append(cand)
        for status, members in generic.items():
            if gate.passes({m.clause.date for m in members}, {m.clause.msg_id for m in members}):
                cand = _build(kind, members, (), status, pre, store, items_by_id, multi_msgs)
                if cand:
                    candidates.append(cand)

    return [c for c in candidates if not catalog.check(c.kind, c.settings, tuple(c.pick_options))]


def _build(
    kind: AlertKind,
    members: list[_Tagged],
    ids: tuple[str, ...],
    status: str | None,
    pre: PreprocessedChat,
    store: StoreContext,
    items_by_id: dict[str, StoreItem],
    multi_msgs: set[int],
) -> Candidate | None:
    clauses = [m.clause for m in members]
    texts = [c.text for c in clauses]
    settings: dict[str, Any] = {}
    pick_options: dict[str, list[str]] = {}
    defaulted: list[str] = []
    needs_pick = False

    id_key = "itemId" if kind in _ITEM_KINDS else "customerId"
    if len(ids) == 1:
        settings[id_key] = ids[0]
    elif len(ids) > 1:
        needs_pick = True
        pick_options[id_key] = list(ids)

    if kind == AlertKind.ORDER_STATUS_CHANGE:
        if status is None:
            return None
        settings["status"] = status
    elif kind in (AlertKind.PAYMENT_RECEIVED, AlertKind.NEW_ORDER):
        amount = _mode([a for t in texts if (a := _first_match(_MIN_AMOUNT_RES, t)) is not None])
        if amount is not None:
            settings["minAmount"] = amount
    elif kind == AlertKind.OVERDUE_INVOICES:
        days = _mode([d for t in texts if (d := _days_in(t)) is not None])
        if days is None:
            days = DEFAULT_OVERDUE_DAYS
            defaulted.append("days")
        settings["days"] = days
    elif kind == AlertKind.LOW_STOCK:
        below = _mode([b for t in texts if (b := _first_match(_BELOW_RES, t)) is not None])
        if below is None and len(ids) == 1:
            usual = infer_usual_stock(store, pre, items_by_id[ids[0]])
            if usual:
                below = round(LOW_STOCK_FRACTION * usual)
                defaulted.append("below")
        if below is not None:
            settings["below"] = below

    dates = sorted({c.date for c in clauses})
    return Candidate(
        kind=kind,
        settings=settings,
        needs_pick=needs_pick,
        pick_options=pick_options,
        dates=dates,
        count=len({c.msg_id for c in clauses}),
        evidence_pool=_evidence(clauses),
        defaulted=defaulted,
        kind_margin=round(sum(m.margin for m in members) / len(members), 2),
        multi_intent=any(c.msg_id in multi_msgs for c in clauses),
    )
