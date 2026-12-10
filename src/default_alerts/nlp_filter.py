"""Stage 2 — noise filtering, clause splitting, n-gram clustering & the distinct-day gate.

Zero LLM cost. Greetings, acknowledgements and periodic report requests are removed with
rules plus a small TF-IDF + LogisticRegression intent classifier trained on *generalized
synthetic prototypes* (no store sentences). Surviving clauses are clustered with word and
character n-gram TF-IDF; clusters seen on fewer than ``minDistinctDays`` calendar days are
discarded before any entity extraction or LLM work.
"""

from __future__ import annotations

import itertools
import re
from functools import lru_cache

import numpy as np
from rapidfuzz import fuzz, process
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .schemas import Clause, PreprocessedChat, StoreContext

# --------------------------------------------------------------------------- rules

CLAUSE_SPLIT_RE = re.compile(r"\s+(?:aur|and|plus|also|saath me|saath mein)\s+|[,;?!|]+")

REPORT_RES = [
    re.compile(r"\b(total|poora|pura)\s+(sale|sales|bikri|collection|hisab|profit)\b"),
    re.compile(r"\b(aaj|kal|din|roz|roj|hafte|mahine|mahina|month|week)\s*(ka|ki|ke)?\s*(hisab|hisaab|report|summary|sale|sales|collection)\b"),
    re.compile(r"\b(daily|weekly|monthly|morning|evening|yearly|periodic)\b.{0,20}\b(report|summary|hisab|sale|sales|update)\b"),
    re.compile(r"\b(report|summary|hisab kitab|hisab)\s+(bhej|bhejo|bhejna|do|dena|batao|chahiye)\b"),
    re.compile(r"\bsale\s+(kitni|kitna|kitne)\b"),
    re.compile(r"\bprofit\b"),
    re.compile(r"\b(is|iss|pichle|last|this)\s+(mahine|month|hafte|week)\b.{0,25}\b(sale|total|hisab|report)\b"),
]

GREETING_RE = re.compile(
    r"^(?:hello|hi+|hey|namaste|namaskar|ram ram|radhe radhe|jai (?:shree )?(?:krishna|ram)|"
    r"sat sri akal|good (?:morning|evening|afternoon|night)|gm|gn|kaise ho|how are you|"
    r"kya haal hai|salaam|salam)(?:\s+(?:sir|ji|bhai|madam|mea|team))*$"
)
ACK_RE = re.compile(
    r"^(?:ok(?:ay)?|k|thik(?: hai| h)?|theek hai|thanks?(?: you)?|thank u|dhanyavaad|shukriya|"
    r"done|haan(?: ji)?|han ji|ji|accha|achha|got it|noted|sahi hai|bilkul|ji haan|yes|no|nahi)"
    r"(?:\s+(?:sir|ji|bhai|mea|thanks|thik hai))*$"
)

# --------------------------------------------------------------------------- intent classifier

_GREETINGS = ["hello", "hi", "hii", "hey", "good morning", "good evening", "namaste", "ram ram",
              "radhe radhe", "jai shree krishna", "gm", "sat sri akal", "kaise ho", "how are you",
              "kya haal hai"]
_ACKS = ["ok", "okay", "thik hai", "theek hai", "thanks", "thank you", "dhanyavaad", "shukriya",
         "done", "haan", "han ji", "accha", "got it", "noted", "sahi hai", "bilkul"]
_SUFFIX = ["", " sir", " bhai", " ji"]
_REPORT_HEADS = ["is mahine ki", "aaj ka", "kal ka", "weekly", "daily", "monthly", "hafte ki",
                 "pichle mahine ki", "morning", "evening", "last week ka"]
_REPORT_TAILS = ["total sale", "hisab", "sale report", "summary", "profit", "hisab kitab",
                 "report", "collection", "sale kitni hui"]
_REPORT_ASK = ["", " bhej do", " bhejna", " batao", " chahiye"]
_PARTIES = ["ramesh", "suresh", "mohan", "party", "customer", "vendor", "dealer"]
_GOODS = ["maal", "item", "product", "saman", "goods", "stock item"]
_ACTION_TEMPLATES = [
    "{p} ka payment aaya kya", "payment aaya kya", "{p} ka paisa aa gaya", "payment mila kya {p}",
    "{g} kitna bacha hai", "{g} ka stock kitna hai", "{g} khatam ho gaya", "{g} stock check karo",
    "{g} khatam hai kya", "{g} {n} se kam ho to batana", "naya order aaya kya", "koi new order aaya",
    "{p} ka order aaya", "order delivered ho gaya kya", "{p} ka order cancelled hua",
    "order dispatched hua kya", "{p} ka udhaar pending hai", "{n} days se pending invoice",
    "{p} ka {n} days se pending hai", "overdue invoices kaun se hain", "{p} ka balance baaki hai",
]


def build_intent_prototypes() -> list[tuple[str, str]]:
    """Return (text, label) training prototypes: greeting / ack / report / actionable."""
    data: list[tuple[str, str]] = []
    data += [(g + s, "greeting") for g in _GREETINGS for s in _SUFFIX]
    data += [(a + s, "ack") for a in _ACKS for s in _SUFFIX]
    data += [(h + " " + t + a, "report")
             for h, t, a in itertools.product(_REPORT_HEADS, _REPORT_TAILS, _REPORT_ASK)]
    for tpl in _ACTION_TEMPLATES:
        for p, g, n in itertools.product(_PARTIES[:4], _GOODS[:4], ["3", "10"]):
            data.append((tpl.format(p=p, g=g, n=n), "actionable"))
    return sorted(set(data))


@lru_cache(maxsize=1)
def get_intent_model() -> Pipeline:
    """Train (once) and return the TF-IDF + LogisticRegression clause-intent classifier."""
    texts, labels = zip(*build_intent_prototypes(), strict=True)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000, C=10.0, class_weight="balanced")),
    ])
    model.fit(list(texts), list(labels))
    return model


def is_report_request(text: str) -> bool:
    """True if ``text`` asks for a periodic report/summary (never an alert habit)."""
    return any(r.search(text) for r in REPORT_RES)


def classify_clause(text: str, strong_signal: bool = False) -> str:
    """Return ``greeting``/``ack``/``report``/``actionable`` for a normalized clause.

    Rules run first; ``strong_signal`` (a strong domain keyword match computed by the
    caller) short-circuits the statistical model so real habits are never vetoed.
    """
    if is_report_request(text):
        return "report"
    if GREETING_RE.match(text):
        return "greeting"
    if ACK_RE.match(text):
        return "ack"
    if strong_signal:
        return "actionable"
    model = get_intent_model()
    proba = model.predict_proba([text])[0]
    label = str(model.classes_[int(np.argmax(proba))])
    return label if proba.max() >= 0.55 else "actionable"


# --------------------------------------------------------------------------- clauses

_FAMILIES = {
    "stock": re.compile(r"\b(stock|bacha|khatam|maal|kam|low)\b"),
    "pay": re.compile(r"\b(payment|paisa|paise|received|mila|aaya|aaye)\b"),
    "order": re.compile(r"\b(order|delivered|cancelled|dispatched|shipped)\b"),
    "dues": re.compile(r"\b(pending|udhaar|invoice|invoices|overdue|outstanding|balance)\b"),
}
_DIGITS_RE = re.compile(r"\d+")
STOPWORDS = frozenset(
    "ka ki ke ko se ne me mein men hai hain ho hua hui kya aur ya to bhi tha thi the "
    "ji bhai sir madam jee aaj kal abhi koi kuch ye woh yeh wo please plz batao bata dena "
    "dekho dekh karo kar do de".split()
)
GENERIC_NAME_TOKENS = frozenset(
    "traders trader steel steels store stores enterprises enterprise sons and co company "
    "agency agencies mr mrs shri shree m s pvt ltd & ji bhai".split()
)


def split_clauses(text: str) -> list[str]:
    """Split a normalized message into topic clauses (multi-topic messages)."""
    parts = [p.strip() for p in CLAUSE_SPLIT_RE.split(text)]
    return [p for p in parts if len(p) >= 2]


def intent_hints(text: str) -> str:
    """Coarse domain-family tags appended to clause text so paraphrases cluster together."""
    tags = [f"__fam_{name}__" for name, rx in _FAMILIES.items() if rx.search(text)]
    return " ".join(tags * 3)


def _entity_token_vocab(store: StoreContext) -> list[str]:
    from .preprocessing import normalize_text

    vocab: set[str] = set()
    for ent in [*store.items, *store.customers]:
        for name in [ent.name, *ent.aliases]:
            vocab.update(t for t in normalize_text(name).split()
                         if len(t) >= 3 and t not in STOPWORDS)
    return sorted(vocab)


def mask_text(text: str, vocab: list[str]) -> str:
    """Mask numbers and store-entity tokens so clustering sees intent, not names."""
    out: list[str] = []
    for tok in text.split():
        if tok in STOPWORDS:
            out.append(tok)
        elif _DIGITS_RE.fullmatch(tok):
            out.append("num")
        elif vocab and len(tok) >= 3 and process.extractOne(
            tok, vocab, scorer=fuzz.ratio, score_cutoff=88
        ) and not any(rx.search(tok) for rx in _FAMILIES.values()):
            out.append("ent")
        else:
            out.append(tok)
    return " ".join(out)


def cluster_texts(texts: list[str], distance_threshold: float = 0.8) -> list[int]:
    """Cluster texts with word(1-2) + char_wb(3-5) TF-IDF and agglomerative cosine clustering."""
    if len(texts) < 2:
        return [0] * len(texts)
    features = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])
    matrix = features.fit_transform(texts).toarray()
    labels = AgglomerativeClustering(
        n_clusters=None, metric="cosine", linkage="average", distance_threshold=distance_threshold
    ).fit_predict(matrix)
    return [int(x) for x in labels]


class Stage2Result:
    """Output of Stage 2: surviving clauses plus filtering statistics."""

    def __init__(self, clauses: list[Clause], stats: dict[str, int]) -> None:
        self.clauses = clauses
        self.stats = stats


def filter_and_cluster(
    pre: PreprocessedChat, store: StoreContext, min_distinct_days: int
) -> Stage2Result:
    """Run Stage 2 and return clauses from clusters spanning >= ``min_distinct_days`` days."""
    from .nlp_extract import strong_kind_signal  # local import avoids a cycle

    stats = {"messages": len(pre.seller_messages), "clauses": 0, "noise": 0,
             "actionable": 0, "dropped_by_gate": 0}
    raw_clauses: list[Clause] = []
    cid = 0
    for msg in pre.seller_messages:
        for text in split_clauses(msg.clean_text):
            stats["clauses"] += 1
            label = classify_clause(text, strong_signal=strong_kind_signal(text))
            if label != "actionable":
                stats["noise"] += 1
                continue
            raw_clauses.append(Clause(clause_id=cid, msg_id=msg.msg_id, date=msg.date,
                                      raw_text=msg.raw_text, text=text))
            cid += 1
    stats["actionable"] = len(raw_clauses)
    if not raw_clauses:
        return Stage2Result([], stats)

    vocab = _entity_token_vocab(store)
    docs = [f"{mask_text(c.text, vocab)} {intent_hints(c.text)}" for c in raw_clauses]
    labels = cluster_texts(docs)
    days_per_cluster: dict[int, set[str]] = {}
    for clause, label in zip(raw_clauses, labels, strict=True):
        clause.cluster_id = label
        days_per_cluster.setdefault(label, set()).add(clause.date)
    kept = [c for c in raw_clauses if len(days_per_cluster[c.cluster_id]) >= min_distinct_days]
    stats["dropped_by_gate"] = len(raw_clauses) - len(kept)
    return Stage2Result(kept, stats)
