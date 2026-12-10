"""Stage 1 — preprocessing, normalization & day indexing (zero LLM cost).

* Splits seller messages from MEA messages; MEA replies go into a separate
  index so they can give context without polluting seller-habit evidence.
* ``raw_text`` is never modified.
* ``clean_text`` is lowercased, de-noised and normalized across Hindi
  (Devanagari) and Roman Hinglish spellings.
* Timestamps become ``YYYY-MM-DD`` days (the day as written in the timestamp's
  own offset, i.e. the seller's local day) so several same-day messages
  count as one distinct day.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone

from rapidfuzz import fuzz, process

from .schemas import NormalizedMessage, PreprocessedChat, StoreChatHistory

# --------------------------------------------------------------------------- text normalization

_DEV = "\u0900-\u097f"
_BEFORE = rf"(?<![\w{_DEV}])"
_AFTER = rf"(?![\w{_DEV}])"

# Devanagari (after nukta/chandrabindu stripping) -> Roman Hinglish. The Roman
# canonicalization pass below then handles both scripts uniformly.
_DEVANAGARI_WORDS: dict[str, str] = {
    "उधार": "udhaar", "उधारी": "udhaar",
    "खत्म": "khatam", "खतम": "khatam", "खत्तम": "khatam", "खल्लास": "khatam",
    "बाकी": "pending", "बकाया": "pending", "पेंडिंग": "pending",
    "हजार": "hazaar", "हज़ार": "hazaar",
    "दिन": "days", "दिनों": "days",
    "डिलीवर": "delivered", "डिलिवर": "delivered",
    "डिलीवर्ड": "delivered", "डिलिवर्ड": "delivered",
    "रिजेक्ट": "cancelled", "रिजेक्टेड": "cancelled", "रद्द": "cancelled",
    "कैंसल": "cancelled", "कैंसिल": "cancelled",
    "ऑर्डर": "order", "आर्डर": "order", "ऑडर": "order",
    "स्टॉक": "stock", "स्टाक": "stock",
    "पेमेंट": "payment",
    "रुपये": "rs", "रुपए": "rs", "रुपया": "rs", "रूपये": "rs",
    "एक": "ek", "दो": "do", "तीन": "teen", "चार": "chaar", "पाच": "paanch",
    "पांच": "paanch", "सात": "saat", "आठ": "aath", "नौ": "nau", "दस": "das",
    "डेढ": "dedh", "ढाई": "dhai", "सौ": "sau",
}

# Roman variants -> canonical token.
_ROMAN_CANON: dict[str, tuple[str, ...]] = {
    "udhaar": ("udhaar", "udhar", "udhaaar", "uddhar", "udhari", "udhaari"),
    "khatam": ("khatam", "khtm", "khatm", "khatamm", "khatham", "khtam", "khallas", "katam",
               "stock out", "stockout", "out of stock", "outofstock"),
    "pending": ("pending", "pendng", "baki", "baaki", "baqi", "bakaya", "baakee"),
    "delivered": ("delivered", "deliver", "deliverd", "delivar", "dilivered", "diliver", "delivr"),
    "cancelled": ("cancelled", "canceled", "cancel", "cancl", "rejected", "reject", "rejct", "radd"),
    "days": ("days", "day", "din", "dino", "dinon"),
    "payment": ("payment", "paymnt", "pymnt", "pymt"),
    "stock": ("stock", "stok", "stck", "sotck", "stoc"),
    "bacha": ("bacha", "bachaa", "bcha", "bchaa", "bachi", "bache"),
    "aaya": ("aaya", "aya", "ayaa", "aayaa"),
    "kitna": ("kitna", "ketna", "kitnaa", "kitn"),
    "ji": ("ji", "jee", "jii"),
    "check": ("check", "chek", "chck"),
    "dispatched": ("dispatched", "dispatch", "dispatchd", "dispached"),
}

_NUMBER_WORDS: dict[str, str] = {
    "ek": "1", "do": "2", "teen": "3", "char": "4", "chaar": "4", "paanch": "5",
    "panch": "5", "chhe": "6", "chhah": "6", "saat": "7", "aath": "8", "nau": "9",
    "das": "10", "bees": "20", "pachas": "50", "sau": "100", "dedh": "1.5", "dhai": "2.5",
}


def _word_re(words: Iterable[str]) -> re.Pattern[str]:
    alts = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"{_BEFORE}(?:{alts}){_AFTER}")


_DEVANAGARI_RE = _word_re(_DEVANAGARI_WORDS)
_ROMAN_RES: list[tuple[str, re.Pattern[str]]] = [
    (canon, _word_re(variants)) for canon, variants in _ROMAN_CANON.items()
]
_CURRENCY_RE = _word_re(("rs", "rupees", "rupee", "rupaye", "rupiye", "rupay", "inr"))
_NUMWORD_RE = re.compile(
    rf"{_BEFORE}({'|'.join(sorted(_NUMBER_WORDS, key=len, reverse=True))})\s+"
    rf"(?=(?:hazaar|hazar|hajaar|hajar|hazzar|days){_AFTER})"
)
_HAZAAR_RE = re.compile(
    rf"(?<![\w.])(?:(\d+(?:\.\d+)?)\s*)?(?:hazaar|hazar|hajaar|hajar|hazzar){_AFTER}"
)
_K_RE = re.compile(rf"(?<![\w.])(\d+(?:\.\d+)?)\s*k{_AFTER}")
_DIGIT_COMMA_RE = re.compile(r"(?<=\d),(?=\d{2,3}(?:\D|$))")
_RS_DOT_RE = re.compile(r"\brs\.\s*(?=\d)")
_INVISIBLE_RE = re.compile("[\u200b-\u200d\u2060\ufeff]")
_NOISE_RE = re.compile(rf"[^\w\s{_DEV}%.]")
_STRAY_DOT_RE = re.compile(r"(?<!\d)\.|\.(?!\d)")
_SPACE_RE = re.compile(r"\s+")
_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
# nukta (ज़->ज), chandrabindu (पाँच->पाच), danda (।, ॥) are noise for matching
_DEV_STRIP = str.maketrans({"\u093c": None, "\u0901": None, "\u0964": " ", "\u0965": " "})


# --------------------------------------------------------------------------- transliteration

_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j",
    "झ": "jh", "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t",
    "थ": "th", "द": "d", "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh",
    "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}
_INDEP_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri", "ए": "e",
    "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o",
}
_MATRAS = {
    "\u093e": "a", "\u093f": "i", "\u0940": "ee", "\u0941": "u", "\u0942": "oo",
    "\u0943": "ri", "\u0947": "e", "\u0948": "ai", "\u094b": "o", "\u094c": "au",
    "\u0949": "o",
}
_DEV_RUN_RE = re.compile(f"[{_DEV}]+")


def _translit_word(word: str) -> str:
    """Rough Devanagari -> Roman transliteration (good enough for fuzzy matching).

    Applies simple Hindi schwa deletion (कितना -> kitna, कपिल -> kapil).
    """
    # units: (text, kind) with kind "inh" (consonant + inherent a), "cv" (consonant + explicit
    # vowel / conjunct tail) or "v" (anything else)
    units: list[tuple[str, str]] = []
    i, n = 0, len(word)
    while i < n:
        ch = word[i]
        nxt = word[i + 1] if i + 1 < n else ""
        if ch in _CONS:
            if nxt in _MATRAS:
                units.append((_CONS[ch] + _MATRAS[nxt], "cv"))
                i += 2
                continue
            if nxt == "\u094d":
                units.append((_CONS[ch], "v"))
                i += 2
                continue
            units.append((_CONS[ch] + "a", "inh"))
        elif ch in _INDEP_VOWELS:
            units.append((_INDEP_VOWELS[ch], "v"))
        elif ch == "\u0902":
            units.append(("n", "v"))
        elif ch == "\u0903":
            units.append(("h", "v"))
        elif ch in _MATRAS:
            units.append((_MATRAS[ch], "v"))
        i += 1
    consonants = sum(1 for _, k in units if k in ("inh", "cv"))
    keep: list[str] = []
    for idx, (text, kind) in enumerate(units):
        if kind == "inh":
            is_last = idx == len(units) - 1
            if is_last and consonants >= 2:
                text = text[:-1]
            elif (
                0 < idx < len(units) - 1
                and units[idx - 1][0][-1] in "aeiou"
                and units[idx + 1][1] == "cv"
            ):
                text = text[:-1]
        keep.append(text)
    return "".join(keep)


def transliterate_devanagari(text: str) -> str:
    """Transliterate any remaining Devanagari runs in ``text`` to Roman letters."""
    return _DEV_RUN_RE.sub(lambda m: _translit_word(m.group(0)), text)


# --------------------------------------------------------------------------- typo vocabulary

_TYPO_VOCAB = (
    "payment", "pending", "delivered", "cancelled", "invoice", "udhaar", "khatam",
    "outstanding", "overdue", "dispatched",
)
_TYPO_VOCAB_SET = frozenset(_TYPO_VOCAB)
_MM_RE = re.compile(r"(?<![\w.])(\d+)\s+(mm|kg|gm|ltr|ml)(?![\w])")


@lru_cache(maxsize=4096)
def _fix_token(token: str) -> str:
    if len(token) < 6 or token in _TYPO_VOCAB_SET or not token.isascii() or not token.isalpha():
        return token
    hit = process.extractOne(token, _TYPO_VOCAB, scorer=fuzz.ratio, score_cutoff=82)
    return hit[0] if hit else token


def _thousands(match: re.Match[str]) -> str:
    base = float(match.group(1)) if match.group(1) else 1.0
    return str(int(round(base * 1000)))


def normalize_text(text: str) -> str:
    """Return the ``clean_text`` form of ``text`` (see module docstring).

    Pipeline: unicode/nukta cleanup, lowercase, emoji & punctuation stripping,
    Devanagari -> Roman (known words, then transliteration), Hinglish canonicalization (``udhar``->``udhaar``,
    ``khtm``->``khatam``, ``baki``->``pending``, ``din``->``days``,
    ``deliver``->``delivered``, ``reject``->``cancelled``), and amounts
    (``5k``/``5 hazaar``/``₹5,000`` -> ``5000``).
    """
    s = unicodedata.normalize("NFKC", text)
    s = _INVISIBLE_RE.sub("", s)
    s = s.translate(_DEV_STRIP).translate(_DEV_DIGITS).lower()
    s = _DIGIT_COMMA_RE.sub("", s)
    s = s.replace("₹", " rs ")
    s = _RS_DOT_RE.sub("rs ", s)
    s = _DEVANAGARI_RE.sub(lambda m: f" {_DEVANAGARI_WORDS[m.group(0)]} ", s)
    s = transliterate_devanagari(s)
    for canon, pattern in _ROMAN_RES:
        s = pattern.sub(canon, s)
    s = _CURRENCY_RE.sub("rs", s)
    s = _NUMWORD_RE.sub(lambda m: _NUMBER_WORDS[m.group(1)] + " ", s)
    s = _HAZAAR_RE.sub(_thousands, s)
    s = _K_RE.sub(_thousands, s)
    s = _NOISE_RE.sub(" ", s)
    s = _STRAY_DOT_RE.sub(" ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    s = _MM_RE.sub(r"\1\2", s)
    return " ".join(_fix_token(tok) for tok in s.split())


# --------------------------------------------------------------------------- dates


def to_calendar_date(value: str | datetime) -> str:
    """Convert an ISO-8601 string or datetime to ``YYYY-MM-DD`` (timestamp's own offset)."""
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    return dt.date().isoformat()


def distinct_dates(items: Iterable[NormalizedMessage | str | datetime]) -> list[str]:
    """Sorted unique ``YYYY-MM-DD`` dates; same-day messages count once."""
    out: set[str] = set()
    for item in items:
        out.add(item.date if isinstance(item, NormalizedMessage) else to_calendar_date(item))
    return sorted(out)


def _utc(dt: datetime) -> datetime:
    """Comparable UTC datetime (naive timestamps are assumed to be UTC)."""
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# --------------------------------------------------------------------------- stage 1


def preprocess_chat(
    history: StoreChatHistory, mea_window_minutes: int = 30
) -> PreprocessedChat:
    """Run Stage 1 on a store's chat history.

    Seller and MEA messages are kept in separate lists (chronological, with
    ``msg_id`` = original position). ``mea_index`` maps each seller message to
    MEA messages within ``mea_window_minutes`` either side, for optional
    context lookup only.
    """
    seller: list[NormalizedMessage] = []
    mea: list[NormalizedMessage] = []
    for idx, msg in enumerate(history.messages):
        norm = NormalizedMessage(
            msg_id=idx,
            sender=msg.from_,
            at=msg.at,
            date=to_calendar_date(msg.at),
            raw_text=msg.text,
            clean_text=normalize_text(msg.text),
        )
        (seller if msg.from_ == "seller" else mea).append(norm)

    seller.sort(key=lambda m: (_utc(m.at), m.msg_id))
    mea.sort(key=lambda m: (_utc(m.at), m.msg_id))

    window = timedelta(minutes=mea_window_minutes)
    mea_index = {
        s.msg_id: [m.msg_id for m in mea if abs(_utc(m.at) - _utc(s.at)) <= window]
        for s in seller
    }
    return PreprocessedChat(
        store_id=history.store_id,
        seller_messages=seller,
        mea_messages=mea,
        mea_index=mea_index,
        seller_dates=distinct_dates(seller),
    )


def mea_context_for(chat: PreprocessedChat, seller_msg_id: int) -> list[NormalizedMessage]:
    """Return the nearby MEA messages indexed for a seller message (empty if none)."""
    wanted = set(chat.mea_index.get(seller_msg_id, []))
    return [m for m in chat.mea_messages if m.msg_id in wanted]
