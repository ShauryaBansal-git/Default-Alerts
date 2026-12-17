
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

from .schemas import AlertCatalog, StoreChatHistory, StoreContext, StoreExpected

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_data_dir(data_dir: Path | str | None = None) -> Path:
    """Resolve the data directory: argument > ``DEFAULT_ALERTS_DATA_DIR`` > ``<root>/data``."""
    if data_dir is not None:
        return Path(data_dir)
    env = os.environ.get("DEFAULT_ALERTS_DATA_DIR")
    return Path(env) if env else _PROJECT_ROOT / "data"


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def load_alert_catalog(path: Path | str | None = None) -> AlertCatalog:
    """Load and validate the alert catalog (``alert_kinds.json``)."""
    if path is None:
        env = os.environ.get("DEFAULT_ALERTS_CATALOG_PATH")
        path = Path(env) if env else _PROJECT_ROOT / "alert_kinds.json"
    return AlertCatalog.model_validate(_read_json(Path(path)))


def load_store_context(store_id: str, data_dir: Path | str | None = None) -> StoreContext:
    """Load the store snapshot for ``store_id`` (``<data_dir>/stores/<store_id>.json``)."""
    path = get_data_dir(data_dir) / "stores" / f"{store_id}.json"
    return StoreContext.model_validate(_read_json(path))


def load_store_chats(store_id: str, data_dir: Path | str | None = None) -> StoreChatHistory:
    """Load the raw chat history for ``store_id`` (``<data_dir>/chats/<store_id>.json``)."""
    path = get_data_dir(data_dir) / "chats" / f"{store_id}.json"
    return StoreChatHistory.model_validate(_read_json(path))


def load_expected(
    store_id: str, data_dir: Path | str | None = None, gate_mode: str | None = None
) -> StoreExpected:
    """Load ground-truth expected suggestions (``<data_dir>/expected/<store_id>.json``).

    With ``gate_mode="frequency"`` a file in ``expected_frequency/`` (stores whose answer differs
    when repeats on one day count) takes precedence over ``expected/``.
    """
    root = get_data_dir(data_dir)
    if gate_mode == "frequency":
        override = root / "expected_frequency" / f"{store_id}.json"
        if override.is_file():
            return StoreExpected.model_validate(_read_json(override))
    return StoreExpected.model_validate(_read_json(root / "expected" / f"{store_id}.json"))


class CsvError(ValueError):
    """The uploaded CSV cannot be understood (the message explains why)."""


_MESSAGE_COLS = ("message", "seller_message", "user_message", "query", "input")
_RESPONSE_COLS = ("response", "reply", "mea_response", "assistant", "answer", "output")
_SENDER_COLS = ("from", "sender", "role")
_TEXT_COLS = ("text", "message", "content")
_TIME_COLS = ("at", "timestamp", "time", "datetime", "date", "created_at", "sent_at")
_TIME_FORMATS = ("%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d-%m-%Y %H:%M:%S",
                 "%d-%m-%Y %H:%M", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y")


def _parse_time(value: str, row: int) -> Any:
    from datetime import datetime

    v = value.strip()
    try:
        return datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        pass
    for fmt in _TIME_FORMATS:
        try:
            return datetime.strptime(v, fmt)
        except ValueError:
            continue
    raise CsvError(f"Row {row}: cannot read the date/time {value!r}. Use e.g. 2026-03-01 10:30:00 or 01/03/2026 10:30.")


def parse_chat_csv(text: str, store_id: str = "upload") -> tuple[StoreChatHistory, dict[str, Any]]:
    """Turn CSV text into a chat history. Returns ``(history, info)``.

    Two layouts are understood (header names are case-insensitive):

    * ``message[,response][,timestamp]`` - one row per seller message and the MEA reply to it.
    * ``from,text[,timestamp]`` - one row per message; ``from`` is ``seller`` or ``mea``.

    A timestamp column (``timestamp``, ``at``, ``date``, ``time``, ...) is optional. Without one,
    rows get sequential synthetic times in file order, so only the frequency gate is meaningful
    (``info["has_timestamps"]`` is False).
    """
    from datetime import datetime, timedelta, timezone

    csv.field_size_limit(10_000_000)
    text = text.lstrip("\ufeff")
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    reader = csv.DictReader(text.splitlines(), dialect=dialect)
    if not reader.fieldnames:
        raise CsvError("The file is empty.")
    cols = {(name or "").strip().lower(): name for name in reader.fieldnames}

    def pick(options: tuple[str, ...]) -> str | None:
        return next((cols[o] for o in options if o in cols), None)

    sender_col, time_col = pick(_SENDER_COLS), pick(_TIME_COLS)
    if sender_col and pick(_TEXT_COLS):
        layout, text_col, response_col = "from,text", pick(_TEXT_COLS), None
    elif pick(_MESSAGE_COLS):
        layout, text_col, response_col = "message,response", pick(_MESSAGE_COLS), pick(_RESPONSE_COLS)
    else:
        raise CsvError("Could not find a message column. The header needs a 'message' column "
                       f"(optionally 'response' and 'timestamp'), or 'from' and 'text'. Found: {list(reader.fieldnames)}")

    base = datetime(2026, 1, 1, 10, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    messages: list[dict[str, str]] = []
    rows = 0
    for i, row in enumerate(reader):
        rows += 1
        when = (_parse_time(row[time_col], i + 2) if time_col and (row.get(time_col) or "").strip()
                else base + timedelta(minutes=2 * i))
        body = (row.get(text_col) or "").strip()
        if layout == "from,text":
            who = (row.get(sender_col) or "").strip().lower()
            who = {"seller": "seller", "user": "seller", "customer": "seller", "mea": "mea",
                   "assistant": "mea", "bot": "mea", "system": "mea"}.get(who, "")
            if body and who:
                messages.append({"from": who, "at": when.isoformat(), "text": body})
            elif body:
                raise CsvError(f"Row {i + 2}: 'from' must be 'seller' or 'mea', got {row.get(sender_col)!r}.")
        else:
            if body:
                messages.append({"from": "seller", "at": when.isoformat(), "text": body})
            reply = (row.get(response_col) or "").strip() if response_col else ""
            if reply and body:
                messages.append({"from": "mea", "at": (when + timedelta(minutes=1)).isoformat(), "text": reply})
    if not any(m["from"] == "seller" for m in messages):
        raise CsvError("No seller messages were found in the file.")
    info = {"rows": rows, "layout": layout, "has_timestamps": bool(time_col),
            "columns": list(reader.fieldnames)}
    return StoreChatHistory.model_validate({"store_id": store_id, "messages": messages}), info


def load_chat_csv(path: Path | str, store_id: str = "csv_store") -> StoreChatHistory:
    """Load a chat CSV file (see :func:`parse_chat_csv` for the accepted layouts)."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    return parse_chat_csv(text, store_id)[0]


def list_store_ids(data_dir: Path | str | None = None) -> list[str]:
    """Return sorted store ids that have a store JSON file."""
    stores = get_data_dir(data_dir) / "stores"
    return sorted(p.stem for p in stores.glob("*.json"))


def load_env_file(path: Path | str | None = None) -> list[str]:
    """Load ``KEY=VALUE`` lines from a ``.env`` file into ``os.environ``.

    Existing environment variables win (never overridden) and empty values are ignored, so a
    blank ``OPENAI_API_KEY=`` template line changes nothing. Without ``path`` the first of
    ``./.env`` and ``<project root>/.env`` that exists is used. Returns the keys that were set.
    """
    candidates = [Path(path)] if path else [Path.cwd() / ".env", _PROJECT_ROOT / ".env"]
    env_path = next((p for p in candidates if p.is_file()), None)
    if env_path is None:
        return []
    loaded: list[str] = []
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and value and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded
