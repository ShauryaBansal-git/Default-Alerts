"""Swappable I/O layer.

Everything that reads catalog / store / chat data lives here. To use live MEA
data sources later, reimplement these functions; callers don't change.
"""

from __future__ import annotations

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


def load_expected(store_id: str, data_dir: Path | str | None = None) -> StoreExpected:
    """Load ground-truth expected suggestions (``<data_dir>/expected/<store_id>.json``)."""
    path = get_data_dir(data_dir) / "expected" / f"{store_id}.json"
    return StoreExpected.model_validate(_read_json(path))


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
