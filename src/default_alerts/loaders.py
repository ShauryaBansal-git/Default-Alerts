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
