"""Pydantic v2 contracts: catalog, store/chat inputs, pipeline candidates and final output."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Settings that identify *what* an alert is about (vs. tunable thresholds).
IDENTITY_KEYS: tuple[str, ...] = ("itemId", "customerId", "status")
#: Settings that reference store entities and must exist in the store.
ENTITY_KEYS: tuple[str, ...] = ("itemId", "customerId")


class AlertKind(StrEnum):
    """The alert kinds MEA supports (the only kinds ever emitted)."""

    NEW_ORDER = "NEW_ORDER"
    ORDER_STATUS_CHANGE = "ORDER_STATUS_CHANGE"
    PAYMENT_RECEIVED = "PAYMENT_RECEIVED"
    LOW_STOCK = "LOW_STOCK"
    OUT_OF_STOCK = "OUT_OF_STOCK"
    OVERDUE_INVOICES = "OVERDUE_INVOICES"


# --------------------------------------------------------------------------- catalog


class AlertKindSpec(BaseModel):
    """One supported alert kind and the settings it accepts."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    kind: AlertKind
    description: str = ""
    allowed_settings: list[str] = Field(default_factory=list, alias="allowedSettings")
    required_settings: list[str] = Field(default_factory=list, alias="requiredSettings")

    @model_validator(mode="after")
    def _required_must_be_allowed(self) -> AlertKindSpec:
        missing = set(self.required_settings) - set(self.allowed_settings)
        if missing:
            raise ValueError(f"{self.kind}: required settings not allowed: {sorted(missing)}")
        return self


class HabitGate(BaseModel):
    """Rule deciding when a repeated need counts as a habit.

    ``frequency``: the need must appear in at least ``min_occurrences`` messages (any days).
    ``days``: it must appear on at least ``min_distinct_days`` distinct calendar days.
    """

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    mode: Literal["days", "frequency"] = "days"
    min_occurrences: int = Field(default=3, alias="minOccurrences", ge=1)
    min_distinct_days: int = Field(default=3, alias="minDistinctDays", ge=1)

    def passes(self, dates: Iterable[str], msg_ids: Iterable[int]) -> bool:
        """True if the given dates / message ids satisfy the gate."""
        if self.mode == "frequency":
            return len(set(msg_ids)) >= self.min_occurrences
        return len(set(dates)) >= self.min_distinct_days

    @property
    def threshold(self) -> int:
        """The number that must be reached (messages or days, depending on ``mode``)."""
        return self.min_occurrences if self.mode == "frequency" else self.min_distinct_days


def as_gate(value: HabitGate | int) -> HabitGate:
    """Accept a gate, or an int meaning "at least N distinct days"."""
    return value if isinstance(value, HabitGate) else HabitGate(mode="days", min_distinct_days=int(value))


class AlertCatalog(BaseModel):
    """The alert catalog (``alert_kinds.json``)."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    default_channel: str = Field(alias="defaultChannel")
    max_suggestions: int = Field(alias="maxSuggestions", ge=1)
    min_distinct_days: int = Field(alias="minDistinctDays", ge=1)
    alert_kinds: list[AlertKindSpec] = Field(alias="alertKinds")
    habit_gate: HabitGate | None = Field(default=None, alias="habitGate")

    @property
    def gate(self) -> HabitGate:
        """The active habit gate (``minDistinctDays`` is used for the days mode)."""
        g = self.habit_gate or HabitGate(mode="days")
        return g.model_copy(update={"min_distinct_days": self.min_distinct_days})

    def get(self, kind: AlertKind | str) -> AlertKindSpec:
        """Return the spec for ``kind`` or raise ``KeyError``."""
        for spec in self.alert_kinds:
            if spec.kind == kind:
                return spec
        raise KeyError(str(kind))

    def check(
        self, kind: str, settings: dict[str, Any], pending_keys: tuple[str, ...] = ()
    ) -> list[str]:
        """Return validation errors for ``kind``/``settings`` (empty list means valid).

        ``pending_keys`` are required settings the seller will still pick (needsPick).
        """
        try:
            spec = self.get(kind)
        except KeyError:
            return [f"unknown kind {kind!r}"]
        errors = [f"unsupported setting {k!r}" for k in settings if k not in spec.allowed_settings]
        for key in spec.required_settings:
            if key not in settings and key not in pending_keys:
                errors.append(f"missing required setting {key!r}")
        return errors


# --------------------------------------------------------------------------- store


class StoreItem(BaseModel):
    """An inventory item. ``aliases`` are other names the seller may use (e.g. Hindi)."""

    model_config = ConfigDict(populate_by_name=True)

    id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    usual_stock: float | None = Field(default=None, alias="usualStock")
    sku_ids: list[int] = Field(default_factory=list, alias="skuIds",
                               description="Backend SKU ids (one per pack) used when creating alerts.")


class StoreCustomer(BaseModel):
    """A customer / party of the store (``shopId`` is the backend's numeric customer id)."""

    model_config = ConfigDict(populate_by_name=True)

    id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    shop_id: int | None = Field(default=None, alias="shopId")


class ExistingAlert(BaseModel):
    """An alert that is active, turned off, or was declined."""

    id: str | None = None
    kind: AlertKind
    settings: dict[str, Any] = Field(default_factory=dict)


class StoreContext(BaseModel):
    """Store snapshot: inventory, customers and alert state."""

    model_config = ConfigDict(populate_by_name=True)

    store_id: str
    store_name: str
    items: list[StoreItem] = Field(default_factory=list)
    customers: list[StoreCustomer] = Field(default_factory=list)
    alerts: list[ExistingAlert] = Field(default_factory=list)
    turned_off: list[ExistingAlert] = Field(default_factory=list, alias="turnedOff")
    declined: list[ExistingAlert] = Field(default_factory=list)


# --------------------------------------------------------------------------- chat


class ChatMessage(BaseModel):
    """A raw chat message. The JSON key ``from`` maps to ``from_``."""

    model_config = ConfigDict(populate_by_name=True)

    from_: Literal["seller", "mea"] = Field(alias="from")
    at: datetime
    text: str


class StoreChatHistory(BaseModel):
    """Raw chat history between a seller and MEA for one store."""

    store_id: str
    messages: list[ChatMessage] = Field(default_factory=list)


# --------------------------------------------------------------------------- stage 1


class NormalizedMessage(BaseModel):
    """A chat message after Stage 1 (``raw_text`` is untouched, for verbatim evidence)."""

    msg_id: int
    sender: Literal["seller", "mea"]
    at: datetime
    date: str = Field(description="Calendar day, YYYY-MM-DD, in the timestamp's own offset.")
    raw_text: str
    clean_text: str


class PreprocessedChat(BaseModel):
    """Stage 1 output: seller habit messages, separately indexed MEA context."""

    store_id: str
    seller_messages: list[NormalizedMessage] = Field(default_factory=list)
    mea_messages: list[NormalizedMessage] = Field(default_factory=list)
    mea_index: dict[int, list[int]] = Field(default_factory=dict)
    seller_dates: list[str] = Field(default_factory=list)

    @property
    def distinct_seller_days(self) -> int:
        """Number of distinct calendar days with at least one seller message."""
        return len(self.seller_dates)


# --------------------------------------------------------------------------- stages 2-3


class Clause(BaseModel):
    """One clause of a seller message that survived Stage 2 noise filtering."""

    clause_id: int
    msg_id: int
    date: str
    raw_text: str
    text: str
    cluster_id: int = -1


class EvidenceRef(BaseModel):
    """A verbatim seller message usable as evidence."""

    msg_id: int
    date: str
    raw_text: str


class Candidate(BaseModel):
    """A habit candidate produced by Stage 3 (>= minDistinctDays days)."""

    model_config = ConfigDict(populate_by_name=True)

    kind: AlertKind
    settings: dict[str, Any] = Field(default_factory=dict)
    needs_pick: bool = False
    pick_options: dict[str, list[str]] = Field(default_factory=dict)
    dates: list[str] = Field(default_factory=list)
    count: int = 0
    evidence_pool: list[EvidenceRef] = Field(default_factory=list)
    defaulted: list[str] = Field(default_factory=list, description="Slots filled by a default.")
    kind_margin: float = 0.0
    multi_intent: bool = False
    source: Literal["habit", "explicit"] = "habit"
    channels: list[str] = Field(default_factory=list, description="Delivery channels the seller asked for.")

    @property
    def distinct_days(self) -> int:
        """Number of distinct calendar days this habit was seen."""
        return len(self.dates)

    @property
    def last_date(self) -> str:
        """Most recent date this habit was seen."""
        return self.dates[-1] if self.dates else ""


# --------------------------------------------------------------------------- output


class Suggestion(BaseModel):
    """A final suggestion shown to the seller for approval (never auto-enabled)."""

    model_config = ConfigDict(populate_by_name=True)

    kind: AlertKind
    settings: dict[str, Any] = Field(default_factory=dict)
    channel: Literal["IN_APP"] = "IN_APP"
    needs_pick: bool = Field(default=False, alias="needsPick")
    pick_options: dict[str, list[str]] = Field(default_factory=dict, alias="pickOptions")
    score: float = Field(ge=0.0, le=1.0)
    reason: str
    evidence: list[str] = Field(default_factory=list, max_length=3)
    distinct_days: int = Field(alias="distinctDays", ge=1)
    source: Literal["habit", "explicit"] = "habit"
    requested_channels: list[str] = Field(default_factory=list, alias="requestedChannels")
    occurrences: int = Field(default=1, ge=1, description="Number of seller messages behind the suggestion.")


class TokenUsage(BaseModel):
    """LLM token accounting for one store run."""

    mode: Literal["none", "offline-estimate", "live"] = "none"
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    baseline_tokens: int = 0
    sent_tokens: int = 0

    @property
    def reduction(self) -> float:
        """Fraction of baseline (full-chat) tokens saved; 1.0 when nothing is sent."""
        if self.baseline_tokens <= 0:
            return 0.0
        return max(0.0, 1.0 - self.sent_tokens / self.baseline_tokens)


class UnresolvedRequest(BaseModel):
    """An explicit alert request that was understood but could not become a suggestion."""

    kind: str
    quote: str
    reason: str


class SuggestionResult(BaseModel):
    """Pipeline result for one store."""

    model_config = ConfigDict(populate_by_name=True)

    store_id: str
    suggestions: list[Suggestion] = Field(default_factory=list)
    unresolved_requests: list[UnresolvedRequest] = Field(default_factory=list)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class ExpectedSuggestion(BaseModel):
    """Ground-truth suggestion used for evaluation."""

    model_config = ConfigDict(populate_by_name=True)

    kind: AlertKind
    settings: dict[str, Any] = Field(default_factory=dict)
    needs_pick: bool = Field(default=False, alias="needsPick")


class StoreExpected(BaseModel):
    """Ground-truth expected suggestions for one store."""

    store_id: str
    suggestions: list[ExpectedSuggestion] = Field(default_factory=list)
