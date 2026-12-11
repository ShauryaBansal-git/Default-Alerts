"""Backend adapter: turns approved suggestions into MEA alert-creation requests.

Contract (from the backend team's sample bodies)::

    POST {ALERTS_API_URL}/v2/scheduled-tasks
    Authorization: <the seller's own token>      (sent exactly as given, no "Bearer" added)

An alert is a scheduled task with ``trigger.kind = "WATCH"`` and ``mode = "DIRECT"``. The body has
``title, instructionSummary, trigger, watch{source, filters}, mode, plan, instruction, delivery``.
There is no draft state and ``isActive`` is not sent on create: **a created alert is live**, so
requests may only be sent after the seller approved that suggestion. Dry-run is the default.

Mapping of our kinds to ``watch.source`` / ``filters``::

    NEW_ORDER            ORDER_PLACED          minAmount, shopIds
    ORDER_STATUS_CHANGE  ORDER_STATUS_CHANGED  toStatuses, (shopIds)
    PAYMENT_RECEIVED     PAYMENT_RECEIVED      minAmount, shopIds
    LOW_STOCK            STOCK_BELOW           skuIds, threshold = below
    OUT_OF_STOCK         STOCK_BELOW           skuIds, threshold = 0
    OVERDUE_INVOICES     INVOICE_OVERDUE       minDaysOverdue = days, (shopIds)

Not handled yet (needs the backend's ``watch-catalog`` response): checking that a source/filter is
offered, and ``timeOfDay`` / ``intervalMinutes`` for scheduled sources.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from .schemas import AlertCatalog, AlertKind, StoreContext, Suggestion, SuggestionResult

ENDPOINT = "{base}/v2/scheduled-tasks"
DEFAULT_TIMEZONE = "Asia/Kolkata"
CHANNEL_MAP = {"IN_APP": "APP", "WHATSAPP": "WHATSAPP", "EMAIL": "EMAIL"}

SOURCE_BY_KIND: dict[AlertKind, str] = {
    AlertKind.NEW_ORDER: "ORDER_PLACED",
    AlertKind.ORDER_STATUS_CHANGE: "ORDER_STATUS_CHANGED",
    AlertKind.PAYMENT_RECEIVED: "PAYMENT_RECEIVED",
    AlertKind.LOW_STOCK: "STOCK_BELOW",
    AlertKind.OUT_OF_STOCK: "STOCK_BELOW",
    AlertKind.OVERDUE_INVOICES: "INVOICE_OVERDUE",
}
#: Our normalized status -> backend ``toStatuses`` (ASSUMPTION: ``cancelled`` means the three
#: *rejected* statuses, as in the backend's own "delivered or rejected" example).
STATUS_MAP: dict[str, list[str]] = {
    "delivered": ["ORDER_DELIVERED", "ORDER_COMPLETED"],
    "cancelled": ["ORDER_REJECTED_BY_SELLER", "ORDER_REJECTED_BY_BUYER", "ORDER_REJECTED_BY_RETAILER"],
    "dispatched": ["ORDER_SHIPPED"],
    "shipped": ["ORDER_SHIPPED"],
    "confirmed": ["ORDER_ACCEPTED"],
}


# --------------------------------------------------------------------------- request model


class Trigger(BaseModel):
    kind: Literal["WATCH"] = "WATCH"
    timezone: str = DEFAULT_TIMEZONE
    activeHours: dict[str, str] | None = None  # noqa: N815 - backend field names


class Watch(BaseModel):
    source: str
    filters: dict[str, Any] = Field(default_factory=dict)


class Instruction(BaseModel):
    version: Literal[1] = 1
    period: Literal["NONE"] = "NONE"
    sourceRequest: str  # noqa: N815


class Delivery(BaseModel):
    channels: list[str] = Field(default_factory=lambda: ["APP"])


class AlertRequest(BaseModel):
    """Body of ``POST /v2/scheduled-tasks`` for an alert."""

    title: str = Field(max_length=60)
    instructionSummary: str = Field(max_length=200)  # noqa: N815
    trigger: Trigger = Field(default_factory=Trigger)
    watch: Watch
    mode: Literal["DIRECT"] = "DIRECT"
    plan: None = None
    instruction: Instruction
    delivery: Delivery = Field(default_factory=Delivery)

    def body(self) -> dict[str, Any]:
        """JSON-ready body (field names exactly as the backend expects)."""
        return self.model_dump(mode="json")


class SkipSuggestion(ValueError):
    """A suggestion that must not be sent (the message says why)."""


# --------------------------------------------------------------------------- building


def _customer(store: StoreContext, customer_id: str) -> tuple[int, str]:
    for c in store.customers:
        if c.id == customer_id:
            if c.shop_id is not None:
                return c.shop_id, c.name
            if c.id.isdigit():
                return int(c.id), c.name
            raise SkipSuggestion(f"customer {c.name!r} has no numeric shopId")
    raise SkipSuggestion(f"unknown customer {customer_id!r}")


def _skus(store: StoreContext, item_id: str) -> tuple[list[int], str]:
    for it in store.items:
        if it.id == item_id:
            if it.sku_ids:
                return list(it.sku_ids), it.name
            if it.id.isdigit():
                return [int(it.id)], it.name
            raise SkipSuggestion(f"item {it.name!r} has no skuIds")
    raise SkipSuggestion(f"unknown item {item_id!r}")


def _title(kind: AlertKind, s: dict[str, Any], who: str | None, what: str | None) -> str:
    if kind == AlertKind.LOW_STOCK:
        text = f"Low stock: {what}"
    elif kind == AlertKind.OUT_OF_STOCK:
        text = f"Out of stock: {what}"
    elif kind == AlertKind.OVERDUE_INVOICES:
        text = f"Overdue {s['days']}+ days" + (f": {who}" if who else "")
    elif kind == AlertKind.PAYMENT_RECEIVED:
        text = "Payments: " + who if who else "Payments received"
    elif kind == AlertKind.ORDER_STATUS_CHANGE:
        text = f"{s['status'].capitalize()} orders" + (f": {who}" if who else "")
    else:
        text = "New orders" + (f": {who}" if who else "")
    return text[:60]


def build_request(
    store: StoreContext,
    suggestion: Suggestion,
    catalog: AlertCatalog,
    picks: dict[str, str] | None = None,
) -> AlertRequest:
    """Convert a suggestion into a backend request, applying the seller's ``picks`` if any.

    Raises:
        SkipSuggestion: needs a pick, invalid pick, catalog violation, or nothing to map to.
    """
    settings = dict(suggestion.settings)
    for key, options in suggestion.pick_options.items():
        chosen = (picks or {}).get(key)
        if chosen is None:
            raise SkipSuggestion(f"needs the seller to pick {key} from {options}")
        if chosen not in options:
            raise SkipSuggestion(f"{chosen!r} is not one of the offered {key} options")
        settings[key] = chosen
    errors = catalog.check(suggestion.kind.value, settings)
    if errors:
        raise SkipSuggestion("; ".join(errors))
    if not suggestion.evidence:
        raise SkipSuggestion("no seller quote available for instruction.sourceRequest")

    kind, filters = suggestion.kind, {}
    who = what = None
    if "customerId" in settings:
        shop_id, who = _customer(store, settings["customerId"])
        filters["shopIds"] = [shop_id]
    if "itemId" in settings:
        filters["skuIds"], what = _skus(store, settings["itemId"])

    if kind in (AlertKind.NEW_ORDER, AlertKind.PAYMENT_RECEIVED):
        if settings.get("minAmount"):  # 0 means "no filter" and is left out
            filters["minAmount"] = settings["minAmount"]
    elif kind == AlertKind.ORDER_STATUS_CHANGE:
        statuses = STATUS_MAP.get(settings["status"])
        if not statuses:
            raise SkipSuggestion(f"status {settings['status']!r} has no backend equivalent yet")
        filters["toStatuses"] = list(statuses)
    elif kind == AlertKind.LOW_STOCK:
        if "below" not in settings:
            raise SkipSuggestion("STOCK_BELOW needs a threshold but none was stated or inferable")
        filters["threshold"] = settings["below"]
    elif kind == AlertKind.OUT_OF_STOCK:
        filters["threshold"] = 0
    elif kind == AlertKind.OVERDUE_INVOICES:
        filters["minDaysOverdue"] = settings["days"]

    return AlertRequest(
        title=_title(kind, settings, who, what),
        instructionSummary=suggestion.reason[:200],
        watch=Watch(source=SOURCE_BY_KIND[kind], filters=filters),
        instruction=Instruction(sourceRequest=suggestion.evidence[-1][:500]),
        delivery=Delivery(channels=[CHANNEL_MAP.get(suggestion.channel, "APP")]),
    )


# --------------------------------------------------------------------------- clients


class SendResult(BaseModel):
    """Outcome of one request."""

    ok: bool
    status: int = 0
    body: str = ""


class AlertClient(Protocol):
    """Anything that can create an alert from a request."""

    live: bool

    def create_alert(self, request: AlertRequest) -> SendResult: ...


class DryRunClient:
    """Records requests instead of sending them (the default)."""

    live = False

    def __init__(self) -> None:
        self.sent: list[AlertRequest] = []

    def create_alert(self, request: AlertRequest) -> SendResult:
        self.sent.append(request)
        return SendResult(ok=True, status=0, body="dry-run: nothing was sent")


PostFn = Callable[[str, dict[str, str], bytes], tuple[int, str]]


def _urllib_post(url: str, headers: dict[str, str], body: bytes) -> tuple[int, str]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310 - URL comes from config
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")


class HttpAlertClient:
    """Creates REAL alerts. ``token`` must be the seller's own token. ``post`` is replaceable."""

    live = True

    def __init__(self, base_url: str | None = None, token: str | None = None,
                 post: PostFn = _urllib_post) -> None:
        self.base_url = (base_url or os.environ.get("ALERTS_API_URL", "")).rstrip("/")
        self.token = token or os.environ.get("ALERTS_API_TOKEN", "")
        if not self.base_url:
            raise ValueError("ALERTS_API_URL is not set")
        if not self.token:
            raise ValueError("ALERTS_API_TOKEN (the seller's own token) is not set")
        self._post = post

    def create_alert(self, request: AlertRequest) -> SendResult:
        headers = {"Content-Type": "application/json", "Authorization": self.token}
        try:
            status, text = self._post(ENDPOINT.format(base=self.base_url), headers,
                                      json.dumps(request.body()).encode("utf-8"))
        except Exception as exc:  # network errors are reported, not raised
            return SendResult(ok=False, status=0, body=str(exc))
        return SendResult(ok=200 <= status < 300, status=status, body=text[:500])


# --------------------------------------------------------------------------- orchestration


class SubmitReport(BaseModel):
    """What was (or would be) sent and what was skipped."""

    requests: list[dict[str, Any]] = Field(default_factory=list)
    results: list[SendResult] = Field(default_factory=list)
    skipped: list[dict[str, str]] = Field(default_factory=list)


def submit_suggestions(
    result: SuggestionResult,
    catalog: AlertCatalog,
    store: StoreContext,
    client: AlertClient | None = None,
    picks: dict[int, dict[str, str]] | None = None,
    approved: set[int] | None = None,
) -> SubmitReport:
    """Send sendable suggestions through ``client`` (dry run by default).

    Created alerts are live, so a live client only sends suggestions whose index is in
    ``approved`` (the seller said yes). ``picks`` maps a suggestion index to the seller's choices,
    e.g. ``{0: {"customerId": "c_1"}}``. A dry run builds every sendable request.
    """
    client = client or DryRunClient()
    report = SubmitReport()
    for idx, sug in enumerate(result.suggestions):
        if client.live and idx not in (approved or set()):
            report.skipped.append({"kind": sug.kind.value, "reason": "not approved by the seller"})
            continue
        try:
            request = build_request(store, sug, catalog, (picks or {}).get(idx))
        except SkipSuggestion as exc:
            report.skipped.append({"kind": sug.kind.value, "reason": str(exc)})
            continue
        report.requests.append({"suggestion": idx, "kind": sug.kind.value, "body": request.body()})
        report.results.append(client.create_alert(request))
    return report
