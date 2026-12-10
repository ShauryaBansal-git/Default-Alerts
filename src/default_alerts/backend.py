from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from .schemas import AlertCatalog, AlertKind, Suggestion, SuggestionResult

ENDPOINT_TEMPLATE = "{base}/stores/{store_id}/alerts"  # assumed
SOURCE_NAME = "default-alerts"


class RequestMetadata(BaseModel):
    """Extra context shown to the seller / stored with the suggestion."""

    model_config = ConfigDict(populate_by_name=True)

    source: str = SOURCE_NAME
    score: float
    reason: str
    evidence: list[str] = Field(default_factory=list)
    distinct_days: int = Field(alias="distinctDays")


class AlertRequest(BaseModel):
    """Assumed alert-creation request body."""

    model_config = ConfigDict(populate_by_name=True)

    store_id: str = Field(alias="storeId")
    kind: AlertKind
    settings: dict[str, Any] = Field(default_factory=dict)
    channel: Literal["IN_APP"] = "IN_APP"
    enabled: Literal[False] = False
    status: Literal["SUGGESTED"] = "SUGGESTED"
    metadata: RequestMetadata

    def body(self) -> dict[str, Any]:
        """JSON-ready body using the camelCase field names."""
        return self.model_dump(mode="json", by_alias=True)


class SkipSuggestion(ValueError):
    """A suggestion that must not be sent (the message says why)."""


def build_request(
    store_id: str,
    suggestion: Suggestion,
    catalog: AlertCatalog,
    picks: dict[str, str] | None = None,
) -> AlertRequest:
    """Convert a suggestion into a request, applying the seller's ``picks`` if given.

    Raises:
        SkipSuggestion: still needs a pick, the pick is invalid, or settings violate the catalog.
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
    return AlertRequest(
        storeId=store_id, kind=suggestion.kind, settings=settings, channel=catalog.default_channel,  # type: ignore[arg-type]
        metadata=RequestMetadata(score=suggestion.score, reason=suggestion.reason,
                                 evidence=suggestion.evidence, distinctDays=suggestion.distinct_days))


# --------------------------------------------------------------------------- clients


class SendResult(BaseModel):
    """Outcome of one request."""

    ok: bool
    status: int = 0
    body: str = ""


class AlertClient(Protocol):
    """Anything that can create an alert from a request."""

    def create_alert(self, request: AlertRequest) -> SendResult: ...


class DryRunClient:
    """Records requests instead of sending them (the default)."""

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
    """Posts requests to the (assumed) alert API. ``post`` can be replaced in tests."""

    def __init__(self, base_url: str | None = None, token: str | None = None,
                 post: PostFn = _urllib_post) -> None:
        self.base_url = (base_url or os.environ.get("ALERTS_API_URL", "")).rstrip("/")
        self.token = token or os.environ.get("ALERTS_API_TOKEN", "")
        if not self.base_url:
            raise ValueError("ALERTS_API_URL is not set")
        self._post = post

    def create_alert(self, request: AlertRequest) -> SendResult:
        url = ENDPOINT_TEMPLATE.format(base=self.base_url, store_id=request.store_id)
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            status, text = self._post(url, headers, json.dumps(request.body()).encode("utf-8"))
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
    client: AlertClient | None = None,
    picks: dict[int, dict[str, str]] | None = None,
) -> SubmitReport:
    """Send every sendable suggestion of ``result`` through ``client`` (dry run by default).

    ``picks`` maps a suggestion's index to the seller's choices, e.g. ``{0: {"customerId": "c_1"}}``.
    """
    client = client or DryRunClient()
    report = SubmitReport()
    for idx, sug in enumerate(result.suggestions):
        try:
            request = build_request(result.store_id, sug, catalog, (picks or {}).get(idx))
        except SkipSuggestion as exc:
            report.skipped.append({"kind": sug.kind.value, "reason": str(exc)})
            continue
        report.requests.append(request.body())
        report.results.append(client.create_alert(request))
    return report
