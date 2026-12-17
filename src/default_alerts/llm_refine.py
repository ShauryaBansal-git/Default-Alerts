from __future__ import annotations

import json
import logging
import math
import os
from typing import Any

from pydantic import BaseModel, Field

from .prompts import REFINE_SYSTEM_PROMPT, REFINE_USER_PROMPT
from .schemas import (
    ENTITY_KEYS,
    AlertCatalog,
    AlertKind,
    Candidate,
    StoreContext,
    TokenUsage,
)

log = logging.getLogger(__name__)

MAX_EVIDENCE = 3
MAX_REASON_CHARS = 240
PAYLOAD_EVIDENCE = 5


# --------------------------------------------------------------------------- models


class RefinedSettings(BaseModel):
    """Settings the LLM may return (all optional; validated against the catalog afterwards)."""

    customerId: str | None = None  # noqa: N815 - matches catalog setting names
    itemId: str | None = None  # noqa: N815
    status: str | None = None
    minAmount: int | None = None  # noqa: N815
    below: int | None = None
    days: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class RefinedItem(BaseModel):
    """One refined suggestion; several items may share a ``source_id`` (multi-intent split)."""

    source_id: int
    keep: bool = True
    kind: str
    settings: RefinedSettings = Field(default_factory=RefinedSettings)
    reason: str
    evidence: list[str] = Field(default_factory=list)


class RefinementResponse(BaseModel):
    """Structured LLM output."""

    items: list[RefinedItem]


class RefinedCandidate(BaseModel):
    """A validated candidate with its reason and verbatim evidence."""

    candidate: Candidate
    reason: str
    evidence: list[str]


# --------------------------------------------------------------------------- helpers


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (about 4 characters per token)."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


def pick_evidence(candidate: Candidate, limit: int = MAX_EVIDENCE) -> list[str]:
    """Up to ``limit`` verbatim messages, one per day, most recent days first (chronological)."""
    per_day: dict[str, str] = {}
    for ref in candidate.evidence_pool:
        per_day.setdefault(ref.date, ref.raw_text)
    days = sorted(per_day)[-limit:]
    return [per_day[d] for d in days]


def _entity_label(candidate: Candidate, store: StoreContext, key: str) -> str | None:
    value = candidate.settings.get(key)
    table = {i.id: i.name for i in store.items} if key == "itemId" else {
        c.id: c.name for c in store.customers
    }
    return table.get(value) if value else None


def _explicit_reason(candidate: Candidate, store: StoreContext) -> str:
    s = candidate.settings
    item = _entity_label(candidate, store, "itemId") or "an item"
    cust = _entity_label(candidate, store, "customerId")
    who = f" from {cust}" if cust else ""
    phrase = {
        "NEW_ORDER": f"a new order{who} arrives" + (f" of {s['minAmount']} or more" if "minAmount" in s else ""),
        "PAYMENT_RECEIVED": f"a payment{who} is received" + (f" of {s['minAmount']} or more" if "minAmount" in s else ""),
        "LOW_STOCK": f"{item} stock falls below {s.get('below', 'a set level')}",
        "OUT_OF_STOCK": f"{item} runs out of stock",
        "OVERDUE_INVOICES": f"invoices{who} are overdue by {s.get('days', '')}+ days",
        "ORDER_STATUS_CHANGE": f"an order{who} is {s.get('status', 'updated')}",
    }[candidate.kind.value]
    return f"You asked to be told when {phrase}; this alert does that automatically."


def template_reason(candidate: Candidate, store: StoreContext) -> str:
    """Deterministic plain-language reason."""
    if candidate.source == "explicit":
        return _explicit_reason(candidate, store)
    last = candidate.last_date
    d = candidate.distinct_days
    freq = f"{candidate.count} times" + (f" on {d} days" if d > 1 else "")
    latest = f" (latest {last})" if d > 1 else ""
    item = _entity_label(candidate, store, "itemId")
    cust = _entity_label(candidate, store, "customerId")
    who = f" for {cust}" if cust else ""
    if candidate.needs_pick:
        who = " for one of several similarly named parties (please pick one)"
    s = candidate.settings
    kind = candidate.kind.value
    if kind == "LOW_STOCK":
        thr = f" below {s['below']}" if "below" in s else ""
        return f"You checked how much {item or 'this item'} is left {freq}{latest}; get told when it drops{thr}."
    if kind == "OUT_OF_STOCK":
        return f"You asked whether {item or 'this item'} had run out {freq}{latest}; get told the moment it does."
    if kind == "PAYMENT_RECEIVED":
        amt = f" of {s['minAmount']} or more" if "minAmount" in s else ""
        return f"You asked if a payment{amt} had arrived{who} {freq}{latest}; get told as soon as one does."
    if kind == "OVERDUE_INVOICES":
        return f"You kept asking about dues pending {s.get('days', '')} days{who} {freq}{latest}; get told when invoices become overdue.".replace("  ", " ")
    if kind == "NEW_ORDER":
        amt = f" worth {s['minAmount']} or more" if "minAmount" in s else ""
        return f"You asked about new orders{amt}{who} {freq}{latest}; get told when one comes in."
    return f"You asked whether orders{who} were {s.get('status', 'updated')} {freq}{latest}; get told when that happens."


def offline_refine(candidates: list[Candidate], store: StoreContext) -> list[RefinedCandidate]:
    """Deterministic stand-in for the LLM: template reasons and spread-out verbatim evidence."""
    return [
        RefinedCandidate(
            candidate=c, reason=template_reason(c, store), evidence=pick_evidence(c)
        )
        for c in candidates
    ]


def build_payload(candidates: list[Candidate]) -> str:
    """Compact JSON of the candidates sent to the LLM."""
    rows = []
    for idx, c in enumerate(candidates):
        rows.append({
            "id": idx,
            "kind": c.kind.value,
            **({"source": "explicit"} if c.source == "explicit" else {}),
            "settings": c.settings,
            "needsPick": c.needs_pick,
            "pickOptions": c.pick_options,
            "occurrences": c.count,
            "distinctDays": c.distinct_days,
            "lastSeen": c.last_date,
            "evidence": pick_evidence(c, PAYLOAD_EVIDENCE),
        })
    return json.dumps(rows, ensure_ascii=False, separators=(",", ":"))


def catalog_json(catalog: AlertCatalog) -> str:
    """Compact catalog schema sent to the LLM (kind + allowed/required settings only)."""
    return json.dumps(
        [{"kind": s.kind.value, "allowed": s.allowed_settings, "required": s.required_settings}
         for s in catalog.alert_kinds],
        separators=(",", ":"),
    )


def _validated_text(candidate: Candidate, reason: str, evidence: list[str],
                    store: StoreContext) -> tuple[str, list[str]]:
    pool = {ref.raw_text for ref in candidate.evidence_pool}
    verbatim = [q for q in dict.fromkeys(evidence) if q in pool][:MAX_EVIDENCE]
    reason = " ".join(reason.split())
    if not reason or len(reason) > MAX_REASON_CHARS:
        reason = template_reason(candidate, store)
    return reason, verbatim or pick_evidence(candidate)


def apply_response(
    response: RefinementResponse,
    candidates: list[Candidate],
    store: StoreContext,
    catalog: AlertCatalog,
) -> list[RefinedCandidate]:
    """Validate LLM output against candidates, catalog and store; fall back per candidate."""
    valid_ids = {"itemId": {i.id for i in store.items}, "customerId": {c.id for c in store.customers}}
    by_source: dict[int, list[RefinedItem]] = {}
    for item in response.items:
        by_source.setdefault(item.source_id, []).append(item)

    out: list[RefinedCandidate] = []
    for idx, cand in enumerate(candidates):
        items = by_source.get(idx)
        if not items:  # LLM skipped it: keep the deterministic candidate
            out.extend(offline_refine([cand], store))
            continue
        for item in items:
            if not item.keep:
                continue
            try:
                kind = AlertKind(item.kind)
            except ValueError:
                kind = cand.kind  # unsupported kind: keep the NLP result
            if kind == cand.kind:
                # same intent: deterministic slots/ids are never the LLM's to change
                settings = dict(cand.settings)
            else:
                # multi-intent split: take the LLM's settings but only catalog-valid, store-valid ones
                settings = {k: v for k, v in item.settings.to_dict().items()
                            if k in catalog.get(kind).allowed_settings}
                for key in ENTITY_KEYS:
                    if key in settings and settings[key] not in valid_ids[key]:
                        settings.pop(key)
                    if key in cand.settings and key in catalog.get(kind).allowed_settings:
                        settings[key] = cand.settings[key]
                if catalog.check(kind.value, settings, tuple(cand.pick_options)):
                    kind, settings = cand.kind, dict(cand.settings)
            refined = cand.model_copy(update={"kind": kind, "settings": settings})
            reason, evidence = _validated_text(cand, item.reason, item.evidence, store)
            out.append(RefinedCandidate(candidate=refined, reason=reason, evidence=evidence))
    return out


# --------------------------------------------------------------------------- entry point


def _default_llm() -> Any:
    from langchain_openai import ChatOpenAI  # lazy: only needed for live calls

    return ChatOpenAI(model=os.environ.get("DEFAULT_ALERTS_MODEL", "gpt-4o-mini"), temperature=0)


def refine(
    candidates: list[Candidate],
    store: StoreContext,
    catalog: AlertCatalog,
    baseline_text: str,
    use_llm: bool | None = None,
    llm: Any | None = None,
) -> tuple[list[RefinedCandidate], TokenUsage]:
    """Refine candidates (LLM when enabled and possible, otherwise offline) and track tokens.

    Args:
        candidates: Stage 3 candidates (already >= minDistinctDays and not suppressed).
        baseline_text: Full raw chat text, used only to estimate the full-chat token baseline.
        use_llm: ``True``/``False`` to force; ``None`` means "use the LLM iff OPENAI_API_KEY is set".
        llm: Optional LangChain chat model (dependency injection for tests).
    """
    cat_json = catalog_json(catalog)
    baseline = estimate_tokens(REFINE_SYSTEM_PROMPT + cat_json + baseline_text)
    usage = TokenUsage(mode="none", baseline_tokens=baseline)
    if not candidates:
        return [], usage

    user = REFINE_USER_PROMPT.format(catalog_json=cat_json, candidates_json=build_payload(candidates))
    live = (llm is not None) or (use_llm if use_llm is not None else bool(os.environ.get("OPENAI_API_KEY")))
    if live and llm is None and not os.environ.get("OPENAI_API_KEY"):
        live = False

    if live:
        try:
            model = llm if llm is not None else _default_llm()
            structured = model.with_structured_output(RefinementResponse, include_raw=True)
            result = structured.invoke([("system", REFINE_SYSTEM_PROMPT), ("human", user)])
            parsed = result.get("parsed") if isinstance(result, dict) else result
            raw = result.get("raw") if isinstance(result, dict) else None
            if parsed is None:
                raise ValueError("LLM returned no parsable output")
            meta = getattr(raw, "usage_metadata", None) or {}
            prompt_toks = int(meta.get("input_tokens", estimate_tokens(REFINE_SYSTEM_PROMPT + user)))
            comp_toks = int(meta.get("output_tokens", estimate_tokens(parsed.model_dump_json())))
            usage = usage.model_copy(update={
                "mode": "live", "calls": 1, "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks, "sent_tokens": prompt_toks + comp_toks,
            })
            return apply_response(parsed, candidates, store, catalog), usage
        except Exception as exc:  # network/auth/parse errors must not break the pipeline
            log.warning("LLM refinement failed (%s); using offline fallback", exc)

    refined = offline_refine(candidates, store)
    prompt_toks = estimate_tokens(REFINE_SYSTEM_PROMPT + user)
    comp_toks = sum(estimate_tokens(r.reason + "".join(r.evidence)) + 20 for r in refined)
    usage = usage.model_copy(update={
        "mode": "offline-estimate", "calls": 0, "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks, "sent_tokens": prompt_toks + comp_toks,
    })
    return refined, usage


def invoke_structured(llm: Any, schema: type[BaseModel], system: str, user: str) -> tuple[Any, int, int]:
    """Call a LangChain chat model with structured output.

    Returns ``(parsed, prompt_tokens, completion_tokens)``; token counts come from the API's
    usage metadata when present, otherwise they are estimated.
    """
    # Some OpenAI-compatible providers (e.g. Gemini) need a different structured-output method:
    # set DEFAULT_ALERTS_STRUCTURED_METHOD to json_schema, function_calling or json_mode.
    method = os.environ.get("DEFAULT_ALERTS_STRUCTURED_METHOD")
    kwargs: dict[str, Any] = {"include_raw": True, **({"method": method} if method else {})}
    structured = llm.with_structured_output(schema, **kwargs)
    result = structured.invoke([("system", system), ("human", user)])
    parsed = result.get("parsed") if isinstance(result, dict) else result
    raw = result.get("raw") if isinstance(result, dict) else None
    if parsed is None:
        err = result.get("parsing_error") if isinstance(result, dict) else None
        raise ValueError(f"LLM returned no parsable output{f': {err}' if err else ''}")
    meta = getattr(raw, "usage_metadata", None) or {}
    prompt_toks = int(meta.get("input_tokens", estimate_tokens(system + user)))
    comp_toks = int(meta.get("output_tokens", estimate_tokens(parsed.model_dump_json())))
    return parsed, prompt_toks, comp_toks


class _Ping(BaseModel):
    """Tiny schema used by :func:`check_llm`."""

    ok: bool
    word: str


def check_llm(llm: Any | None = None) -> dict[str, Any]:
    """Make one tiny structured call and report what happened (never prints the API key).

    Returns a dict with the provider settings in use and either ``ok=True`` plus the reply and
    token counts, or ``ok=False`` plus the error text. Use it to test a provider such as Gemini.
    """
    info: dict[str, Any] = {
        "base_url": os.environ.get("OPENAI_API_BASE") or "OpenAI default",
        "model": os.environ.get("DEFAULT_ALERTS_MODEL", "gpt-4o-mini"),
        "structured_method": os.environ.get("DEFAULT_ALERTS_STRUCTURED_METHOD") or "library default",
        "key_set": bool(os.environ.get("OPENAI_API_KEY")),
    }
    if llm is None and not info["key_set"]:
        return {**info, "ok": False, "error": "OPENAI_API_KEY is not set (check your .env)"}
    try:
        parsed, p, c = invoke_structured(
            llm if llm is not None else _default_llm(), _Ping,
            "Return ok=true and word='pong'.", "ping")
        return {**info, "ok": True, "reply": parsed.model_dump(), "prompt_tokens": p, "completion_tokens": c}
    except Exception as exc:  # report, never raise
        return {**info, "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:500]}"}
