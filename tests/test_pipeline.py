"""Test suite: loaders, Stage 1 preprocessing, and the full pipeline on all 30 stores (offline)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from default_alerts import llm_refine, prompts, ranking
from default_alerts.llm_refine import RefinedCandidate, RefinedItem, RefinedSettings, RefinementResponse
from default_alerts.loaders import (
    list_store_ids,
    load_alert_catalog,
    load_expected,
    load_store_chats,
    load_store_context,
)
from default_alerts.pipeline import evaluate_all, run_pipeline, run_store
from default_alerts.preprocessing import (
    distinct_dates,
    mea_context_for,
    normalize_text,
    preprocess_chat,
    to_calendar_date,
    transliterate_devanagari,
)
from default_alerts.schemas import (
    AlertKind,
    AlertKindSpec,
    Candidate,
    ChatMessage,
    EvidenceRef,
    StoreChatHistory,
    StoreContext,
    Suggestion,
    SuggestionResult,
)

ALL_IDS = [f"store_{i:02d}" for i in range(1, 31)]
EMPTY_MIN = 6  # at least this many "suggest nothing" stores must exist


@pytest.fixture(scope="session")
def catalog():
    return load_alert_catalog()


@pytest.fixture(scope="session")
def results() -> dict[str, SuggestionResult]:
    """Offline pipeline results for all 30 stores (computed once)."""
    return {sid: run_store(sid, use_llm=False) for sid in ALL_IDS}


@pytest.fixture(scope="session")
def report():
    return evaluate_all(use_llm=False)


def _sig(kind, settings, needs_pick):
    return (str(getattr(kind, "value", kind)), json.dumps(settings, sort_keys=True), bool(needs_pick))


# =========================================================================== catalog & loaders


def test_catalog_matches_spec(catalog) -> None:
    assert (catalog.default_channel, catalog.max_suggestions, catalog.min_distinct_days) == ("IN_APP", 5, 3)
    expected = {
        "NEW_ORDER": (["customerId", "minAmount"], []),
        "ORDER_STATUS_CHANGE": (["status", "customerId"], ["status"]),
        "PAYMENT_RECEIVED": (["customerId", "minAmount"], []),
        "LOW_STOCK": (["itemId", "below"], ["itemId"]),
        "OUT_OF_STOCK": (["itemId"], ["itemId"]),
        "OVERDUE_INVOICES": (["days", "customerId"], ["days"]),
    }
    assert {s.kind.value for s in catalog.alert_kinds} == set(expected)
    for spec in catalog.alert_kinds:
        assert (spec.allowed_settings, spec.required_settings) == expected[spec.kind.value]


def test_catalog_check_and_spec_validation(catalog) -> None:
    assert catalog.check("LOW_STOCK", {"itemId": "x", "below": 3}) == []
    assert catalog.check("LOW_STOCK", {"below": 3})  # itemId missing
    assert catalog.check("LOW_STOCK", {"below": 3}, pending_keys=("itemId",)) == []
    assert catalog.check("NEW_ORDER", {"status": "x"})  # unsupported setting
    assert catalog.check("CUSTOM_KIND", {})  # unsupported kind
    with pytest.raises(ValidationError):
        AlertKindSpec(kind="LOW_STOCK", allowedSettings=["itemId"], requiredSettings=["below"])


def test_loaders_cover_all_30_stores() -> None:
    assert list_store_ids() == ALL_IDS
    for sid in ALL_IDS:
        ctx, chat, exp = load_store_context(sid), load_store_chats(sid), load_expected(sid)
        assert ctx.store_id == chat.store_id == exp.store_id == sid
        assert chat.messages and any(m.from_ == "mea" for m in chat.messages)


def test_chat_message_alias() -> None:
    a = ChatMessage.model_validate({"from": "seller", "at": "2025-01-01T10:00:00+05:30", "text": "hi"})
    b = ChatMessage(from_="mea", at="2025-01-01T10:00:00+05:30", text="hello")
    assert a.from_ == "seller" and b.from_ == "mea"
    assert a.model_dump(by_alias=True)["from"] == "seller"
    with pytest.raises(ValidationError):
        ChatMessage.model_validate({"from": "bot", "at": "2025-01-01T10:00:00", "text": "x"})


def test_loaders_custom_dir_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for sub in ("stores", "chats"):
        (tmp_path / sub).mkdir()
    (tmp_path / "stores" / "x.json").write_text(json.dumps({"store_id": "x", "store_name": "X"}))
    (tmp_path / "chats" / "x.json").write_text(json.dumps(
        {"store_id": "x", "messages": [{"from": "seller", "at": "2025-01-01T00:00:00", "text": "a"}]}))
    assert list_store_ids(tmp_path) == ["x"]
    assert load_store_context("x", tmp_path).items == []
    monkeypatch.setenv("DEFAULT_ALERTS_DATA_DIR", str(tmp_path))
    assert list_store_ids() == ["x"] and len(load_store_chats("x").messages) == 1


# =========================================================================== stage 1


@pytest.mark.parametrize(("raw", "expected"), [
    ("Verma ji ka UDHAR 5k ho gaya 😅", "verma ji ka udhaar 5000 ho gaya"),
    ("Atta khtm ho gaya!!", "atta khatam ho gaya"),
    ("Sariya stock out hai kya", "sariya khatam hai kya"),
    ("Baki 2.5k", "pending 2500"),
    ("Rs. 1,500 baaki hai", "rs 1500 pending hai"),
    ("₹5,000 pending", "rs 5000 pending"),
    ("Ek hazaar ka maal", "1000 ka maal"),
    ("dedh hazaar", "1500"),
    ("teen din se payment pending", "3 days se payment pending"),
    ("order deliver ho gaya", "order delivered ho gaya"),
    ("Ramesh ne order reject kar diya", "ramesh ne order cancelled kar diya"),
    ("8 mm sariya", "8mm sariya"),
    ("paymant aya kya", "payment aaya kya"),
    ("  Ok   10k!!!\n\n thanks  ", "ok 10000 thanks"),
])
def test_hinglish_normalization(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


@pytest.mark.parametrize(("raw", "expected"), [
    ("शर्मा जी का उधार ५ हज़ार हो गया।", "sharma ji ka udhaar 5000 ho gaya"),
    ("चीनी खत्म हो गई 😬", "cheenee khatam ho gaee"),
    ("सरिया कितना बचा है?", "sariya kitna bacha hai"),
    ("कपिल स्टील्स का पेमेंट आया क्या", "kapil steels ka payment aaya kya"),
    ("तीन दिन से पेमेंट बाकी है", "3 days se payment pending hai"),
    ("डेढ़ हज़ार रुपये आए", "1500 rs aae"),
    ("आर्डर रिजेक्ट हो गया", "order cancelled ho gaya"),
])
def test_devanagari_normalization(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


def test_scripts_converge_and_idempotent() -> None:
    assert normalize_text("उधार") == normalize_text("udhar") == normalize_text("UDHAAR")
    assert normalize_text("खत्म") == normalize_text("khtm") == normalize_text("stock out")
    assert normalize_text("बाकी") == normalize_text("baki") == normalize_text("pending")
    assert transliterate_devanagari("कपिल") == "kapil"
    for sid in ALL_IDS:
        for m in load_store_chats(sid).messages:
            once = normalize_text(m.text)
            assert normalize_text(once) == once


def _chat(*rows: tuple[str, str, str]) -> StoreChatHistory:
    return StoreChatHistory.model_validate({
        "store_id": "s", "messages": [{"from": f, "at": a, "text": t} for f, a, t in rows]})


def test_seller_mea_separation_and_raw_text_preserved() -> None:
    raw = "ATTA KHATAM AGAIN!!!   😡"
    pre = preprocess_chat(_chat(
        ("seller", "2025-03-01T09:00:00+05:30", raw),
        ("mea", "2025-03-01T09:01:00+05:30", "Noted"),
        ("seller", "2025-03-01T20:00:00+05:30", "ok"),
    ))
    assert [m.sender for m in pre.seller_messages] == ["seller", "seller"]
    assert [m.sender for m in pre.mea_messages] == ["mea"]
    assert pre.seller_messages[0].raw_text == raw
    assert pre.seller_messages[0].clean_text == "atta khatam again"
    ctx = mea_context_for(pre, pre.seller_messages[0].msg_id)
    assert [m.raw_text for m in ctx] == ["Noted"]
    assert mea_context_for(pre, pre.seller_messages[1].msg_id) == []


@pytest.mark.parametrize("sid", ALL_IDS)
def test_raw_text_preserved_for_every_store(sid: str) -> None:
    raw = load_store_chats(sid)
    pre = preprocess_chat(raw)
    by_id = {m.msg_id: m for m in pre.seller_messages + pre.mea_messages}
    assert [by_id[i].raw_text for i in range(len(raw.messages))] == [m.text for m in raw.messages]


def test_same_day_messages_are_one_distinct_day() -> None:
    assert to_calendar_date("2025-02-11T23:50:00+05:30") == "2025-02-11"
    assert distinct_dates(["2025-03-05T10:00:00", "2025-03-05T21:00:00", "2025-03-01T01:00:00+05:30"]) == [
        "2025-03-01", "2025-03-05"]
    pre = preprocess_chat(_chat(
        ("seller", "2025-03-05T09:00:00+05:30", "a"), ("seller", "2025-03-05T10:00:00+05:30", "b"),
        ("mea", "2025-03-07T10:00:00+05:30", "c"), ("seller", "2025-03-06T10:00:00+05:30", "d")))
    assert pre.seller_dates == ["2025-03-05", "2025-03-06"] and pre.distinct_seller_days == 2


# =========================================================================== pipeline: 30 stores


def test_dataset_shape(results) -> None:
    kinds_expected = set()
    empties = 0
    for sid in ALL_IDS:
        exp = load_expected(sid)
        kinds_expected.update(e.kind for e in exp.suggestions)
        empties += not exp.suggestions
    assert kinds_expected == set(AlertKind)
    assert empties >= EMPTY_MIN


@pytest.mark.parametrize("sid", ALL_IDS)
def test_output_schema_and_catalog_validity(sid: str, results, catalog) -> None:
    result = SuggestionResult.model_validate(results[sid].model_dump(by_alias=True))
    store = load_store_context(sid)
    chat = load_store_chats(sid)
    raw_seller = {m.text for m in chat.messages if m.from_ == "seller"}
    ids = {"itemId": {i.id for i in store.items}, "customerId": {c.id for c in store.customers}}
    assert len(result.suggestions) <= catalog.max_suggestions
    for s in result.suggestions:
        pending = tuple(s.pick_options)
        assert catalog.check(s.kind.value, s.settings, pending) == []
        assert s.channel == "IN_APP" and 0.0 <= s.score <= 1.0
        assert s.distinct_days >= catalog.min_distinct_days
        assert 1 <= len(s.evidence) <= 3 and all(q in raw_seller for q in s.evidence)  # verbatim
        assert s.reason and len(s.reason) <= 240
        assert s.needs_pick == bool(s.pick_options)
        for key in ("itemId", "customerId"):
            if key in s.settings:
                assert s.settings[key] in ids[key]
            for opt in s.pick_options.get(key, []):
                assert opt in ids[key] and key not in s.settings
        assert "enabled" not in s.model_dump(by_alias=True)  # never auto-enabled
    scores = [s.score for s in result.suggestions]
    assert scores == sorted(scores, reverse=True)


def test_accuracy_at_least_80_percent(results, report) -> None:
    exact = 0
    for sid in ALL_IDS:
        got = {_sig(s.kind, s.settings, s.needs_pick) for s in results[sid].suggestions}
        want = {_sig(e.kind, e.settings, e.needs_pick) for e in load_expected(sid).suggestions}
        exact += got == want
    assert exact / len(ALL_IDS) >= 0.80
    assert report["store_accuracy"] == exact / len(ALL_IDS)
    assert report["recall"] >= 0.80 and report["precision"] >= 0.80


def test_zero_noise_on_empty_stores(results) -> None:
    empty = [sid for sid in ALL_IDS if not load_expected(sid).suggestions]
    assert len(empty) >= EMPTY_MIN
    assert all(results[sid].suggestions == [] for sid in empty)


def test_needs_pick_ambiguity(results) -> None:
    by = lambda sid, kind: [s for s in results[sid].suggestions if s.kind == kind]  # noqa: E731
    pay = by("store_25", AlertKind.PAYMENT_RECEIVED)[0]  # "Kapil" -> two customers
    assert pay.needs_pick and "customerId" not in pay.settings
    assert sorted(pay.pick_options["customerId"]) == ["c_kapil_steels", "c_kapil_traders"]
    over = by("store_25", AlertKind.OVERDUE_INVOICES)[0]  # "kapil steels" -> unambiguous
    assert not over.needs_pick and over.settings == {"days": 30, "customerId": "c_kapil_steels"}
    low = by("store_26", AlertKind.LOW_STOCK)[0]  # "sariya" -> 8mm and 10mm
    assert low.needs_pick and sorted(low.pick_options["itemId"]) == ["i_10mm", "i_8mm"]
    out = by("store_26", AlertKind.OUT_OF_STOCK)[0]  # "8mm sariya" -> resolved
    assert not out.needs_pick and out.settings == {"itemId": "i_8mm"}
    amb = by("store_29", AlertKind.OVERDUE_INVOICES)[0]  # "sharma" vs agency/agencies
    assert amb.needs_pick and amb.settings == {"days": 45}
    assert by("store_29", AlertKind.PAYMENT_RECEIVED)[0].settings == {"customerId": "c_sh_agency"}


def test_turned_off_declined_and_active_are_suppressed(results) -> None:
    for sid in ("store_11", "store_24", "store_27", "store_30"):
        store = load_store_context(sid)
        for s in results[sid].suggestions:
            assert not ranking.is_suppressed(store, s.kind, s.settings)
    kinds24 = {s.kind for s in results["store_24"].suggestions}
    assert kinds24 == {AlertKind.PAYMENT_RECEIVED, AlertKind.NEW_ORDER}
    assert {s.kind for s in results["store_30"].suggestions} == {
        AlertKind.OUT_OF_STOCK, AlertKind.OVERDUE_INVOICES, AlertKind.ORDER_STATUS_CHANGE}
    assert results["store_27"].suggestions and all(
        s.settings.get("itemId") != "i_sariya" for s in results["store_27"].suggestions)


def test_script_typo_and_multi_topic_stores(results) -> None:
    def got(sid):
        return {_sig(s.kind, s.settings, s.needs_pick) for s in results[sid].suggestions}
    for sid in ("store_21", "store_22", "store_23", "store_27", "store_28"):
        assert got(sid) == {_sig(e.kind, e.settings, e.needs_pick) for e in load_expected(sid).suggestions}
    assert len(results["store_23"].suggestions) == 5  # five habits hidden in three multi-topic phrasings


def test_default_below_from_usual_stock_and_mea_inference(results) -> None:
    s01 = next(s for s in results["store_01"].suggestions)
    assert s01.settings == {"itemId": "i_atta", "below": 10}  # round(0.2 * 50)
    s13 = next(s for s in results["store_13"].suggestions if s.kind == AlertKind.LOW_STOCK)
    assert s13.settings["below"] == 24  # usualStock inferred from MEA replies (120)


def test_top5_cap_and_ranking_units(catalog) -> None:
    store = StoreContext(store_id="s", store_name="S")
    refined = [
        RefinedCandidate(candidate=Candidate(
            kind=AlertKind.NEW_ORDER, settings={"minAmount": 1000 * (i + 1)}, dates=[f"2025-03-{d:02d}" for d in (1, 5, 9)],
            count=3 + i, evidence_pool=[EvidenceRef(msg_id=i, date="2025-03-09", raw_text="x")]),
            reason="r", evidence=["x"])
        for i in range(8)
    ]
    out = ranking.rank(refined, store, catalog, date(2025, 3, 10))
    assert len(out) == 5 and all(s.channel == "IN_APP" for s in out)
    assert [s.score for s in out] == sorted((s.score for s in out), reverse=True)
    cand = refined[0].candidate
    assert ranking.score(cand, date(2025, 3, 10)) > ranking.score(cand, date(2025, 4, 30))  # recency
    off = StoreContext.model_validate({"store_id": "s", "store_name": "S", "turnedOff": [
        {"kind": "LOW_STOCK", "settings": {"itemId": "a"}}]})
    assert ranking.is_suppressed(off, AlertKind.LOW_STOCK, {"itemId": "a", "below": 3})
    assert not ranking.is_suppressed(off, AlertKind.LOW_STOCK, {"itemId": "b"})


# =========================================================================== tokens & LLM layer


def test_token_reduction_vs_full_chat(results, report) -> None:
    assert report["avg_token_reduction"] >= 0.5
    for sid in ALL_IDS:
        usage = results[sid].token_usage
        assert usage.baseline_tokens > 0 and usage.sent_tokens < usage.baseline_tokens
        if not results[sid].suggestions:
            assert usage.sent_tokens == 0 and usage.reduction == 1.0
        else:
            assert usage.mode == "offline-estimate" and usage.calls == 0


def test_prompts_are_generic() -> None:
    text = (prompts.REFINE_SYSTEM_PROMPT + prompts.REFINE_USER_PROMPT).lower()
    for sid in ALL_IDS:
        for m in load_store_chats(sid).messages:
            if m.from_ == "seller" and len(m.text) > 12:
                assert m.text.lower() not in text


class _FakeLLM:
    """Minimal stand-in for a LangChain chat model with structured output."""

    def __init__(self, response=None, error: Exception | None = None) -> None:
        self.response, self.error, self.calls = response, error, 0

    def with_structured_output(self, schema, include_raw=False):
        outer = self

        class _Chain:
            def invoke(self, messages):
                outer.calls += 1
                if outer.error:
                    raise outer.error
                raw = SimpleNamespace(usage_metadata={"input_tokens": 700, "output_tokens": 90})
                return {"parsed": outer.response, "raw": raw}
        return _Chain()


def _candidate_inputs():
    store = load_store_context("store_03")
    chat = load_store_chats("store_03")
    return store, chat, load_alert_catalog()


def test_llm_path_validates_and_tracks_tokens() -> None:
    store, chat, catalog = _candidate_inputs()
    offline = run_pipeline(store, chat, catalog, use_llm=False)
    quote = offline.suggestions[0].evidence[0]
    response = RefinementResponse(items=[RefinedItem(
        source_id=0, kind="PAYMENT_RECEIVED",
        settings=RefinedSettings(customerId="c_not_in_store", minAmount=999),  # invented id + extra
        reason="You often check whether this customer has paid.",
        evidence=[quote, "a quote the seller never wrote"])])
    fake = _FakeLLM(response)
    result = run_pipeline(store, chat, catalog, llm=fake)
    assert fake.calls == 1
    sug = result.suggestions[0]
    assert sug.settings == {"customerId": "c_verma"}  # ids untouched, invented minAmount ignored
    assert sug.evidence == [quote]  # fabricated quote dropped
    assert sug.reason == "You often check whether this customer has paid."
    usage = result.token_usage
    assert (usage.mode, usage.calls, usage.prompt_tokens, usage.completion_tokens) == ("live", 1, 700, 90)
    assert usage.sent_tokens == 790 and usage.reduction < 1.0


def test_llm_unsupported_kind_and_drop_are_handled() -> None:
    store, chat, catalog = _candidate_inputs()
    bad = RefinementResponse(items=[RefinedItem(source_id=0, kind="CUSTOM_KIND", reason="x", evidence=[])])
    res = run_pipeline(store, chat, catalog, llm=_FakeLLM(bad))
    assert [s.kind for s in res.suggestions] == [AlertKind.PAYMENT_RECEIVED]  # reverted to NLP result
    drop = RefinementResponse(items=[RefinedItem(source_id=0, keep=False, kind="PAYMENT_RECEIVED", reason="x")])
    assert run_pipeline(store, chat, catalog, llm=_FakeLLM(drop)).suggestions == []


def test_llm_failure_falls_back_offline_and_empty_store_makes_no_call() -> None:
    store, chat, catalog = _candidate_inputs()
    res = run_pipeline(store, chat, catalog, llm=_FakeLLM(error=RuntimeError("network down")))
    assert res.token_usage.mode == "offline-estimate" and len(res.suggestions) == 1
    store7, chat7 = load_store_context("store_07"), load_store_chats("store_07")
    fake = _FakeLLM(RefinementResponse(items=[]))
    res7 = run_pipeline(store7, chat7, catalog, llm=fake)
    assert fake.calls == 0 and res7.suggestions == [] and res7.token_usage.sent_tokens == 0


def test_no_api_key_means_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    res = run_store("store_03", use_llm=None)
    assert res.token_usage.mode == "offline-estimate"
    res_true = run_store("store_03", use_llm=True)  # requested but no key: safe offline fallback
    assert res_true.token_usage.mode == "offline-estimate"
    assert llm_refine.estimate_tokens("abcd" * 10) == 10


# =========================================================================== alert discovery


def _discover_chat(days_delay: int = 4):
    rows = []
    for i in range(days_delay):  # uncovered recurring need, frustrated tone
        rows.append(("seller", f"2025-03-{2 + 4 * i:02d}T10:00:00+05:30", "order abhi tak nahi pahuncha, phir se late hai!!"))
    for i in range(4):  # covered by PAYMENT_RECEIVED
        rows.append(("seller", f"2025-03-{3 + 4 * i:02d}T11:00:00+05:30", "payment aaya kya?"))
    for i in range(4):  # greetings must not count
        rows.append(("seller", f"2025-03-{1 + 5 * i:02d}T08:00:00+05:30", "good morning"))
    for i in range(3):  # periodic report requests are a discoverable theme
        rows.append(("seller", f"2025-03-{5 + 6 * i:02d}T09:00:00+05:30", "aaj ka hisab bhej do"))
    return _chat(*rows)


def test_discovery_finds_uncovered_recurring_theme() -> None:
    from default_alerts.discovery import discover_store, merge_themes

    store = StoreContext(store_id="s", store_name="S")
    clusters, stats = discover_store(preprocess_chat(_discover_chat()), store, min_days=3)
    themes = {t.label: t for t in merge_themes({"s": clusters})}
    assert "delivery_delay" in themes and "report_digest" in themes
    delay = themes["delivery_delay"]
    assert delay.distinct_days == 4 and delay.sentiment_label == "frustrated" and delay.urgency > 0
    assert all(q in {m.text for m in _discover_chat().messages} for q in delay.quotes)  # verbatim
    assert not any("payment" in t.representative for t in themes.values())  # covered by a kind
    assert not any("morning" in t.representative for t in themes.values())  # greeting dropped
    assert stats["covered"] == 4 and stats["dropped"] == 4


def test_discovery_respects_day_gate() -> None:
    from default_alerts.discovery import discover_store

    store = StoreContext(store_id="s", store_name="S")
    clusters, _ = discover_store(preprocess_chat(_discover_chat(days_delay=2)), store, min_days=3)
    assert all(c["label"] != "delivery_delay" for c in clusters)


def test_discovery_cli_runs_on_dataset(capsys: pytest.CaptureFixture[str]) -> None:
    from default_alerts.pipeline import main

    assert main(["--discover", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["stats"]["clauses"] > 0 and isinstance(payload["themes"], list)
    assert any(t["label"] == "report_digest" for t in payload["themes"])


def _themes():
    from default_alerts.discovery import discover_store, merge_themes

    clusters, _ = discover_store(preprocess_chat(_discover_chat()), StoreContext(store_id="s", store_name="S"), 3)
    return merge_themes({"s": clusters})


def test_finalize_offline_marks_alertable_themes(catalog, monkeypatch: pytest.MonkeyPatch) -> None:
    from default_alerts.discovery import finalize_themes

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    final, usage = finalize_themes(_themes(), catalog, "x" * 4000, use_llm=None)
    by = {f.theme.label: f for f in final}
    assert by["delivery_delay"].verdict.can_be_alert and by["delivery_delay"].source == "offline"
    assert usage.mode == "offline-estimate" and usage.calls == 0 and usage.sent_tokens < usage.baseline_tokens
    assert final[0].verdict.can_be_alert  # accepted candidates are listed first


def test_finalize_llm_validates_verdicts(catalog) -> None:
    from default_alerts.discovery import DiscoveryResponse, ThemeVerdict, finalize_themes

    themes = _themes()
    resp = DiscoveryResponse(verdicts=[
        ThemeVerdict(theme_id=0, can_be_alert=True, alert_name="Late delivery alert " * 10,
                     trigger="Order not delivered after the promised date", data_needed=["promised delivery date"],
                     maps_to_existing_kind="CUSTOM_KIND", priority="urgent!!", reason="r " * 400),
        ThemeVerdict(theme_id=99, can_be_alert=True, alert_name="ghost"),  # unknown id is ignored
    ])
    fake = _FakeLLM(resp)
    final, usage = finalize_themes(themes, catalog, "x" * 4000, llm=fake)
    assert fake.calls == 1 and usage.mode == "live" and (usage.prompt_tokens, usage.completion_tokens) == (700, 90)
    first = next(f for f in final if f.source == "llm")
    v = first.verdict
    assert v.maps_to_existing_kind is None and v.priority == "low"  # invalid values are normalized
    assert len(v.alert_name) <= 60 and len(v.reason) <= 240
    assert all(f.source == "offline" for f in final if f is not first)  # unanswered themes fall back
    assert all(f.verdict.alert_name != "ghost" for f in final)


def test_finalize_accepts_valid_existing_kind_and_can_reject(catalog) -> None:
    from default_alerts.discovery import DiscoveryResponse, ThemeVerdict, finalize_themes

    themes = _themes()
    resp = DiscoveryResponse(verdicts=[
        ThemeVerdict(theme_id=i, can_be_alert=(i == 0), alert_name="A", trigger="T",
                     maps_to_existing_kind="NEW_ORDER", priority="high", reason="ok")
        for i in range(len(themes))])
    final, _ = finalize_themes(themes, catalog, llm=_FakeLLM(resp))
    assert sum(f.verdict.can_be_alert for f in final) == 1
    accepted = final[0]
    assert accepted.verdict.maps_to_existing_kind == "NEW_ORDER" and accepted.verdict.priority == "high"
    assert all(f.verdict.alert_name == "" for f in final[1:])  # rejected themes carry no alert fields


def test_finalize_failure_fallback_and_no_themes(catalog) -> None:
    from default_alerts.discovery import finalize_themes

    final, usage = finalize_themes(_themes(), catalog, llm=_FakeLLM(error=RuntimeError("down")))
    assert final and all(f.source == "offline" for f in final) and usage.mode == "offline-estimate"
    fake = _FakeLLM()
    none, usage0 = finalize_themes([], catalog, llm=fake)
    assert none == [] and fake.calls == 0 and usage0.sent_tokens == 0


# =========================================================================== backend adapter (real contract)


def _body(sid: str, kind: AlertKind, results, catalog, nth: int = 0, picks=None) -> dict:
    from default_alerts.backend import build_request

    sug = [s for s in results[sid].suggestions if s.kind == kind][nth]
    return build_request(load_store_context(sid), sug, catalog, picks).body()


def test_body_matches_backend_contract(results, catalog) -> None:
    body = _body("store_25", AlertKind.OVERDUE_INVOICES, results, catalog)
    assert list(body) == ["title", "instructionSummary", "trigger", "watch", "mode", "plan", "instruction", "delivery"]
    assert body["trigger"] == {"kind": "WATCH", "timezone": "Asia/Kolkata", "activeHours": None}
    assert body["watch"] == {"source": "INVOICE_OVERDUE", "filters": {"shopIds": [2501], "minDaysOverdue": 30}}
    assert (body["mode"], body["plan"]) == ("DIRECT", None)
    assert body["instruction"]["version"] == 1 and body["instruction"]["period"] == "NONE"
    assert body["instruction"]["sourceRequest"] in {m.text for m in load_store_chats("store_25").messages}
    assert body["delivery"] == {"channels": ["APP"]}
    assert len(body["title"]) <= 60 and len(body["instructionSummary"]) <= 200
    assert not {"isActive", "enabled", "status"} & set(body) and not any(k.startswith("_") for k in body)


def test_kind_to_watch_source_mapping(results, catalog) -> None:
    low = _body("store_01", AlertKind.LOW_STOCK, results, catalog)["watch"]
    assert low == {"source": "STOCK_BELOW", "filters": {"skuIds": [1001, 1002], "threshold": 10}}
    out = _body("store_02", AlertKind.OUT_OF_STOCK, results, catalog)["watch"]
    assert out["source"] == "STOCK_BELOW" and out["filters"]["threshold"] == 0 and out["filters"]["skuIds"]
    pay = _body("store_03", AlertKind.PAYMENT_RECEIVED, results, catalog)["watch"]
    assert pay == {"source": "PAYMENT_RECEIVED", "filters": {"shopIds": [301]}}
    assert _body("store_05", AlertKind.NEW_ORDER, results, catalog)["watch"] == {"source": "ORDER_PLACED", "filters": {}}
    assert _body("store_15", AlertKind.PAYMENT_RECEIVED, results, catalog)["watch"]["filters"] == {"minAmount": 10000}
    deliv = _body("store_06", AlertKind.ORDER_STATUS_CHANGE, results, catalog)["watch"]
    assert deliv == {"source": "ORDER_STATUS_CHANGED",
                     "filters": {"toStatuses": ["ORDER_DELIVERED", "ORDER_COMPLETED"]}}
    canc = _body("store_30", AlertKind.ORDER_STATUS_CHANGE, results, catalog)["watch"]["filters"]["toStatuses"]
    assert canc == ["ORDER_REJECTED_BY_SELLER", "ORDER_REJECTED_BY_BUYER", "ORDER_REJECTED_BY_RETAILER"]
    assert _body("store_16", AlertKind.NEW_ORDER, results, catalog)["watch"]["filters"] == {"shopIds": [1601]}


def test_needs_pick_is_skipped_until_seller_picks(results, catalog) -> None:
    from default_alerts.backend import SkipSuggestion, build_request

    store = load_store_context("store_25")
    sug = next(s for s in results["store_25"].suggestions if s.needs_pick)
    with pytest.raises(SkipSuggestion, match="pick customerId"):
        build_request(store, sug, catalog)
    with pytest.raises(SkipSuggestion, match="not one of"):
        build_request(store, sug, catalog, {"customerId": "c_sharma"})
    body = build_request(store, sug, catalog, {"customerId": "c_kapil_traders"}).body()
    assert body["watch"]["filters"] == {"shopIds": [2502]}


def test_unmappable_suggestions_are_skipped(catalog) -> None:
    from default_alerts.backend import SkipSuggestion, build_request

    store = load_store_context("store_01")
    base = dict(score=0.5, reason="r", evidence=["q"], distinctDays=3)
    with pytest.raises(SkipSuggestion, match="threshold"):  # LOW_STOCK without a stated/inferable level
        build_request(store, Suggestion.model_validate(dict(kind="LOW_STOCK", settings={"itemId": "i_atta"}, **base)), catalog)
    with pytest.raises(SkipSuggestion, match="no backend equivalent"):
        build_request(store, Suggestion.model_validate(dict(kind="ORDER_STATUS_CHANGE", settings={"status": "returned"}, **base)), catalog)
    with pytest.raises(SkipSuggestion, match="no numeric shopId"):
        no_ids = StoreContext.model_validate({"store_id": "s", "store_name": "S", "customers": [{"id": "c_x", "name": "X"}]})
        build_request(no_ids, Suggestion.model_validate(dict(kind="NEW_ORDER", settings={"customerId": "c_x"}, **base)), catalog)
    numeric = StoreContext.model_validate({"store_id": "s", "store_name": "S", "customers": [{"id": "77", "name": "X"}]})
    ok = build_request(numeric, Suggestion.model_validate(dict(kind="NEW_ORDER", settings={"customerId": "77"}, **base)), catalog)
    assert ok.watch.filters == {"shopIds": [77]}


def test_dry_run_builds_everything_sendable(results, catalog) -> None:
    from default_alerts.backend import DryRunClient, submit_suggestions

    store = load_store_context("store_25")
    report = submit_suggestions(results["store_25"], catalog, store)
    assert len(report.requests) == 2 and len(report.skipped) == 1
    assert report.skipped[0]["kind"] == "PAYMENT_RECEIVED" and all(r.status == 0 for r in report.results)
    client = DryRunClient()
    picks = {i: {"customerId": "c_kapil_steels"} for i, s in enumerate(results["store_25"].suggestions) if s.needs_pick}
    assert len(submit_suggestions(results["store_25"], catalog, store, client, picks=picks).requests) == 3


def test_live_client_needs_approval_and_uses_real_endpoint(results, catalog) -> None:
    from default_alerts.backend import HttpAlertClient, submit_suggestions

    calls = []

    def fake_post(url, headers, body):
        calls.append((url, headers, json.loads(body)))
        return (201, "created") if len(calls) == 1 else (422, "invalid")

    store = load_store_context("store_25")
    client = HttpAlertClient("https://api.example.test/", "seller-token-123", post=fake_post)
    none = submit_suggestions(results["store_25"], catalog, store, client)  # nobody approved anything
    assert calls == [] and {s["reason"] for s in none.skipped} >= {"not approved by the seller"}
    report = submit_suggestions(results["store_25"], catalog, store, client, approved={0, 2})
    assert len(calls) == 2 and calls[0][0] == "https://api.example.test/v2/scheduled-tasks"
    assert calls[0][1]["Authorization"] == "seller-token-123"  # sent as-is, no "Bearer"
    assert calls[0][2]["watch"]["source"] == "INVOICE_OVERDUE"
    assert [r.ok for r in report.results] == [True, False] and report.results[1].status == 422

    def boom(url, headers, body):
        raise OSError("connection refused")
    bad = submit_suggestions(results["store_25"], catalog, store,
                             HttpAlertClient("https://x.test", "t", post=boom), approved={0})
    assert [r.ok for r in bad.results] == [False] and "refused" in bad.results[0].body


def test_http_client_requires_config_and_cli_paths(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from default_alerts.backend import HttpAlertClient
    from default_alerts.pipeline import main

    monkeypatch.delenv("ALERTS_API_URL", raising=False)
    monkeypatch.delenv("ALERTS_API_TOKEN", raising=False)
    with pytest.raises(ValueError, match="ALERTS_API_URL"):
        HttpAlertClient()
    with pytest.raises(ValueError, match="seller's own token"):
        HttpAlertClient("https://x.test")
    assert main(["--store", "store_25", "--submit", "--send"]) == 2  # live alerts need --approve
    assert main(["--store", "store_25", "--submit", "--send", "--approve", "0"]) == 2  # no URL/token
    capsys.readouterr()
    assert main(["--store", "store_25", "--submit"]) == 0  # dry run
    out = capsys.readouterr()
    assert "DRY RUN" in out.err and json.loads(out.out)["requests"][0]["body"]["mode"] == "DIRECT"


# =========================================================================== .env loading


def test_env_file_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from default_alerts.loaders import load_env_file

    for k in ("T_KEY", "T_QUOTED", "T_EXPORT", "T_KEEP", "T_EMPTY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("T_KEEP", "from-shell")
    env = tmp_path / ".env"
    env.write_text('# comment\nT_KEY=abc123\nT_QUOTED="quoted value"\nexport T_EXPORT=exp\n'
                   "T_KEEP=from-file\nT_EMPTY=\nnot a line\n", encoding="utf-8")
    loaded = load_env_file(env)
    import os
    assert sorted(loaded) == ["T_EXPORT", "T_KEY", "T_QUOTED"]
    assert (os.environ["T_KEY"], os.environ["T_QUOTED"], os.environ["T_EXPORT"]) == ("abc123", "quoted value", "exp")
    assert os.environ["T_KEEP"] == "from-shell"  # real environment wins
    assert "T_EMPTY" not in os.environ and load_env_file(tmp_path / "missing.env") == []
    for k in ("T_KEY", "T_QUOTED", "T_EXPORT"):
        monkeypatch.delenv(k, raising=False)
