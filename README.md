# default-alerts

Reads ~30 days of seller ↔ MEA chat and proposes **3–5 default alerts** for the seller to approve.
Nothing is ever auto-enabled. Architecture: **NLP-first + selective LLM (Approach B)** — all
heavy lifting is deterministic and free; the LLM (optional) only sees a tiny, pre-filtered
candidate list.

```
chat JSON ─▶ 1 preprocessing ─▶ 2 nlp_filter ─▶ 3 nlp_extract ─▶ suppress ─▶ 4a llm_refine ─▶ 4b ranking ─▶ ≤5 suggestions
             (seller/MEA split,   (noise+report    (kind scoring,    (active/     (optional      (score, cap,
              normalize, days)     filter, cluster,  rapidfuzz ids,   turnedOff/   ChatOpenAI;    IN_APP)
                                   >=3-day gate)     slots)           declined)    offline mock)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
default-alerts --all            # accuracy / noise / token summary over the 30 sample stores
default-alerts --store store_25 # JSON suggestions for one store
default-alerts --all --use-llm  # live ChatOpenAI refinement (needs OPENAI_API_KEY)
default-alerts --store store_25 --submit  # build alert-creation requests (DRY RUN, nothing sent)
default-alerts --store store_25 --submit --send --approve 0   # create LIVE alerts for approved suggestions
default-alerts --all --gate days                 # use the original 'distinct days' rule instead
default-alerts --csv chat.csv [--store-file store.json]   # run on a message,response CSV (frequency gate)
default-alerts --check-llm      # one tiny call to the configured LLM provider; shows errors instead of falling back
default-alerts --discover       # find recurring seller needs NO alert kind covers, then decide which can be alerts
default-alerts --discover --use-llm   # same, with ChatOpenAI making the final decision
```

Python ≥ 3.11. Without `OPENAI_API_KEY` (or with `use_llm=False`) the pipeline runs fully offline.

## Layout

| Path | Role |
|---|---|
| `alert_kinds.json` | The only 6 kinds, their allowed/required settings, `IN_APP`, cap 5, min 3 days |
| `src/default_alerts/loaders.py` | **All** file I/O (catalog, store, chats, expected). Replace to use live MEA data |
| `schemas.py` | Pydantic v2 contracts for inputs, candidates and output |
| `preprocessing.py` | Stage 1 – seller/MEA split, `raw_text` kept, `clean_text`, `YYYY-MM-DD` days |
| `nlp_filter.py` | Stage 2 – noise/report filter (rules + TF-IDF/LogReg), clauses, n-gram clustering, day gate |
| `nlp_extract.py` | Stage 3 – kind scoring, rapidfuzz entity match (`needsPick`), slot extraction |
| `llm_refine.py` | Stage 4a – `ChatOpenAI` structured refinement, validation, token tracker, offline mode |
| `prompts.py` | Generic LLM prompts (constants only, no example chats) |
| `ranking.py` | Stage 4b – suppression, score, top-5 cap |
| `pipeline.py` | Orchestrator, evaluation, CLI |
| `data/{stores,chats,expected}` | 30 synthetic stores with ground truth |

## Behaviour worth knowing

* **Habit gate** (`habitGate` in `alert_kinds.json`): by default **frequency** - the same need must
  appear in at least 3 messages, on any days (`minOccurrences`). The alternative is the original
  **days** rule - at least `minDistinctDays` (3) different calendar days, which ignores same-day
  repeats. Frequency also works on data without dates. The gate runs on clusters in Stage 2 and
  again per (kind, entity/status) in Stage 3; each suggestion reports `occurrences` and
  `distinctDays`. Override from the command line with `--gate days|frequency` and `--min-count N`.
* **Stage 1** keeps `raw_text` verbatim (used as evidence) and builds `clean_text`: lowercase,
  emoji/punctuation stripped, Devanagari → Roman (known words, then transliteration),
  Hinglish variants unified (`udhar→udhaar`, `khtm/stock out→khatam`, `baki→pending`,
  `5k/hazaar→5000`, `din→days`, `deliver→delivered`, `reject→cancelled`) and small typos fixed
  against a keyword vocabulary. Days use the timestamp's own offset (seller's local day).
* **Stage 2** drops greetings, acks and periodic report requests, splits multi-topic messages
  into clauses and clusters the rest on masked text (names/numbers removed) so paraphrases group.
* **Entities.** A mention matching several store entities (≥ 88 `token_set_ratio`, within 6
  points) is kept with `needsPick=true`; the ambiguous id is *omitted* from `settings` and the
  options are listed in `pickOptions`. A single match fills `itemId`/`customerId`.
  A customer/item is only attached when that specific one recurs on ≥ 3 days; otherwise a generic
  alert is proposed (items are required for stock kinds, so no generic stock alerts).
* **Slots.** `days`, `minAmount`, `below`, `status` come from regex rules (modal value, ≥ 2
  mentions for numbers). `LOW_STOCK.below` defaults to `round(0.2 × usualStock)` (store field, or
  the median stock level MEA reported). `OVERDUE_INVOICES.days` is required: if the seller never
  states one, **30** is used and the score is reduced.
* **Status** `rejected` is normalized to `cancelled` (Stage 1 rule).
* **LLM step** sends only the catalog schema + candidates (≤ 5 verbatim quotes each). The reply is
  re-validated: kinds/settings must be in the catalog, ids must exist and are never changed, quotes
  must be verbatim substrings, otherwise the deterministic result is used. Errors fall back offline.
  No candidates ⇒ no call and zero tokens.
* **Token tracking** (`token_usage` on every result): live runs use the API's usage metadata;
  offline runs estimate ≈ 4 chars/token for what *would* be sent. The baseline is the same
  system prompt + catalog + the full raw chat. Output tokens are included in "sent".
* **Ranking** suppresses anything already covered by `alerts`, `turnedOff` or `declined`
  (same kind and same itemId/customerId/status), forces `IN_APP`, scores 0–1 from distinct days,
  frequency, recency and parameter clarity, and caps at 5.

## Output

```json
{ "kind": "OVERDUE_INVOICES", "settings": {"days": 30, "customerId": "c_kapil_steels"},
  "channel": "IN_APP", "needsPick": false, "pickOptions": {}, "score": 0.81,
  "reason": "...", "evidence": ["Kapil steels ka 30 din se pending hai"], "distinctDays": 4 }
```

## Web app: upload a CSV, get triggers (`web.py`)

```bash
default-alerts-web                  # then open http://127.0.0.1:8000
default-alerts-web --port 9000      # another port
default-alerts-web --host 0.0.0.0   # reachable by others on your network (NO authentication!)
```

Upload a chat CSV (or click "Try sample chat") and the page lists the alert triggers found, each with
its settings, confidence, reason and the seller's own words as evidence, plus the dry-run backend
request. Nothing is created or sent anywhere. Pages and API are served by the Python standard
library, with no extra dependencies.

**CSV format** (header names are case-insensitive, `;` and tab delimiters work, Excel files too):

| Layout | Columns |
|---|---|
| Seller message + reply | `message`, optional `response`, optional `timestamp` |
| One row per message | `from` (`seller` or `mea`), `text`, optional `timestamp` |

Without a timestamp column the dates are synthetic, so only the frequency gate is meaningful.
Optional **store details** JSON (same shape as `data/stores/store_01.json`) lets names in the chat be
matched and existing alerts be skipped. Limits: 5 MB and 1000 rows per upload.

**API** (for integration; CORS is open):

```bash
curl -X POST --data-binary @chat.csv -H "Content-Type: text/csv" \
     "http://127.0.0.1:8000/api/analyze?gate=frequency&minCount=3"
# or JSON: {"csv": "...", "store": {...}, "gate": "frequency", "minCount": 3, "useLlm": false}
```

The response has `summary`, `gate`, `triggers` (the same objects as `suggestions` in the CLI output),
`unresolvedRequests`, `tokenUsage`, `backendPreview` (dry-run alert-creation requests) and
`warnings`. Errors return `{"error": "..."}` with status 400 (bad file/options), 413 (too large) or 500.
`GET /api/health` reports the default gate and whether the server has an LLM key. Inside another
Python service call `default_alerts.web.analyze_csv(text, store=None, gate=None, min_count=None)`.


## Limitations

* The 30-store dataset is synthetic and was written alongside the rules and the classifier's
  prototypes, so the reported accuracy is **in-distribution**. Expect lower numbers on real chats;
  the lexicons in `nlp_extract.py` and the prototypes in `nlp_filter.py` are the places to extend.
* Devanagari handling is a rough transliteration; store `aliases` help match Hindi spellings.
* The live `ChatOpenAI` path is exercised in tests with a fake model, not against the real API.
