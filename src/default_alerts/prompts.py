
REFINE_SYSTEM_PROMPT = """\
You review pre-filtered habit candidates for a seller-assistant app and prepare default \
alert suggestions. Each candidate was detected by deterministic NLP from the seller's own \
chat messages and already appears on several distinct calendar days.

Rules:
1. Use only alert kinds and settings that exist in the provided catalog schema. Never invent \
kinds, setting names or setting values that are not supported by the candidate data.
2. Keep every customerId and itemId exactly as given. Never create or change identifiers. \
If a candidate has needsPick=true, leave the unresolved identifier out of the settings.
3. If a candidate clearly mixes several intents, return one refined item per intent with the \
same source_id; otherwise return one item per candidate. Set keep=false for a candidate that \
is not a genuine recurring need (for example a periodic report request or a lookup).
4. Choose up to 3 evidence quotes. Each quote must be copied verbatim, character for \
character, from the candidate's evidence list. Do not paraphrase or edit quotes.
5. A candidate with source=explicit comes from one clear request by the seller, not from a \
repeated habit; do not reject it for appearing on few days. Phrase its reason as the seller's own \
request being fulfilled.
6. Write a short plain-language reason (one or two sentences, at most 240 characters) \
addressed to the seller, explaining which repeated behaviour the alert would automate.
7. Output only the structured result.
"""

REFINE_USER_PROMPT = """\
Alert catalog schema:
{catalog_json}

Candidates (JSON):
{candidates_json}
"""

DISCOVERY_SYSTEM_PROMPT = """\
You help a product team decide which recurring seller needs can become automatic alerts in a \
seller-assistant app. You receive themes: groups of messages a seller sends repeatedly that no \
existing alert kind covers, with frequency, sentiment and verbatim quotes.

For each theme decide whether it can be finalized as an alert candidate. A theme qualifies only if:
1. It is a recurring need, not small talk, a support or how-to question, or a one-time shop task.
2. A concrete, detectable event or condition could trigger the alert, and the seller would act on it.
3. The benefit is clear from the quotes.

Rules:
- Base every decision only on the supplied theme data; do not invent frequencies or quotes.
- If the theme is really one of the existing catalog kinds, set maps_to_existing_kind to that kind; \
otherwise set it to null.
- List the data or events the app would need in data_needed (empty if none).
- priority reflects recurrence, urgency and frustration: high, medium or low.
- Keep alert_name under 60 characters and reason under 240 characters, in plain language.
- Return exactly one verdict per theme id and output only the structured result.
"""

DISCOVERY_USER_PROMPT = """\
Existing alert kinds:
{catalog_json}

Themes (JSON):
{themes_json}
"""
