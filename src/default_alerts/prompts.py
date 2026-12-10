"""LLM prompts for Stage 4a, stored as plain constants.

They are deliberately generic: they describe the task and the output contract and
contain no example chat sentences or store-specific wording.
"""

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
5. Write a short plain-language reason (one or two sentences, at most 240 characters) \
addressed to the seller, explaining which repeated behaviour the alert would automate.
6. Output only the structured result.
"""

REFINE_USER_PROMPT = """\
Alert catalog schema:
{catalog_json}

Candidates (JSON):
{candidates_json}
"""
