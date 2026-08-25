# Vera-Next — magicpin AI Challenge submission

## Approach

A single `compose(category, merchant, trigger, customer) -> dict` composer (`composer.py`) is the
one function everything else calls: `bot.py`'s `/v1/tick`, `generate_submission.py` (offline, for
`submission.jsonl`), and `conversation_handlers.py`'s multi-turn replies.

**Composition**: one LLM call (OpenAI, `temperature=0`, JSON mode) per message, with a system
prompt that encodes the brief's rules directly — anti-fabrication, specificity-anchoring, category
voice/taboo words, single-CTA-in-last-sentence, compulsion levers, anti-repetition — rather than
relying on the model to infer them. Every LLM output is then **mechanically validated**
(`validate_and_repair`): taboo-word check, generic-discount-when-a-specific-offer-exists check,
stacked-CTA check, repeat-of-conversation-history check. A failed check discards the LLM output
rather than shipping it — the message falls through to a **deterministic template fallback**
(`fallback_compose`) that pulls the same specific numbers/dates/names straight out of the trigger
payload (e.g. `recall_due` → actual slot labels + offer price; `perf_dip` → actual `%`/baseline;
`competitor_opened` → actual competitor name/distance/offer). This makes the bot's floor a real,
specific, non-generic message even with zero LLM calls, and its ceiling an LLM-composed message
when the API is available.

**Multi-turn** (`conversation_handlers.py`) layers rule-based control over an LLM reply-composer,
because the three replay scenarios in the brief (auto-reply hell, intent transition, hostile/
off-topic) are things a judge scores mechanically — better to get them right by rule than hope an
LLM infers them under pressure:
- **Auto-reply detection**: counts exact verbatim repeats of the merchant's message within the
  conversation. 2nd occurrence → one "try it yourself first" nudge (Pattern B in the brief). 3rd+
  occurrence → confirmed auto-reply, exit gracefully, no more turns burned.
- **Intent transition**: a regex over explicit-intent phrases (English + Hindi: "let's do it",
  "shuru karo", "join karna hai", ...) immediately flips conversation mode from `pitch` to `action`
  and skips straight to the next concrete step — never asks another qualifying question.
- **Hostile/off-topic**: absorbs abuse politely without escalating; redirects clearly off-mission
  asks (GST, loans, visas, ...) back to the marketing/profile mission without a hard refusal.
- **Graceful exit**: explicit "not interested"/"stop", or 3 non-substantive turns in a row, ends
  the conversation rather than continuing to nudge.

**Suppression / idempotency**: `bot.py` keeps context in an in-memory `(scope, context_id) →
{version, payload}` store, honoring the idempotent-by-version contract from the testing brief. A
`suppression_key` is only ever sent once (tracked in a set); repeated ticks for the same trigger
instance are silently skipped. `/v1/tick` caps itself at 20 actions.

## Trade-offs

- **LLM-first, template-second** rather than template-first: the LLM path gives Hindi-English
  code-mix, category-specific phrasing nuance, and better use of thin/ambiguous context than a
  fixed template can — but it's the first thing to fail (network, rate limit, malformed JSON), so
  the fallback exists to guarantee the bot never times out or ships an empty/generic message.
- **Rule-based state machine over pure LLM** for the three replay scenarios, trading some
  conversational nuance for guaranteed mechanical correctness on exactly what the brief says it
  will grade.
- Conversation state (`conversations` dict) is process-local in-memory, matching the brief's "no
  restarts during test" requirement — no Redis/DB added since the test window is short and single-
  process is explicitly allowed.
- `submission.jsonl` in this repo was generated via `generate_submission.py` running against the
  **template fallback path** (no live `OPENAI_API_KEY`/network in the environment this was built
  in). With a real key set, the same script produces LLM-composed messages instead — same contract,
  higher ceiling on voice/nuance. The fallback templates were written to pull every available rich
  payload field (dates, %, competitor names, slot labels, offer prices) specifically so this
  degrade-mode output is still specific and non-generic, not a placeholder.

## What additional context would have helped most

- **Merchant reply-latency / time-of-day patterns** — the brief's compulsion levers assume good
  timing, but `MerchantContext` doesn't carry when a merchant is typically responsive; `/v1/tick`
  currently sends whenever a trigger is active regardless of local time-of-day for that merchant.
- **A canonical auto-reply phrase list** for the merchant's specific WhatsApp Business setup would
  sharpen 1st-occurrence detection (currently only a generic phrase regex + repeat-counting).
- **Explicit `opt_out`/frequency-cap signals** per merchant — right now dedup is purely
  `suppression_key`-based; a per-merchant "messaged N times this week" cap would round out the
  "diversified conversation portfolio, not spam" goal from the brief.

## Running

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...        # optional — bot works without it via template fallback
export OPENAI_MODEL=gpt-4o-mini     # optional
uvicorn bot:app --host 0.0.0.0 --port 8080
```

Regenerate `submission.jsonl` against a fresh dataset export:
```bash
python dataset/generate_dataset.py --seed-dir dataset --out dataset/expanded
python generate_submission.py --dataset dataset/expanded --out submission.jsonl
```

Local self-test against the provided harness:
```bash
export BOT_URL=http://localhost:8080
python judge_simulator.py
```

## Files
- `bot.py` — FastAPI server, all 5 required endpoints + optional `/v1/teardown`
- `composer.py` — `compose()` contract: LLM call + validation + template fallback
- `conversation_handlers.py` — `respond()`: multi-turn state machine
- `generate_submission.py` — offline runner producing `submission.jsonl`
- `submission.jsonl` — the 30 required test-pair outputs
- `requirements.txt`
