"""
conversation_handlers.py — multi-turn reply logic (optional deliverable per
challenge-brief.md §7.4).

    respond(state, merchant_message) -> {"action": "send"|"wait"|"end", ...}

This implements the challenge's "open challenges" (§12) mechanically, ahead
of trusting an LLM to get them right on its own:
  1. Auto-reply detection: same verbatim message 3+ times => confirmed
     auto-reply, exit gracefully after one human-directed nudge (Pattern B).
  2. Intent-transition: explicit "yes / let's do it / go ahead" (English or
     Hindi) immediately switches from pitch/qualifying mode to action mode —
     never asks another qualifying question after clear intent.
  3. Hostile / off-topic: absorbs abuse politely, redirects off-mission asks
     without refusing rudely, and doesn't derail the conversation goal.
  4. Graceful exit: explicit "not interested" / "stop", or 3 unanswered
     nudges in a row, ends the conversation cleanly.

`state` is a plain dict owned by the caller (bot.py) with this shape:
{
  "conversation_id": str, "merchant_id": str, "customer_id": str | None,
  "category": dict, "merchant": dict, "trigger": dict, "customer": dict | None,
  "turns": [{"from": "vera"|"merchant_on_behalf"|"merchant"|"customer", "body": str}],
  "mode": "pitch" | "action" | "closed",
  "unanswered_nudges": int,
}
"""

from __future__ import annotations

import re
from typing import Any

import composer

NOT_INTERESTED_RE = re.compile(
    r"\b(not interested|no thanks|nahi chahiye|band karo|stop|unsubscribe|"
    r"leave me alone|don'?t (message|contact) me)\b", re.IGNORECASE
)

INTENT_YES_RE = re.compile(
    r"\b(yes|let'?s do it|go ahead|i want to join|join karna hai|karte hain|"
    r"shuru karo|haan chalo|ok karo|sign me up|start karo|kar do)\b", re.IGNORECASE
)

WAIT_RE = re.compile(
    r"\b(call (me )?later|abhi busy|busy hoon|thoda time do|later please|"
    r"not now|remind me later|will check|will get back)\b", re.IGNORECASE
)

AUTO_REPLY_PHRASES_RE = re.compile(
    r"(thank you for (contacting|reaching)|automated (assistant|message|reply)|"
    r"will get back to you shortly|hamari team tak pahuncha|"
    r"currently (unavailable|away)|we (will|shall) respond shortly)", re.IGNORECASE
)

ABUSE_RE = re.compile(
    r"\b(idiot|stupid|useless|bakwas|bewakoof|nonsense|shut up|f\*?u\*?c\*?k|"
    r"chutiya|bhenchod|madarchod)\b", re.IGNORECASE
)

OFF_TOPIC_MARKERS = ["gst", "income tax", "loan", "insurance claim", "visa", "passport"]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _merchant_side_turns(state: dict) -> list[str]:
    return [_normalize(t["body"]) for t in state.get("turns", []) if t.get("from") in ("merchant", "customer")]


def _repeat_count_before_this(state: dict, message: str) -> int:
    norm = _normalize(message)
    prior = _merchant_side_turns(state)  # excludes current message; caller appends after this check
    return prior.count(norm)


def respond(state: dict, merchant_message: str) -> dict:
    category = state["category"]
    merchant = state["merchant"]
    trigger = state["trigger"]
    customer = state.get("customer")
    from_role = "customer" if customer else "merchant"

    repeat_count = _repeat_count_before_this(state, merchant_message)
    is_canned_phrase = bool(AUTO_REPLY_PHRASES_RE.search(merchant_message))

    # record this turn
    state.setdefault("turns", []).append({"from": from_role, "body": merchant_message})

    # --- 1. Confirmed auto-reply (3rd+ verbatim occurrence): exit gracefully ---
    if repeat_count >= 2:
        result = {
            "action": "end",
            "rationale": "Same message seen 3+ times verbatim — confirmed WhatsApp Business "
                         "auto-reply, not a real reply. Exiting gracefully rather than burning "
                         "more turns.",
        }
        state["mode"] = "closed"
        return result

    # --- 2. Suspected auto-reply (2nd verbatim occurrence, or canned phrasing): nudge once ---
    if repeat_count == 1 or (is_canned_phrase and state.get("auto_reply_suspected")):
        body = composer.REPLY_FALLBACKS["auto_reply_nudge"]
        state["auto_reply_suspected"] = True
        state.setdefault("turns", []).append({"from": "vera" if from_role == "merchant" else "merchant_on_behalf", "body": body})
        return {"action": "send", "body": body, "cta": "binary",
                "rationale": "Suspected auto-reply (repeated/canned text) — trying once more to "
                             "reach a human before exiting, per Pattern B in the brief."}
    if is_canned_phrase:
        state["auto_reply_suspected"] = True  # flag for next turn, but still answer this one normally

    # --- 3. Explicit not-interested / stop: graceful exit ---
    if NOT_INTERESTED_RE.search(merchant_message):
        state["mode"] = "closed"
        return {"action": "end",
                "rationale": "Merchant/customer explicitly signaled not interested or asked to stop — "
                             "exiting immediately without pressing further."}

    # --- 4. Explicit wait request ---
    if WAIT_RE.search(merchant_message) and not INTENT_YES_RE.search(merchant_message):
        return {"action": "wait", "wait_seconds": 1800,
                "rationale": "They asked for time — backing off rather than pushing."}

    # --- 5. Intent transition: switch straight to action mode ---
    if INTENT_YES_RE.search(merchant_message) and state.get("mode") != "action":
        state["mode"] = "action"
        llm = composer.compose_reply(category, merchant, trigger, customer, state.get("turns", []),
                                      merchant_message, fallback_key="action_transition")
        body = llm["body"]
        state.setdefault("turns", []).append({"from": "vera" if from_role == "merchant" else "merchant_on_behalf", "body": body})
        state["unanswered_nudges"] = 0
        return {"action": "send", "body": body, "cta": llm.get("cta", "open_ended"),
                "rationale": "Detected explicit intent ('yes'/'let's do it') — routing directly to "
                             "action instead of asking another qualifying question."}

    # --- 6. Hostile / off-topic: absorb politely, redirect, stay on-mission ---
    if ABUSE_RE.search(merchant_message):
        body = composer.REPLY_FALLBACKS["hostile_redirect"]
        state.setdefault("turns", []).append({"from": "vera" if from_role == "merchant" else "merchant_on_behalf", "body": body})
        return {"action": "send", "body": body, "cta": "open_ended",
                "rationale": "Message contained hostile language — responding politely without "
                             "escalating, and steering back to the original topic."}
    if any(m in merchant_message.lower() for m in OFF_TOPIC_MARKERS):
        body = composer.REPLY_FALLBACKS["hostile_redirect"]
        state.setdefault("turns", []).append({"from": "vera" if from_role == "merchant" else "merchant_on_behalf", "body": body})
        return {"action": "send", "body": body, "cta": "open_ended",
                "rationale": "Off-topic / out-of-scope request — politely declined and redirected "
                             "back to the marketing/profile mission."}

    # --- 7. Normal continuation: compose a contextual reply via the LLM (or fallback) ---
    llm = composer.compose_reply(category, merchant, trigger, customer, state.get("turns", []), merchant_message)
    body = llm["body"]
    state.setdefault("turns", []).append({"from": "vera" if from_role == "merchant" else "merchant_on_behalf", "body": body})

    # track unanswered-nudge count for graceful exit after repeated non-response patterns
    if is_canned_phrase or not merchant_message.strip():
        state["unanswered_nudges"] = state.get("unanswered_nudges", 0) + 1
    else:
        state["unanswered_nudges"] = 0

    if state.get("unanswered_nudges", 0) >= 3:
        state["mode"] = "closed"
        return {"action": "end",
                "rationale": "3 unanswered/non-substantive nudges in a row — exiting gracefully "
                             "rather than continuing to send."}

    return {"action": "send", "body": body, "cta": llm.get("cta", "open_ended"),
            "rationale": llm.get("rationale", "Contextual reply advancing the conversation goal.")}
