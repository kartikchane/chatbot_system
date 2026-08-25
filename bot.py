"""
bot.py — magicpin AI Challenge candidate bot ("Vera-Next").

Implements the 5 endpoints from challenge-testing-brief.md §2:
  POST /v1/context   — idempotent context push (category/merchant/customer/trigger)
  POST /v1/tick       — periodic wake-up; bot may initiate proactive sends
  POST /v1/reply      — synchronous reply to a merchant/customer message
  GET  /v1/healthz    — liveness + loaded-context counts
  GET  /v1/metadata   — bot identity

Run:
    export OPENAI_API_KEY=sk-...      # optional — falls back to templates without it
    uvicorn bot:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI
from pydantic import BaseModel

import composer
import conversation_handlers

app = FastAPI(title="Vera-Next — magicpin AI Challenge bot")
START = time.time()
TEAM_NAME = os.environ.get("TEAM_NAME", "Team Vera-Next")
TEAM_MEMBERS = os.environ.get("TEAM_MEMBERS", "you").split(",")
CONTACT_EMAIL = os.environ.get("CONTACT_EMAIL", "team@example.com")

# ---------------------------------------------------------------------------
# In-memory state
# ---------------------------------------------------------------------------

# (scope, context_id) -> {"version": int, "payload": dict}
contexts: dict[tuple[str, str], dict] = {}

# conversation_id -> state dict (see conversation_handlers.respond docstring)
conversations: dict[str, dict] = {}

# suppression_key -> True, once a message with that key has been sent (any conversation)
sent_suppression_keys: set[str] = set()

VALID_SCOPES = {"category", "merchant", "customer", "trigger"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _get_ctx(scope: str, context_id: Optional[str]) -> Optional[dict]:
    if not context_id:
        return None
    entry = contexts.get((scope, context_id))
    return entry["payload"] if entry else None


# ---------------------------------------------------------------------------
# GET /v1/healthz
# ---------------------------------------------------------------------------

@app.get("/v1/healthz")
async def healthz():
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _cid) in contexts:
        counts[scope] = counts.get(scope, 0) + 1
    return {"status": "ok", "uptime_seconds": int(time.time() - START), "contexts_loaded": counts}


# ---------------------------------------------------------------------------
# GET /v1/metadata
# ---------------------------------------------------------------------------

@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": TEAM_NAME,
        "team_members": TEAM_MEMBERS,
        "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        "approach": "Single-prompt LLM composer per (category, merchant, trigger, customer) with "
                    "mechanical post-validation (taboo words, generic-offer detection, anti-repetition, "
                    "single-CTA enforcement) and a deterministic template fallback when the LLM is "
                    "unavailable. Multi-turn replies run a rule-based state machine (auto-reply "
                    "detection via verbatim-repeat counting, explicit intent-transition routing, "
                    "hostile/off-topic handling, graceful exit) layered on top of an LLM reply composer.",
        "contact_email": CONTACT_EMAIL,
        "version": "1.0.0",
        "submitted_at": _now_iso(),
    }


# ---------------------------------------------------------------------------
# POST /v1/context
# ---------------------------------------------------------------------------

class CtxBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str


@app.post("/v1/context")
async def push_context(body: CtxBody):
    if body.scope not in VALID_SCOPES:
        return {"accepted": False, "reason": "invalid_scope", "details": f"scope must be one of {sorted(VALID_SCOPES)}"}

    key = (body.scope, body.context_id)
    cur = contexts.get(key)
    if cur and cur["version"] >= body.version:
        return {"accepted": False, "reason": "stale_version", "current_version": cur["version"]}

    contexts[key] = {"version": body.version, "payload": body.payload}
    return {"accepted": True, "ack_id": f"ack_{body.context_id}_v{body.version}", "stored_at": _now_iso()}


# ---------------------------------------------------------------------------
# POST /v1/tick
# ---------------------------------------------------------------------------

class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = []


def _template_for(trigger: dict) -> tuple[str, list[str]]:
    kind = trigger.get("kind", "generic")
    return f"vera_{kind}_v1", []


@app.post("/v1/tick")
async def tick(body: TickBody):
    actions = []
    for trg_id in body.available_triggers:
        if len(actions) >= 20:
            break

        trigger = _get_ctx("trigger", trg_id)
        if not trigger:
            continue

        suppression_key = trigger.get("suppression_key", "")
        if suppression_key and suppression_key in sent_suppression_keys:
            continue  # already sent this exact trigger instance

        merchant_id = trigger.get("merchant_id")
        merchant = _get_ctx("merchant", merchant_id)
        if not merchant:
            continue

        category = _get_ctx("category", merchant.get("category_slug"))
        if not category:
            continue

        customer_id = trigger.get("customer_id")
        customer = _get_ctx("customer", customer_id) if customer_id else None

        composed = composer.compose(category, merchant, trigger, customer)

        conversation_id = f"conv_{merchant_id}_{trg_id}"
        conversations[conversation_id] = {
            "conversation_id": conversation_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "category": category,
            "merchant": merchant,
            "trigger": trigger,
            "customer": customer,
            "turns": [{"from": composed["send_as"], "body": composed["body"]}],
            "mode": "pitch",
            "unanswered_nudges": 0,
        }
        if suppression_key:
            sent_suppression_keys.add(suppression_key)

        template_name, template_params = _template_for(trigger)
        actions.append({
            "conversation_id": conversation_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "send_as": composed["send_as"],
            "trigger_id": trg_id,
            "template_name": template_name,
            "template_params": template_params,
            "body": composed["body"],
            "cta": composed["cta"],
            "suppression_key": composed["suppression_key"],
            "rationale": composed["rationale"],
        })

    return {"actions": actions}


# ---------------------------------------------------------------------------
# POST /v1/reply
# ---------------------------------------------------------------------------

class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int


@app.post("/v1/reply")
async def reply(body: ReplyBody):
    state = conversations.get(body.conversation_id)
    if state is None:
        # Judge started a conversation we don't have a tick-record for (shouldn't normally
        # happen, but stay robust): synthesize minimal state from available context.
        merchant = _get_ctx("merchant", body.merchant_id) or {}
        category = _get_ctx("category", merchant.get("category_slug")) or {}
        customer = _get_ctx("customer", body.customer_id) if body.customer_id else None
        state = {
            "conversation_id": body.conversation_id,
            "merchant_id": body.merchant_id,
            "customer_id": body.customer_id,
            "category": category,
            "merchant": merchant,
            "trigger": {},
            "customer": customer,
            "turns": [],
            "mode": "pitch",
            "unanswered_nudges": 0,
        }
        conversations[body.conversation_id] = state

    if state.get("mode") == "closed":
        return {"action": "end", "rationale": "Conversation was already closed."}

    result = conversation_handlers.respond(state, body.message)

    if result["action"] == "send":
        return {"action": "send", "body": result["body"], "cta": result.get("cta", "open_ended"),
                "rationale": result.get("rationale", "")}
    if result["action"] == "wait":
        return {"action": "wait", "wait_seconds": result.get("wait_seconds", 1800),
                "rationale": result.get("rationale", "")}
    return {"action": "end", "rationale": result.get("rationale", "")}


# ---------------------------------------------------------------------------
# Optional teardown hook (§11 of testing brief)
# ---------------------------------------------------------------------------

@app.post("/v1/teardown")
async def teardown():
    contexts.clear()
    conversations.clear()
    sent_suppression_keys.clear()
    return {"status": "wiped"}
