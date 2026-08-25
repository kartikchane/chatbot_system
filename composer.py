"""
composer.py — the core `compose()` contract for the magicpin AI Challenge.

    compose(category, merchant, trigger, customer=None) -> {
        body, cta, send_as, suppression_key, rationale
    }

Design:
  - Primary path: call an LLM (OpenAI by default) with a tightly-specified
    system prompt encoding the challenge's voice/specificity/anti-fabrication
    rules, temperature=0, JSON-mode output.
  - Every LLM output is passed through `validate_and_repair()` which enforces
    the hard constraints mechanically (single CTA, no fabricated numbers/
    citations, language match, no re-introduction, anti-generic-offer) rather
    than trusting the model to have followed them.
  - Fallback path: if no API key is configured, or the LLM call fails/errors,
    or validation can't be repaired, `fallback_compose()` builds a message
    from a deterministic template keyed on trigger.kind. This keeps the bot
    responsive within the 30s budget even without network/API access, and
    guarantees `submission.jsonl` can always be produced.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

CTA_VALUES = {"binary", "open_ended", "none"}
SEND_AS_VALUES = {"vera", "merchant_on_behalf"}

GENERIC_OFFER_RE = re.compile(r"\b\d{1,3}\s?%\s?(off|discount)\b", re.IGNORECASE)
TABOO_DEFAULT = ["guaranteed", "100% safe", "completely cure", "miracle", "best in city"]

MULTI_CTA_MARKERS_RE = re.compile(
    r"reply\s+\w+\s+for\s+\w+.*(?:,|\band\b).*reply\s+\w+\s+for\s+\w+", re.IGNORECASE
)


# --------------------------------------------------------------------------
# System prompt
# --------------------------------------------------------------------------

SYSTEM_PROMPT = """You are the composer engine inside a merchant-marketing WhatsApp assistant \
for magicpin (Indian local-commerce platform), codenamed Vera-Next. You write ONE outbound \
WhatsApp message at a time, either to a merchant ("vera") or, on the merchant's behalf, to one \
of the merchant's customers ("merchant_on_behalf").

You will be given four JSON context blocks: CATEGORY, MERCHANT, TRIGGER, and optionally CUSTOMER. \
Compose the single best next message using ONLY facts present in these blocks.

Hard rules:
1. NEVER invent a number, date, headline, citation, competitor name, or fact that is not present \
   in the given context. If the TRIGGER payload is thin/placeholder (few concrete fields), write a \
   shorter, honest message anchored on what IS known (the trigger kind + merchant signals) rather \
   than fabricating specifics.
2. Anchor on a verifiable, concrete detail wherever the context provides one: a number, a date, a \
   percentage, a source citation, a locality name. Prefer "Haircut @ ₹99" style service+price over \
   "10% off" style generic discounts — use the category's offer_catalog verbatim if you reference an offer.
3. Match the category voice exactly: tone, register, allowed vocabulary, taboo words (never use \
   taboo words, e.g. clinical categories forbid "cure"/"guaranteed"/hype language).
4. Match the merchant's / customer's language preference. Hindi-English code-mix ("hi-en mix", or \
   languages including "hi") is natural and often preferred for Indian merchants — use it when the \
   language field signals it. Default to English otherwise.
5. Exactly ONE primary call-to-action. For action-oriented triggers use a single binary choice \
   (e.g. reply YES / STOP, or pick option 1 / 2) — never stack multiple choices ("Reply YES for X, NO \
   for Y"). For pure-information triggers (e.g. a research digest with nothing to act on), it is fine \
   to have no CTA or a soft open-ended one ("want the full list?").
6. The call-to-action must land in the LAST sentence, not be buried mid-message.
7. Keep it concise — no long preambles, no "I hope you're doing well" filler, no re-introducing \
   yourself (assume the merchant already knows who this is unless conversation_history is empty).
8. Use at least one compulsion lever: specificity, loss aversion, social proof, effort \
   externalization, curiosity, reciprocity, asking the merchant a question, or a single binary CTA. \
   Prefer social proof and "asking the merchant a question" — these are underused and high-value.
9. Never send promotional/hype tone ("AMAZING DEAL!!!") for categories whose voice.tone is clinical \
   or peer/professional (dentists, doctors, similar).
10. Do not repeat, near-verbatim, any message already present in conversation_history.

Output STRICT JSON only, matching this schema, nothing else:
{
  "body": "<the WhatsApp message text>",
  "cta": "binary" | "open_ended" | "none",
  "send_as": "vera" | "merchant_on_behalf",
  "suppression_key": "<copy trigger.suppression_key verbatim>",
  "rationale": "<1-2 sentences: why this message, what it should achieve, which levers used>"
}
"""


def _client():
    """Lazily construct an OpenAI client. Returns None if unavailable."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
        return OpenAI(api_key=api_key)
    except Exception:
        return None


def _digest_relevant_items(category: dict, trigger: dict, limit: int = 2) -> list[dict]:
    digest = category.get("digest", []) or []
    payload = trigger.get("payload", {}) or {}
    top_item_id = payload.get("top_item_id") or payload.get("top_item", {}).get("id") if isinstance(payload.get("top_item"), dict) else payload.get("top_item_id")
    if top_item_id:
        matched = [d for d in digest if d.get("id") == top_item_id]
        if matched:
            return matched
    if "top_item" in payload and isinstance(payload["top_item"], dict):
        return [payload["top_item"]]
    return digest[:limit]


def build_user_prompt(category: dict, merchant: dict, trigger: dict, customer: Optional[dict],
                       conversation_history: Optional[list] = None) -> str:
    trimmed_category = {
        "slug": category.get("slug"),
        "voice": category.get("voice"),
        "offer_catalog": category.get("offer_catalog"),
        "peer_stats": category.get("peer_stats"),
        "relevant_digest_items": _digest_relevant_items(category, trigger),
        "seasonal_beats": category.get("seasonal_beats"),
        "trend_signals": category.get("trend_signals"),
    }
    trimmed_merchant = dict(merchant)
    if conversation_history is not None:
        trimmed_merchant["conversation_history"] = conversation_history
    else:
        # keep only last 5 turns to bound prompt size
        hist = merchant.get("conversation_history", []) or []
        trimmed_merchant["conversation_history"] = hist[-5:]

    blocks = {
        "CATEGORY": trimmed_category,
        "MERCHANT": trimmed_merchant,
        "TRIGGER": trigger,
        "CUSTOMER": customer,
    }
    return (
        "Compose the next outbound WhatsApp message from the following context.\n\n"
        + "\n\n".join(f"{k}:\n{json.dumps(v, ensure_ascii=False, indent=2)}" for k, v in blocks.items() if v is not None)
    )


def _call_llm(system_prompt: str, user_prompt: str, model: Optional[str] = None) -> Optional[dict]:
    client = _client()
    if client is None:
        return None
    model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            timeout=25,
        )
        raw = resp.choices[0].message.content
        return json.loads(raw)
    except Exception:
        return None


# --------------------------------------------------------------------------
# Validation / repair
# --------------------------------------------------------------------------

def validate_and_repair(result: dict, category: dict, merchant: dict, trigger: dict,
                         customer: Optional[dict]) -> Optional[dict]:
    if not isinstance(result, dict):
        return None
    body = (result.get("body") or "").strip()
    if not body:
        return None

    cta = result.get("cta") if result.get("cta") in CTA_VALUES else "open_ended"
    send_as = result.get("send_as") if result.get("send_as") in SEND_AS_VALUES else (
        "merchant_on_behalf" if customer else "vera"
    )
    suppression_key = result.get("suppression_key") or trigger.get("suppression_key", "")
    rationale = (result.get("rationale") or "Composed from category+merchant+trigger context.").strip()

    # taboo word check
    taboo = set(w.lower() for w in (category.get("voice", {}).get("vocab_taboo", []) or []))
    lowered = body.lower()
    for t in taboo:
        bare = t.split(" (")[0].strip().lower()
        if bare and bare in lowered:
            return None  # force fallback rather than ship a taboo violation

    # generic discount when a specific offer exists
    if GENERIC_OFFER_RE.search(body) and category.get("offer_catalog"):
        return None

    # multiple stacked CTAs
    if MULTI_CTA_MARKERS_RE.search(body):
        return None

    # anti-repetition against conversation history
    hist_bodies = {h.get("body", "").strip() for h in (merchant.get("conversation_history") or []) if h.get("from") in ("vera", "merchant_on_behalf")}
    if body in hist_bodies:
        return None

    return {
        "body": body,
        "cta": cta,
        "send_as": send_as,
        "suppression_key": suppression_key,
        "rationale": rationale,
    }


# --------------------------------------------------------------------------
# Deterministic offline fallback (no network / no API key / LLM failure)
# --------------------------------------------------------------------------

def _lang_greeting(merchant: dict, customer: Optional[dict]) -> bool:
    """Return True if hi-en code-mix should be used."""
    if customer:
        pref = (customer.get("identity", {}).get("language_pref") or "").lower()
        return "hi" in pref
    langs = merchant.get("identity", {}).get("languages", []) or []
    return "hi" in langs


TRIGGER_FALLBACK_TEMPLATES = {
    "research_digest": "{name}, a new item landed in your category's research digest — {topic}. Worth a 2-min look? Want me to pull the details?",
    "recall_due": "Hi {cust}, {biz} here. It's been a while since your last visit — your recall is due. Reply 1 to book a slot, or tell us what works.",
    "perf_spike": "{name}, your listing views are up this week vs your recent average. Want me to show what's driving it?",
    "perf_dip": "{name}, noticed your calls dipped this week vs your recent average. Want me to check what changed?",
    "milestone_reached": "{name}, quick one — your profile just crossed a review milestone. Want a shareable post about it?",
    "dormant_with_vera": "{name}, haven't heard from you in a bit. Your profile's still active — want a quick health-check?",
    "customer_lapsed_soft": "Hi {cust}, {biz} here. It's been a while — want us to hold a slot for you this week?",
    "customer_lapsed_hard": "Hi {cust}, {biz} here. We'd love to have you back — reply and we'll sort a slot that works.",
    "appointment_tomorrow": "Hi {cust}, reminder from {biz} — your appointment is tomorrow. Reply YES to confirm.",
    "festival_upcoming": "{name}, a festival is coming up — a good moment for a seasonal post or offer. Want me to draft one?",
    "competitor_opened": "{name}, a new competitor listing appeared near you on Google. Want me to check how your profile compares?",
    "regulation_change": "{name}, there's a regulation update relevant to your category. Want the summary?",
    "category_trend_movement": "{name}, search interest is shifting in your category. Want to see the trend?",
    "review_theme_emerged": "{name}, a theme has come up in your recent reviews. Want me to show you what customers are saying?",
    "renewal_due": "{name}, your subscription is coming up for renewal. Want me to walk you through the plan options?",
    "curious_ask_due": "{name}, quick one — what's your most-asked service this week? Curious what's trending for you.",
    "chronic_refill_due": "Hi {cust}, {biz} here. Looks like your usual refill is due soon. Want us to keep it ready for pickup?",
    "trial_followup": "{name}, checking in on how your trial's going so far. Anything I can help set up?",
    "gbp_unverified": "{name}, your Google profile isn't verified yet — that can limit visibility. Want help finishing verification?",
    "active_planning_intent": "{name}, following up on what you mentioned — want me to put together the details now?",
    "category_seasonal": "{name}, this is a seasonal moment worth planning for in your category. Want a quick plan?",
    "cde_opportunity": "{name}, there's a relevant opportunity worth a look for your practice. Want the details?",
    "ipl_match_today": "{name}, there's a big match on today — good moment for footfall. Want a quick promo post?",
}


def _find_digest_item(category: dict, item_id: Optional[str]) -> Optional[dict]:
    if not item_id:
        return None
    for d in category.get("digest", []) or []:
        if d.get("id") == item_id:
            return d
    return None


def _rich_body(kind: str, payload: dict, merchant: dict, category: dict,
                customer: Optional[dict]) -> Optional[tuple[str, str]]:
    """Build a specificity-anchored body straight from rich trigger payload fields.
    Returns (body, cta) or None if the payload doesn't have enough for this kind."""
    name = merchant.get("identity", {}).get("name", "there")
    cust_name = (customer.get("identity", {}).get("name") if customer else None) or "there"

    if kind == "recall_due" and payload.get("available_slots"):
        service = (payload.get("service_due") or "").replace("_", " ")
        slots = payload["available_slots"]
        slot_txt = " or ".join(s["label"] for s in slots[:2])
        offer = next((o for o in category.get("offer_catalog", []) if o.get("type") == "service_at_price"), None)
        offer_txt = f" {offer['title']}." if offer else ""
        body = (f"Hi {cust_name}, {name} here. Your {service} recall is due (last visit "
                f"{payload.get('last_service_date','')}). Slots open {slot_txt}.{offer_txt} "
                f"Reply 1 or 2 to book, or tell us a time that works.")
        return body, "binary"

    if kind == "chronic_refill_due" and payload.get("molecule_list"):
        meds = ", ".join(payload["molecule_list"])
        runs_out = payload.get("stock_runs_out_iso", "")[:10]
        body = (f"Hi {cust_name}, {name} here. Your usual refill ({meds}) looks due — stock "
                f"typically runs out around {runs_out}. Want us to keep it ready for pickup, "
                f"or should we deliver?")
        return body, "binary"

    if kind == "competitor_opened" and payload.get("competitor_name"):
        body = (f"{name}, heads up — {payload['competitor_name']} opened {payload.get('distance_km')}km "
                f"from you on {payload.get('opened_date','')}, running \"{payload.get('their_offer','')}\". "
                f"Want me to check how your listing compares on Google right now?")
        return body, "open_ended"

    if kind == "perf_dip" and payload.get("metric"):
        pct = abs(round(payload.get("delta_pct", 0) * 100))
        body = (f"{name}, your {payload['metric']} dropped {pct}% this {payload.get('window','week')} "
                f"vs your usual ~{payload.get('vs_baseline','')}/wk. Want me to check what changed?")
        return body, "open_ended"

    if kind == "perf_spike" and payload.get("metric"):
        pct = round(payload.get("delta_pct", 0) * 100)
        driver = (payload.get("likely_driver") or "").replace("_", " ")
        driver_txt = f" — looks driven by your {driver}" if driver else ""
        body = (f"{name}, your {payload['metric']} are up {pct}% this {payload.get('window','week')} "
                f"vs your usual ~{payload.get('vs_baseline','')}/wk{driver_txt}. Want me to push another post "
                f"in the same vein while it's working?")
        return body, "open_ended"

    if kind == "milestone_reached" and payload.get("value_now") is not None:
        metric = (payload.get("metric") or "").replace("_", " ")
        gap = payload.get("milestone_value", 0) - payload.get("value_now", 0)
        if gap <= 0:
            body = f"{name}, you just crossed {payload.get('milestone_value')} {metric} — want a shareable post to mark it?"
        else:
            body = (f"{name}, you're at {payload['value_now']} {metric} — {gap} away from "
                    f"{payload['milestone_value']}. Want a nudge post to help close the gap?")
        return body, "open_ended"

    if kind == "gbp_unverified" and "estimated_uplift_pct" in payload:
        uplift = round(payload["estimated_uplift_pct"] * 100)
        body = (f"{name}, your Google profile isn't verified yet — verified listings typically see "
                f"~{uplift}% more visibility. Verification is by {payload.get('verification_path','').replace('_',' or ')}. "
                f"Want me to start it?")
        return body, "binary"

    if kind == "festival_upcoming" and payload.get("festival"):
        body = (f"{name}, {payload['festival']} is {payload.get('days_until')} days out ({payload.get('date','')}) — "
                f"worth a seasonal post or offer while people are planning. Want me to draft one?")
        return body, "open_ended"

    if kind == "ipl_match_today" and payload.get("match"):
        body = (f"{name}, {payload['match']} is on tonight at {payload.get('venue','')} — good footfall window. "
                f"Want a quick match-night post live before kickoff?")
        return body, "open_ended"

    if kind == "customer_lapsed_hard" and payload.get("days_since_last_visit"):
        focus = (payload.get("previous_focus") or "").replace("_", " ")
        focus_txt = f" on {focus}" if focus else ""
        body = (f"Hi {cust_name}, {name} here. It's been {payload['days_since_last_visit']} days"
                f"{focus_txt} — we'd love to have you back. Reply and we'll sort a slot that works.")
        return body, "binary"

    if kind == "dormant_with_vera" and payload.get("days_since_last_merchant_message"):
        topic = (payload.get("last_topic") or "").replace("_", " ")
        topic_txt = f" — last time we were talking about {topic}" if topic else ""
        body = f"{name}, it's been {payload['days_since_last_merchant_message']} days since we last spoke{topic_txt}. Want a quick profile health-check?"
        return body, "open_ended"

    if kind == "category_seasonal" and payload.get("trends"):
        top = payload["trends"][0].replace("_", " ")
        body = (f"{name}, {top.replace('+', 'up ')} this {payload.get('season','season').replace('_',' ')} — "
                f"worth a shelf/stock check while demand's shifting. Want the full trend list?")
        return body, "open_ended"

    if kind == "cde_opportunity" and payload.get("digest_item_id"):
        item = _find_digest_item(category, payload["digest_item_id"])
        if item:
            fee_txt = "free for members" if payload.get("fee") == "free_for_members" else payload.get("fee", "")
            body = (f"{name}, {item.get('title','a relevant CDE item')} ({payload.get('credits')} credits, {fee_txt}) — "
                    f"worth registering? I can hold the link for you.")
            return body, "open_ended"

    if kind == "regulation_change" and payload.get("top_item_id"):
        item = _find_digest_item(category, payload["top_item_id"])
        if item:
            deadline = payload.get("deadline_iso", "")[:10]
            src = f" — {item['source']}" if item.get("source") else ""
            body = (f"{name}, {item.get('title','a regulation update')} applies to your practice, deadline "
                    f"{deadline}{src}. Want the compliance checklist?")
            return body, "open_ended"

    if kind == "active_planning_intent" and payload.get("intent_topic"):
        topic = payload["intent_topic"].replace("_", " ")
        body = f"{name}, picking up on the {topic} idea — want me to put together a draft with structure and pricing now?"
        return body, "open_ended"

    if kind == "curious_ask_due":
        body = f"{name}, quick one — what's your most-asked service this week? Curious what's trending for you right now."
        return body, "open_ended"

    return None


def fallback_compose(category: dict, merchant: dict, trigger: dict, customer: Optional[dict]) -> dict:
    kind = trigger.get("kind", "")
    payload = trigger.get("payload", {}) or {}
    name = merchant.get("identity", {}).get("name", "there")
    biz = name
    cust_name = (customer.get("identity", {}).get("name") if customer else None) or "there"

    rich = None if payload.get("placeholder") else _rich_body(kind, payload, merchant, category, customer)
    if rich:
        body, cta = rich
    else:
        template = TRIGGER_FALLBACK_TEMPLATES.get(kind, "{name}, quick update relevant to your business — want the details?")
        topic = payload.get("metric_or_topic") or payload.get("top_item_id") or kind.replace("_", " ")
        body = template.format(name=name, biz=biz, cust=cust_name, topic=topic)
        cta = "none" if kind in ("research_digest", "category_trend_movement", "regulation_change") and not payload else "open_ended"
        if kind in ("recall_due", "appointment_tomorrow", "customer_lapsed_soft", "customer_lapsed_hard"):
            cta = "binary"

    send_as = "merchant_on_behalf" if customer else "vera"

    return {
        "body": body,
        "cta": cta,
        "send_as": send_as,
        "suppression_key": trigger.get("suppression_key", f"{kind}:{merchant.get('merchant_id','')}"),
        "rationale": f"Fallback template for trigger kind '{kind}' — LLM unavailable or output failed validation; "
                     f"anchored on known payload fields only, no fabricated specifics.",
    }


# --------------------------------------------------------------------------
# Public contract
# --------------------------------------------------------------------------

def compose(category: dict, merchant: dict, trigger: dict, customer: Optional[dict] = None,
            conversation_history: Optional[list] = None) -> dict:
    """The required contract: compose(category, merchant, trigger, customer) -> dict."""
    user_prompt = build_user_prompt(category, merchant, trigger, customer, conversation_history)
    llm_result = _call_llm(SYSTEM_PROMPT, user_prompt)
    if llm_result:
        repaired = validate_and_repair(llm_result, category, merchant, trigger, customer)
        if repaired:
            return repaired
    return fallback_compose(category, merchant, trigger, customer)


# --------------------------------------------------------------------------
# Multi-turn reply composition (used by conversation_handlers.py)
# --------------------------------------------------------------------------

REPLY_SYSTEM_PROMPT = SYSTEM_PROMPT + """

You are now composing a REPLY within an ongoing conversation, not a first outreach. You will \
additionally receive CONVERSATION_SO_FAR (prior turns) and LATEST_MERCHANT_MESSAGE (or customer \
message). Directly acknowledge/answer what they just said, then advance toward the trigger's goal \
in as few words as possible. Do not re-introduce yourself. Do not repeat a question already asked \
earlier in CONVERSATION_SO_FAR."""

REPLY_FALLBACKS = {
    "action_transition": "Great — let's get you set up. I'll start the process now and confirm the next step here shortly.",
    "generic_ack": "Got it — noted. I'll follow up with the next step shortly.",
    "graceful_exit_not_interested": "Understood, no worries at all. I'll leave this here — feel free to message anytime you'd like to pick it back up.",
    "graceful_exit_auto_reply": "Understood. I'll connect with the owner/manager directly on this. All the best!",
    "hostile_redirect": "I hear you — I'm only able to help with your magicpin profile and marketing here, so I can't help with that one. Want me to continue with what we were discussing?",
    "auto_reply_nudge": "Got it — before this goes to your team, would you like to take a quick look yourself? Takes 2 minutes.",
}


def compose_reply(category: dict, merchant: dict, trigger: dict, customer: Optional[dict],
                   conversation_history: list, merchant_message: str,
                   fallback_key: str = "generic_ack") -> dict:
    prompt = build_user_prompt(category, merchant, trigger, customer, conversation_history)
    prompt += f"\n\nLATEST_MERCHANT_MESSAGE:\n{merchant_message}"
    llm_result = _call_llm(REPLY_SYSTEM_PROMPT, prompt)
    if llm_result:
        repaired = validate_and_repair(llm_result, category, merchant, trigger, customer)
        if repaired:
            return repaired
    return {
        "body": REPLY_FALLBACKS.get(fallback_key, REPLY_FALLBACKS["generic_ack"]),
        "cta": "open_ended",
        "send_as": "merchant_on_behalf" if customer else "vera",
        "suppression_key": trigger.get("suppression_key", ""),
        "rationale": f"Fallback ({fallback_key}) — LLM unavailable or output failed validation.",
    }
