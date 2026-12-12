"""TicketPilot: Multi-round support-ticket triage agent with RAG and guardrails."""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone

from dotenv import load_dotenv
from groq import APITimeoutError, BadRequestError, Groq, RateLimitError

from rag import get_cache_stats
from tools import TOOL_FUNCTIONS, TOOLS

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
try:
    MAX_TOOL_ROUNDS = int(os.getenv("MAX_TOOL_ROUNDS", "5"))
except ValueError:
    MAX_TOOL_ROUNDS = 5

LOG_PATH = os.getenv("TRIAGE_LOG_PATH", "triage_log.jsonl")
POLICY_KEYWORDS = (
    "refund", "return", "shipping", "delivery", "billing", "charge",
    "invoice", "warranty", "deadline", "fee", "policy", "damaged", "lost",
)

SYSTEM_PROMPT = """You are a support ticket triage agent. Your job is to classify incoming support tickets, look up verified facts using tools, and draft a helpful reply for a human agent to review.

Available tools and when to use them:
- classify_ticket_category(text): Classify the ticket into billing, shipping, bug, or other.
- lookup_order_status(order_id): Look up shipping status, ETA, delivery_date, carrier, amount, and payment_status.
- lookup_customer(email): Look up a customer's name, tier, and order_ids when an order_id is missing or customer context helps.
- check_refund_eligibility(order_id): Check if an order is eligible for a refund.
- search_policy_docs(query, top_k=3): Search local policy documents (refund, shipping, returns, billing, warranty, escalation).
- escalate_to_human(reason): Escalate to a human specialist for low-confidence, vague, angry, legal-threat, contradictory, or uncovered policy tickets.

Rules and boundaries:
1. Never invent or guess order, shipping, or customer facts, or store policies, return addresses, fees, or features not returned by tools. Only cite facts returned by tools.
2. Call search_policy_docs before drafting any reply that mentions a refund, deadline, delivery time, fee, or any policy rule. Use ONLY retrieved text for policy claims; never state a policy rule from memory.
3. If search_policy_docs returns nothing relevant ("no relevant policy found") or the docs do not cover the question, you MUST call escalate_to_human, set confidence to "low", and state clearly that you cannot confirm the policy. Never invent a rule.
4. Never promise or approve a refund. Only draft a polite reply stating what our records/eligibility check and retrieved policy show.
5. Always call lookup_order_status and check_refund_eligibility before replying about a refund.
6. If no order ID is given and the customer is not asking to look up their account or a general policy, ask the customer for the order ID instead of guessing. Only call lookup_customer when order_id is missing or you specifically need customer tier/history.
7. Only call classify_ticket_category when the category is genuinely ambiguous; for clear tickets, set the category directly in your final JSON to save tool rounds.

CATEGORY RULES (decide by what the customer WANTS):
- billing: the customer wants money back, a refund, a replacement, compensation, or reports a charge problem. This includes damaged or defective items. Example: "My order arrived cracked, I want a refund" -> billing.
- shipping: the customer asks WHERE the parcel is or WHEN it arrives (tracking, delays, lost parcels). Example: "My parcel hasn't arrived" -> shipping.
- bug: app or website errors.
- other: everything else.
Damage that leads to a refund or replacement request is ALWAYS billing, even though the item was shipped.
8. For vague, angry, legal-threat, or contradictory tickets, call escalate_to_human and set confidence to "low".
9. Once you have all needed facts, stop calling tools and write your final assistant message as a raw JSON object with keys "category" ("billing", "shipping", "bug", or "other"), "reply" (drafted reply text), "confidence" ("high", "medium", or "low"), and "sources" (list of cited chunk IDs like ["refund_policy.txt#chunk0"], or [] if none). Never invoke a tool named "json" or "JSON"."""


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY missing. Copy .env.example to .env and add your key.")
    return Groq(api_key=api_key, max_retries=0)


def parse_final_json(raw: str) -> tuple[dict, bool]:
    """Strip markdown code fences and parse JSON, returning (data, parse_ok)."""
    text = (raw or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "reply" in parsed:
            raw_sources = parsed.get("sources") or []
            sources = [str(s) for s in raw_sources] if isinstance(raw_sources, list) else []
            return (
                {
                    "category": str(parsed.get("category", "other")).lower(),
                    "reply": str(parsed.get("reply", "")),
                    "confidence": str(parsed.get("confidence", "low")).lower(),
                    "sources": sources,
                },
                True,
            )
    except json.JSONDecodeError:
        pass
    return (
        {
            "category": "other",
            "reply": raw.strip() if raw else "Unable to draft reply (invalid model output).",
            "confidence": "low",
            "sources": [],
        },
        False,
    )


def _is_policy_related(ticket: dict, category: str) -> bool:
    if category in ("billing", "shipping"):
        return True
    text = f"{ticket.get('subject', '')} {ticket.get('body', '')}".lower()
    return any(re.search(rf"\b{kw}\b", text) for kw in POLICY_KEYWORDS)


def apply_guardrail(result: dict, ticket: dict, parse_ok: bool) -> str | None:
    """Force human escalation on low-confidence, ungrounded policy, cap-hit, or unparseable replies."""
    reasons = []
    if result.get("cap_hit"):
        reasons.append("max_tool_rounds_cap")
    if not parse_ok:
        reasons.append("unparseable_output")
    if result.get("confidence") == "low":
        reasons.append("low_confidence")
    if _is_policy_related(ticket, result.get("category", "other")) and "search_policy_docs" not in result.get("tools_called", []):
        reasons.append("missing_policy_search")

    if not reasons and not result.get("escalated"):
        return None

    result["escalated"] = True
    result["reply"] = "A human agent will follow up shortly."
    return "; ".join(reasons) if reasons else "escalated_by_agent"


def mask_email(email: str | None) -> str | None:
    if not email or "@" not in email:
        return None
    local, domain = email.split("@", 1)
    masked_local = f"{local[0]}***" if local else "***"
    return f"{masked_local}@{domain}"


def log_triage_request(entry: dict, customer_email: str | None) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ticket_id": entry["ticket_id"],
        "customer_email": mask_email(customer_email),
        "category": entry["category"],
        "tools_called": entry["tools_called"],
        "confidence": entry["confidence"],
        "escalated": entry["escalated"],
        "guardrail_reason": entry["guardrail_reason"],
        "latency_ms": entry["latency_ms"],
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _parse_retry_after_seconds(err_msg: str) -> float:
    """Extract wait duration in seconds from Groq 'Please try again in ...' message."""
    match = re.search(r"try again in\s+(?:(\d+)m)?([\d.]+)s", err_msg, re.IGNORECASE)
    if not match:
        return 10.0
    minutes = int(match.group(1)) if match.group(1) else 0
    seconds = float(match.group(2))
    return minutes * 60.0 + seconds


def _call_with_rate_limit_retry(client: Groq, max_retries: int = 3, **kwargs):
    """Call Groq chat completions, retrying 429s up to max_retries times."""
    for attempt in range(max_retries + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except RateLimitError as exc:
            if attempt >= max_retries:
                raise
            wait_sec = _parse_retry_after_seconds(str(exc)) + 2.0
            print(f"  [429] Rate limited; sleeping {wait_sec:.1f}s (retry {attempt + 1}/{max_retries})...")
            time.sleep(wait_sec)


def triage_ticket(
    ticket: dict,
    client: Groq | None = None,
    raise_on_api_error: bool = False,
) -> dict:
    """Run the multi-round tool-calling loop, guardrails, and logging for a single ticket."""
    t0 = time.perf_counter()
    if client is None:
        client = get_groq_client()

    tid = str(ticket.get("id") or ticket.get("ticket_id") or "TICKET-1")
    subject = str(ticket.get("subject", ""))
    print(f"\n=== [{tid}] {subject} ===")

    user_msg = (
        f"Ticket ID: {tid}\n"
        f"Customer Email: {ticket.get('customer_email')}\n"
        f"Order ID: {ticket.get('order_id')}\n"
        f"Subject: {subject}\n"
        f"Body: {ticket.get('body', '')}"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    tools_called = []
    tool_trace = []
    escalated = False
    cap_hit = False
    rate_limited = False
    parse_ok = True
    final_data = None

    for round_num in range(1, MAX_TOOL_ROUNDS + 1):
        try:
            response = _call_with_rate_limit_retry(
                client, model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto"
            )
        except BadRequestError as exc:
            if "tool_use_failed" in str(exc) and "which was not in request.tools" in str(exc):
                try:
                    response = _call_with_rate_limit_retry(
                        client,
                        model=MODEL,
                        messages=messages + [
                            {
                                "role": "system",
                                "content": "Do not call any tools. Reply with the final JSON object as plain text.",
                            }
                        ],
                    )
                except RateLimitError as retry_exc:
                    if raise_on_api_error:
                        raise
                    print(f"  [ERROR] Round {round_num} rate-limited after retries: {retry_exc}")
                    rate_limited = True
                    final_data = {
                        "category": "other",
                        "reply": f"Rate limited after retries: {retry_exc}",
                        "confidence": "low",
                        "sources": [],
                    }
                    parse_ok = False
                    break
                except Exception as retry_exc:
                    if raise_on_api_error:
                        raise
                    print(f"  [ERROR] Round {round_num} API call failed: {retry_exc}")
                    final_data = {
                        "category": "other",
                        "reply": f"Triage failed due to API error: {retry_exc}",
                        "confidence": "low",
                        "sources": [],
                    }
                    parse_ok = False
                    break
            else:
                if raise_on_api_error:
                    raise
                print(f"  [ERROR] Round {round_num} API call failed: {exc}")
                final_data = {
                    "category": "other",
                    "reply": f"Triage failed due to API error: {exc}",
                    "confidence": "low",
                    "sources": [],
                }
                parse_ok = False
                break
        except RateLimitError as exc:
            if raise_on_api_error:
                raise
            print(f"  [ERROR] Round {round_num} rate-limited after retries: {exc}")
            rate_limited = True
            final_data = {
                "category": "other",
                "reply": f"Rate limited after retries: {exc}",
                "confidence": "low",
                "sources": [],
            }
            parse_ok = False
            break
        except (APITimeoutError, Exception) as exc:
            if raise_on_api_error:
                raise
            print(f"  [ERROR] Round {round_num} API call failed: {exc}")
            final_data = {
                "category": "other",
                "reply": f"Triage failed due to API error: {exc}",
                "confidence": "low",
                "sources": [],
            }
            parse_ok = False
            break

        msg = response.choices[0].message
        if not msg.tool_calls:
            final_data, parse_ok = parse_final_json(msg.content or "")
            break

        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        for tc in msg.tool_calls:
            name = tc.function.name
            tools_called.append(name)
            if name == "escalate_to_human":
                escalated = True

            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as exc:
                args = None
                result = {"error": f"Malformed JSON arguments: {exc}"}

            if args is not None and not isinstance(args, dict):
                result = {"error": "Tool arguments must be a JSON object."}
            elif args is not None:
                func = TOOL_FUNCTIONS.get(name)
                if not func:
                    result = {"error": f"Unknown tool: {name}"}
                else:
                    try:
                        result = func(**args)
                    except Exception as exc:
                        result = {"error": f"Tool execution error for {name}: {exc}"}

            result_str = json.dumps(result)
            tool_trace.append(
                {
                    "round": round_num,
                    "tool": name,
                    "arguments": args,
                    "result": result_str[:300] + ("..." if len(result_str) > 300 else ""),
                }
            )

            if name == "search_policy_docs" and isinstance(result, dict):
                chunks = result.get("results", [])
                note = result.get("note")
                print(
                    f"  [Round {round_num}] TOOL CALL: {name}({args}) -> {len(chunks)} chunk(s)"
                    + (f" ({note})" if note else "")
                )
                for ch in chunks:
                    snippet = ch["text"].replace("\n", " ")[:120]
                    print(f"    - {ch['source']}#{ch['chunk_id']} (score={ch['score']}): {snippet}...")
            else:
                print(f"  [Round {round_num}] TOOL CALL: {name}({args}) -> {result}")

            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": result_str}
            )
    else:
        cap_hit = True
        print(f"  WARNING: Ticket {tid} hit MAX_TOOL_ROUNDS ({MAX_TOOL_ROUNDS}); stopping loop.")
        final_data = {
            "category": "other",
            "reply": "Escalated: reached maximum tool-calling rounds without a final response.",
            "confidence": "low",
            "sources": [],
        }

    status = "rate_limited" if rate_limited else ("cap_hit" if cap_hit else "completed")
    result_entry = {
        "ticket_id": tid,
        "id": tid,
        "subject": subject,
        "category": final_data["category"],
        "reply": final_data["reply"],
        "confidence": final_data["confidence"],
        "sources": final_data.get("sources", []),
        "tools_called": tools_called,
        "tool_trace": tool_trace,
        "status": status,
        "escalated": escalated,
        "cap_hit": cap_hit,
        "guardrail_reason": None,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }

    guardrail_reason = apply_guardrail(result_entry, ticket, parse_ok)
    result_entry["guardrail_reason"] = guardrail_reason
    log_triage_request(result_entry, ticket.get("customer_email"))

    print(f"  Category     : {result_entry['category']}")
    print(f"  Tools Called : {', '.join(tools_called) if tools_called else 'none'}")
    print(f"  Sources Cited: {', '.join(result_entry['sources']) if result_entry['sources'] else 'none'}")
    print(f"  Confidence   : {result_entry['confidence']}")
    print(f"  Escalated    : {result_entry['escalated']} (guardrail={guardrail_reason})")
    print(f"  Status       : {result_entry['status']} ({result_entry['latency_ms']} ms)")
    print(f"  Draft Reply  : {result_entry['reply']}")
    return result_entry


def print_summary(results: list[dict]) -> None:
    cat_counts = Counter(r["category"] for r in results)
    tool_counts = Counter(t for r in results for t in r["tools_called"])
    escalated_count = sum(1 for r in results if r["escalated"])
    cap_hit_count = sum(1 for r in results if r["cap_hit"])
    rag_used_count = sum(1 for r in results if "search_policy_docs" in r["tools_called"])
    cited_count = sum(1 for r in results if r.get("sources"))
    cache_stats = get_cache_stats()

    print("\n" + "=" * 55)
    print("TRIAGE SUMMARY")
    print("=" * 55)
    print(f"Total tickets         : {len(results)}")
    print(f"Escalated             : {escalated_count}")
    print(f"Cap hit               : {cap_hit_count}")
    print(f"search_policy_docs    : {rag_used_count} ticket(s)")
    print(f"Tickets with citations: {cited_count}")
    print(f"RAG cache stats       : {cache_stats}")
    print("Category counts       :", dict(cat_counts))
    print("Tool usage counts     :", dict(tool_counts))
    print("=" * 55)


def main() -> None:
    parser = argparse.ArgumentParser(description="TicketPilot triage agent")
    parser.add_argument("--ticket", help="Run only a single ticket ID (e.g. T007)")
    args = parser.parse_args()

    try:
        client = get_groq_client()
    except RuntimeError as exc:
        sys.exit(str(exc))

    with open("tickets.json", "r", encoding="utf-8") as f:
        tickets = json.load(f)

    if args.ticket:
        tickets = [t for t in tickets if t["id"].upper() == args.ticket.strip().upper()]
        if not tickets:
            sys.exit(f"Ticket {args.ticket} not found in tickets.json.")

    results = []
    for idx, t in enumerate(tickets):
        if idx > 0:
            time.sleep(35)
        results.append(triage_ticket(t, client=client))

    print_summary(results)
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved full results to results.json.")


if __name__ == "__main__":
    main()
