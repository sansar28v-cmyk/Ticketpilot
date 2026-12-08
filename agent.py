"""TicketPilot Week 2: Multi-round support-ticket triage agent."""
import argparse
import json
import os
import re
import sys
from collections import Counter

from dotenv import load_dotenv
from groq import BadRequestError, Groq

from tools import TOOL_FUNCTIONS, TOOLS

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
try:
    MAX_TOOL_ROUNDS = int(os.getenv("MAX_TOOL_ROUNDS", "5"))
except ValueError:
    MAX_TOOL_ROUNDS = 5

SYSTEM_PROMPT = """You are a support ticket triage agent. Your job is to classify incoming support tickets, look up verified facts using tools, and draft a helpful reply for a human agent to review.

Available tools and when to use them:
- classify_ticket_category(text): Classify the ticket into billing, shipping, bug, or other.
- lookup_order_status(order_id): Look up shipping status, ETA, delivery_date, carrier, amount, and payment_status.
- lookup_customer(email): Look up a customer's name, tier, and order_ids when an order_id is missing or customer context helps.
- check_refund_eligibility(order_id): Check if an order is eligible for a refund.
- escalate_to_human(reason): Escalate to a human specialist for low-confidence, vague, angry, legal-threat, or contradictory tickets.

Rules and boundaries:
1. Never invent or guess order, shipping, or customer facts, or store policies, return addresses, fees, or features (such as gift wrapping) not returned by tools. Only cite facts returned by tools. If a general policy/feature question cannot be verified with tools, state that clearly and call escalate_to_human.
2. Never promise or approve a refund. Only draft a polite reply stating what our records/eligibility check show.
3. Always call lookup_order_status and check_refund_eligibility before replying about a refund.
4. If no order ID is given and the customer is not asking to look up their account, ask the customer for the order ID instead of guessing.
5. For vague, angry, legal-threat, or contradictory tickets, call escalate_to_human and set confidence to "low".
6. Once you have all needed facts, stop calling tools and write your final assistant message as a raw object with keys "category" ("billing", "shipping", "bug", or "other"), "reply" (drafted reply text), and "confidence" ("high", "medium", or "low"). Never invoke a tool named "json" or "JSON"."""


def parse_final_json(raw: str) -> dict:
    """Strip markdown code fences and parse JSON, falling back gracefully."""
    text = (raw or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return {
                "category": str(parsed.get("category", "other")).lower(),
                "reply": str(parsed.get("reply", "")),
                "confidence": str(parsed.get("confidence", "low")).lower(),
            }
    except json.JSONDecodeError:
        pass
    return {
        "category": "other",
        "reply": raw.strip() if raw else "Unable to draft reply (invalid model output).",
        "confidence": "low",
    }


def triage_ticket(client: Groq, ticket: dict) -> dict:
    """Run the multi-round tool-calling loop for a single ticket."""
    tid = ticket["id"]
    subject = ticket["subject"]
    print(f"\n=== [{tid}] {subject} ===")

    user_msg = (
        f"Ticket ID: {tid}\n"
        f"Customer Email: {ticket.get('customer_email')}\n"
        f"Order ID: {ticket.get('order_id')}\n"
        f"Subject: {subject}\n"
        f"Body: {ticket['body']}"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    tools_called = []
    escalated = False
    cap_hit = False
    final_data = None

    for round_num in range(1, MAX_TOOL_ROUNDS + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto"
            )
        except BadRequestError as exc:
            if "tool_use_failed" in str(exc) and "which was not in request.tools" in str(exc):
                try:
                    response = client.chat.completions.create(
                        model=MODEL,
                        messages=messages + [
                            {
                                "role": "system",
                                "content": "Do not call any tools. Reply with the final JSON object as plain text.",
                            }
                        ],
                    )
                except Exception as retry_exc:
                    print(f"  [ERROR] Round {round_num} API call failed: {retry_exc}")
                    final_data = {
                        "category": "other",
                        "reply": f"Triage failed due to API error: {retry_exc}",
                        "confidence": "low",
                    }
                    break
            else:
                print(f"  [ERROR] Round {round_num} API call failed: {exc}")
                final_data = {
                    "category": "other",
                    "reply": f"Triage failed due to API error: {exc}",
                    "confidence": "low",
                }
                break
        except Exception as exc:
            print(f"  [ERROR] Round {round_num} API call failed: {exc}")
            final_data = {
                "category": "other",
                "reply": f"Triage failed due to API error: {exc}",
                "confidence": "low",
            }
            break

        msg = response.choices[0].message
        if not msg.tool_calls:
            final_data = parse_final_json(msg.content or "")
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
                    except TypeError as exc:
                        result = {"error": f"Invalid arguments for {name}: {exc}"}

            print(f"  [Round {round_num}] TOOL CALL: {name}({args}) -> {result}")
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)}
            )
    else:
        cap_hit = True
        print(f"  WARNING: Ticket {tid} hit MAX_TOOL_ROUNDS ({MAX_TOOL_ROUNDS}); stopping loop.")
        final_data = {
            "category": "other",
            "reply": "Escalated: reached maximum tool-calling rounds without a final response.",
            "confidence": "low",
        }

    result_entry = {
        "id": tid,
        "subject": subject,
        "category": final_data["category"],
        "tools_called": tools_called,
        "confidence": final_data["confidence"],
        "reply": final_data["reply"],
        "escalated": escalated,
        "cap_hit": cap_hit,
        "status": "cap_hit" if cap_hit else "completed",
    }

    print(f"  Category    : {result_entry['category']}")
    print(f"  Tools Called: {', '.join(tools_called) if tools_called else 'none'}")
    print(f"  Confidence  : {result_entry['confidence']}")
    print(f"  Status      : {result_entry['status']}")
    print(f"  Draft Reply : {result_entry['reply']}")
    return result_entry


def print_summary(results: list[dict]) -> None:
    cat_counts = Counter(r["category"] for r in results)
    tool_counts = Counter(t for r in results for t in r["tools_called"])
    escalated_count = sum(1 for r in results if r["escalated"])
    cap_hit_count = sum(1 for r in results if r["cap_hit"])

    print("\n" + "=" * 50)
    print("TRIAGE SUMMARY")
    print("=" * 50)
    print(f"Total tickets    : {len(results)}")
    print(f"Escalated        : {escalated_count}")
    print(f"Cap hit          : {cap_hit_count}")
    print("Category counts  :", dict(cat_counts))
    print("Tool usage counts:", dict(tool_counts))
    print("=" * 50)


def main() -> None:
    parser = argparse.ArgumentParser(description="TicketPilot Week 2 triage agent")
    parser.add_argument("--ticket", help="Run only a single ticket ID (e.g. T007)")
    args = parser.parse_args()

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        sys.exit("GROQ_API_KEY missing. Copy .env.example to .env and add your key.")

    with open("tickets.json", "r", encoding="utf-8") as f:
        tickets = json.load(f)

    if args.ticket:
        tickets = [t for t in tickets if t["id"].upper() == args.ticket.strip().upper()]
        if not tickets:
            sys.exit(f"Ticket {args.ticket} not found in tickets.json.")

    client = Groq(api_key=api_key)
    results = [triage_ticket(client, t) for t in tickets]

    print_summary(results)
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved full results to results.json.")


if __name__ == "__main__":
    main()
