"""TicketPilot - Week 1: first tool-calling LLM request (Groq)."""
import json
import os
import sys

from dotenv import load_dotenv
from groq import Groq

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    sys.exit("GROQ_API_KEY missing. Copy .env.example to .env and add your key.")

client = Groq(api_key=api_key)
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# ---------- Fake data ----------
ORDERS = {
    "A123": {"status": "shipped", "eta": "2026-12-09", "carrier": "BlueDart", "customer_email": "asha@example.com"},
    "A124": {"status": "processing", "eta": "2026-12-12", "carrier": None, "customer_email": "ravi@example.com"},
    "A125": {"status": "delivered", "eta": "2026-12-01", "carrier": "Delhivery", "customer_email": "asha@example.com"},
    "A126": {"status": "cancelled", "eta": None, "carrier": None, "customer_email": "meena@example.com"},
    "A127": {"status": "out_for_delivery", "eta": "2026-12-06", "carrier": "DTDC", "customer_email": "john@example.com"},
    "A128": {"status": "returned", "eta": None, "carrier": "Ecom Express", "customer_email": "ravi@example.com"},
}

CUSTOMERS = {
    "asha@example.com": {"name": "Asha K", "tier": "gold", "order_ids": ["A123", "A125"]},
    "ravi@example.com": {"name": "Ravi S", "tier": "silver", "order_ids": ["A124", "A128"]},
    "meena@example.com": {"name": "Meena P", "tier": "standard", "order_ids": ["A126"]},
    "john@example.com": {"name": "John D", "tier": "standard", "order_ids": ["A127"]},
}


# ---------- Real tool functions ----------
def lookup_order_status(order_id: str) -> dict:
    order = ORDERS.get(order_id.strip().upper())
    if not order:
        return {"found": False, "error": f"Order {order_id} not found"}
    return {"found": True, "order_id": order_id.strip().upper(), **order}


def lookup_customer(email: str) -> dict:  # stretch goal
    customer = CUSTOMERS.get(email.strip().lower())
    if not customer:
        return {"found": False, "error": f"Customer {email} not found"}
    return {"found": True, "email": email.strip().lower(), **customer}


TOOL_FUNCTIONS = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
}

# ---------- Tool schemas ----------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Look up the current shipping status of an order by its ID (e.g. 'A123').",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "The order ID, e.g. 'A123'"}
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_customer",
            "description": "Look up a customer's name, tier and order IDs by their email address.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email": {"type": "string", "description": "Customer email address"}
                },
                "required": ["email"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are a support assistant. Use the tools to look up facts. "
    "Never guess order or customer details. If a tool says not found, tell the user honestly."
)


def ask(question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    print(f"\n=== USER: {question}")

    for _ in range(5):  # loop allows chained tool calls
        try:
            response = client.chat.completions.create(
                model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto"
            )
        except Exception as e:
            err = f"API error: {e}"
            print(f"=== ERROR: {err}")
            return err

        msg = response.choices[0].message

        if not msg.tool_calls:
            print(f"=== FINAL ANSWER: {msg.content}")
            return msg.content

        # Keep the assistant's tool-call message in history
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
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as e:
                args = None
                result = {"error": f"Malformed tool arguments: {e}"}

            if args is not None and not isinstance(args, dict):
                result = {"error": "Tool arguments must be a JSON object."}
            elif args is not None:
                print(f"--- TOOL CALL: {tc.function.name}({args})")
                func = TOOL_FUNCTIONS.get(tc.function.name)
                try:
                    result = func(**args) if func else {"error": f"Unknown tool {tc.function.name}"}
                except TypeError as e:
                    result = {"error": f"Invalid arguments for {tc.function.name}: {e}"}

            print(f"--- TOOL RESULT: {result}")
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)}
            )

    return "Stopped: too many tool-call rounds."


if __name__ == "__main__":
    questions = [
        "What's the status of order A123?",                                   # known
        "What's the status of order Z999?",                                   # unknown
        "Who is asha@example.com and what's the status of her latest order?", # chained (stretch)
    ]
    if len(sys.argv) > 1:
        questions = [" ".join(sys.argv[1:])]
    for q in questions:
        ask(q)
