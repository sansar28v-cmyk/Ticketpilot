"""Tools and JSON schemas for the TicketPilot Week 2 triage agent."""
import re
from datetime import date

from data import CUSTOMERS, ORDERS, REFERENCE_DATE
from rag import search_policy_docs


def lookup_order_status(order_id: str) -> dict:
    key = order_id.strip().upper()
    order = ORDERS.get(key)
    if not order:
        return {"found": False, "error": f"Order {order_id} not found"}
    return {"found": True, "order_id": key, **order}


def lookup_customer(email: str) -> dict:
    key = email.strip().lower()
    customer = CUSTOMERS.get(key)
    if not customer:
        return {"found": False, "error": f"Customer {email} not found"}
    return {"found": True, "email": key, **customer}


def classify_ticket_category(text: str) -> dict:
    lower = text.lower()
    rules = [
        ("bug", ["bug", "crash", "error", "freeze", "blank screen", "app", "500"]),
        ("billing", ["refund", "charge", "charged", "billing", "invoice", "payment", "double"]),
        ("shipping", ["shipping", "shipped", "delivery", "delivered", "package", "tracking", "late", "arrived"]),
    ]
    for category, keywords in rules:
        if any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in keywords):
            return {"category": category}
    return {"category": "other"}


def check_refund_eligibility(order_id: str) -> dict:
    key = order_id.strip().upper()
    order = ORDERS.get(key)
    if not order:
        return {"eligible": False, "reason": f"Order {order_id} not found."}

    status = order["status"]
    payment_status = order.get("payment_status")

    if status == "delivered":
        delivery_str = order.get("delivery_date")
        if not delivery_str:
            return {"eligible": False, "reason": f"Order {key} is delivered but missing delivery_date."}
        days_since = (REFERENCE_DATE - date.fromisoformat(delivery_str)).days
        if days_since <= 30:
            return {
                "eligible": True,
                "reason": f"Order {key} was delivered on {delivery_str} ({days_since} days ago, within 30-day window).",
            }
        return {
            "eligible": False,
            "reason": f"Order {key} was delivered on {delivery_str} ({days_since} days ago, outside 30-day window).",
        }

    if status == "cancelled":
        if payment_status == "paid":
            return {"eligible": True, "reason": f"Order {key} is cancelled and payment_status is paid."}
        return {
            "eligible": False,
            "reason": f"Order {key} is cancelled with payment_status '{payment_status}' (not paid).",
        }

    if status == "returned":
        return {
            "eligible": False,
            "reason": f"Order {key} is already returned (payment_status: {payment_status}).",
        }

    return {
        "eligible": False,
        "reason": f"Order {key} is not yet delivered (current status: {status}).",
    }


def escalate_to_human(reason: str) -> dict:
    print(f"    [ESCALATION LOG] Escalated to human agent: {reason}")
    return {"escalated": True, "reason": reason}


TOOL_FUNCTIONS = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
    "search_policy_docs": search_policy_docs,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Look up an order's shipping status, ETA, delivery_date, carrier, amount, and payment_status by order ID (e.g. 'A123').",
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
            "description": "Look up a customer's name, tier, and list of order IDs by email address. Use when no order ID is provided or customer context is needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email": {"type": "string", "description": "Customer email address"}
                },
                "required": ["email"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "classify_ticket_category",
            "description": "Classify ticket text into one of: billing, shipping, bug, other using keyword rules.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Combined ticket subject and body text"}
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_eligibility",
            "description": "Check whether an order is eligible for a refund based on delivery date (within 30 days of reference date) or cancelled+paid status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "The order ID, e.g. 'A125'"}
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Escalate a ticket to a human support specialist. Use for low-confidence, vague, angry, legal-threat, or contradictory tickets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Brief explanation of why human escalation is needed"}
                },
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_policy_docs",
            "description": "Search TicketPilot's local policy documents (refund, shipping, returns, billing, warranty, escalation) by semantic similarity. Always call this before stating any policy rule, deadline, delivery estimate, or fee.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language search query describing the policy question"},
                    "top_k": {"type": "integer", "description": "Maximum number of policy chunks to return (default 3)", "default": 3},
                },
                "required": ["query"],
            },
        },
    },
]
