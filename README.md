# TicketPilot - Week 1: First Tool-Calling LLM Call

A minimal script where an LLM (via Groq's free tier) decides to call a Python function
(`lookup_order_status`) instead of replying with plain text. Stretch goal included:
`lookup_customer`, so the model can chain two tools in one conversation.

## What is a tool call?
A tool call is the model saying "run this function with these arguments" instead of answering.
The model never runs code itself. Flow:
1. You send the user message plus tool schemas (name, description, parameters).
2. The model replies with a `tool_calls` entry (function name + JSON arguments).
3. Your code runs the real Python function.
4. You send the result back as a `tool` message.
5. The model writes the final answer grounded in that result.

## Run it
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                               # then add your GROQ_API_KEY
python main.py                                     # runs 3 demo questions
python main.py "Status of order A124?"             # or ask your own
```

## Demo output
The script prints each step: `TOOL CALL` -> `TOOL RESULT` -> `FINAL ANSWER`.

## Sample output
```text
=== USER: What's the status of order A123?
--- TOOL CALL: lookup_order_status({'order_id': 'A123'})
--- TOOL RESULT: {'found': True, 'order_id': 'A123', 'status': 'shipped', 'eta': '2026-12-09', 'carrier': 'BlueDart', 'customer_email': 'asha@example.com'}
=== FINAL ANSWER: Your order **A123** has been shipped. It’s on its way with **BlueDart** and is expected to arrive on **December 9, 2026**. Let me know if there’s anything else you need!

=== USER: What's the status of order Z999?
--- TOOL CALL: lookup_order_status({'order_id': 'Z999'})
--- TOOL RESULT: {'found': False, 'error': 'Order Z999 not found'}
=== FINAL ANSWER: I’m sorry, but I couldn’t find any information for order **Z999**. If you have a different order number or need help with something else, just let me know!

=== USER: Who is asha@example.com and what's the status of her latest order?
--- TOOL CALL: lookup_customer({'email': 'asha@example.com'})
--- TOOL RESULT: {'found': True, 'email': 'asha@example.com', 'name': 'Asha K', 'tier': 'gold', 'order_ids': ['A123', 'A125']}
--- TOOL CALL: lookup_order_status({'order_id': 'A125'})
--- TOOL RESULT: {'found': True, 'order_id': 'A125', 'status': 'delivered', 'eta': '2026-12-01', 'carrier': 'Delhivery', 'customer_email': 'asha@example.com'}
=== FINAL ANSWER: Asha K (gold‑tier customer) placed two recent orders: **A123** and **A125**.  
The most recent one, **order A125**, has already been **delivered** (it arrived on 2026‑12‑01 via Delhivery).
```

## Troubleshooting
- **Missing API key (`GROQ_API_KEY missing`)**: Copy `_.env.example` (or `.env.example`) to `.env` and set `GROQ_API_KEY` to your Groq key, or export `GROQ_API_KEY` in your shell.
- **Model deprecated / not found (`model_not_found`)**: Check available tool-calling models at [console.groq.com/docs/models](https://console.groq.com/docs/models) and set `GROQ_MODEL` in `.env` (for example, `GROQ_MODEL=openai/gpt-oss-120b`).

## Security
`.env` is git-ignored. Never commit your API key.
