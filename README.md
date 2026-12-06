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

## Security
`.env` is git-ignored. Never commit your API key.
