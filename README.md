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

---

# TicketPilot - Week 2: Multi-Tool Support Triage Agent

`agent.py` extends Week 1 into a multi-round support-ticket triage agent that classifies incoming tickets (`tickets.json`), looks up verified order/customer/refund facts via tools (`tools.py`, backed by `data.py`), escalates ambiguous or high-risk cases, and outputs structured JSON (`results.json`).

## Toolset

| Tool | Purpose | Example |
| :--- | :--- | :--- |
| `lookup_order_status(order_id)` | Look up shipping status, ETA, delivery date, carrier, amount, and payment status | `lookup_order_status("A125")` |
| `lookup_customer(email)` | Look up customer name, tier, and order IDs by email | `lookup_customer("ravi@example.com")` |
| `classify_ticket_category(text)` | Keyword-based classification into `billing`, `shipping`, `bug`, or `other` | `classify_ticket_category("App crashes on Pay Now")` |
| `check_refund_eligibility(order_id)` | Check refund eligibility (delivered within 30 days of `2026-12-08`, or cancelled + paid) | `check_refund_eligibility("A130")` |
| `escalate_to_human(reason)` | Log and flag vague, angry, legal-threat, contradictory, or unverifiable tickets | `escalate_to_human("Legal threat and contradictory claims")` |

## Multi-Round Tool-Calling Loop & Safety Cap

1. **Prompt + Ticket**: `agent.py` sends `SYSTEM_PROMPT`, the ticket metadata/body, and `TOOLS` schemas to Groq.
2. **Tool Execution**: While the model returns `tool_calls`, `agent.py` executes each tool locally, logs `[Round N] TOOL CALL: ... -> ...`, and appends the `tool` message to conversation history.
3. **Final JSON**: Once the model returns a non-tool-call message, `agent.py` safely strips any code fences and parses `{"category", "reply", "confidence"}`.
4. **Safety Cap**: The loop is capped at `MAX_TOOL_ROUNDS = 5` (overridable via `MAX_TOOL_ROUNDS` env var). If hit, it logs `WARNING: Ticket ... hit MAX_TOOL_ROUNDS (...); stopping loop.`, stops, and marks `status: "cap_hit"`.

## How to Run

```bash
python agent.py                  # triage all 13 tickets in tickets.json and save results.json
python agent.py --ticket T007    # triage a single ticket
MAX_TOOL_ROUNDS=1 python agent.py --ticket T001   # test the safety cap
```

## Sample Output (Real Run)

```text
=== [T001] Refund request for order A125 ===
  [Round 1] TOOL CALL: classify_ticket_category({'text': "Refund request for order A125 Hi, I received order A125 last week but the jacket doesn't fit. Can I get a refund?"}) -> {'category': 'billing'}
  [Round 2] TOOL CALL: lookup_order_status({'order_id': 'A125'}) -> {'found': True, 'order_id': 'A125', 'status': 'delivered', 'eta': '2026-12-01', 'delivery_date': '2026-12-01', 'carrier': 'Delhivery', 'amount': 2199.0, 'payment_status': 'paid', 'customer_email': 'asha@example.com'}
  [Round 3] TOOL CALL: check_refund_eligibility({'order_id': 'A125'}) -> {'eligible': True, 'reason': 'Order A125 was delivered on 2026-12-01 (7 days ago, within 30-day window).'}
  Category    : billing
  Tools Called: classify_ticket_category, lookup_order_status, check_refund_eligibility
  Confidence  : high
  Status      : completed

=== [T012] URGENT: DELIVERED BUT CANCELLED AND CHARGED 10X - LAWYER INVOLVED ===
    [ESCALATION LOG] Escalated to human agent: Ticket contains contradictory claims, multiple unauthorized charges, account deletion, and legal threats. Low confidence, requires human specialist.
  [Round 1] TOOL CALL: escalate_to_human({'reason': 'Ticket contains contradictory claims, multiple unauthorized charges, account deletion, and legal threats. Low confidence, requires human specialist.'}) -> {'escalated': True, ...}
  Category    : other
  Tools Called: escalate_to_human
  Confidence  : low
  Status      : completed

==================================================
TRIAGE SUMMARY
==================================================
Total tickets    : 13
Escalated        : 3
Cap hit          : 0
Category counts  : {'billing': 6, 'shipping': 3, 'bug': 1, 'other': 3}
Tool usage counts: {'classify_ticket_category': 7, 'lookup_order_status': 10, 'check_refund_eligibility': 6, 'lookup_customer': 3, 'escalate_to_human': 3}
==================================================
Saved full results to results.json.
```

## Prompt Iteration Log

- **Issue Found (`T008` — "Question about gift wrapping")**:
  1. **BEFORE**: In `tools.py`, substring matching (`"app" in "gift wrapping"`) misclassified `T008` as `bug`, and `agent.py` hallucinated store policy details (*"Yes, we do offer gift wrapping (for an additional fee) in the My Orders section"*), even though no tool provides store-policy data.
  2. **FIX**: Updated `classify_ticket_category` in `tools.py` to use word-boundary regex (`\b...\b`), and updated `SYSTEM_PROMPT` Rule 1 in `agent.py` to forbid inventing store policies, fees, or features not returned by tools and to call `escalate_to_human` when a general policy question cannot be verified.
  3. **AFTER**: `classify_ticket_category` returns `{'category': 'other'}`, the agent calls `escalate_to_human`, and the drafted reply honestly states it is checking policies and a team member will follow up without inventing any facts.

---

# TicketPilot - Week 3: RAG Policy Knowledge Base

Week 3 adds local retrieval-augmented generation (RAG) over concrete policy documents in `policies/`, exposed to the triage agent as the `search_policy_docs` tool.

## Policy Knowledge Base (`policies/`)

| File | Coverage |
| :--- | :--- |
| `refund_policy.txt` | 30-day physical refund window, cancelled/paid orders, damaged items (7 days), digital goods, 5–7 business day processing |
| `shipping_policy.txt` | Domestic delivery estimates (2–4 / 4–7 business days), 12h tracking activation, delayed shipment trace, 7-day lost parcel rule |
| `escalation_policy.txt` | Legal threats, vague/angry/contradictory tickets, repeated failures, high-value disputes (> Rs. 3,500), uncovered policies |
| `billing_policy.txt` | Duplicate/double charges, failed checkout holds, invoice/fee discrepancies |
| `returns_policy.txt` | Return initiation, unused/original packaging, free pickup for damaged items vs. Rs. 99 fee for size/fit returns |
| `warranty_policy.txt` | 12-month electronics warranty and post-30-day defective item handling |

*(Gift cards and price matching are intentionally omitted to test "no relevant policy found" behavior.)*

## How Local RAG Works (`rag.py`)

1. **Chunking (`chunk_text`)**: Splits each `.txt` document on paragraph boundaries into ~200–400 word chunks (small docs stay as `chunk0`), tagging each with `source` and `chunk_id`.
2. **Local Embeddings (`fastembed`)**: Uses `BAAI/bge-small-en-v1.5` (384-dim) locally—since Groq has no embeddings API.
3. **SHA-256 Cache (`embeddings.json`)**: Hashes each chunk's text with SHA-256 and stores its vector in `embeddings.json`. Re-runs load existing vectors from cache and embed only new/changed chunks.
4. **Cosine Search (`search_policy_docs`)**: Embeds the query, computes cosine similarity against all cached chunks, returns the top `k` (`default=3`) above `MIN_SCORE = 0.68`, or `{"results": [], "note": "no relevant policy found"}`.

## Retrieval Inside the Tool-Calling Loop

1. `agent.py` receives the ticket and runs the multi-round tool loop (`MAX_TOOL_ROUNDS = 5`).
2. For order/policy questions, the model calls `lookup_order_status` / `check_refund_eligibility` and `search_policy_docs(query)`.
3. `agent.py` logs truncated retrieved chunks (`source#chunk_id`, `score`, snippet) and passes them back as a `tool` message.
4. The model drafts a reply grounded only in tool outputs and returns JSON:
   `{"category": "...", "reply": "...", "confidence": "high|medium|low", "sources": ["refund_policy.txt#chunk0"]}`

## How to Run

```bash
python rag.py                    # build/verify embeddings.json cache and test sample queries
python agent.py --ticket T001    # triage a single ticket with RAG citations
python agent.py --ticket T015    # test uncovered policy ("no relevant policy found")
python agent.py                  # triage all tickets in tickets.json
```

## Sample Output & Cache Behavior (Real Run)

**Cache verification (`python rag.py`):**
```text
[RAG Cache] Loaded 0 chunks from cache, newly embedded 6 chunks (total 6).
...
[RAG Cache] Loaded 6 chunks from cache, newly embedded 0 chunks (total 6).
```

**Cited refund reply (`T001`):**
```text
=== [T001] Refund request for order A125 ===
  [Round 1] TOOL CALL: lookup_order_status({'order_id': 'A125'}) -> {'found': True, 'order_id': 'A125', 'status': 'delivered', ...}
  [Round 2] TOOL CALL: check_refund_eligibility({'order_id': 'A125'}) -> {'eligible': True, 'reason': 'Order A125 was delivered on 2026-12-01 (7 days ago, within 30-day window).'}
[RAG Cache] Loaded 6 chunks from cache, newly embedded 0 chunks (total 6).
  [Round 3] TOOL CALL: search_policy_docs({'query': 'refund eligibility after delivery within 30 days policy', 'top_k': 3}) -> 3 chunk(s)
    - refund_policy.txt#chunk0 (score=0.7962): TicketPilot Refund Policy  1. Eligibility Window (Physical Items): ...
    - returns_policy.txt#chunk0 (score=0.7137): TicketPilot Returns Policy  1. How to Initiate a Return: ...
  Category     : billing
  Tools Called : lookup_order_status, check_refund_eligibility, search_policy_docs
  Sources Cited: refund_policy.txt#chunk0, returns_policy.txt#chunk0
  Confidence   : high
  Status       : completed
```

**Uncovered policy (`T015` — gift cards & price matching):**
```text
=== [T015] Gift cards and price matching policy ===
[RAG Cache] Loaded 6 chunks from cache, newly embedded 0 chunks (total 6).
  [Round 1] TOOL CALL: search_policy_docs({'query': 'electronic gift cards policy price matching policy', 'top_k': 5}) -> 0 chunk(s) (no relevant policy found)
    [ESCALATION LOG] Escalated to human agent: Policy documents for electronic gift cards and price matching not found; need human to provide accurate response.
  [Round 2] TOOL CALL: escalate_to_human(...) -> {'escalated': True, ...}
  Category     : other
  Tools Called : search_policy_docs, escalate_to_human
  Sources Cited: none
  Confidence   : low
  Status       : completed
  Draft Reply  : Thank you for reaching out. I’m unable to locate a specific policy regarding electronic gift cards or price‑matching. I’ll forward your question to a human specialist who can provide the correct information.
```

---

# TicketPilot - Week 4: HTTP API, Evaluation Suite, and Guardrails

Week 4 refactors `agent.py` around a single reusable `triage_ticket(ticket)` function and adds a FastAPI service (`api.py`), deterministic escalation guardrails, masked JSONL request logging (`triage_log.jsonl`), and an automated evaluation suite (`evaluate.py` + `eval_tickets.json`).

## Setup & Running the API

```powershell
pip install -r requirements.txt
.\venv\Scripts\uvicorn.exe api:app --reload
```

Endpoints:
- `GET /health` -> `{"status": "ok"}`
- `POST /triage` -> triages one ticket with Pydantic validation (rejects empty/whitespace `subject` or `body` with HTTP 422; `body` max 5000 chars), in-memory per-IP rate limiting (10 req/min -> HTTP 429), and clean error handling (429 / 503 / 504).
- `POST /triage/batch` -> triages up to 20 tickets, returning `count`, `total_latency_ms`, and per-ticket `results`.

## Example PowerShell Request & Response

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/triage `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"ticket_id":"API-A125","subject":"Refund request for order A125","body":"Hi, I received order A125 last week but the jacket does not fit. Can I get a refund?","customer_email":"asha@example.com","order_id":"A125"}' |
  ConvertTo-Json -Depth 5
```

Sample response (abbreviated):
```json
{
  "ticket_id": "API-A125",
  "category": "billing",
  "confidence": "high",
  "sources": ["refund_policy.txt#chunk0", "returns_policy.txt#chunk0"],
  "tools_called": ["lookup_order_status", "check_refund_eligibility", "search_policy_docs"],
  "status": "completed",
  "escalated": false,
  "guardrail_reason": null,
  "latency_ms": 9240.5
}
```

## Guardrails (`apply_guardrail` in `agent.py`)

After the LLM loop finishes, deterministic Python code in `apply_guardrail` forces `escalated = true`, retains `category`, replaces `reply` with `"A human agent will follow up shortly."`, and records `guardrail_reason` if any of these hold:
1. `max_tool_rounds_cap`: loop hit `MAX_TOOL_ROUNDS`.
2. `unparseable_output`: final assistant output was not valid JSON.
3. `low_confidence`: model returned `"confidence": "low"`.
4. `missing_policy_search`: ticket is policy-related (by keyword or `billing`/`shipping` category) but `search_policy_docs` was never called.

## Request Logging (`triage_log.jsonl`)

Every call to `triage_ticket` appends one JSON line to `triage_log.jsonl` (git-ignored) with `timestamp`, `ticket_id`, masked `customer_email` (e.g. `a***@example.com`), `category`, `tools_called`, `confidence`, `escalated`, `guardrail_reason`, and `latency_ms`. API keys are never logged.

## Running the Evaluation Suite

```powershell
python evaluate.py --sleep 55                          # direct via triage_ticket (55s spacing for 8k TPM)
python evaluate.py --api http://127.0.0.1:8000         # via POST /triage
```

## Evaluation Results (Before vs. After Prompt Fix)

Fix applied between runs: updated `SYSTEM_PROMPT` Rule 3 in `agent.py` to require calling `escalate_to_human` and setting `confidence: "low"` when `search_policy_docs` returns no relevant policy, and added an explicit category guide.

| Metric | Before | After |
| :--- | :--- | :--- |
| Overall accuracy | 25/28 (89.3%) | 26/28 (92.9%) |
| Category accuracy | 10/12 (83.3%) | 10/12 (83.3%) |
| Policy search called | 7/7 (100.0%) | 7/7 (100.0%) |
| Policy source match | 7/7 (100.0%) | 7/7 (100.0%) |
| Escalation accuracy | 1/2 (50.0%) | 2/2 (100.0%) |

## Known Limitations
- **Fake static data**: `data.py` uses hardcoded orders/customers rather than a real database.
- **Keyword classifier**: `classify_ticket_category` uses simple regex keyword rules; edge cases (e.g., damaged return shipping) can overlap between `billing` and `shipping`.
- **In-memory rate limiter**: `api.py` stores per-IP request timestamps in process memory, so limits reset on restart and do not share across workers.
- **Small eval set**: `eval_tickets.json` has 12 synthetic tickets (28 checks), which is a smoke benchmark rather than a production test suite.
- **LLM nondeterminism & free-tier rate limits**: Groq free-tier 8,000 TPM / 200,000 TPD limits require pacing (`--sleep 55`), and model outputs can vary slightly across runs.
