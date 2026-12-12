# TicketPilot: AI Support Ticket Triage Agent

An LLM-powered support agent that reads a customer ticket, decides which tools to call, grounds its reply in real company policy documents, and **escalates to a human instead of guessing**. It is exposed as a FastAPI service and measured with an evaluation suite.

Built over four weeks during the **SkillMe remote AI Engineer internship**, each week adding one core agent-engineering skill.

> **Eval result:** 96.4% (27 of 28 checks passed) on a 12-ticket ground-truth set.

---

## What it does

Given a ticket like:

> "My order A125 arrived damaged. I want a refund."

the agent:

1. Looks up the order and checks refund eligibility (tool calls).
2. Searches the policy knowledge base for the relevant rule (RAG).
3. Drafts a short reply that **cites its sources** (for example `refund_policy.txt#chunk0`).
4. Returns a category, confidence, tools used, and a full tool trace.
5. If it is unsure, or answers a policy question without checking the policies, the guardrail forces an **escalation to a human**.

## Architecture

```
POST /triage  ->  validation  ->  triage_ticket()  ->  JSON result
                                        |
                          multi-round tool-calling loop (max 5 rounds)
                                        |
        +-------------+-----------------+------------------+------------------+
        |             |                 |                  |                  |
 lookup_order_  lookup_customer  check_refund_    search_policy_docs   escalate_to_human
    status                        eligibility    (RAG: embed + cosine)
                                        |
                                 guardrail check -> escalate if low confidence,
                                 policy question without retrieval, cap hit,
                                 or unparseable output
```

The API, the CLI and the evaluation script all call the **same** `triage_ticket()` function, so the eval tests the real code path.

## Toolset

| Tool | Purpose |
|---|---|
| `lookup_order_status(order_id)` | Order status, ETA, delivery date, payment status |
| `lookup_customer(email)` | Customer name, tier and order IDs |
| `classify_ticket_category(text)` | Keyword-based category: billing, shipping, bug, other |
| `check_refund_eligibility(order_id)` | Refund rules applied to an order (30-day window, cancelled and paid, and so on) |
| `search_policy_docs(query, top_k)` | Semantic search over the policy documents |
| `escalate_to_human(reason)` | Hands the ticket to a human agent |

## Project structure

```
Ticketpilot/
├── main.py              # Week 1: first tool-calling request
├── agent.py             # Triage agent: loop, guardrails, retries, logging
├── tools.py             # Tool functions and JSON schemas
├── data.py              # Fake orders and customers
├── rag.py               # Chunking, embeddings, cache, cosine search
├── policies/            # Policy documents (refund, shipping, returns, billing, warranty, escalation)
├── api.py               # FastAPI service
├── evaluate.py          # Evaluation runner
├── tickets.json         # Sample tickets for the agent run
├── eval_tickets.json    # Ground-truth tickets for evaluation
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

```bash
git clone https://github.com/sansar28v-cmyk/Ticketpilot
cd Ticketpilot
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Create a `.env` file (never commit it) with a free key from [console.groq.com](https://console.groq.com):

```
GROQ_API_KEY=your_key_here
# Optional: GROQ_MODEL=llama-3.3-70b-versatile
```

The first run builds the policy embeddings and caches them. Later runs report `newly embedded 0 chunks`.

## Usage

**Run the agent over all sample tickets**

```bash
python agent.py
python agent.py --ticket T001      # a single ticket
```

**Start the API**

```bash
uvicorn api:app --port 8000
```

Open `http://127.0.0.1:8000/docs` for the interactive page, or call it directly:

```bash
curl -X POST http://127.0.0.1:8000/triage -H "Content-Type: application/json" \
  -d "{\"subject\":\"Damaged item, want refund\",\"body\":\"My order A125 arrived damaged. I want a refund.\",\"customer_email\":\"asha@example.com\",\"order_id\":\"A125\"}"
```

**Example response (shortened)**

```json
{
  "category": "billing",
  "confidence": "high",
  "sources": ["refund_policy.txt#chunk0"],
  "tools_called": ["lookup_order_status", "check_refund_eligibility", "search_policy_docs"],
  "escalated": false,
  "guardrail_reason": null
}
```

**Run the evaluation**

```bash
python evaluate.py --sleep 30
```

The `--sleep` pause keeps the run inside the free-tier per-minute token limit.

## Guardrails and safe failure

- **Input validation:** empty or whitespace-only subject or body returns a clean `422` with a clear message.
- **No crashes on tool or API failure:** errors return structured responses instead of a stack trace.
- **Tool-loop cap:** at most 5 tool-call rounds per ticket, with a warning if the cap is hit.
- **Escalation guardrail:** a ticket is escalated when confidence is low, when a policy question was answered without searching the policies, when the loop cap is hit, or when the output cannot be parsed. Escalated tickets always receive a safe holding reply.
- **Honesty about missing policy:** if no document covers the question (for example gift cards or price matching), the agent says it cannot confirm and escalates.
- **Rate-limit handling:** automatic wait-and-retry on provider rate limits.
- **Request logging:** ticket ID, category, tools used, and timing are written to a local log. Customer emails are masked and the log is git-ignored.

## Evaluation

`eval_tickets.json` holds 12 tickets with an expected category, an expected policy topic where relevant, and an expected escalation flag where relevant.

| Metric | Result |
|---|---|
| Tickets | 12 |
| Total checks | 28 |
| Passed checks | 27 |
| **Overall accuracy** | **96.4%** |
| Category accuracy | 11/12 (91.7%) |
| Policy search called | 7/7 (100%) |
| Correct policy source retrieved | 7/7 (100%) |
| Escalation behaviour | 2/2 (100%) |

### What the eval caught (iteration log)

- **Invented policy:** for a gift-card and price-matching question, the agent escalated correctly but its draft reply invented a policy. Fix: escalated tickets always get the holding reply "A human agent will follow up shortly." Re-run: pass.
- **Wrong category:** a damaged-item refund request was labelled `shipping`. Fix: a category rule that decides by what the customer wants (refund, replacement or compensation means `billing`). Re-run: pass.
- **Regression:** that rule caused a warranty claim (E10) to be labelled `billing` instead of `other`. This is the one remaining failing check, and it is documented below.
- **Rate limits:** free-tier limits crashed full runs. Fix: wait-and-retry on `429` errors.

## Known limitations

- Orders and customers are fake in-memory data; there is no real database or helpdesk integration.
- The eval set is small (12 tickets), and LLM output varies between runs.
- E10 (warranty claim) is still categorised as `billing`.
- Plain order-status questions can be over-escalated by the guardrail.
- The classification tool is keyword-based, and the rate limiter is simple and in-memory.
- The fake data has no currency field, so replies may mix currency symbols.

## What I'd build next

- Replace the fake data with a real database and a helpdesk API (Zendesk, Freshdesk).
- Grow the eval set to a few hundred tickets with several runs per ticket to measure variance.
- Add an LLM-based classifier and a confidence score from the model.
- Add a human-review queue, authentication, and a monitoring dashboard.
- Containerise with Docker and deploy.

## Weekly progression

| Week | Skill | What was built |
|---|---|---|
| 1 | Tool calling | First LLM call where the model chose a Python function |
| 2 | Agent loop | Multi-tool triage agent with a tool-calling loop and safety cap |
| 3 | RAG | Policy knowledge base, `search_policy_docs`, and cited replies |
| 4 | Production readiness | FastAPI endpoint, evaluation suite, guardrails, and logging |

## Tech stack

Python, Groq API (LLM tool calling), FastAPI and Uvicorn, Pydantic, local embeddings with cosine-similarity retrieval, `python-dotenv`.

## Security

`.env` is git-ignored and the API key is never committed. Use `.env.example` as the template.

## Acknowledgements

Built as part of the **SkillMe** remote AI Engineer internship.
