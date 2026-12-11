"""TicketPilot Week 4: FastAPI HTTP service for the support-ticket triage agent."""
import time
from collections import defaultdict, deque

from fastapi import FastAPI, HTTPException, Request
from groq import APITimeoutError, RateLimitError
from pydantic import BaseModel, Field, field_validator

from agent import triage_ticket

RATE_LIMIT_PER_MIN = 10
MAX_BATCH_SIZE = 20

app = FastAPI(title="TicketPilot Triage API", version="4.0.0")
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)


class TicketRequest(BaseModel):
    ticket_id: str | None = Field(default=None, max_length=64)
    subject: str = Field(..., max_length=300)
    body: str = Field(..., max_length=5000)
    customer_email: str | None = Field(default=None, max_length=254)
    order_id: str | None = Field(default=None, max_length=64)

    @field_validator("subject", "body")
    @classmethod
    def must_not_be_blank(cls, v: str, info) -> str:
        if not v or not v.strip():
            raise ValueError(f"{info.field_name} must not be empty or whitespace-only.")
        return v.strip()


class BatchTriageRequest(BaseModel):
    tickets: list[TicketRequest] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)


def _check_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    bucket = _rate_buckets[client_ip]
    while bucket and now - bucket[0] > 60.0:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_PER_MIN:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({RATE_LIMIT_PER_MIN} requests/minute per IP).",
        )
    bucket.append(now)


def _run_triage(req: TicketRequest, default_id: str) -> dict:
    ticket = {
        "id": req.ticket_id or default_id,
        "subject": req.subject,
        "body": req.body,
        "customer_email": req.customer_email,
        "order_id": req.order_id,
    }
    try:
        res = triage_ticket(ticket, raise_on_api_error=True)
    except RateLimitError as exc:
        raise HTTPException(status_code=429, detail=f"Groq rate limit reached: {exc}")
    except APITimeoutError:
        raise HTTPException(status_code=504, detail="Upstream LLM request timed out.")
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Triage service unavailable: {exc}")

    return {
        "ticket_id": res["ticket_id"],
        "category": res["category"],
        "reply": res["reply"],
        "confidence": res["confidence"],
        "sources": res["sources"],
        "tools_called": res["tools_called"],
        "status": res["status"],
        "escalated": res["escalated"],
        "guardrail_reason": res["guardrail_reason"],
        "latency_ms": res["latency_ms"],
        "tool_trace": res["tool_trace"],
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/triage")
def triage(req: TicketRequest, request: Request) -> dict:
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(client_ip)
    return _run_triage(req, default_id="API-1")


@app.post("/triage/batch")
def triage_batch(payload: BatchTriageRequest, request: Request) -> dict:
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(client_ip)
    t0 = time.perf_counter()
    results = [
        _run_triage(item, default_id=f"BATCH-{idx + 1}")
        for idx, item in enumerate(payload.tickets)
    ]
    return {
        "count": len(results),
        "total_latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "results": results,
    }
