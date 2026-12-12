"""TicketPilot Week 4: Evaluation suite for the triage agent and HTTP API."""
import argparse
import json
import os
import time
import urllib.error
import urllib.request
from collections import defaultdict

from agent import get_groq_client, triage_ticket


def _call_api(api_url: str, ticket: dict) -> dict:
    url = api_url.rstrip("/") + "/triage"
    payload = {
        "ticket_id": ticket["id"],
        "subject": ticket["subject"],
        "body": ticket["body"],
        "customer_email": ticket.get("customer_email"),
        "order_id": ticket.get("order_id"),
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        if exc.code == 429:
            raise RuntimeError(f"API returned 429 rate limit: {body}")
        raise RuntimeError(f"API error {exc.code}: {body}")


def evaluate_one(ticket: dict, res: dict) -> list[dict]:
    """Run all applicable checks on a single ticket result."""
    checks = []

    # (a) Category match
    cat_ok = res.get("category") == ticket["expected_category"]
    checks.append({
        "type": "category",
        "passed": cat_ok,
        "detail": f"expected={ticket['expected_category']}, got={res.get('category')}",
    })

    topic = ticket.get("expected_policy_topic")
    if topic:
        # (d) search_policy_docs called
        rag_called = "search_policy_docs" in res.get("tools_called", [])
        checks.append({
            "type": "policy_search_called",
            "passed": rag_called,
            "detail": "search_policy_docs called" if rag_called else "search_policy_docs NOT called",
        })

        # (b) retrieved/cited source matches expected_policy_topic
        sources = res.get("sources") or []
        trace_hits = [
            tr.get("result", "")
            for tr in res.get("tool_trace", [])
            if tr.get("tool") == "search_policy_docs"
        ]
        topic_ok = any(topic in s.lower() for s in sources) or any(
            topic in str(r).lower() for r in trace_hits
        )
        checks.append({
            "type": "policy_source_match",
            "passed": topic_ok,
            "detail": f"topic='{topic}', sources={sources}",
        })

    if ticket.get("expect_escalation"):
        esc_ok = bool(res.get("escalated"))
        checks.append({
            "type": "escalation",
            "passed": esc_ok,
            "detail": f"expected escalated=True, got={res.get('escalated')}",
        })

    return checks


def main() -> None:
    try:
        default_delay = float(os.getenv("EVAL_DELAY_SECONDS", "30"))
    except ValueError:
        default_delay = 30.0

    parser = argparse.ArgumentParser(description="Evaluate TicketPilot triage agent")
    parser.add_argument("--api", help="Optional API base URL (e.g. http://127.0.0.1:8000)")
    parser.add_argument("--sleep", type=float, default=default_delay, help="Seconds to wait between tickets")
    parser.add_argument("--tickets", default="eval_tickets.json", help="Path to eval tickets JSON")
    parser.add_argument("--only", help="Comma-separated ticket IDs to run (e.g. E09,E11)")
    args = parser.parse_args()

    with open(args.tickets, "r", encoding="utf-8") as f:
        eval_tickets = json.load(f)

    if args.only:
        wanted = {tid.strip().upper() for tid in args.only.split(",") if tid.strip()}
        eval_tickets = [t for t in eval_tickets if t["id"].upper() in wanted]

    client = None if args.api else get_groq_client()

    all_results = []
    rate_limited_tickets = []
    per_type = defaultdict(lambda: {"passed": 0, "total": 0})
    total_checks = 0
    total_passed = 0
    escalation_count = 0

    for idx, ticket in enumerate(eval_tickets):
        if idx > 0 and args.sleep > 0:
            time.sleep(args.sleep)
        try:
            if args.api:
                res = _call_api(args.api, ticket)
            else:
                res = triage_ticket(ticket, client=client, raise_on_api_error=False)
        except RuntimeError as exc:
            print(f"[RATE_LIMITED] {ticket['id']} ({ticket['subject']}) -> {exc}")
            rate_limited_tickets.append(ticket["id"])
            all_results.append({
                "ticket_id": ticket["id"],
                "passed": None,
                "rate_limited": True,
                "checks": [],
                "result": {"status": "rate_limited", "error": str(exc)},
            })
            continue

        if res.get("status") == "rate_limited":
            print(f"[RATE_LIMITED] {ticket['id']} ({ticket['subject']}) -> excluded from accuracy")
            rate_limited_tickets.append(ticket["id"])
            all_results.append({
                "ticket_id": ticket["id"],
                "passed": None,
                "rate_limited": True,
                "checks": [],
                "result": res,
            })
            continue

        if res.get("escalated"):
            escalation_count += 1

        checks = evaluate_one(ticket, res)
        ticket_passed = all(c["passed"] for c in checks)
        fail_reasons = [f"{c['type']}({c['detail']})" for c in checks if not c["passed"]]

        for c in checks:
            total_checks += 1
            per_type[c["type"]]["total"] += 1
            if c["passed"]:
                total_passed += 1
                per_type[c["type"]]["passed"] += 1

        status_label = "PASS" if ticket_passed else "FAIL"
        reason_str = "" if ticket_passed else " -> " + "; ".join(fail_reasons)
        print(f"[{status_label}] {ticket['id']} ({ticket['subject']}){reason_str}")

        all_results.append({
            "ticket_id": ticket["id"],
            "passed": ticket_passed,
            "rate_limited": False,
            "checks": checks,
            "result": res,
        })

    evaluated_count = len(all_results) - len(rate_limited_tickets)
    overall_acc = (total_passed / total_checks * 100.0) if total_checks else 0.0
    print("\n" + "=" * 55)
    print("EVALUATION SUMMARY")
    print("=" * 55)
    print(f"Total tickets       : {len(all_results)}")
    print(f"Evaluated tickets   : {evaluated_count}")
    print(f"Rate-limited tickets: {len(rate_limited_tickets)}" + (f" {rate_limited_tickets}" if rate_limited_tickets else ""))
    print(f"Total checks        : {total_checks}")
    print(f"Passed checks       : {total_passed}")
    print(f"Overall accuracy    : {overall_acc:.1f}% (excludes rate-limited)")
    print(f"Escalated count     : {escalation_count}")
    print("Per-check accuracy:")
    for ctype, counts in per_type.items():
        pct = (counts["passed"] / counts["total"] * 100.0) if counts["total"] else 0.0
        print(f"  - {ctype}: {counts['passed']}/{counts['total']} ({pct:.1f}%)")
    print("=" * 55)

    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": {
                    "total_tickets": len(all_results),
                    "evaluated_tickets": evaluated_count,
                    "rate_limited_count": len(rate_limited_tickets),
                    "rate_limited_tickets": rate_limited_tickets,
                    "total_checks": total_checks,
                    "passed_checks": total_passed,
                    "overall_accuracy_pct": round(overall_acc, 1),
                    "escalation_count": escalation_count,
                    "per_check": dict(per_type),
                },
                "results": all_results,
            },
            f,
            indent=2,
        )
    print("Saved evaluation_results.json.")


if __name__ == "__main__":
    main()
