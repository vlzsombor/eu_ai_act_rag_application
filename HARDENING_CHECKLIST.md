# Hardening Checklist

Use this after completing the lightweight local API demo.

## Logging
- Use structured JSON logs (request id, latency, status, refinement count).
- Avoid logging secrets and full user text when not needed.
- Add warning/error alerts for repeated failures.

## Latency and reliability
- Track p50/p95 latency for `/query`.
- Add upstream timeouts for LLM and retrieval calls.
- Keep retry/backoff bounded and monitor fallback-rate.

## Health checks
- Keep `GET /health` for app liveness.
- Add dependency checks (Qdrant reachability, API key presence) for readiness.

## Scaling and ops
- Add rate limiting for public traffic.
- Run with multiple workers and test concurrency behavior.
- Containerize with Docker and add environment-specific configs.

