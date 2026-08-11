# pybulkhead -  Work in Progress

A small, self-audited **retry + circuit-breaker resilience layer** for LLM
calls against **Amazon Bedrock**. It exists as a deliberately small
alternative to pulling in a much larger multi-provider SDK just to get retry
and fallback behavior , the entire resilience surface here fits in three
files (`errors.py`, `providers.py`, `router.py`) and is small enough to read
end to end in one sitting.

This build is **sync-only** and **Bedrock-only** by design (see [Deferred:
AsyncRouter](#deferred-asyncrouter) and [Explicitly out of
scope](#explicitly-out-of-scope) below for what's cut and why).

## Quick start

```python
from pybulkhead import Deployment, RetryConfig, Router, make_bedrock_invoke

primary = Deployment(
    name="claude-primary",
    invoke=make_bedrock_invoke("anthropic.claude-3-5-sonnet-20241022-v2:0", region_name="us-east-1"),
    retry_config=RetryConfig(max_attempts=3, breaker_fail_max=5, timeout_seconds=15),
)
fallback = Deployment(
    name="claude-fallback",
    invoke=make_bedrock_invoke("anthropic.claude-3-haiku-20240307-v1:0", region_name="us-west-2"),
)

with Router([primary, fallback]) as router:
    result = router.call([{"role": "user", "content": "hello"}])
    print(result.deployment_name, result.attempts, result.raw_response)
```

`Router` tries deployments in the order given. If `claude-primary` is
throttled, down, or its circuit breaker is open, the call transparently
falls over to `claude-fallback`. `result.failed_attempts` records what was
tried and skipped along the way.

Run `python -m pybulkhead.demo` for a fully narrated, offline walkthrough of
every scenario described in this README (no AWS credentials needed , it uses
fake `invoke` callables instead of real Bedrock calls).

For a LangGraph integration example , a `Router` wired into both a
synchronous graph node (`graph.invoke`) and an async one
(`graph.ainvoke` + `asyncio.to_thread`, the interim pattern for calling this
sync-only `Router` from async code) , see
[`examples/langgraph_node.py`](examples/langgraph_node.py):

```bash
uv sync --group examples
uv run --group examples python -m examples.langgraph_node
```

## The core design decision: retry is outer, the breaker is inner

`Router.call()` retries **each deployment** through `tenacity`, and **each
individual retry attempt** , not the retry sequence as a whole , is routed
through that deployment's `pybreaker.CircuitBreaker`:

```python
retryer = tenacity.Retrying(
    stop=tenacity.stop_after_attempt(rc.max_attempts),
    wait=tenacity.wait_exponential(multiplier=rc.initial_wait, max=rc.max_wait),
    retry=tenacity.retry_if_exception_type(TransientProviderError),
    reraise=True,
)
raw = retryer(lambda: deployment.breaker.call(self._classified_invoke, deployment, messages, kwargs))
```

Two consequences fall out of putting the breaker *inside* the retry loop
instead of wrapping the whole thing:

1. **The breaker can trip mid-retry-sequence, and across separate `.call()`
   invocations.** Each attempt independently increments pybreaker's fail
   counter. If a deployment is having a bad day, the breaker opens as soon
   as `breaker_fail_max` consecutive failures accumulate , it doesn't need
   to wait for one `Router.call()` to fully exhaust its retries first.
2. **An already-open breaker aborts the retry loop immediately instead of
   burning attempts.** `pybreaker.CircuitBreakerError` is deliberately
   *not* in tenacity's `retry_if_exception_type(TransientProviderError)`
   set, so the moment the breaker is open, `deployment.breaker.call(...)`
   raises `CircuitBreakerError`, tenacity treats that as non-retryable, and
   `reraise=True` sends it straight back to `Router.call()` to fall over to
   the next deployment , no wasted retries against a deployment already
   known to be broken.

`PermanentProviderError` (from [error classification](#error-classification))
also isn't in the retryable set, for the same reason: retrying a bad-auth or
unknown-model error can't ever succeed, so it should fail over on the first
attempt, not after burning `max_attempts` tries.

`tenacity.Retrying(...)` is built as an explicit object per call, not the
`@retry` decorator , decorators are static, and retry behavior needs to vary
per `Deployment` at runtime since each one carries its own `RetryConfig`.

## `RetryConfig`

Each `Deployment` carries its own `RetryConfig`, so a flaky-but-cheap model
and an expensive-but-stable model can be tuned independently:

| Field | Default | Meaning |
|---|---|---|
| `max_attempts` | `3` | Attempts against one deployment before failing over. `1` means no retries. |
| `initial_wait` | `0.5` | Seconds before the first retry (exponential backoff multiplier). |
| `max_wait` | `8.0` | Cap on backoff between retries. |
| `breaker_fail_max` | `5` | Consecutive failed attempts before this deployment's breaker opens. |
| `breaker_reset_timeout` | `60` | Seconds an open breaker stays open before allowing a probe attempt. |
| `timeout_seconds` | `30.0` | Per-attempt wall-clock bound (see below) , independent of retries. |

## Per-call timeout

Nothing about retries protects against a deployment that *hangs* instead of
erroring , tenacity never gets a chance to retry because no exception was
ever raised. Each attempt runs on a `ThreadPoolExecutor` owned by the
`Router`, bounded by `future.result(timeout=retry_config.timeout_seconds)`.
A timeout is converted into a `TransientProviderError`, so it flows through
the exact same retry/fallback path as any other transient failure , no
special-casing needed elsewhere.

Python can't forcibly kill a running thread, so a timed-out call's
background thread keeps running to completion in the background even after
`Router.call()` has already moved on to the next deployment. This bounds
*your* wait time, not the deployment's actual resource usage.

## Error classification

| Condition | Classification |
|---|---|
| HTTP `400/401/403/404/422` | `PermanentProviderError` |
| HTTP `408/429/5xx` | `TransientProviderError` |
| A botocore throttling error code (even reported under a non-429 status , AWS does this) | `TransientProviderError` |
| `TimeoutError`, `EndpointConnectionError`, `ConnectTimeoutError`, `ReadTimeoutError` | `TransientProviderError` |
| Anything unrecognized | `TransientProviderError` (default) |
| Already a `Permanent`/`TransientProviderError` | Passed through unchanged |

Unrecognized exceptions default to transient deliberately: retrying a
bounded number of times is cheaper than silently giving up on a deployment
forever because of an error type nobody anticipated.

## Thread-safety & lifecycle

`pybreaker`'s default in-memory state storage isn't atomic, and a `Router`
may reasonably be shared across threads in a real application. A
per-deployment `threading.Lock` guards each `deployment.breaker.call(...)`
invocation (held for the full retry sequence against that deployment, not
released between individual retry attempts), so concurrent threads calling
`router.call()` against the same deployment don't corrupt its breaker
counters.

`Router` also owns a `ThreadPoolExecutor` (for the timeout above), which
needs explicit shutdown:

```python
with Router(deployments) as router:
    router.call(messages)
# executor is shut down on exit
```

or call `router.close()` directly if you're not using the context manager.

## Health & manual reset

A breaker only closes again after `breaker_reset_timeout` elapses *and* a
probe call succeeds. Operators need visibility, and a way to force a reset
when they already know an incident is over:

```python
>>> router.health()
{'claude-primary': {'state': 'open', 'fail_counter': 5},
 'claude-fallback': {'state': 'closed', 'fail_counter': 0}}

>>> router.reset_breaker("claude-primary")  # e.g. AWS confirmed the regional issue is fixed
>>> router.health()["claude-primary"]["state"]
'closed'
```

`reset_breaker` raises `ValueError` for an unknown deployment name rather
than failing silently.

## Observability hooks

`Router` accepts three optional callbacks so consumers can wire in their own
metrics (Prometheus, OTel, whatever) without scraping log lines:

```python
router = Router(
    deployments,
    on_deployment_failure=lambda name, exc: metrics.increment("llm.deployment_failure", tags=[name]),
    on_fallback=lambda frm, to: metrics.increment("llm.fallback", tags=[frm, to]),
    on_breaker_open=lambda name: alerting.page(f"breaker open for {name}"),
)
```

Every callback invocation is wrapped in its own `try/except` that logs and
continues , a broken metrics callback can never break the underlying LLM
call path.

## Deferred: AsyncRouter

The original design for this library included an `AsyncRouter` for use from
async call sites (e.g. an async LangGraph node), and it's deliberately cut
from this build to keep scope honest rather than ship something rushed.
Here's the design, cut but not forgotten:

`AsyncRouter` would mirror `Router`'s shape but use `tenacity.AsyncRetrying`
and `asyncio.wait_for(...)` for the timeout instead of the thread-pool
approach above. The interesting complication is the circuit breaker:
`pybreaker.CircuitBreaker.call()` is sync-only, and calling it with a
coroutine would just treat the un-awaited coroutine object as a "successful"
return value. So `AsyncRouter` would need to drive pybreaker's internal
state directly , `breaker.current_state` to check before attempting, then
`breaker._state.on_success()` / `breaker._state.on_failure(exc)` after ,
the same private methods pybreaker's own sync `call()` invokes internally,
serialized by a per-deployment `asyncio.Lock` since those internals aren't
concurrency-safe on their own. Because that relies on underscore-prefixed
internals, it would need `pybreaker` pinned to a known-good major version
plus a guard test asserting those methods still exist, so a `pybreaker`
upgrade fails loudly in CI instead of silently corrupting breaker state.

That's a meaningfully larger and riskier piece of work than everything else
in this library combined, which is exactly why it's out of scope here rather
than half-built.

## Explicitly out of scope

- **Streaming responses** , retry/fallback semantics mid-stream are a
  separate design problem, not a small addition.
- **Semantic caching, cost tracking, guardrails** , that's what larger
  gateway tools are for; adding it here defeats the "small and auditable"
  point of this library.
- **Cross-model behavioral equivalence checking** (verifying a fallback
  model's decisions match the primary's) , genuinely unsolved, not
  attempted.
- **Weighted/random load balancing** across multiple healthy deployments ,
  strict priority order only.
- **Config file / YAML loading** , deployment lists stay plain Python.
- **Providers other than Bedrock** , `Deployment.provider` and
  `normalize.py`'s dispatch map are structured as an extension point, but
  only `"bedrock"` is implemented.

## Running the demo and tests

```bash
uv sync
uv run python -m pybulkhead.demo
uv run pytest
```
