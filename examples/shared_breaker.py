"""Shared circuit breaker state across multiple Deployment instances.

Run:
    uv run python -m examples.shared_breaker

By default, each `Deployment` gets its own private, in-memory
`pybreaker.CircuitBreaker` -- two `Deployment` objects for "the same"
underlying model (e.g. built independently by two replicas of a service)
know nothing about each other's failures (scenario 1).

Passing the *same* `CircuitBreakerStorage` object to two different
`Deployment`s makes them share fail counters and open/closed state
(scenario 2) -- the same mechanism you'd use in production with
`pybreaker.CircuitRedisStorage` pointed at a shared Redis instance
(namespaced by deployment name), so that multiple *processes* agree on one
deployment's health instead of each rediscovering it independently.

This example simulates "two processes" as two `Deployment` objects in one
script, sharing a `pybreaker.CircuitMemoryStorage` instance instead of
Redis, so it runs offline with no extra services. Swap
`CircuitMemoryStorage` for `CircuitRedisStorage(...)` for real multi-process
use.
"""

import pybreaker

from pybulkhead import Deployment, RetryConfig, Router, TransientProviderError


def make_always_raise(exc_factory):
    def _invoke(messages, **kwargs):
        raise exc_factory()

    return _invoke


def make_ok(payload):
    def _invoke(messages, **kwargs):
        return payload

    return _invoke


def _banner(title):
    print()
    print(f"=== {title} ===")


def _call_and_ignore(router, messages):
    try:
        router.call(messages)
    except Exception:
        pass


def scenario_isolated_by_default():
    _banner("1. Default: each Deployment's breaker is private")
    retry_config = RetryConfig(max_attempts=1, breaker_fail_max=3, initial_wait=0.01, timeout_seconds=5)

    # Two Deployment objects "for the same model", as two service replicas
    # might each independently build at their own startup.
    instance_a = Deployment(
        name="claude-primary",
        invoke=make_always_raise(lambda: TransientProviderError("throttled")),
        retry_config=retry_config,
    )
    instance_b = Deployment(
        name="claude-primary",
        invoke=make_always_raise(lambda: TransientProviderError("throttled")),
        retry_config=retry_config,
    )

    with Router([instance_a]) as router_a:
        for _ in range(3):
            _call_and_ignore(router_a, [{"role": "user", "content": "hi"}])

    print(f"instance A's breaker (took all 3 failures): {instance_a.breaker.current_state}")
    print(f"instance B's breaker (never called):        {instance_b.breaker.current_state}")
    print("-> B has no idea A's deployment is unhealthy; it'll rediscover that the hard way.")


def scenario_shared_storage():
    _banner("2. Opt in: same breaker_storage -> shared fail counter and state")
    shared_storage = pybreaker.CircuitMemoryStorage("closed")
    retry_config = RetryConfig(max_attempts=1, breaker_fail_max=3, initial_wait=0.01, timeout_seconds=5)

    instance_a = Deployment(
        name="claude-primary",
        invoke=make_always_raise(lambda: TransientProviderError("throttled")),
        retry_config=retry_config,
        breaker_storage=shared_storage,
    )
    instance_b = Deployment(
        name="claude-primary",
        invoke=make_ok({"text": "instance B would have succeeded if it had been tried"}),
        retry_config=retry_config,
        breaker_storage=shared_storage,
    )

    with Router([instance_a]) as router_a:
        for i in range(1, 4):
            _call_and_ignore(router_a, [{"role": "user", "content": "hi"}])
            print(f"instance A call {i}: shared breaker state = {instance_a.breaker.current_state}")

    print(f"instance B's breaker (never called itself, same shared storage): {instance_b.breaker.current_state}")

    with Router([instance_b]) as router_b:
        try:
            router_b.call([{"role": "user", "content": "hi"}])
        except Exception as exc:
            print(f"instance B's call was skipped without even trying: {type(exc).__name__}: {exc}")


def main():
    scenario_isolated_by_default()
    scenario_shared_storage()
    print()


if __name__ == "__main__":
    main()
