"""Runnable, narrated walkthrough of pybulkhead's resilience behavior.

No real AWS credentials needed -- every deployment below uses a small fake
`invoke` callable instead of `make_bedrock_invoke`, so the whole thing runs
offline in a couple of seconds.
"""

import time

from pybulkhead import (
    AllDeploymentsFailedError,
    Deployment,
    PermanentProviderError,
    RetryConfig,
    Router,
    TransientProviderError,
)


def make_always_raise(exc_factory):
    def _invoke(messages, **kwargs):
        raise exc_factory()

    return _invoke


def make_flaky(fail_times, exc_factory):
    calls = {"n": 0}

    def _invoke(messages, **kwargs):
        calls["n"] += 1
        if calls["n"] <= fail_times:
            raise exc_factory()
        return {"text": "recovered", "attempt": calls["n"]}

    return _invoke


def make_ok(payload):
    def _invoke(messages, **kwargs):
        return payload

    return _invoke


def make_slow(seconds):
    def _invoke(messages, **kwargs):
        time.sleep(seconds)
        return {"text": "you should never see this"}

    return _invoke


def _banner(title):
    print()
    print(f"=== {title} ===")


def scenario_permanent_error_skip():
    _banner("1. Permanent error -> immediate skip, no wasted retries")
    dead = Deployment(
        name="dead-model",
        invoke=make_always_raise(lambda: PermanentProviderError("model decommissioned")),
    )
    backup = Deployment(name="backup-model", invoke=make_ok({"text": "hello from backup"}))

    with Router([dead, backup]) as router:
        result = router.call([{"role": "user", "content": "hi"}])
        print(f"served by {result.deployment_name!r} after {result.attempts} attempt(s)")
        print(f"failed_attempts: {result.failed_attempts}")


def scenario_transient_retry_recovery():
    _banner("2. Transient error -> recovers within the retry budget")
    flaky = Deployment(
        name="flaky-model",
        invoke=make_flaky(2, lambda: TransientProviderError("throttled")),
        retry_config=RetryConfig(initial_wait=0.05, max_wait=0.1),
    )

    with Router([flaky]) as router:
        result = router.call([{"role": "user", "content": "hi"}])
        print(f"succeeded after {result.attempts} attempt(s): {result.raw_response}")


def scenario_breaker_trip_and_hooks():
    _banner("3. Repeated failures trip the breaker; hooks narrate the fallback")
    events = []
    always_fails = Deployment(
        name="always-fails",
        invoke=make_always_raise(lambda: TransientProviderError("still throttled")),
        retry_config=RetryConfig(max_attempts=1, breaker_fail_max=2, initial_wait=0.01),
    )
    fallback = Deployment(name="fallback-model", invoke=make_ok({"text": "fallback response"}))

    router = Router(
        [always_fails, fallback],
        on_deployment_failure=lambda name, exc: events.append(f"  hook: {name!r} failed ({exc})"),
        on_fallback=lambda frm, to: events.append(f"  hook: fell back from {frm!r} to {to!r}"),
        on_breaker_open=lambda name: events.append(f"  hook: breaker OPEN for {name!r}"),
    )
    with router:
        for i in range(1, 4):
            events.clear()
            result = router.call([{"role": "user", "content": "hi"}])
            print(f"call {i}: served by {result.deployment_name!r}")
            for event in events:
                print(event)
        print(f"final breaker state: {router.health()['always-fails']}")


def scenario_timeout_triggers_fallback():
    _banner("4. A hung (not erroring) model is bounded by timeout_seconds")
    slow = Deployment(
        name="slow-model",
        invoke=make_slow(5),
        retry_config=RetryConfig(max_attempts=1, timeout_seconds=1),
    )
    fast = Deployment(name="fast-model", invoke=make_ok({"text": "fast response"}))

    with Router([slow, fast]) as router:
        start = time.monotonic()
        result = router.call([{"role": "user", "content": "hi"}])
        elapsed = time.monotonic() - start
        print(
            f"served by {result.deployment_name!r} in {elapsed:.2f}s "
            f"(slow-model's fake invoke sleeps 5s, timeout_seconds=1)"
        )
        print(f"failed_attempts: {result.failed_attempts}")


def scenario_manual_health_and_reset():
    _banner("5. Manual health() / reset_breaker(), bypassing reset_timeout")
    state = {"resolved": False}

    def _incident_invoke(messages, **kwargs):
        if not state["resolved"]:
            raise TransientProviderError("regional outage")
        return {"text": "serving normally again"}

    incident = Deployment(
        name="incident-model",
        invoke=_incident_invoke,
        retry_config=RetryConfig(max_attempts=1, breaker_fail_max=1, breaker_reset_timeout=60),
    )

    with Router([incident]) as router:
        print(f"health before:                 {router.health()}")
        try:
            router.call([{"role": "user", "content": "hi"}])
        except AllDeploymentsFailedError:
            pass
        print(f"health after 1 failure:        {router.health()}")

        state["resolved"] = True
        print("operator confirms the regional issue is fixed and resets the breaker")
        print(f"(instead of waiting the {incident.retry_config.breaker_reset_timeout}s reset_timeout)")
        router.reset_breaker("incident-model")
        print(f"health after manual reset:     {router.health()}")

        result = router.call([{"role": "user", "content": "hi"}])
        print(f"call right after reset succeeds: {result.raw_response}")


def main():
    scenario_permanent_error_skip()
    scenario_transient_retry_recovery()
    scenario_breaker_trip_and_hooks()
    scenario_timeout_triggers_fallback()
    scenario_manual_health_and_reset()
    print()


if __name__ == "__main__":
    main()
