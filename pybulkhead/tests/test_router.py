import time
from unittest.mock import Mock

import pytest

from pybulkhead.errors import PermanentProviderError, TransientProviderError
from pybulkhead.providers import Deployment, RetryConfig
from pybulkhead.router import AllDeploymentsFailedError, Router


def _deployment(name, invoke, **retry_overrides):
    retry_overrides.setdefault("timeout_seconds", 5)
    return Deployment(name=name, invoke=invoke, retry_config=RetryConfig(**retry_overrides))


# --- Feature 4: core retry + breaker composition ---------------------------


def test_permanent_error_skips_immediately_and_falls_back():
    invoke_a = Mock(side_effect=PermanentProviderError("dead"))
    invoke_b = Mock(return_value="ok")
    router = Router([_deployment("A", invoke_a), _deployment("B", invoke_b)])

    result = router.call([])

    assert result.deployment_name == "B"
    assert invoke_a.call_count == 1
    router.close()


def test_transient_error_recovers_after_retry():
    invoke = Mock(side_effect=[TransientProviderError("x"), TransientProviderError("x"), "ok"])
    router = Router([_deployment("d", invoke, initial_wait=0.01, max_wait=0.02)])

    result = router.call([])

    assert result.raw_response == "ok"
    assert invoke.call_count == 3
    router.close()


def test_max_attempts_one_fails_over_after_single_attempt():
    invoke_a = Mock(side_effect=TransientProviderError("x"))
    invoke_b = Mock(return_value="ok")
    router = Router(
        [_deployment("A", invoke_a, max_attempts=1), _deployment("B", invoke_b)]
    )

    result = router.call([])

    assert result.deployment_name == "B"
    assert invoke_a.call_count == 1
    router.close()


def test_breakers_trip_independently_per_deployment():
    invoke_a = Mock(side_effect=TransientProviderError("x"))
    a = _deployment("A", invoke_a, max_attempts=1, breaker_fail_max=2)
    router_a = Router([a])
    for _ in range(2):
        with pytest.raises(AllDeploymentsFailedError):
            router_a.call([])
    assert a.breaker.current_state == "open"
    router_a.close()

    invoke_b = Mock(side_effect=TransientProviderError("y"))
    b = _deployment("B", invoke_b, max_attempts=1, breaker_fail_max=4)
    router_b = Router([b])
    for _ in range(2):
        with pytest.raises(AllDeploymentsFailedError):
            router_b.call([])
    assert b.breaker.current_state == "closed"
    router_b.close()


def test_all_deployments_failing_records_one_error_each():
    invoke_a = Mock(side_effect=PermanentProviderError("x"))
    invoke_b = Mock(side_effect=PermanentProviderError("y"))
    router = Router([_deployment("A", invoke_a), _deployment("B", invoke_b)])

    with pytest.raises(AllDeploymentsFailedError) as excinfo:
        router.call([])

    assert set(excinfo.value.deployment_errors) == {"A", "B"}
    router.close()


# --- Feature 5: per-call timeout --------------------------------------------


def test_timeout_triggers_fallback_without_waiting_for_full_sleep():
    def _slow(messages, **kwargs):
        time.sleep(0.3)
        return "too slow"

    slow = _deployment("slow", _slow, max_attempts=1, timeout_seconds=0.05)
    fast = _deployment("fast", Mock(return_value="ok"))
    router = Router([slow, fast])

    start = time.monotonic()
    result = router.call([])
    elapsed = time.monotonic() - start

    assert result.deployment_name == "fast"
    assert elapsed < 0.3
    router.close()


# --- Feature 6: sync thread-safety + lifecycle ------------------------------


def test_context_manager_closes_executor_on_exit():
    d = _deployment("d", Mock(return_value="ok"))
    with Router([d]) as router:
        result = router.call([])
        assert result.raw_response == "ok"

    with pytest.raises(RuntimeError):
        router._executor.submit(lambda: None)


# --- Feature 7: health check + manual breaker reset -------------------------


def test_health_and_reset_breaker():
    calls = {"n": 0}

    def _flaky_then_ok(messages, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise TransientProviderError("x")
        return "ok"

    d = _deployment("d", _flaky_then_ok, max_attempts=1, breaker_fail_max=2, breaker_reset_timeout=60)
    router = Router([d])

    assert router.health() == {"d": {"state": "closed", "fail_counter": 0}}

    for _ in range(2):
        with pytest.raises(AllDeploymentsFailedError):
            router.call([])
    assert router.health()["d"]["state"] == "open"

    router.reset_breaker("d")
    assert router.health()["d"]["state"] == "closed"

    result = router.call([])  # succeeds immediately, no need to wait reset_timeout=60s
    assert result.raw_response == "ok"

    with pytest.raises(ValueError):
        router.reset_breaker("nonexistent")

    router.close()


# --- Feature 8: observability hooks -----------------------------------------


def test_hooks_fire_on_deployment_failure_and_fallback():
    events = []
    router = Router(
        [
            _deployment("A", Mock(side_effect=PermanentProviderError("dead"))),
            _deployment("B", Mock(return_value="ok")),
        ],
        on_deployment_failure=lambda name, exc: events.append(("failure", name, type(exc))),
        on_fallback=lambda frm, to: events.append(("fallback", frm, to)),
    )

    result = router.call([])

    assert result.raw_response == "ok"
    assert ("failure", "A", PermanentProviderError) in events
    assert ("fallback", "A", "B") in events
    router.close()


def test_broken_hook_does_not_break_the_call():
    def bad_hook(*args):
        raise RuntimeError("boom")

    router = Router(
        [_deployment("A", Mock(return_value="ok"))],
        on_deployment_failure=bad_hook,
        on_fallback=bad_hook,
        on_breaker_open=bad_hook,
    )

    result = router.call([])

    assert result.raw_response == "ok"
    router.close()
