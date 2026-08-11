import concurrent.futures
import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import pybreaker
import tenacity

from . import errors
from .errors import PermanentProviderError, TransientProviderError
from .providers import Deployment

logger = logging.getLogger(__name__)


class AllDeploymentsFailedError(Exception):
    def __init__(self, deployment_errors: dict[str, Exception]):
        self.deployment_errors = deployment_errors
        super().__init__(f"all {len(deployment_errors)} deployments failed")


@dataclass
class CallResult:
    raw_response: Any
    deployment_name: str
    attempts: int
    failed_attempts: list[tuple[str, str]] = field(default_factory=list)


class Router:
    def __init__(
        self,
        deployments: list[Deployment],
        on_deployment_failure: Callable[[str, Exception], None] | None = None,
        on_fallback: Callable[[str, str], None] | None = None,
        on_breaker_open: Callable[[str], None] | None = None,
    ) -> None:
        self._deployments = deployments
        self._executor = concurrent.futures.ThreadPoolExecutor()
        self._locks = {d.name: threading.Lock() for d in deployments}
        self._on_deployment_failure = on_deployment_failure
        self._on_fallback = on_fallback
        self._on_breaker_open = on_breaker_open

    def __enter__(self) -> "Router":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def close(self) -> None:
        self._executor.shutdown(wait=True)

    def _fire(self, callback: Callable | None, *args: Any) -> None:
        if callback is None:
            return
        try:
            callback(*args)
        except Exception:
            logger.exception("observability callback %r raised", callback)

    def _classified_invoke(self, deployment: Deployment, messages: Any, kwargs: dict) -> Any:
        rc = deployment.retry_config
        try:
            future = self._executor.submit(deployment.invoke, messages, **kwargs)
            return future.result(timeout=rc.timeout_seconds)
        except concurrent.futures.TimeoutError as exc:
            raise TransientProviderError(f"timeout after {rc.timeout_seconds}s") from exc
        except (PermanentProviderError, TransientProviderError):
            raise
        except Exception as exc:
            raise errors.classify_exception(exc) from exc

    def _call_with_retry(self, deployment: Deployment, messages: Any, kwargs: dict) -> tuple[Any, int]:
        rc = deployment.retry_config
        retryer = tenacity.Retrying(
            stop=tenacity.stop_after_attempt(rc.max_attempts),
            wait=tenacity.wait_exponential(multiplier=rc.initial_wait, max=rc.max_wait),
            retry=tenacity.retry_if_exception_type(TransientProviderError),
            reraise=True,
        )
        with self._locks[deployment.name]:
            raw = retryer(
                lambda: deployment.breaker.call(self._classified_invoke, deployment, messages, kwargs)
            )
        return raw, retryer.statistics["attempt_number"]

    def call(self, messages: Any, **kwargs: Any) -> CallResult:
        deployment_errors: dict[str, Exception] = {}
        failed_attempts: list[tuple[str, str]] = []
        previous_name: str | None = None

        for deployment in self._deployments:
            if deployment.breaker.current_state == "open":
                exc = pybreaker.CircuitBreakerError(f"{deployment.name} breaker is open")
                deployment_errors[deployment.name] = exc
                failed_attempts.append((deployment.name, str(exc)))
                self._fire(self._on_breaker_open, deployment.name)
                self._fire(self._on_deployment_failure, deployment.name, exc)
                previous_name = deployment.name
                continue

            try:
                raw, attempts = self._call_with_retry(deployment, messages, kwargs)
            except Exception as exc:
                deployment_errors[deployment.name] = exc
                failed_attempts.append((deployment.name, str(exc)))
                self._fire(self._on_deployment_failure, deployment.name, exc)
                if isinstance(exc, pybreaker.CircuitBreakerError):
                    self._fire(self._on_breaker_open, deployment.name)
                previous_name = deployment.name
                continue

            if previous_name is not None:
                self._fire(self._on_fallback, previous_name, deployment.name)
            return CallResult(
                raw_response=raw,
                deployment_name=deployment.name,
                attempts=attempts,
                failed_attempts=failed_attempts,
            )

        raise AllDeploymentsFailedError(deployment_errors)

    def health(self) -> dict[str, dict]:
        return {
            d.name: {"state": d.breaker.current_state, "fail_counter": d.breaker.fail_counter}
            for d in self._deployments
        }

    def reset_breaker(self, deployment_name: str) -> None:
        for d in self._deployments:
            if d.name == deployment_name:
                d.breaker.close()
                return
        raise ValueError(f"unknown deployment: {deployment_name}")
