import json
from dataclasses import dataclass, field
from typing import Any
from collections.abc import Callable

import boto3
import pybreaker


@dataclass
class RetryConfig:
    max_attempts: int = 3
    initial_wait: float = 0.5
    max_wait: float = 8.0
    breaker_fail_max: int = 5
    breaker_reset_timeout: int = 60
    timeout_seconds: float = 30.0


@dataclass
class Deployment:
    name: str
    invoke: Callable[..., Any]
    provider: str = "bedrock"
    model: str | None = None
    retry_config: RetryConfig = field(default_factory=RetryConfig)
    metadata: dict[str, Any] = field(default_factory=dict)
    breaker_storage: pybreaker.CircuitBreakerStorage | None = None
    breaker: pybreaker.CircuitBreaker = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.breaker = pybreaker.CircuitBreaker(
            fail_max=self.retry_config.breaker_fail_max,
            reset_timeout=self.retry_config.breaker_reset_timeout,
            name=self.name,
            state_storage=self.breaker_storage,
        )


def make_bedrock_invoke(
    model_id: str, region_name: str = "us-east-1", **boto_kwargs: Any
) -> Callable[..., Any]:
    client = boto3.client("bedrock-runtime", region_name=region_name, **boto_kwargs)

    def _invoke(messages: list[dict], **kwargs: Any) -> Any:
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": kwargs.pop("max_tokens", 1024),
            "messages": messages,
            **kwargs,
        }
        return client.invoke_model(
            modelId=model_id,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json",
        )

    return _invoke
