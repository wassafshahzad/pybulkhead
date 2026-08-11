import json
from dataclasses import dataclass
from typing import Any


@dataclass
class NormalizedResponse:
    text: str
    model: str | None
    input_tokens: int | None
    output_tokens: int | None
    finish_reason: str | None
    raw: Any


def _normalize_bedrock(raw_response: Any) -> NormalizedResponse:
    payload = json.loads(raw_response["body"].read())
    usage = payload.get("usage", {})
    content = payload.get("content") or [{}]
    return NormalizedResponse(
        text=content[0].get("text", ""),
        model=payload.get("model"),
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        finish_reason=payload.get("stop_reason"),
        raw=raw_response,
    )


_NORMALIZERS = {"bedrock": _normalize_bedrock}


def normalize(raw_response: Any, provider: str) -> NormalizedResponse:
    try:
        normalizer = _NORMALIZERS[provider]
    except KeyError:
        raise ValueError(
            f"no normalizer for provider {provider!r}; only {list(_NORMALIZERS)} implemented"
        ) from None
    return normalizer(raw_response)
