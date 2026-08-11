try:
    from botocore.exceptions import (
        ClientError,
        ConnectTimeoutError,
        EndpointConnectionError,
        ReadTimeoutError,
    )
except ImportError:
    ClientError = ConnectTimeoutError = EndpointConnectionError = ReadTimeoutError = ()


class TransientProviderError(Exception): ...
class PermanentProviderError(Exception): ...


_PERMANENT_STATUS_CODES = {400, 401, 403, 404, 422}

_THROTTLING_ERROR_CODES = {
    "ThrottlingException",
    "TooManyRequestsException",
    "RequestLimitExceeded",
    "ProvisionedThroughputExceededException",
}


def _status_code_of(exc: Exception) -> int | None:
    if isinstance(exc, ClientError):
        return exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    for attr in ("status_code", "http_status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def _botocore_error_code_of(exc: Exception) -> str | None:
    if isinstance(exc, ClientError):
        return exc.response.get("Error", {}).get("Code")
    return None


def classify_exception(exc: Exception) -> Exception:
    if isinstance(exc, (PermanentProviderError, TransientProviderError)):
        return exc

    if isinstance(exc, (TimeoutError, EndpointConnectionError, ConnectTimeoutError, ReadTimeoutError)):
        return TransientProviderError(str(exc))

    # AWS sometimes reports throttling as HTTP 400 with this error code
    # rather than 429, so check it before falling back to status codes.
    if _botocore_error_code_of(exc) in _THROTTLING_ERROR_CODES:
        return TransientProviderError(str(exc))

    if _status_code_of(exc) in _PERMANENT_STATUS_CODES:
        return PermanentProviderError(str(exc))

    # Everything else (408/429/5xx, and anything unrecognized) is treated
    # as transient: retrying a bounded number of times is cheaper than
    # silently giving up on a deployment forever.
    return TransientProviderError(str(exc))
