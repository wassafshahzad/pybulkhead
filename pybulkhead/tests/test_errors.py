from botocore.exceptions import ClientError, EndpointConnectionError

from pybulkhead.errors import (
    PermanentProviderError,
    TransientProviderError,
    classify_exception,
)


def _client_error(status: int, code: str = "SomeError") -> ClientError:
    return ClientError(
        {
            "Error": {"Code": code, "Message": "boom"},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        "InvokeModel",
    )


def test_permanent_status_codes_classify_as_permanent():
    for status in (400, 401, 403, 404, 422):
        assert isinstance(classify_exception(_client_error(status)), PermanentProviderError)


def test_transient_status_codes_classify_as_transient():
    for status in (408, 429, 500, 503):
        assert isinstance(classify_exception(_client_error(status)), TransientProviderError)


def test_throttling_error_code_is_transient_even_with_permanent_status():
    exc = _client_error(400, code="ThrottlingException")
    assert isinstance(classify_exception(exc), TransientProviderError)


def test_connection_and_timeout_errors_are_transient():
    conn_exc = EndpointConnectionError(endpoint_url="https://example.com")
    assert isinstance(classify_exception(conn_exc), TransientProviderError)
    assert isinstance(classify_exception(TimeoutError()), TransientProviderError)


def test_unrecognized_exception_defaults_to_transient():
    assert isinstance(classify_exception(ValueError("weird")), TransientProviderError)


def test_already_classified_exception_passes_through_unchanged():
    permanent = PermanentProviderError("boom")
    assert classify_exception(permanent) is permanent

    transient = TransientProviderError("boom")
    assert classify_exception(transient) is transient
