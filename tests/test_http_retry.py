"""Unit tests for ``send_with_retry`` against a MockTransport that fails first."""

import logging

import httpx
import pytest

from cwym_agent.geodata import http_retry
from cwym_agent.geodata.http_retry import BACKOFF, send_with_retry


def _client(outcomes: list, calls: list[int]) -> httpx.Client:
    """Each request pops the next outcome: an int status or an exception."""

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return httpx.Response(outcome)

    return httpx.Client(transport=httpx.MockTransport(handler), timeout=10.0)


@pytest.mark.parametrize(
    "failure",
    [503, 429, httpx.ReadTimeout("t"), httpx.RemoteProtocolError("p"), httpx.ConnectError("c")],
)
def test_recovers_after_one_transient_failure(failure, no_retry_sleep):
    calls: list[int] = []

    response = send_with_retry(_client([failure, 200], calls), "GET", "http://x/a")

    assert response.status_code == 200
    assert len(calls) == 2
    assert no_retry_sleep == [BACKOFF]


def test_404_only_retried_when_asked(no_retry_sleep):
    calls: list[int] = []
    assert send_with_retry(_client([404, 200], calls), "GET", "http://x/a").status_code == 404
    assert len(calls) == 1 and no_retry_sleep == []

    calls.clear()
    assert send_with_retry(_client([404, 200], calls), "GET", "http://x/a", retry_404=True).status_code == 200
    assert len(calls) == 2


def test_400_is_not_retried(no_retry_sleep):
    calls: list[int] = []

    response = send_with_retry(_client([400, 200], calls), "GET", "http://x/a", retry_404=True)

    assert response.status_code == 400 and len(calls) == 1 and no_retry_sleep == []


def test_fails_twice_returns_last_response():
    calls: list[int] = []

    response = send_with_retry(_client([503, 503, 200], calls), "GET", "http://x/a")

    assert response.status_code == 503 and len(calls) == 2


def test_fails_twice_raises_last_exception():
    calls: list[int] = []

    with pytest.raises(httpx.ReadTimeout):
        send_with_retry(_client([httpx.ReadTimeout("a"), httpx.ReadTimeout("b"), 200], calls), "GET", "http://x/a")

    assert len(calls) == 2


def test_no_retry_when_first_attempt_used_over_half_the_budget(monkeypatch, no_retry_sleep):
    calls: list[int] = []
    clock = iter([0.0, 6.0, 6.0, 6.0])
    monkeypatch.setattr(http_retry.time, "monotonic", lambda: next(clock))

    response = send_with_retry(_client([503, 200], calls), "GET", "http://x/a")

    assert response.status_code == 503 and len(calls) == 1 and no_retry_sleep == []


def test_exception_not_retried_when_budget_used(monkeypatch):
    calls: list[int] = []
    clock = iter([0.0, 6.0, 6.0])
    monkeypatch.setattr(http_retry.time, "monotonic", lambda: next(clock))

    with pytest.raises(httpx.ReadTimeout):
        send_with_retry(_client([httpx.ReadTimeout("a"), 200], calls), "GET", "http://x/a")

    assert len(calls) == 1


def test_retry_is_logged(caplog):
    with caplog.at_level(logging.WARNING, logger="cwym_agent.geodata.http_retry"):
        send_with_retry(_client([503, 200], []), "GET", "http://host.example/a")

    assert "retrying GET host.example after 503 (attempt 2/2)" in caplog.text
