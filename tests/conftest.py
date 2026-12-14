import pytest

from cwym_agent.geodata import http_retry


@pytest.fixture(autouse=True)
def no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Keeps retries instant; the recorded delays are available to tests."""

    delays: list[float] = []
    monkeypatch.setattr(http_retry, "_sleep", delays.append)
    return delays
