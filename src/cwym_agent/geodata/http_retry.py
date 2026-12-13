"""One bounded retry for transient HTTP failures of upstream geodata services."""

import logging
import time

import httpx

from cwym_agent import observability

logger = logging.getLogger(__name__)

TRANSIENT_EXCEPTIONS = (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError)
TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})
BACKOFF = 0.75
_sleep = time.sleep  # patched in tests


def _default_budget(client: httpx.Client) -> float | None:
    timeout = client.timeout
    return timeout.read if timeout.read is not None else timeout.pool


def send_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    retry_404: bool = False,
    budget: float | None = None,
    **kwargs,
) -> httpx.Response:
    """Sends the request, retrying once on a transient failure.

    ``retry_404`` is for services that answer 404 under load (WFS/OAF behind a
    proxy). The retry is skipped when the first attempt already used more than
    half of the time budget, so the worst case stays near 1.5x the timeout.
    Never calls ``raise_for_status``; callers keep their own error handling."""

    if budget is None:
        budget = _default_budget(client)
    start = time.monotonic()
    reason: str
    try:
        response = client.request(method, url, **kwargs)
    except TRANSIENT_EXCEPTIONS as exc:
        if budget is not None and time.monotonic() - start > budget / 2:
            raise
        reason = type(exc).__name__
    else:
        status = response.status_code
        if status not in TRANSIENT_STATUSES and not (retry_404 and status == 404):
            return response
        if budget is not None and time.monotonic() - start > budget / 2:
            return response
        reason = str(status)

    host = httpx.URL(url).host
    logger.warning("retrying %s %s after %s (attempt 2/2)", method, host, reason)
    observability.note(f"http retry: {method} {host} {reason}")
    _sleep(BACKOFF)
    return client.request(method, url, **kwargs)
