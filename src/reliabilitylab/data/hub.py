"""Rate-limit-aware loading of Hugging Face Hub datasets.

Several ReliabilityLab workflows start at the same time on every pull
request push, and each one downloads intent datasets from the Hugging
Face Hub. Anonymous Hub clients share a per-IP request budget, so a
burst of parallel jobs on GitHub-hosted runners can receive
``429 Too Many Requests`` and abort an otherwise healthy experiment.

``load_hub_dataset`` wraps ``datasets.load_dataset`` and retries only
on HTTP 429, waiting for the interval the Hub asks for. Every other
error is raised immediately, so genuine failures still fail fast.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

RATE_LIMIT_STATUS = 429
DEFAULT_MAX_ATTEMPTS = 4
DEFAULT_WAIT_SECONDS = 60.0
MAX_WAIT_SECONDS = 330.0


def _iter_exception_chain(
    exc: BaseException,
):
    """Yield an exception and its causes, guarding against cycles."""

    seen: set[int] = set()
    current: BaseException | None = exc

    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def rate_limit_wait_seconds(
    exc: BaseException,
) -> float | None:
    """Return the wait in seconds if ``exc`` is a Hub rate limit, else None."""

    for error in _iter_exception_chain(exc):
        response = getattr(error, "response", None)

        if getattr(response, "status_code", None) != RATE_LIMIT_STATUS:
            continue

        headers = getattr(response, "headers", None) or {}
        retry_after = headers.get("Retry-After")

        try:
            wait = float(retry_after)
        except (TypeError, ValueError):
            wait = DEFAULT_WAIT_SECONDS

        return min(max(wait, 1.0), MAX_WAIT_SECONDS)

    return None


def load_hub_dataset(
    name: str,
    *args: Any,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    loader: Callable[..., Any] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    **kwargs: Any,
) -> Any:
    """Call ``datasets.load_dataset`` with retries on Hub rate limits."""

    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    if loader is None:
        from datasets import load_dataset

        loader = load_dataset

    for attempt in range(1, max_attempts + 1):
        try:
            return loader(name, *args, **kwargs)
        except Exception as exc:
            wait = rate_limit_wait_seconds(exc)

            if wait is None or attempt == max_attempts:
                raise

            print(
                f"Hugging Face Hub rate limit while loading {name} "
                f"(attempt {attempt} of {max_attempts}); "
                f"retrying in {wait:.0f} s",
                flush=True,
            )
            sleep(wait)

    raise AssertionError("unreachable")
