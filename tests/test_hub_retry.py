"""Tests for rate-limit-aware Hugging Face dataset loading."""

from types import SimpleNamespace

import pytest

from reliabilitylab.data.hub import (
    MAX_WAIT_SECONDS,
    load_hub_dataset,
    rate_limit_wait_seconds,
)


class FakeHTTPError(Exception):
    def __init__(self, status_code, headers=None):
        super().__init__(f"HTTP {status_code}")
        self.response = SimpleNamespace(
            status_code=status_code,
            headers=headers or {},
        )


def make_loader(outcomes):
    calls = []

    def loader(name, *args, **kwargs):
        calls.append((name, args, kwargs))
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    return loader, calls


def test_retries_after_rate_limit_and_honours_retry_after():
    loader, calls = make_loader(
        [FakeHTTPError(429, {"Retry-After": "12"}), "dataset"]
    )
    waits = []

    result = load_hub_dataset(
        "DeepPavlov/hwu64",
        loader=loader,
        sleep=waits.append,
    )

    assert result == "dataset"
    assert len(calls) == 2
    assert calls[0][0] == "DeepPavlov/hwu64"
    assert waits == [12.0]


def test_non_rate_limit_errors_are_not_retried():
    loader, calls = make_loader([FakeHTTPError(404), "unused"])

    with pytest.raises(FakeHTTPError):
        load_hub_dataset("missing", loader=loader, sleep=lambda _: None)

    assert len(calls) == 1


def test_gives_up_after_max_attempts():
    loader, calls = make_loader([FakeHTTPError(429) for _ in range(3)])
    waits = []

    with pytest.raises(FakeHTTPError):
        load_hub_dataset(
            "busy",
            max_attempts=3,
            loader=loader,
            sleep=waits.append,
        )

    assert len(calls) == 3
    assert len(waits) == 2


def test_rate_limit_found_in_exception_cause_and_wait_is_capped():
    try:
        try:
            raise FakeHTTPError(429, {"Retry-After": "9999"})
        except FakeHTTPError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert rate_limit_wait_seconds(outer) == MAX_WAIT_SECONDS


def test_plain_errors_have_no_rate_limit_wait():
    assert rate_limit_wait_seconds(ValueError("boom")) is None


def test_max_attempts_must_be_positive():
    with pytest.raises(ValueError):
        load_hub_dataset("x", max_attempts=0, loader=lambda *_: None)
