import random

import pytest

from support_rag.resilience import CircuitBreaker, CircuitOpenError, backoff_delays, retry


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def boom():
    raise ConnectionError("down")


def test_breaker_opens_fails_fast_and_recovers():
    clock = Clock()
    br = CircuitBreaker("dep", failure_threshold=2, recovery_timeout=10, clock=clock)
    for _ in range(2):
        with pytest.raises(ConnectionError):
            br.call(boom)
    assert br.state == "open"
    called = []
    with pytest.raises(CircuitOpenError):
        br.call(lambda: called.append(1))
    assert not called  # failed fast without calling the dependency
    clock.t = 11
    assert br.call(lambda: "ok") == "ok" and br.state == "closed"


def test_half_open_failure_reopens():
    clock = Clock()
    br = CircuitBreaker("dep", failure_threshold=1, recovery_timeout=5, clock=clock)
    with pytest.raises(ConnectionError):
        br.call(boom)
    clock.t = 6
    with pytest.raises(ConnectionError):
        br.call(boom)
    assert br.state == "open" and br.opened_at == 6


def test_backoff_is_exponential_and_capped():
    delays = backoff_delays(6, base=0.5, factor=2, max_delay=3, jitter=0)
    assert delays == [0.5, 1.0, 2.0, 3.0, 3.0]
    jittered = backoff_delays(3, base=1, jitter=0.1, rng=random.Random(1))
    assert all(0.9 * d <= j <= 1.1 * d for d, j in zip([1, 2], jittered))


def test_retry_succeeds_after_transient_failures():
    calls, slept = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise TimeoutError
        return "done"

    assert retry(flaky, attempts=3, base=0.1, jitter=0, sleep=slept.append) == "done"
    assert slept == [0.1, 0.2]


def test_retry_gives_up_and_never_retries_open_circuit():
    slept = []
    with pytest.raises(ConnectionError):
        retry(boom, attempts=2, sleep=slept.append)
    assert len(slept) == 1

    def open_circuit():
        raise CircuitOpenError("open")

    with pytest.raises(CircuitOpenError):
        retry(open_circuit, attempts=5, sleep=slept.append)
    assert len(slept) == 1
