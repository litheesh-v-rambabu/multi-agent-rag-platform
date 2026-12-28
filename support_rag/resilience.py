"""Circuit breaker and retry with exponential backoff and jitter, used for every call that
crosses a network boundary (service to service, and calls to hosted LLM providers)."""
from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TypeVar

T = TypeVar("T")


class CircuitOpenError(RuntimeError):
    """Raised without calling the dependency while the breaker is open."""


@dataclass
class CircuitBreaker:
    """Closed -> open after ``failure_threshold`` consecutive failures. While open, calls fail
    fast. After ``recovery_timeout`` seconds one trial call is let through (half-open); success
    closes the breaker, failure opens it again."""

    name: str
    failure_threshold: int = 5
    recovery_timeout: float = 30.0
    clock: Callable[[], float] = time.monotonic
    state: str = "closed"
    failures: int = 0
    opened_at: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _before(self) -> None:
        with self._lock:
            if self.state == "open":
                if self.clock() - self.opened_at >= self.recovery_timeout:
                    self.state = "half_open"
                else:
                    raise CircuitOpenError(f"circuit '{self.name}' is open")

    def _on_success(self) -> None:
        with self._lock:
            self.state, self.failures = "closed", 0

    def _on_failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.state == "half_open" or self.failures >= self.failure_threshold:
                self.state, self.opened_at = "open", self.clock()

    def call(self, fn: Callable[..., T], *args, **kwargs) -> T:
        self._before()
        try:
            result = fn(*args, **kwargs)
        except Exception:
            self._on_failure()
            raise
        self._on_success()
        return result

    def snapshot(self) -> dict:
        return {"name": self.name, "state": self.state, "failures": self.failures}


def backoff_delays(attempts: int, base: float = 0.2, factor: float = 2.0, max_delay: float = 5.0,
                   jitter: float = 0.1, rng: random.Random | None = None) -> list[float]:
    """Delays slept between attempts: base * factor**n, capped, with +/- ``jitter`` fraction."""
    rng = rng or random.Random()
    out = []
    for n in range(max(0, attempts - 1)):
        d = min(max_delay, base * factor ** n)
        out.append(d * (1 + rng.uniform(-jitter, jitter)))
    return out


def retry(fn: Callable[[], T], attempts: int = 3, base: float = 0.2, factor: float = 2.0, max_delay: float = 5.0,
          jitter: float = 0.1, retry_on: tuple[type[BaseException], ...] = (Exception,),
          sleep: Callable[[float], None] = time.sleep, rng: random.Random | None = None) -> T:
    """Call ``fn`` up to ``attempts`` times. An open circuit is never retried: failing fast is
    the point of the breaker."""
    delays = backoff_delays(attempts, base, factor, max_delay, jitter, rng)
    for attempt in range(attempts):
        try:
            return fn()
        except CircuitOpenError:
            raise
        except retry_on:
            if attempt == attempts - 1:
                raise
            sleep(delays[attempt])
    raise AssertionError("unreachable")
