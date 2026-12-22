"""Reusable decorators: timing with Prometheus metrics, retries, and fitted-state guards."""

from __future__ import annotations

import functools
import inspect
import logging
import time
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar

from prometheus_client import Histogram

P = ParamSpec("P")
R = TypeVar("R")

logger = logging.getLogger(__name__)

OPERATION_SECONDS = Histogram(
    "resume_screener_operation_seconds",
    "Duration of instrumented operations",
    labelnames=("operation",),
)


class NotFittedError(RuntimeError):
    """Raised when a component is used before ``fit`` was called."""


def timed(operation: str | None = None) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Measure a function's duration, log it and record it in a Prometheus histogram.

    Works on both regular and ``async`` functions.
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        label = operation or func.__qualname__
        histogram = OPERATION_SECONDS.labels(operation=label)

        def _record(start: float) -> None:
            elapsed = time.perf_counter() - start
            histogram.observe(elapsed)
            logger.debug("%s took %.1f ms", label, elapsed * 1000)

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                start = time.perf_counter()
                try:
                    return await func(*args, **kwargs)
                finally:
                    _record(start)

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                _record(start)

        return wrapper

    return decorator


def retry(
    times: int = 3,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
    delay: float = 0.5,
    backoff: float = 2.0,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Retry a flaky call (for example a model download) with exponential backoff."""
    if times < 1:
        raise ValueError("times must be >= 1")

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            wait = delay
            for attempt in range(1, times + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    if attempt == times:
                        raise
                    logger.warning("%s failed (%s), retry %d/%d", func.__qualname__, exc, attempt, times)
                    time.sleep(wait)
                    wait *= backoff
            raise AssertionError("unreachable")

        return wrapper

    return decorator


def require_fitted(method: Callable[P, R]) -> Callable[P, R]:
    """Guard a method so it fails clearly when its object has not been fitted."""

    @functools.wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        self = args[0]
        if not getattr(self, "is_fitted", False):
            raise NotFittedError(f"{type(self).__name__}.{method.__name__} called before fit()")
        return method(*args, **kwargs)

    return wrapper
