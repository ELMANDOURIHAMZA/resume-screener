"""Validated attributes implemented as data descriptors."""

from __future__ import annotations

from typing import Any


class Bounded:
    """A numeric attribute that must stay within ``[low, high]``.

    Used for hyper-parameters such as BM25's ``k1`` and ``b``: an invalid value
    fails at assignment time instead of producing silent nonsense later.
    """

    def __init__(self, low: float = float("-inf"), high: float = float("inf")) -> None:
        self.low = low
        self.high = high
        self.name = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name
        self.private_name = f"_{name}"

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        return getattr(instance, self.private_name)

    def __set__(self, instance: Any, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{self.name} must be a number, got {type(value).__name__}")
        if not self.low <= value <= self.high:
            raise ValueError(f"{self.name} must be in [{self.low}, {self.high}], got {value}")
        setattr(instance, self.private_name, float(value))
