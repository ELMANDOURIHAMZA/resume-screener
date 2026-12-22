import asyncio

import pytest

from app.core.decorators import NotFittedError, require_fitted, retry, timed
from app.core.descriptors import Bounded
from app.core.registry import Registry, UnknownEntryError


def test_registry_register_get_and_errors():
    registry: Registry[int] = Registry("number")
    registry.register("One", 1)
    assert registry.get("one") == 1
    assert "ONE" in registry
    assert list(registry) == ["one"]
    assert len(registry) == 1
    with pytest.raises(ValueError):
        registry.register("one", 2)
    with pytest.raises(UnknownEntryError):
        registry.get("two")


def test_timed_wraps_sync_and_async():
    @timed("test.sync")
    def add(a, b):
        return a + b

    @timed()
    async def double(x):
        return 2 * x

    assert add(1, 2) == 3
    assert add.__name__ == "add"
    assert asyncio.run(double(4)) == 8


def test_retry_eventually_succeeds_then_gives_up():
    calls = {"n": 0}

    @retry(times=3, exceptions=(ValueError,), delay=0)
    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ValueError("boom")
        return "ok"

    assert flaky() == "ok"
    assert calls["n"] == 3

    @retry(times=2, exceptions=(ValueError,), delay=0)
    def broken():
        raise ValueError("always")

    with pytest.raises(ValueError):
        broken()
    with pytest.raises(ValueError):
        retry(times=0)


def test_require_fitted_guard():
    class Model:
        is_fitted = False

        @require_fitted
        def predict(self):
            return 1

    model = Model()
    with pytest.raises(NotFittedError):
        model.predict()
    model.is_fitted = True
    assert model.predict() == 1


def test_bounded_descriptor_validates():
    class Params:
        k = Bounded(0, 1)

        def __init__(self, k):
            self.k = k

    assert Params(0.5).k == 0.5
    assert isinstance(Params.__dict__["k"], Bounded)
    with pytest.raises(ValueError):
        Params(2)
    with pytest.raises(TypeError):
        Params("x")
    with pytest.raises(TypeError):
        Params(True)
