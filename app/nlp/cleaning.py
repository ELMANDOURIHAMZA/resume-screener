"""Composable text cleaning.

Each step is a small callable object; steps compose with the ``|`` operator into
a :class:`CleaningPipeline`, which applies them with :func:`functools.reduce`.
The same pipeline runs inside the scikit-learn model (via
:class:`TextCleanerTransformer`), so training and serving always see exactly the
same preprocessing.
"""

from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Iterable
from functools import reduce

from sklearn.base import BaseEstimator, TransformerMixin


class TextCleaner(ABC):
    """One cleaning step: a pure function from text to text."""

    @abstractmethod
    def __call__(self, text: str) -> str: ...

    def __or__(self, other: TextCleaner) -> CleaningPipeline:
        return CleaningPipeline(self, other)

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class CleaningPipeline(TextCleaner):
    """An ordered sequence of cleaning steps, itself usable as a step."""

    def __init__(self, *steps: TextCleaner) -> None:
        flat: list[TextCleaner] = []
        for step in steps:
            flat.extend(step.steps if isinstance(step, CleaningPipeline) else (step,))
        self.steps: tuple[TextCleaner, ...] = tuple(flat)

    def __call__(self, text: str) -> str:
        return reduce(lambda acc, step: step(acc), self.steps, text)

    def __len__(self) -> int:
        return len(self.steps)

    def __repr__(self) -> str:
        return " | ".join(map(repr, self.steps))


class UnicodeNormalizer(TextCleaner):
    def __call__(self, text: str) -> str:
        text = unicodedata.normalize("NFKD", text)
        return "".join(ch for ch in text if not unicodedata.combining(ch))


class Lowercaser(TextCleaner):
    def __call__(self, text: str) -> str:
        return text.lower()


class ContactInfoRemover(TextCleaner):
    """Drop emails, URLs and phone numbers: they carry no skill signal and are personal data."""

    _PATTERN = re.compile(
        r"\S+@\S+\.\S+"  # emails
        r"|(?:https?://|www\.)\S+"  # urls
        r"|\+?\d[\d\s().-]{7,}\d"  # phone numbers
    )

    def __call__(self, text: str) -> str:
        return self._PATTERN.sub(" ", text)


class TechTermNormalizer(TextCleaner):
    """Protect technical terms that the punctuation filter would otherwise destroy."""

    _REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
        (re.compile(pattern), replacement)
        for pattern, replacement in (
            (r"c\+\+", " cplusplus "),
            (r"c#", " csharp "),
            (r"f#", " fsharp "),
            (r"\.net\b", " dotnet "),
            (r"\bnode\.js\b", " nodejs "),
            (r"\bvue\.js\b", " vuejs "),
            (r"\breact\.js\b", " react "),
            (r"\bci/cd\b", " cicd "),
            (r"\ba/b\b", " ab "),
            (r"\bmicrosoft office\b", " msoffice "),
        )
    )

    def __call__(self, text: str) -> str:
        return reduce(lambda acc, rule: rule[0].sub(rule[1], acc), self._REPLACEMENTS, text)


class NonAlphaRemover(TextCleaner):
    _PATTERN = re.compile(r"[^a-z\s]")

    def __call__(self, text: str) -> str:
        return self._PATTERN.sub(" ", text)


class ShortTokenFilter(TextCleaner):
    """Remove one-letter tokens (left-overs of bullets, initials, broken words)."""

    def __init__(self, min_length: int = 2, keep: Iterable[str] = ("r", "c")) -> None:
        self.min_length = min_length
        self.keep = frozenset(keep)

    def __call__(self, text: str) -> str:
        return " ".join(
            filter(lambda token: len(token) >= self.min_length or token in self.keep, text.split())
        )

    def __repr__(self) -> str:
        return f"ShortTokenFilter(min_length={self.min_length})"


def default_cleaner() -> CleaningPipeline:
    return (
        UnicodeNormalizer()
        | Lowercaser()
        | ContactInfoRemover()
        | TechTermNormalizer()
        | NonAlphaRemover()
        | ShortTokenFilter()
    )


class TextCleanerTransformer(BaseEstimator, TransformerMixin):
    """scikit-learn adapter so cleaning is part of the persisted model pipeline."""

    def __init__(self, cleaner: TextCleaner | None = None) -> None:
        self.cleaner = cleaner

    def fit(self, X: Iterable[str], y: object = None) -> TextCleanerTransformer:
        return self

    def transform(self, X: Iterable[str]) -> list[str]:
        cleaner = self.cleaner or default_cleaner()
        return list(map(cleaner, map(str, X)))
