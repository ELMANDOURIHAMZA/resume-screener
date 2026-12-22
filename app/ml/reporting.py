"""Small fluent Markdown builder and the confusion-matrix figure."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np


class MarkdownDocument:
    def __init__(self) -> None:
        self._blocks: list[str] = []

    def heading(self, text: str, level: int = 2) -> Self:
        self._blocks.append(f"{'#' * level} {text}")
        return self

    def paragraph(self, *lines: str) -> Self:
        self._blocks.append("\n".join(lines))
        return self

    def bullets(self, items: Iterable[str]) -> Self:
        self._blocks.append("\n".join(f"- {item}" for item in items))
        return self

    def table(self, headers: Sequence[str], rows: Iterable[Sequence[Any]], align: str | None = None) -> Self:
        align = align or "l" + "r" * (len(headers) - 1)
        separator = ["---:" if a == "r" else "---" for a in align]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(separator) + " |",
            *("| " + " | ".join(map(_fmt, row)) + " |" for row in rows),
        ]
        self._blocks.append("\n".join(lines))
        return self

    def image(self, alt: str, path: str) -> Self:
        self._blocks.append(f"![{alt}]({path})")
        return self

    def render(self) -> str:
        return "\n\n".join(self._blocks) + "\n"

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render(), encoding="utf-8")
        return path


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def pct(value: float) -> str:
    return f"{value * 100:.1f} %"


def plot_confusion_matrix(matrix: np.ndarray, labels: Sequence[str], path: Path, title: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals > 0)
    fig, ax = plt.subplots(figsize=(13, 11))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("Catégorie prédite")
    ax.set_ylabel("Catégorie réelle")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if matrix[i, j]:
                color = "white" if normalized[i, j] > 0.5 else "black"
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=7, color=color)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Rappel par ligne")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
