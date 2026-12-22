"""Document readers: turn uploaded files into plain text.

Each reader declares the extensions it handles; subclassing registers it, and
:meth:`DocumentReader.for_filename` picks the right one (polymorphic dispatch on
the file type).
"""

from __future__ import annotations

import io
from abc import ABC, abstractmethod
from html.parser import HTMLParser
from pathlib import Path
from typing import ClassVar

from app.core.registry import Registry, UnknownEntryError


class UnsupportedDocumentError(ValueError):
    """The file type has no registered reader."""


class DocumentReadError(ValueError):
    """The file could not be decoded (corrupt, encrypted, empty...)."""


class DocumentReader(ABC):
    registry: ClassVar[Registry[type[DocumentReader]]] = Registry("document reader")
    extensions: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        for extension in cls.extensions:
            DocumentReader.registry.register(extension, cls)

    @abstractmethod
    def _extract(self, data: bytes) -> str: ...

    def read_bytes(self, data: bytes) -> str:
        if not data:
            raise DocumentReadError("empty file")
        try:
            text = self._extract(data)
        except DocumentReadError:
            raise
        except Exception as exc:  # third-party parsers raise many exception types
            raise DocumentReadError(f"{type(self).__name__} could not read the file: {exc}") from exc
        return " ".join(text.split())

    def read_path(self, path: str | Path) -> str:
        return self.read_bytes(Path(path).read_bytes())

    @classmethod
    def for_filename(cls, filename: str) -> DocumentReader:
        extension = Path(filename).suffix.lower()
        try:
            reader_cls = cls.registry.get(extension)
        except UnknownEntryError:
            supported = ", ".join(cls.registry.names())
            raise UnsupportedDocumentError(
                f"unsupported file type '{extension}' (supported: {supported})"
            ) from None
        return reader_cls()


class PlainTextReader(DocumentReader):
    extensions = (".txt", ".md")

    def _extract(self, data: bytes) -> str:
        for encoding in ("utf-8", "latin-1"):
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise DocumentReadError("undecodable text file")


class _TextCollector(HTMLParser):
    _SKIP = frozenset({"script", "style"})

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self._SKIP:
            self._skipping += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skipping:
            self._skipping -= 1

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self.parts.append(data)


class HtmlReader(DocumentReader):
    extensions = (".html", ".htm")

    def _extract(self, data: bytes) -> str:
        return html_to_text(PlainTextReader()._extract(data))


def html_to_text(markup: str) -> str:
    collector = _TextCollector()
    collector.feed(markup)
    collector.close()
    return " ".join(" ".join(collector.parts).split())


class PdfReader(DocumentReader):
    extensions = (".pdf",)

    def _extract(self, data: bytes) -> str:
        import pymupdf

        with pymupdf.open(stream=data, filetype="pdf") as document:
            if document.needs_pass:
                raise DocumentReadError("encrypted PDF")
            return "\n".join(page.get_text() for page in document)


class DocxReader(DocumentReader):
    extensions = (".docx",)

    def _extract(self, data: bytes) -> str:
        try:
            import docx
        except ImportError as exc:
            raise DocumentReadError("python-docx is not installed") from exc
        document = docx.Document(io.BytesIO(data))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
