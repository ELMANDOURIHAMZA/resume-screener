import io

import pytest

from app.nlp.cleaning import (
    CleaningPipeline,
    Lowercaser,
    ShortTokenFilter,
    TextCleanerTransformer,
    default_cleaner,
)
from app.nlp.readers import (
    DocumentReader,
    DocumentReadError,
    DocxReader,
    HtmlReader,
    PdfReader,
    PlainTextReader,
    UnsupportedDocumentError,
    html_to_text,
)
from app.nlp.skills import SkillExtractor


def test_default_cleaner_normalises_and_protects_tech_terms():
    text = "Senior C++ & C# dev, .NET; Node.js — contact: jane.doe@mail.com +1 (555) 123-4567 https://x.io"
    cleaned = default_cleaner()(text)
    assert "cplusplus" in cleaned and "csharp" in cleaned and "dotnet" in cleaned and "nodejs" in cleaned
    assert "mail" not in cleaned and "555" not in cleaned and "https" not in cleaned
    assert cleaned == cleaned.lower()


def test_pipeline_composition_flattens_and_reprs():
    pipeline = Lowercaser() | ShortTokenFilter(min_length=3)
    assert isinstance(pipeline, CleaningPipeline)
    combined = pipeline | Lowercaser()
    assert len(combined) == 3
    assert pipeline("AB Cde FGHI") == "cde fghi"
    assert "ShortTokenFilter" in repr(pipeline)


def test_cleaner_transformer_is_sklearn_compatible():
    transformer = TextCleanerTransformer()
    assert transformer.fit(["x"]) is transformer
    assert transformer.transform(["Hello WORLD"]) == ["hello world"]


def test_skill_extractor_finds_multiword_skills_and_compares():
    extractor = SkillExtractor()
    found = extractor.extract("Experienced in Machine Learning, Python, SQL and C++; CI/CD with Docker.")
    assert {"machine learning", "python", "sql", "cplusplus", "cicd", "docker"} <= found
    match = extractor.compare(frozenset({"python", "aws"}), found)
    assert match.matched == ("python",) and match.missing == ("aws",)
    assert match.coverage == 0.5
    assert "python" in extractor.vocabulary


def test_reader_dispatch_by_extension():
    assert isinstance(DocumentReader.for_filename("cv.PDF"), PdfReader)
    assert isinstance(DocumentReader.for_filename("cv.txt"), PlainTextReader)
    assert isinstance(DocumentReader.for_filename("cv.htm"), HtmlReader)
    assert isinstance(DocumentReader.for_filename("cv.docx"), DocxReader)
    with pytest.raises(UnsupportedDocumentError):
        DocumentReader.for_filename("cv.exe")


def test_text_and_html_readers():
    assert PlainTextReader().read_bytes("Café  developer\n".encode()) == "Café developer"
    assert PlainTextReader().read_bytes(b"\xe9t\xe9") == "été"
    assert html_to_text("<p>Hello <b>world</b><script>x()</script></p>") == "Hello world"
    assert HtmlReader().read_bytes(b"<div>Chef <i>pastry</i></div>") == "Chef pastry"
    with pytest.raises(DocumentReadError):
        PlainTextReader().read_bytes(b"")


def test_pdf_reader_round_trip():
    import pymupdf

    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "Python developer with Docker experience")
    data = document.tobytes()
    assert "Python developer" in PdfReader().read_bytes(data)
    with pytest.raises(DocumentReadError):
        PdfReader().read_bytes(b"not a pdf")


def test_docx_reader_round_trip():
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("Registered nurse, patient care")
    buffer = io.BytesIO()
    document.save(buffer)
    assert "patient care" in DocxReader().read_bytes(buffer.getvalue())
