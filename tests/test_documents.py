from io import BytesIO

import pytest
from docx import Document

from rag.documents import DocumentError, read_document, read_path, split_text


def make_docx() -> bytes:
    document = Document()
    document.add_paragraph("Introduction paragraph.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Database", "Type"
    table.cell(1, 0).text, table.cell(1, 1).text = "FAISS", "Library"
    document.add_paragraph("Closing paragraph.")
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_reads_utf8_text_with_bom():
    assert read_document("notes.txt", "﻿Café notes".encode("utf-8")) == "Café notes"


def test_falls_back_for_non_utf8_text():
    assert read_document("notes.TXT", "Café".encode("cp1252")) == "Café"


def test_reads_markdown_as_text():
    assert read_document("README.md", b"# Title\n\nBody") == "# Title\n\nBody"


def test_reads_docx_paragraphs_and_tables_in_order():
    text = read_document("report.docx", make_docx())
    assert text.splitlines() == ["Introduction paragraph.", "Database | Type", "FAISS | Library", "Closing paragraph."]


def test_normalizes_whitespace():
    assert read_document("a.txt", b"line one  \r\n\r\n\r\n\r\nline two\x00") == "line one\n\nline two"


@pytest.mark.parametrize(
    "name, data, message",
    [
        ("slides.pptx", b"x", "Unsupported file type"),
        ("broken.pdf", b"not a pdf", "Could not read the PDF"),
        ("broken.docx", b"not a zip", "Could not read the Word document"),
        ("empty.txt", b"   \n\n ", "No text could be extracted"),
    ],
)
def test_bad_files_raise_document_error(name, data, message):
    with pytest.raises(DocumentError, match=message):
        read_document(name, data)


def test_read_path(tmp_path):
    path = tmp_path / "doc.txt"
    path.write_text("hello", encoding="utf-8")
    assert read_path(path) == "hello"


def test_split_text_respects_size_and_drops_blank_chunks():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(10))
    chunks = split_text(text, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(0 < len(chunk) <= 200 for chunk in chunks)
    assert all(chunk == chunk.strip() for chunk in chunks)
