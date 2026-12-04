"""Read PDF, Word and text files into plain text, and split text into chunks."""

from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md")


class DocumentError(ValueError):
    """The file could not be read, or contains no text. The message is safe to show to users."""


def read_path(path: str | Path) -> str:
    path = Path(path)
    return read_document(path.name, path.read_bytes())


def read_document(name: str, data: bytes) -> str:
    """Extract the text of a file, choosing the reader by file extension."""
    extension = Path(name).suffix.lower()
    if extension == ".pdf":
        text = _read_pdf(data)
    elif extension == ".docx":
        text = _read_docx(data)
    elif extension in (".txt", ".md"):
        text = _decode_text(data)
    else:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise DocumentError(f"Unsupported file type '{extension or name}'. Supported types: {supported}.")

    text = _normalize(text)
    if not text:
        hint = " If it is a scanned PDF, run it through OCR first." if extension == ".pdf" else ""
        raise DocumentError(f"No text could be extracted from '{name}'.{hint}")
    return text


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph, then sentence, then word breaks."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")  # never fails: every byte maps to a character


def _read_pdf(data: bytes) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError("This PDF is password-protected. Remove the password and upload it again.")
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except DocumentError:
        raise
    except Exception as exc:  # pypdf raises many exception types for damaged files
        raise DocumentError(f"Could not read the PDF: {exc}") from exc


def _read_docx(data: bytes) -> str:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        document = Document(BytesIO(data))
    except Exception as exc:  # python-docx raises zip and package errors for invalid files
        raise DocumentError(
            "Could not read the Word document. Only .docx files are supported; save .doc files as .docx first."
        ) from exc

    # Walk the body in order so table text stays next to the paragraphs around it.
    parts: list[str] = []
    for element in document.element.body.iterchildren():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "p":
            parts.append(Paragraph(element, document).text)
        elif tag == "tbl":
            for row in Table(element, document).rows:
                cells: list[str] = []
                for cell in row.cells:
                    value = cell.text.strip()
                    if value and (not cells or cells[-1] != value):  # merged cells repeat their text
                        cells.append(value)
                if cells:
                    parts.append(" | ".join(cells))
    return "\n".join(parts)


def _normalize(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
