"""Turn uploaded files into plain text."""

from __future__ import annotations

import io

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from shared import InputError

MAX_PAGES = 200
MAX_CHARACTERS = 200_000


def extract_text(name: str, payload: bytes) -> str:
    """Read a PDF, Markdown or text file."""
    suffix = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if suffix == "pdf":
        text = _pdf(payload)
    elif suffix in ("txt", "md", "markdown"):
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise InputError("The text file is not UTF-8. Save it as UTF-8 and try again.") from error
    else:
        raise InputError("Only PDF, .txt and .md files are supported.")
    if not text.strip():
        raise InputError("No text was found. Scanned PDFs need text recognition (OCR) first.")
    return text[:MAX_CHARACTERS]


def _pdf(payload: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(payload))
        if reader.is_encrypted and not reader.decrypt(""):
            raise InputError("The PDF is protected by a password.")
        if len(reader.pages) > MAX_PAGES:
            raise InputError(f"The PDF has more than {MAX_PAGES} pages.")
        parts, size = [], 0
        for number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            parts.append(f"# Page {number}\n\n{text}")
            size += len(text)
            if size > MAX_CHARACTERS:
                break
        return "\n\n".join(parts) if size else ""
    except InputError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, RecursionError, NotImplementedError) as error:
        raise InputError("The PDF is damaged and could not be read.") from error
