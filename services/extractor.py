"""
services/extractor.py — Resume Text Extraction
================================================
Extracts plain text from PDF or DOCX files.
Used by all feature endpoints so we keep it in one place.
"""

import io
import os
import tempfile
from pathlib import Path

from fastapi import HTTPException, UploadFile


async def extract_text(file: UploadFile) -> str:
    """
    Read a PDF or DOCX resume file and return its plain text.

    Args:
        file: FastAPI UploadFile (PDF or DOCX)

    Returns:
        Extracted plain text string

    Raises:
        HTTPException 400 — unsupported file type
        HTTPException 422 — empty / scanned PDF
        HTTPException 500 — unexpected read error
    """
    ext = Path(file.filename).suffix.lower()

    if ext not in (".pdf", ".docx"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Upload a PDF or DOCX file.",
        )

    file_bytes = await file.read()

    try:
        if ext == ".pdf":
            text = _extract_pdf(file_bytes)
        else:
            text = _extract_docx(file_bytes)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to read file: {e}")
        raise HTTPException(
            status_code=422,
            detail=f"Could not read the document content. The file might be corrupted, password-protected, or an image-only PDF. Error: {e}",
        )

    if not text.strip():
        raise HTTPException(
            status_code=422,
            detail="No text found in file. Is it a scanned image PDF?",
        )

    return text.strip()


def extract_text_from_bytes(file_bytes: bytes, filename: str) -> str:
    """Same as extract_text but accepts raw bytes + filename (used by /extract endpoint)."""
    ext = Path(filename).suffix.lower()
    try:
        if ext == ".pdf":
            return _extract_pdf(file_bytes).strip()
        elif ext == ".docx":
            return _extract_docx(file_bytes).strip()
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported type: {ext}")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to read file bytes: {e}")
        raise HTTPException(
            status_code=422,
            detail=f"Could not read the document content. The file might be corrupted, password-protected, or an image-only PDF. Error: {e}",
        )


# ── Private helpers ─────────────────────────────────────────────────────────────

def _extract_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF bytes using PyPDFLoader."""
    from langchain_community.document_loaders import PyPDFLoader

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    pages = loader.load()
    os.unlink(tmp_path)
    return "\n\n".join(page.page_content for page in pages)


def _extract_docx(file_bytes: bytes) -> str:
    """Extract text from DOCX bytes using python-docx."""
    import docx
    document = docx.Document(io.BytesIO(file_bytes))
    return "\n\n".join(p.text for p in document.paragraphs if p.text.strip())
