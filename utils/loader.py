# """
# utils/loader.py — Resume document loading (PDF & DOCX)

# Accepts a Streamlit UploadedFile object or a file path,
# extracts and returns the raw text content.
# """

# import os
# import io
# import tempfile
# from pathlib import Path

# from pypdf import PdfReader
# import docx


# def load_resume(uploaded_file) -> str:
#     """
#     Load and extract text from a resume file.

#     Supports:
#       - PDF  (.pdf)  via pypdf
#       - DOCX (.docx) via python-docx

#     Args:
#         uploaded_file: Streamlit UploadedFile object

#     Returns:
#         Extracted text as a plain string

#     Raises:
#         ValueError: for unsupported file formats or empty documents
#         RuntimeError: for parse failures
#     """
#     filename = uploaded_file.name
#     ext = Path(filename).suffix.lower()

#     if ext == ".pdf":
#         return _load_pdf(uploaded_file)
#     elif ext == ".docx":
#         return _load_docx(uploaded_file)
#     else:
#         raise ValueError(
#             f"Unsupported file format: '{ext}'. "
#             "Please upload a PDF or DOCX file."
#         )


# def _load_pdf(uploaded_file) -> str:
#     """Extract text from a PDF using pypdf."""
#     try:
#         # Read bytes from UploadedFile and wrap in BytesIO
#         file_bytes = uploaded_file.read()
#         reader = PdfReader(io.BytesIO(file_bytes))

#         if len(reader.pages) == 0:
#             raise ValueError("The PDF file appears to be empty.")

#         pages_text = []
#         for page_num, page in enumerate(reader.pages):
#             text = page.extract_text()
#             if text:
#                 pages_text.append(text.strip())

#         full_text = "\n\n".join(pages_text)

#         if not full_text.strip():
#             raise ValueError(
#                 "Could not extract text from the PDF. "
#                 "It may be scanned/image-based. Please use a text-based PDF."
#             )

#         return full_text

#     except ValueError:
#         raise
#     except Exception as e:
#         raise RuntimeError(f"Failed to parse PDF: {str(e)}") from e


# def _load_docx(uploaded_file) -> str:
#     """Extract text from a DOCX file using python-docx."""
#     try:
#         file_bytes = uploaded_file.read()
#         doc = docx.Document(io.BytesIO(file_bytes))

#         paragraphs = []
#         for para in doc.paragraphs:
#             text = para.text.strip()
#             if text:
#                 paragraphs.append(text)

#         full_text = "\n\n".join(paragraphs)

#         if not full_text.strip():
#             raise ValueError("The DOCX file appears to be empty.")

#         return full_text

#     except ValueError:
#         raise
#     except Exception as e:
#         raise RuntimeError(f"Failed to parse DOCX: {str(e)}") from e








"""
utils/loader.py — Simple PDF Loader using PyPDFLoader
"""

import tempfile
from langchain_community.document_loaders import PyPDFLoader


def load_resume(uploaded_file) -> str:
    """
    Load text from a PDF resume using PyPDFLoader.
    """

    # Save uploaded file to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    # Load PDF
    loader = PyPDFLoader(tmp_path)
    documents = loader.load()

    # Combine all pages into one string
    full_text = "\n\n".join([doc.page_content for doc in documents])

    if not full_text.strip():
        raise ValueError("No text found in PDF")

    return full_text