"""
tests/test_upload_check.py — Content-Based Upload Validation & Guardrail Tests
─────────────────────────────────────────────────────────────────────────────
Verifies:
(a) Valid PDF, DOCX, and TXT files pass content validation.
(b) An .exe renamed to .pdf fails with UploadRejected.
(c) A zip renamed to .docx without [Content_Types].xml fails.
(d) A zip bomb fixture (600 MB uncompressed) fails.
(e) A TXT file containing NUL bytes fails.
(f) Archive containing path traversal fails.
(g) API /upload returns HTTP 413 for oversized files.
(h) API /upload returns HTTP 400 for content validation failure.
"""

import os
import sys
import io
import zipfile
import tempfile
import pytest
from fastapi.testclient import TestClient

backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from src.guardrails.upload_check import verify_file_content, UploadRejected
from api import app, get_current_user


def test_valid_files_pass():
    """Valid PDF, DOCX, and TXT files pass content inspection."""
    # 1. Valid PDF
    with tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False) as f:
        f.write(b"%PDF-1.5\n%EOF\n")
        pdf_path = f.name

    # 2. Valid DOCX
    with tempfile.NamedTemporaryFile("wb", suffix=".docx", delete=False) as f:
        with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", "<Types xmlns='http://schemas.openxmlformats.org/package/2006/content-types'/>")
            zf.writestr("word/document.xml", "<w:document xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'/>")
        docx_path = f.name

    # 3. Valid TXT
    with tempfile.NamedTemporaryFile("wb", suffix=".txt", delete=False) as f:
        f.write("Hello, this is a clean UTF-8 text document.".encode("utf-8"))
        txt_path = f.name

    try:
        verify_file_content(pdf_path, ".pdf")
        verify_file_content(docx_path, ".docx")
        verify_file_content(txt_path, ".txt")
    finally:
        for p in (pdf_path, docx_path, txt_path):
            if os.path.exists(p):
                os.unlink(p)


def test_exe_renamed_to_pdf_fails():
    """An executable header (MZ) renamed to .pdf must be rejected."""
    with tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False) as f:
        f.write(b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00")
        fake_pdf = f.name

    try:
        with pytest.raises(UploadRejected, match="Invalid PDF file"):
            verify_file_content(fake_pdf, ".pdf")
    finally:
        if os.path.exists(fake_pdf):
            os.unlink(fake_pdf)


def test_zip_renamed_to_docx_without_content_types_fails():
    """A regular zip archive missing [Content_Types].xml must be rejected as DOCX."""
    with tempfile.NamedTemporaryFile("wb", suffix=".docx", delete=False) as f:
        with zipfile.ZipFile(f, "w") as zf:
            zf.writestr("some_file.txt", "data")
        fake_docx = f.name

    try:
        with pytest.raises(UploadRejected, match="Missing \\[Content_Types\\]\\.xml"):
            verify_file_content(fake_docx, ".docx")
    finally:
        if os.path.exists(fake_docx):
            os.unlink(fake_docx)


def test_zip_bomb_fixture_fails():
    """A zip bomb expanding to 600 MB of zeros must be detected and rejected."""
    with tempfile.NamedTemporaryFile("wb", suffix=".docx", delete=False) as f:
        with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", "<Types/>")
            zf.writestr("word/document.xml", "<w:document/>")
            # 600 MB of zeros (compresses to ~600 KB)
            zf.writestr("word/payload.bin", b"\x00" * (600 * 1024 * 1024))
        bomb_path = f.name

    try:
        with pytest.raises(UploadRejected, match="exceeds 500 MB limit"):
            verify_file_content(bomb_path, ".docx")
    finally:
        if os.path.exists(bomb_path):
            os.unlink(bomb_path)


def test_txt_with_nul_bytes_fails():
    """A text file containing NUL bytes (disguised binary) must be rejected."""
    with tempfile.NamedTemporaryFile("wb", suffix=".txt", delete=False) as f:
        f.write(b"Normal text preamble\x00binary_payload")
        nul_txt = f.name

    try:
        with pytest.raises(UploadRejected, match="NUL byte found"):
            verify_file_content(nul_txt, ".txt")
    finally:
        if os.path.exists(nul_txt):
            os.unlink(nul_txt)


def test_zip_path_traversal_fails():
    """An archive containing directory traversal member names must be rejected."""
    with tempfile.NamedTemporaryFile("wb", suffix=".docx", delete=False) as f:
        with zipfile.ZipFile(f, "w") as zf:
            zf.writestr("[Content_Types].xml", "<Types/>")
            zf.writestr("word/document.xml", "<w:document/>")
            zf.writestr("word/../../evil.sh", "#!/bin/sh\n")
        traversal_docx = f.name

    try:
        with pytest.raises(UploadRejected, match="Directory traversal"):
            verify_file_content(traversal_docx, ".docx")
    finally:
        if os.path.exists(traversal_docx):
            os.unlink(traversal_docx)


def test_api_upload_rejects_content_validation_failure():
    """POST /upload rejects a text file disguised as a PDF with HTTP 400."""
    fake_user = {"user_id": "test_user_upload", "username": "testuser"}
    app.dependency_overrides[get_current_user] = lambda: fake_user
    client = TestClient(app)

    try:
        fake_pdf_content = b"This is plain text, not a real PDF file."
        response = client.post(
            "/upload",
            files={"file": ("fake.pdf", fake_pdf_content, "application/pdf")},
        )
        assert response.status_code == 400
        assert "File content verification failed" in response.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_api_upload_oversized_returns_413(monkeypatch):
    """POST /upload stops streaming and returns HTTP 413 when MAX_UPLOAD_SIZE_BYTES is exceeded."""
    fake_user = {"user_id": "test_user_oversize", "username": "testuser"}
    app.dependency_overrides[get_current_user] = lambda: fake_user
    client = TestClient(app)

    import src.config as config
    # Set limit to 2 MB for test
    monkeypatch.setattr(config, "MAX_UPLOAD_SIZE_BYTES", 2 * 1024 * 1024)

    try:
        # Create a payload of 3 MB (exceeds 2 MB limit)
        oversized_content = b"%PDF-1.4\n" + b"A" * (3 * 1024 * 1024)
        response = client.post(
            "/upload",
            files={"file": ("oversize.pdf", oversized_content, "application/pdf")},
        )
        assert response.status_code == 413
        assert "exceeds maximum allowed limit" in response.json()["detail"]
    finally:
        app.dependency_overrides.clear()
