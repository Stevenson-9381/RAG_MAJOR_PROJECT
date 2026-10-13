"""
src/guardrails/upload_check.py — Content-Based File Validation & Guardrails
───────────────────────────────────────────────────────────────────────────
Enforces magic-byte verification, archive structure inspection, zip bomb
detection, path traversal protection, and text encoding checks before
ingesting user files.
"""

import os
import zipfile


class UploadRejected(Exception):
    """Raised when uploaded file fails content verification."""
    pass


MAX_UNCOMPRESSED_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB
MAX_COMPRESSION_RATIO = 100  # 100:1

ZIP_FOLDER_MAP = {
    ".docx": "word/",
    ".pptx": "ppt/",
    ".xlsx": "xl/",
}


def verify_file_content(path: str, ext: str) -> None:
    """
    Verify the binary contents and structure of an uploaded file.
    Raises UploadRejected if the file content does not match expectations.

    Rules:
      - .pdf: first 5 bytes must be b"%PDF-".
      - .docx / .pptx / .xlsx: first 4 bytes b"PK\\x03\\x04"; open with zipfile;
        must contain "[Content_Types].xml" and right folder (word/, ppt/, xl/);
        sum of uncompressed sizes < 500 MB; compression ratio < 100;
        reject if any member starts with "/" or contains "..".
      - .xls: first 8 bytes b"\\xd0\\xcf\\x11\\xe0\\xa1\\xb1\\x1a\\xe1".
      - .txt / .csv: first 8192 bytes contain no NUL byte and decode as UTF-8 or latin-1.
    """
    if not os.path.isfile(path):
        raise UploadRejected(f"File not found: '{path}'")

    ext = ext.lower().strip()
    if not ext.startswith("."):
        ext = f".{ext}"

    # Rule 1: .pdf -> first 5 bytes must be b"%PDF-"
    if ext == ".pdf":
        with open(path, "rb") as f:
            header = f.read(5)
        if header != b"%PDF-":
            raise UploadRejected("Invalid PDF file: Missing '%PDF-' header signature.")
        return

    # Rule 2: .docx / .pptx / .xlsx -> ZIP archive checks
    if ext in ZIP_FOLDER_MAP:
        with open(path, "rb") as f:
            header = f.read(4)
        if header != b"PK\x03\x04":
            raise UploadRejected(f"Invalid {ext} file: Missing PK archive header signature.")

        try:
            with zipfile.ZipFile(path, "r") as zf:
                namelist = zf.namelist()

                # Must contain [Content_Types].xml
                if "[Content_Types].xml" not in namelist:
                    raise UploadRejected(f"Invalid {ext} file: Missing [Content_Types].xml.")

                # Must contain the expected folder
                expected_folder = ZIP_FOLDER_MAP[ext]
                if not any(name.startswith(expected_folder) for name in namelist):
                    raise UploadRejected(f"Invalid {ext} file: Missing '{expected_folder}' folder.")

                # Zip slip and zip bomb check
                total_uncompressed = 0
                total_compressed = 0

                for info in zf.infolist():
                    name = info.filename
                    # Reject if any member starts with "/" or "\"
                    if name.startswith("/") or name.startswith("\\"):
                        raise UploadRejected(f"Insecure path detected in archive: '{name}'.")
                    # Check for directory traversal ".."
                    parts = name.replace("\\", "/").split("/")
                    if ".." in parts:
                        raise UploadRejected(f"Directory traversal detected in archive: '{name}'.")

                    total_uncompressed += info.file_size
                    total_compressed += info.compress_size

                if total_uncompressed > MAX_UNCOMPRESSED_SIZE_BYTES:
                    raise UploadRejected(
                        f"Zip bomb rejected: uncompressed size ({total_uncompressed / (1024*1024):.1f} MB) "
                        f"exceeds 500 MB limit."
                    )

                compression_ratio = total_uncompressed / max(total_compressed, 1)
                if compression_ratio > MAX_COMPRESSION_RATIO:
                    raise UploadRejected(
                        f"Zip bomb rejected: compression ratio ({compression_ratio:.1f}:1) "
                        f"exceeds limit of {MAX_COMPRESSION_RATIO}:1."
                    )
        except zipfile.BadZipFile as e:
            raise UploadRejected(f"Corrupt or malformed {ext} archive: {str(e)}")
        return

    # Rule 3: .xls -> first 8 bytes b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
    if ext == ".xls":
        with open(path, "rb") as f:
            header = f.read(8)
        if header != b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
            raise UploadRejected("Invalid .xls file: Missing OLE2 header signature.")
        return

    # Rule 4: .txt / .csv -> first 8192 bytes contain no NUL byte and decode as UTF-8 or latin-1
    if ext in {".txt", ".csv"}:
        with open(path, "rb") as f:
            sample = f.read(8192)
        if b"\x00" in sample:
            raise UploadRejected(f"Binary file rejected: NUL byte found in {ext} file.")

        decoded = False
        for encoding in ("utf-8", "latin-1"):
            try:
                sample.decode(encoding)
                decoded = True
                break
            except UnicodeDecodeError:
                continue

        if not decoded:
            raise UploadRejected(f"Invalid text encoding in {ext}: Cannot decode as UTF-8 or latin-1.")
        return

    # Rule 5: .png / .jpg / .jpeg -> only allowed when MULTIMODAL_ENABLED is true
    if ext in {".png", ".jpg", ".jpeg"}:
        from src.config import MULTIMODAL_ENABLED
        if not MULTIMODAL_ENABLED:
            raise UploadRejected(f"File upload rejected: '{ext}' is only allowed when MULTIMODAL_ENABLED is true.")

        with open(path, "rb") as f:
            header = f.read(8)

        if ext == ".png":
            if header != b"\x89PNG\r\n\x1a\n":
                raise UploadRejected("Invalid PNG file: Missing PNG signature header.")
        elif ext in {".jpg", ".jpeg"}:
            if not header.startswith(b"\xff\xd8\xff"):
                raise UploadRejected(f"Invalid {ext} file: Missing JPEG SOI/APP header signature.")

        try:
            from PIL import Image
            with Image.open(path) as img:
                w, h = img.size
                if w * h > 50_000_000:
                    raise UploadRejected(
                        f"Image rejected: resolution ({w}x{h} = {w*h:,} pixels) exceeds "
                        "50 million pixel limit."
                    )
        except UploadRejected:
            raise
        except Exception as e:
            raise UploadRejected(f"Corrupt or unreadable image file in {ext}: {str(e)}")
        return

    raise UploadRejected(f"Unsupported file extension: '{ext}'.")
