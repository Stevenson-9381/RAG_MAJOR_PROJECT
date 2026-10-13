#!/usr/bin/env python3
"""
scripts/seed_demo.py — Seed Demo Account and Documents via Real API
───────────────────────────────────────────────────────────────────
Registers or logs into a demo account and uploads all documents in eval/docs_v2
through the live FastAPI endpoints. Skips any files already present in the library.

Usage:
  python scripts/seed_demo.py [--url http://localhost:8000] [--username demo_presenter]
"""

import os
import sys
import argparse
import requests
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT_DIR / "backend" / "eval" / "docs_v2"


def main():
    parser = argparse.ArgumentParser(description="Seed DocMind demo user and evaluation documents.")
    parser.add_argument("--url", default=os.getenv("API_URL", "http://localhost:8000"), help="Base API URL")
    parser.add_argument("--username", default=os.getenv("DEMO_USERNAME", "demo_presenter"), help="Demo username")
    parser.add_argument("--password", default=os.getenv("DEMO_PASSWORD", "DocMindDemo2026!"), help="Demo password")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    username = args.username
    password = args.password

    print("=" * 70)
    print("  🌱 DocMind — Seeding Demo User & Documents")
    print("=" * 70)
    print(f"Target API:   {base_url}")
    print(f"Demo User:    {username}")
    print(f"Docs Source:  {DOCS_DIR.resolve()}\n")

    if not DOCS_DIR.exists():
        print(f"❌ Error: Documents directory not found: {DOCS_DIR}")
        sys.exit(1)

    session = requests.Session()

    # 1. Register or Login
    token = None
    csrf_token = None

    print(f"🔑 Authenticating user '{username}'...")
    reg_res = session.post(
        f"{base_url}/auth/register",
        json={"username": username, "password": password},
    )

    if reg_res.status_code == 201:
        data = reg_res.json()
        token = data.get("access_token")
        csrf_token = data.get("csrf_token")
        print("✅ Registered new demo user successfully.")
    elif reg_res.status_code == 400 and "already exists" in reg_res.text.lower():
        print("ℹ️ User already exists. Logging in...")
        login_res = session.post(
            f"{base_url}/auth/login",
            json={"username": username, "password": password},
        )
        if login_res.status_code != 200:
            print(f"❌ Error: Failed to login (HTTP {login_res.status_code}): {login_res.text}")
            sys.exit(1)
        data = login_res.json()
        token = data.get("access_token")
        csrf_token = data.get("csrf_token")
        print("✅ Logged in successfully.")
    else:
        print(f"❌ Registration failed with unexpected status {reg_res.status_code}: {reg_res.text}")
        sys.exit(1)

    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if csrf_token:
        headers["X-CSRF-Token"] = csrf_token

    # 2. Fetch existing documents
    print("\n📚 Checking existing documents in library...")
    doc_res = session.get(f"{base_url}/documents", headers=headers)
    if doc_res.status_code != 200:
        print(f"❌ Failed to fetch documents (HTTP {doc_res.status_code}): {doc_res.text}")
        sys.exit(1)

    existing_docs = doc_res.json().get("documents", [])
    existing_filenames = {d["filename"] for d in existing_docs}
    print(f"Currently in library: {len(existing_filenames)} file(s).")

    # 3. Upload eval/docs_v2 files
    doc_files = sorted([f for f in DOCS_DIR.iterdir() if f.is_file()])
    print(f"\n🚀 Processing {len(doc_files)} benchmark files from eval/docs_v2/...")

    uploaded_count = 0
    skipped_count = 0

    for file_path in doc_files:
        fname = file_path.name
        if fname in existing_filenames:
            print(f"  ⏩ Skipping '{fname}' (already in library)")
            skipped_count += 1
            continue

        print(f"  ⬆️ Uploading '{fname}'...", end="", flush=True)
        with open(file_path, "rb") as f:
            upload_res = session.post(
                f"{base_url}/upload",
                files={"file": (fname, f)},
                headers=headers,
            )

        if upload_res.status_code == 200:
            info = upload_res.json()
            pages = info.get("pages", 0)
            chunks = info.get("chunks", 0)
            print(f" ✅ Done ({pages} pages, {chunks} chunks)")
            uploaded_count += 1
        else:
            print(f" ❌ Failed (HTTP {upload_res.status_code}): {upload_res.text}")

    print("\n" + "=" * 70)
    print("  🎉 Demo Seeding Complete!")
    print(f"  Uploaded: {uploaded_count} new document(s)")
    print(f"  Skipped:  {skipped_count} existing document(s)")
    print(f"  Total:    {len(existing_filenames) + uploaded_count} documents ready for demo")
    print("=" * 70)


if __name__ == "__main__":
    main()
