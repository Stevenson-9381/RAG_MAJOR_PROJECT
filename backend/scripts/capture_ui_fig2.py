"""
scripts/capture_ui_fig2.py — Capture High-DPI UI Screenshot (Figure 2)
───────────────────────────────────────────────────────────────────────
1. Registers/logs in a demo user on http://127.0.0.1:8000
2. Uploads docmind_technical_architecture.txt
3. Streams a query so the conversation has a real cited answer
4. Drives headless Chrome via CDP at 2x device pixel ratio (1050x760 @ 2x = 2100x1520 px)
5. Captures results/figures/fig2_ui_citations.png
"""

import asyncio
import base64
import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import httpx
import websockets
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
BACKEND_URL = "http://127.0.0.1:8000"
FRONTEND_URL = "http://localhost:3000"
DOC_PATH = REPO_ROOT / "merged" / "backend" / "eval" / "docs_v2" / "docmind_technical_architecture.txt"
OUT_PNG = REPO_ROOT / "results" / "figures" / "fig2_ui_citations.png"
CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def prepare_backend_session():
    username = "fig2_demo_user"
    password = "DemoUser2026!"
    email = "fig2_demo@test.local"

    with httpx.Client(base_url=BACKEND_URL, timeout=60.0) as client:
        r = client.post("/auth/register", json={"username": username, "password": password, "email": email})
        if r.status_code != 201:
            r = client.post("/auth/login", json={"username": username, "password": password})
        r.raise_for_status()
        auth_data = r.json()
        access_token = auth_data["access_token"]
        user_id = auth_data["user_id"]
        csrf_token = client.cookies.get("docmind_csrf") or auth_data.get("csrf_token", "")
        headers = {"Authorization": f"Bearer {access_token}"}
        if csrf_token:
            headers["X-CSRF-Token"] = csrf_token

        # Upload document if not already present
        docs_resp = client.get("/documents", headers=headers)
        if DOC_PATH.name not in docs_resp.text:
            with open(DOC_PATH, "rb") as f:
                up = client.post("/upload", files={"file": (DOC_PATH.name, f, "text/plain")}, headers=headers)
                up.raise_for_status()

        # Always create a fresh conversation and stream a cited answer
        conv = client.post("/conversations", json={"title": "Architecture & Security Limits"}, headers=headers)
        conv.raise_for_status()
        conv_id = conv.json()["id"]

        question = "What is the maximum upload size MAX_UPLOAD_SIZE_BYTES and what bcrypt work factor secures passwords?"
        with client.stream("POST", "/stream", json={"question": question, "conversation_id": conv_id}, headers=headers) as resp:
            resp.raise_for_status()
            for _ in resp.iter_lines():
                pass

    return access_token, user_id, username, conv_id


async def capture_cdp(access_token: str, user_id: str, username: str):
    profile_dir = REPO_ROOT / "merged" / "backend" / "eval" / "scratch_chrome_fig2"
    if profile_dir.exists():
        shutil.rmtree(profile_dir, ignore_errors=True)
    profile_dir.mkdir(parents=True, exist_ok=True)

    proc = subprocess.Popen(
        [
            CHROME_EXE,
            "--headless=new",
            "--remote-debugging-port=9225",
            f"--user-data-dir={profile_dir}",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        ws_url = None
        for _ in range(25):
            try:
                pages = json.loads(urllib.request.urlopen("http://127.0.0.1:9225/json", timeout=2).read().decode())
                for p in pages:
                    if p.get("type") == "page":
                        ws_url = p["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                time.sleep(0.4)

        if not ws_url:
            raise RuntimeError("Could not connect to headless Chrome CDP on port 9225")

        async with websockets.connect(ws_url, max_size=50 * 1024 * 1024) as ws:
            msg_id = 0

            async def cdp(method, params=None):
                nonlocal msg_id
                msg_id += 1
                cid = msg_id
                await ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
                while True:
                    raw = await ws.recv()
                    data = json.loads(raw)
                    if data.get("id") == cid:
                        if "error" in data:
                            raise RuntimeError(f"CDP error {method}: {data['error']}")
                        return data.get("result", {})

            await cdp("Page.enable")
            await cdp("Network.enable")
            await cdp("Runtime.enable")

            # 2x Device Pixel Ratio: 1050x760 CSS px -> 2100x1520 physical px (600 DPI @ 3.5 in)
            await cdp("Emulation.setDeviceMetricsOverride", {
                "width": 1050,
                "height": 760,
                "deviceScaleFactor": 2,
                "mobile": False,
            })

            await cdp("Page.navigate", {"url": FRONTEND_URL})

            # Wait up to 30s for Next.js hydration (spinner gone)
            for _ in range(30):
                res = await cdp("Runtime.evaluate", {
                    "expression": "document.body.innerText.trim().length > 20 || !!document.querySelector('input[type=\"password\"]')"
                })
                if res.get("result", {}).get("value"):
                    break
                await asyncio.sleep(1.0)

            # Log in directly via browser fetch (sets httpOnly cookie on localhost:8000 + localStorage on localhost:3000)
            login_res = await cdp("Runtime.evaluate", {
                "expression": f"""
                (async () => {{
                    const r = await fetch('http://localhost:8000/auth/login', {{
                        method: 'POST',
                        credentials: 'include',
                        headers: {{ 'Content-Type': 'application/json' }},
                        body: JSON.stringify({{ username: {json.dumps(username)}, password: 'DemoUser2026!' }})
                    }});
                    const d = await r.json();
                    localStorage.setItem('docmind_username', d.username || {json.dumps(username)});
                    localStorage.setItem('docmind_user_id', d.user_id || {json.dumps(user_id)});
                    return r.status;
                }})()
                """,
                "awaitPromise": True,
                "returnByValue": True,
            })
            print("Browser login status:", login_res.get("result", {}).get("value"))
            await cdp("Page.reload", {"ignoreCache": True})
            await asyncio.sleep(3.5)

            # Click the newest conversation item in the sidebar via CDP mouse click
            conv_clicked = False
            for _ in range(20):
                box_res = await cdp("Runtime.evaluate", {
                    "expression": """
                    (() => {
                        const candidates = Array.from(document.querySelectorAll('div, button, li, a'));
                        let best = null;
                        let bestArea = Infinity;
                        for (const el of candidates) {
                            const txt = el.innerText || '';
                            if (txt.includes('Maximum upload size')) {
                                const r = el.getBoundingClientRect();
                                if (r.width > 50 && r.height > 20 && r.height < 120) {
                                    const area = r.width * r.height;
                                    if (area < bestArea) {
                                        bestArea = area;
                                        best = { x: r.left + r.width / 2, y: r.top + r.height / 2 };
                                    }
                                }
                            }
                        }
                        return best;
                    })()
                    """,
                    "returnByValue": True,
                })
                pt = box_res.get("result", {}).get("value")
                if pt:
                    await cdp("Input.dispatchMouseEvent", {"type": "mousePressed", "x": pt["x"], "y": pt["y"], "button": "left", "clickCount": 1})
                    await cdp("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": pt["x"], "y": pt["y"], "button": "left", "clickCount": 1})
                    conv_clicked = True
                    break
                await asyncio.sleep(0.8)
            print("Clicked conversation:", conv_clicked)

            # Wait for answer + citation text to render in the main pane
            for _ in range(20):
                ready = await cdp("Runtime.evaluate", {
                    "expression": "document.body.innerText.includes('bcrypt') || document.body.innerText.includes('100 MB') || document.body.innerText.includes('docmind_technical_architecture')"
                })
                if ready.get("result", {}).get("value"):
                    break
                await asyncio.sleep(0.5)
            await asyncio.sleep(1.5)

            shot = await cdp("Page.captureScreenshot", {"format": "png", "fromSurface": True})
            raw_bytes = base64.b64decode(shot["data"])
            OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
            OUT_PNG.write_bytes(raw_bytes)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    # Stamp explicit 600 DPI metadata (2100 px / 3.5 in = 600 DPI)
    im = Image.open(OUT_PNG)
    im.save(OUT_PNG, dpi=(600, 600))
    im2 = Image.open(OUT_PNG)
    print(f"Saved {OUT_PNG}: size={im2.size}, dpi={im2.info.get('dpi')}")


if __name__ == "__main__":
    token, uid, uname, cid = prepare_backend_session()
    print(f"Prepared session for {uname} (conv={cid})")
    asyncio.run(capture_cdp(token, uid, uname))
