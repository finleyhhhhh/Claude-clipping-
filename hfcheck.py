#!/usr/bin/env python3
"""
Check the Hugging Face setup without ever printing the token.

    python3 hfcheck.py            # config check + live connection check
    python3 hfcheck.py --offline  # config check only

Exit code 0 = everything OK, 1 = something needs attention.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

import os
import sys as _sys
from pathlib import Path

_sys.path.insert(0, str(Path(__file__).resolve().parent))
from envload import ENV_FILE, hf_token_configured, load_env  # noqa: E402

# Gated models ClipsAI's speaker detection downloads (accept terms on each page).
MODELS = ["pyannote/speaker-diarization-3.1", "pyannote/segmentation-3.0"]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Don't follow redirects, so the token is never forwarded to another host."""
    def redirect_request(self, *a, **k):
        return None


def _get(url: str, token: str):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(req, timeout=15) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def main() -> int:
    offline = "--offline" in sys.argv
    for w in load_env():
        print(f"WARNING: {w}")
    ok = True

    if not hf_token_configured():
        print(f"HF_TOKEN: NOT configured. Add a line  HF_TOKEN=...  to {ENV_FILE}")
        return 1
    token = os.environ["HF_TOKEN"].strip()
    print("HF_TOKEN: configured" + ("" if token.startswith("hf_") else
          " (warning: value does not start with 'hf_', check it)"))
    if offline:
        return 0

    try:
        status, body = _get("https://huggingface.co/api/whoami-v2", token)
    except (urllib.error.URLError, OSError) as e:
        print(f"Connection: could not reach huggingface.co ({type(e).__name__}). "
              "Check your internet connection.")
        return 1
    if status == 200:
        who = json.loads(body).get("name", "?")
        print(f"Connection: OK (signed in as {who})")
    elif status in (401, 403):
        print("Connection: Hugging Face REJECTED the token (invalid, expired or revoked).")
        return 1
    else:
        print(f"Connection: unexpected HTTP {status}")
        return 1

    for m in MODELS:
        try:
            status, _ = _get(f"https://huggingface.co/{m}/resolve/main/config.yaml", token)
        except (urllib.error.URLError, OSError):
            print(f"Model {m}: could not check (network)")
            ok = False
            continue
        if status in (200, 302, 307):
            print(f"Model {m}: access OK")
        else:
            print(f"Model {m}: NO ACCESS (HTTP {status}). Accept its terms at "
                  f"https://huggingface.co/{m}")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
