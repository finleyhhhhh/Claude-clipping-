"""
Tiny .env loader (standard library only). Reads KEY=VALUE lines from the .env
file next to this script and puts them in os.environ WITHOUT overriding values
already set in the real environment. It never prints or logs any value.
"""
from __future__ import annotations

import os
import stat
from pathlib import Path

ENV_FILE = Path(os.environ.get("ENV_FILE", Path(__file__).resolve().parent / ".env"))


def load_env(path: Path = ENV_FILE) -> list[str]:
    """Load the file; return a list of warnings (never containing values)."""
    warnings: list[str] = []
    try:
        mode = path.stat().st_mode
    except OSError:
        return warnings  # no .env file: fall back to the real environment
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        warnings.append(f"{path.name} is readable by other users; run: chmod 600 {path.name}")
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        if key and key not in os.environ:
            os.environ[key] = val
    return warnings


def hf_token_configured() -> bool:
    """True if HF_TOKEN is set and non-empty. Never returns the value."""
    return bool(os.environ.get("HF_TOKEN", "").strip())
