"""Vercel entrypoint shim.

The app lives in backend/ and its modules import each other as top-level
(`import providers`), so backend/ must be on sys.path before importing.
Locally you can still run `cd backend && uvicorn main:app`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "backend"))

from main import app  # noqa: E402,F401
