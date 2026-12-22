"""Root Streamlit entrypoint for local runs, Streamlit Cloud, and Hugging Face Spaces."""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from face_app.ui import streamlit_app as _streamlit_app  # noqa: E402,F401
