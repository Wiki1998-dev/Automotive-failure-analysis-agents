"""Isolate every test from the real workspace, audit log and vector store."""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402

_TMP = Path(tempfile.mkdtemp(prefix="autoagent-tests-"))
# Modules copy these paths at import time, so redirect them first.
config.WORKSPACE_DIR = _TMP / "workspace"
config.AUDIT_LOG = _TMP / "audit" / "events.jsonl"
config.CHROMA_PERSIST_DIR = str(_TMP / "chroma")
