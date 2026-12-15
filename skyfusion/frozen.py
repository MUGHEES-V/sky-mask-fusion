"""The settings the command line uses, read from frozen.json. They were chosen on the tuning pictures: see PROTOCOL.md."""
from __future__ import annotations

import json
from pathlib import Path

from .fuse import Settings

_FILE = Path(__file__).with_name("frozen.json")
SETTINGS = Settings(**json.loads(_FILE.read_text(encoding="utf-8"))["settings"]) if _FILE.exists() else Settings()
