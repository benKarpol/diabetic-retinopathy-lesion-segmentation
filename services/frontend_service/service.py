from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def run_frontend(host: str = "127.0.0.1", port: int = 5000) -> int:
    """Run Flask frontend service from frontend_app folder."""
    app_file = ROOT / "services" / "frontend_service" / "frontend_app" / "app.py"
    _ = host
    _ = port
    result = subprocess.run([sys.executable, str(app_file)], cwd=str(ROOT))
    return int(result.returncode)
