from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[2]


def _run(cmd: Iterable[str]) -> int:
    result = subprocess.run(list(cmd), cwd=str(ROOT))
    return int(result.returncode)


def run_train_smp(config_path: str) -> int:
    """Run project training through root train.py with a specific config."""
    # Route to training service entrypoint (keeps root as lightweight).
    train_script = ROOT / "train.py"
    return _run([
        sys.executable,
        str(train_script),
        "--config",
        str(config_path),
        "--root",
        str(ROOT),
    ])


def run_single_channel_suite(suite_manifest_path: str, no_resume: bool = False) -> int:
    """Compatibility wrapper that routes to root train.py architecture."""
    _ = suite_manifest_path
    train_script = ROOT / "train.py"
    cmd = [
        sys.executable,
        str(train_script),
        "--config",
        "experiment_config.json",
        "--root",
        str(ROOT),
    ]
    if not no_resume:
        cmd.append("--resume")
    return _run(cmd)
