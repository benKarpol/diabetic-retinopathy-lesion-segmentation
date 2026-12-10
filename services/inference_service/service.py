from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[2]


def _run(cmd: Iterable[str]) -> int:
    result = subprocess.run(list(cmd), cwd=str(ROOT))
    return int(result.returncode)


def run_basic_inference(weights: str, images_dir: str, out_dir: str, size: int = 512, thr: float = 0.5) -> int:
    """Run basic inference script."""
    script = ROOT / "scripts" / "infer.py"
    return _run([
        sys.executable,
        str(script),
        "--weights",
        weights,
        "--images_dir",
        images_dir,
        "--out_dir",
        out_dir,
        "--size",
        str(size),
        "--thr",
        str(thr),
    ])


def run_production_ensemble_inference(
    images_dir: str,
    out_dir: str,
    threshold: float = 0.5,
    ensemble_config: str | None = None,
) -> int:
    """Run production per-type inference across all images."""
    script = ROOT / "scripts" / "infer_production_ensemble.py"
    cmd = [
        sys.executable,
        str(script),
        "--images_dir",
        images_dir,
        "--out_dir",
        out_dir,
        "--threshold",
        str(threshold),
    ]
    if ensemble_config:
        cmd.extend(["--ensemble_config", ensemble_config])
    return _run(cmd)
