from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def run_quantification_module() -> int:
    """Run quantification module entrypoint from current root layout."""
    script = ROOT / "services" / "quantification_service" / "engine.py"
    result = subprocess.run([sys.executable, str(script)], cwd=str(ROOT))
    return int(result.returncode)


def run_batch_quantification(data_dir: str, output_csv_path: str) -> int:
    """Run quantification through the API function for explicit inputs."""
    sys.path.append(str(ROOT))
    from services.quantification_service.engine import batch_quantify

    batch_quantify(data_dir=data_dir, output_csv_path=output_csv_path)
    return 0
