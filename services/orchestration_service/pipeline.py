from __future__ import annotations

from services.frontend_service import run_frontend
from services.inference_service import run_basic_inference
from services.quantification_service import run_batch_quantification
from services.training_service import run_train_smp


def run_pipeline(
    mode: str,
    config_path: str | None = None,
    weights: str | None = None,
    images_dir: str | None = None,
    out_dir: str | None = None,
    data_dir: str | None = None,
    output_csv: str | None = None,
) -> int:
    """Route execution to a specific service for a microservice-style workflow."""
    if mode == "train":
        if not config_path:
            raise ValueError("config_path is required for train mode")
        return run_train_smp(config_path)

    if mode == "infer":
        if not (weights and images_dir and out_dir):
            raise ValueError("weights, images_dir, and out_dir are required for infer mode")
        return run_basic_inference(weights=weights, images_dir=images_dir, out_dir=out_dir)

    if mode == "quantify":
        if not (data_dir and output_csv):
            raise ValueError("data_dir and output_csv are required for quantify mode")
        return run_batch_quantification(data_dir=data_dir, output_csv_path=output_csv)

    if mode == "frontend":
        return run_frontend()

    raise ValueError(f"Unsupported mode: {mode}")
