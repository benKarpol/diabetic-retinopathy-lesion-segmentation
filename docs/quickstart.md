# Quickstart

This guide starts the local review interface. It does not configure a clinical service or deploy the application to a public server.

## 1. Create an environment

From the repository root, create and activate a virtual environment.

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch installation can depend on the operating system and available accelerator. If the default package does not match your machine, use the installation command recommended by the [official PyTorch selector](https://pytorch.org/get-started/locally/).

## 2. Start the interface

```bash
python services/frontend_service/frontend_app/app.py
```

Open <http://127.0.0.1:5050>. The development server is bound to the local machine and is not intended for deployment.

## 3. Run inference

The five model files are not stored in git; download them once with `python scripts/download_weights.py` (they are placed in `checkpoints/standard/` and checked against `checkpoints/SHA256SUMS`). The the validated per-lesion thresholds and input sizes are in `services/inference_service/thresholds_direct.json`; upload an image in the **Test** tab. MA and HE use 640 px input, the others 512 px.

## 4. Train or reproduce experiments

The IDRiD images and annotations are not included. Obtain the dataset from its [official source](https://doi.org/10.21227/H25W98), review its terms, and follow the [dataset setup notes](explaination/dataset.md). The training runner and experiment-specific instructions are in [`services/training_service/README_BEST_PER_LESION_TRAINING.md`](../services/training_service/README_BEST_PER_LESION_TRAINING.md).

The reported results and the full protocol are in [`RESULTS_REPORT.md`](RESULTS_REPORT.md); the code that produced them is in `reproduction/clean_protocol/`.
