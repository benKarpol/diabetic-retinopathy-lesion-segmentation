# Diabetic Retinopathy Lesion Segmentation and Quantification

A research project that segments the optic disc and four diabetic-retinopathy lesion types (microaneurysms, haemorrhages, hard exudates, soft exudates) in colour fundus photographs, and turns the predicted masks into spatial measurements (areas, counts, distances, fovea-centred zones). It includes training and evaluation code, trained models, a local Flask review interface, and the complete tables and figures behind the reported results.

> **Research prototype. Not a medical device and not for diagnosis or treatment.**

## Summary

- **Task:** binary segmentation of five targets on the public IDRiD dataset (54 training and 27 test fundus images with pixel-level annotations).
- **Models:** one specialist per target, UNet++ with an EfficientNet-B4 encoder (ImageNet initialisation) and scSE attention; lesion-aware loss and sampling to cope with extreme class imbalance. Haemorrhage and soft-exudate models add an attention head and an image-level presence head.
- **Protocol:** 43 train / 11 validation images (fixed seed, manifest hash recorded); thresholds and inference resolution are chosen on the validation images only; the 27 official test images are opened once, after the thresholds are frozen (see the test-access log in [`results/tables/test_access_log.csv`](results/tables/test_access_log.csv)).
- **Quantification:** mask to millimetre areas using the optic disc as a scale reference, connected-component statistics, and a geometric fovea heuristic.
- **Honest scope:** small dataset, single split, one or two seeds. Numbers below are held-out results of single models and carry wide per-image variation.

## How it works

![Pipeline from fundus photograph to measurements](docs/images/pipeline.png)

### 1. Segmentation (what the models learn)

Each target has its own model, so the optic disc, hard exudates, soft exudates, haemorrhages and microaneurysms are segmented independently. A model reads a preprocessed fundus image and outputs a probability per pixel; a per-target threshold (chosen on validation images) turns it into a mask.

![Segmentation model and training](docs/images/model.png)

| Target | What it is | Why it is hard |
| --- | --- | --- |
| Optic disc | Bright disc where the nerve leaves the eye | Easy; used as the scale reference |
| Hard exudates | Yellow lipid deposits | Irregular, patchy |
| Soft exudates | Cotton-wool spots | Few examples (only 22 of the 43 training images have soft-exudate masks) |
| Haemorrhages | Red blotches | Vary widely in size and shape |
| Microaneurysms | Tiny red dots | A few pixels wide, low contrast |

Test performance per target (details and tables in [Results](#results-clean-protocol)):

![Test Dice per target](docs/images/test_dice.png)

### 2. Classification

The project does **not** include a learned diabetic-retinopathy grading model. Classification here means two things:

- **Image-level presence:** the haemorrhage and soft-exudate models have a presence head that predicts whether the lesion occurs in the image at all.
- **Rule-based categories computed from the masks:** each lesion region is assigned a distance zone around the estimated fovea (Zone 1 to 4), and the total lesion area (mm²) is mapped to a coverage level (mild, moderate, severe, critical). These are transparent, rule-based heuristics for research display, not diagnoses.

### 3. Quantification

![Quantification steps and fovea zones](docs/images/quantification.png)

The optic disc gives a pixel-to-millimetre scale, lesion masks become areas and counts, and distances are measured to the optic disc and to an estimated fovea. The schematic uses synthetic shapes, not a real retina. Formulas and caveats are in [How area and distance are calculated](#how-area-and-distance-are-calculated).

### 4. User interface

A local Flask app runs the whole pipeline on an uploaded image. The **Test** tab takes a fundus photograph (with optional demo patient fields) and shows the segmentation overlays per target, the measurements, and the zone and coverage summary. The **Train + Validation** tab is a form for configuring training and validation runs (hyperparameters, loss, architecture, per-lesion model choice).

![Results screen: overlays and measurements](docs/images/ui_results.png)

![Results screen with individual lesion layers](docs/images/ui_results_layers.png)

*Example output of the app on an IDRiD test image. The counts and areas belong to this one image and are not performance metrics.*

![Test tab](docs/images/ui_test_tab.png)

![Train + Validation tab](docs/images/ui_train_tab.png)

*Screenshots and figures include example IDRiD test images with model predictions; see [Data](#data) for attribution.*

![Training curves, hard exudates](results/figures/training_curves_EX.png)

## Repository layout

| Path | Content |
| --- | --- |
| `services/frontend_service/` | Flask review interface (upload an image, view overlays and measurements) |
| `services/inference_service/` | Model loading and inference; validated thresholds and input sizes (`thresholds_direct.json`) |
| `services/quantification_service/` | Connected components, areas, distances, zones |
| `services/training_service/`, `src/` | Models, losses, datasets, training engine |
| `evaluation/` | Test and validation evaluation, clinical-quantification checks, figure generation |
| `reproduction/clean_protocol/` | Scripts, configs, split manifest and thresholds that produced the reported results ([README](reproduction/clean_protocol/README.md)) |
| `results/` | All result tables (`tables/`), figures (`figures/`), per-epoch logs (`training_logs/`), `run_table.csv` |
| `docs/` | [Results report](docs/RESULTS_REPORT.md), [ablation report](docs/ABLATION_REPORT.md), architecture and training notes, quickstart |
| `checkpoints/` | Checksums of the released weights (weights themselves are a release download) |
| `scripts/download_weights.py` | Downloads and verifies the model weights |
| `docs/images/` | Explanatory figures and UI screenshots (`make_figures.py` regenerates the schematics) |
| `tests/` | Smoke tests |

## How area and distance are calculated

The calculations below describe the current implementation in [`services/quantification_service/engine.py`](services/quantification_service/engine.py). They are geometric estimates based on a detected optic-disc mask, not camera-calibrated measurements.

### 1. Estimate the image scale from the optic disc

The largest connected component in the optic-disc mask is used. If it contains \(A_{disc,px}\) pixels, the code treats it as a circle with equivalent diameter:

\[
D_{disc,px} = 2\sqrt{\frac{A_{disc,px}}{\pi}}
\]

It assumes a real optic-disc diameter of 1.8 mm and derives a single isotropic scale:

\[
s = \frac{1.8\text{ mm}}{D_{disc,px}}\quad\text{(mm per pixel)}
\]

This assumes the optic-disc mask is accurate and that a fixed 1.8 mm reference is suitable for the image. No camera metadata, ocular magnification correction, or pixel-aspect correction is applied.

### 2. Convert lesion pixel area to mm²

For a lesion mask with \(A_{lesion,px}\) positive pixels:

\[
A_{lesion,mm^2} = A_{lesion,px}\,s^2
\]

The same scale converts the area of each retained component. In the current engine, the **total pixel area is calculated before small-component filtering**, while the component count, largest-component area, and centroid-based distances use components after filtering. The configured minimum component sizes are 10 pixels for hard and soft exudates, 5 for haemorrhages, and 3 for microaneurysms.

### 3. Measure distance to the optic disc

For each retained lesion component, the centroid is the mean of its pixel row and column coordinates. The engine calculates Euclidean centroid-to-centroid distance to the optic-disc component:

\[
d_{disc,mm} = \sqrt{(r_l-r_d)^2+(c_l-c_d)^2}\;s
\]

The report summarizes these component distances with their mean and minimum. This is distance between centroids, not distance to the optic-disc boundary.

### 4. Estimate fovea-centered zones in the interface

The interface uses a separate **heuristic** to estimate the fovea from the optic-disc center and radius \(r\). It infers eye laterality from whether the disc lies in the left or right half of the image, offsets the estimated fovea horizontally by \(2.5r\) toward the temporal side, and shifts it vertically by \(0.5r\). For each lesion component, it calculates:

\[
d_{DD} = \frac{\sqrt{(x_l-x_f)^2+(y_l-y_f)^2}}{2r}
\]

where \(d_{DD}\) is distance in optic-disc diameters (DD), \((x_f,y_f)\) is the estimated fovea, and \((x_l,y_l)\) is the component centroid. The interface bins components into central (≤1 DD), parafoveal (1–2 DD), perifoveal (2–3 DD), and peripheral (>3 DD) zones.

**Important limitations:** fovea position is a fixed geometric approximation, and optic-disc size is assumed rather than measured from image metadata. Segmentation errors propagate into area, centroid, distance, and zone estimates. These outputs are for research visualization only; the zone labels are not clinical risk assessments.

For further implementation context, see the [quantification notes](docs/explaination/quantification.md).

## Results (clean protocol)

Test results on the 27 official IDRiD test images, direct inference, validation-tuned thresholds, mean ± SD over images (soft exudates: only the 14 test images that have SE masks). Source: [`results/tables/test_metrics_clean_direct.csv`](results/tables/test_metrics_clean_direct.csv).

| Target | Test images | Dice (macro) | AUPR (macro) | Threshold |
| --- | ---: | ---: | ---: | ---: |
| Optic disc | 27 | 0.963 ± 0.024 | 0.996 | 0.51 |
| Hard exudates | 27 | 0.596 ± 0.178 | 0.649 | 0.30 |
| Soft exudates | 14 | 0.453 ± 0.277 | 0.466 | 0.37 |
| Haemorrhages | 27 | 0.425 ± 0.176 | 0.408 | 0.25 |
| Microaneurysms | 27 | 0.346 ± 0.097 | 0.272 | 0.31 |

A second seed for hard and soft exudates gives test Dice 0.578 and 0.508 (seed 42: 0.596 and 0.453), which shows the size of seed-to-seed variation. In the hard-exudate ablation (two seeds), removing ImageNet pretraining lowers Dice by about 0.27, while the other variants show no reliable effect ([ablation report](docs/ABLATION_REPORT.md)). Microaneurysms and soft exudates have few examples and are the hardest targets. These are not clinical performance figures.

### Qualitative examples

Best, median and failure case per target (fundus image, ground truth, prediction, and overlay: true positive green, false positive red, false negative blue; the case is chosen by Dice, not hand-picked). All four targets: [`results/figures/`](results/figures).

![Hard exudates: best, median and failure case](results/figures/qualitative_EX.png)

![Microaneurysms: best, median and failure case](results/figures/qualitative_MA.png)

Everything is documented in the [results report](docs/RESULTS_REPORT.md): protocol and provenance, training runs, thresholds, direct vs sliding-window inference, clinical quantification checks, seed spread, ablation, claims and limitations. Tables are in [`results/tables/`](results/tables), figures in [`results/figures/`](results/figures).

## Run locally

Python 3.11 is recommended. Create an environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Download the model weights (five files of about 85 MB, from the GitHub release, verified by sha256):

```bash
python scripts/download_weights.py
```

Start the local review interface:

```bash
python services/frontend_service/frontend_app/app.py
```

Open <http://127.0.0.1:5050> and use the **Test** tab to upload a fundus image. The app is bound to localhost and is not configured for production deployment. Run the smoke tests with `python -m unittest discover -s tests -v`. More detail: [quickstart](docs/quickstart.md).

## Data

The IDRiD images and annotations are **not** included. Download the dataset from the [IEEE DataPort page](https://doi.org/10.21227/H25W98) or the [IDRiD challenge site](https://idrid.grand-challenge.org/), and place it under `data/` as described in [`data/README.md`](data/README.md). Only training or evaluating the models needs the data; running the app on your own images does not. A few IDRiD test images appear in the figures and screenshots of this repository with predictions overlaid, credited to the dataset authors (CC BY 4.0).

## Reproducing the results

With the dataset in place, the scripts in [`reproduction/clean_protocol/`](reproduction/clean_protocol/README.md) retrain the models, tune thresholds on validation, run the one-shot test evaluation and regenerate the tables and figures. Training was done on an Apple GPU (MPS); expect hours per model.

## Citation and attribution

If you use this work, cite it via [`CITATION.cff`](CITATION.cff). If you use IDRiD, cite:

> Porwal, P. et al. "Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for Diabetic Retinopathy Screening Research." *Data* 3(3), 25 (2018). <https://doi.org/10.3390/data3030025>.

IDRiD is distributed by its authors under CC BY 4.0. A few IDRiD test images appear in figures and screenshots here (with model predictions overlaid); the dataset itself is not redistributed. See [third-party notices](THIRD_PARTY_NOTICES.md).

## License

Source code and documentation: [MIT License](LICENSE). The license does not cover IDRiD or other third-party material (datasets, pretrained weights).
