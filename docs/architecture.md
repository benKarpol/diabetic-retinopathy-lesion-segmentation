# System overview

This research prototype segments five structures in retinal fundus photographs and derives spatial measurements from the resulting masks.

```text
Fundus photograph
        |
        v
Preprocessing and configured model inference
        |
        v
Optic disc + four lesion masks
        |
        +--> overlays and per-target views
        |
        +--> connected regions, areas, and locations
                   |
                   v
         Review interface and report output
```

## Targets

| Target | Meaning |
| --- | --- |
| Optic disc | Anatomical reference structure |
| Hard exudates | Lipid deposits |
| Soft exudates | Cotton-wool spots |
| Haemorrhages | Retinal haemorrhages |
| Microaneurysms | Small focal vascular lesions |

## Main components

- [`src/models/`](../src/models/) contains segmentation model implementations.
- [`services/training_service/`](../services/training_service/) contains training runners, configurations, and experiment records. Training code supports lesion-focused sampling, augmentations, configurable losses, and metric tracking.
- [`services/inference_service/ensemble_engine.py`](../services/inference_service/ensemble_engine.py) loads configured specialist and multi-channel models and produces target masks.
- [`services/quantification_service/`](../services/quantification_service/) analyzes mask components and spatial measurements.
- [`services/frontend_service/frontend_app/`](../services/frontend_service/frontend_app/) provides the local review interface.

## Quantification

The analysis code counts connected mask regions and measures pixel area and location. Where the required anatomical masks are available, it can also estimate physical scale from the optic disc and compute distances relative to an estimated macular/foveal location. These are geometry-based estimates, not clinical measurements; their assumptions and limitations are described in the [quantification notes](explaination/quantification.md).

## Data flow and limitations

The IDRiD dataset is not included in this repository. Training and validation results depend on the dataset split, preprocessing, configuration, and checkpoint used. The best per-target Dice values in the experiment report were selected independently across training runs and must not be interpreted as one model's held-out test performance.

This project is for research and demonstration only. It is not clinically validated or intended for diagnosis, treatment, or patient-care decisions.
