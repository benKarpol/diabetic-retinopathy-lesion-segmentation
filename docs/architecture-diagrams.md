# Architecture Diagrams

## 1. End-to-End Workflow
```mermaid
flowchart TD
    A[IDRiD RGB Image + 5 Masks] --> B[ROI Crop + CLAHE]
    B --> C[Patch Extraction]
    C --> D[Lesion-Aware Sampling]
    D --> E[Hard Positive Quota Batching]
    E --> F[Segmentation Model]
    F --> G[5-Channel Probabilities]
    G --> H[Weighted Dice + Focal + BCE]
    H --> I[Backprop + Optimizer]
    I --> J[Validation Metrics]
    J --> K[Best Checkpoint by Lesion Dice]
    K --> L[K-Fold Summary + Ensemble-Ready Artifacts]
```

## 2. Model High-Level Block
```mermaid
flowchart LR
    A[Input Tensor Bx3xHxW] --> B[Encoder]
    B --> C[Bottleneck]
    C --> D[Decoder + Attention Gates]
    D --> E[Multi-Head 1x1 Convs]
    E --> F[Concatenate 5 Channels]
    F --> G[Sigmoid]
    G --> H[Output Tensor Bx5xHxW]
```

## 3. Pretrained ResNet18 U-Net Path
```mermaid
flowchart TD
    A[Input RGB] --> B[ResNet18 Stem]
    B --> C[Layer1]
    C --> D[Layer2]
    D --> E[Layer3]
    E --> F[Layer4]
    F --> G[Bottleneck Conv + Dropout]
    G --> H[Up4 + AG + Dec4]
    H --> I[Up3 + AG + Dec3]
    I --> J[Up2 + AG + Dec2]
    J --> K[Up1 + AG + Dec1]
    K --> L[5 Heads]
    L --> M[Sigmoid Output]
```

## 4. K-Fold Training Loop
```mermaid
flowchart TD
    A[Build K Folds] --> B[Select Fold i as Validation]
    B --> C[Build Train/Val Loaders]
    C --> D[Train Epoch]
    D --> E[Validate Epoch]
    E --> F{Better Lesion Dice?}
    F -- Yes --> G[Save Best Fold Checkpoint]
    F -- No --> H[Continue]
    G --> H
    H --> I{More Epochs?}
    I -- Yes --> D
    I -- No --> J{More Folds?}
    J -- Yes --> B
    J -- No --> K[Write cv_summary.json]
```

## 5. Data Sampling Logic
```mermaid
flowchart TD
    A[Sample Image] --> B[Mixed Patch Size Draw]
    B --> C{Lesion Target Crop?}
    C -- Yes --> D[Pick Class MA/HE/EX/SE by probs]
    D --> E[Crop Around Positive Pixels]
    C -- No --> F[Fallback Lesion/Random Crop]
    E --> G[Augmentation]
    F --> G
    G --> H[Resize to Patch Size]
    H --> I[Batch Builder with per-class quotas]
```
