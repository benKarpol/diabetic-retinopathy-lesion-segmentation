# Data

This repository does **not** contain the IDRiD dataset. Obtain it from the original source and review its terms (CC BY 4.0, attribution required):

- IEEE DataPort: <https://doi.org/10.21227/H25W98>
- IDRiD challenge site: <https://idrid.grand-challenge.org/>

Use the "Segmentation" part (A) and arrange it like this:

```
data/
  1. Original Images/
    a. Training Set/   IDRiD_01.jpg ... IDRiD_54.jpg
    b. Testing Set/    IDRiD_55.jpg ... IDRiD_81.jpg
  2. All Segmentation Groundtruths/
    a. Training Set/
      1. Microaneurysms/  2. Haemorrhages/  3. Hard Exudates/  4. Soft Exudates/  5. Optic Disc/
    b. Testing Set/      (same sub-folders)
```

The files in `data/` are ignored by git. The fixed 43/11 train/validation split is in `reproduction/clean_protocol/split_manifest.json`.
