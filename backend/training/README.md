# Fusion Meta-Model Training

This folder contains scripts to build a training dataset from your existing 3 modules + gates + fusion outputs, and then train a robust fusion model.

## 1) Generate Feature Dataset From Video Folder
Use this first to process your videos and create an Excel file.

Command:

```bash
python training/build_fusion_dataset.py --input-folder "D:/path/to/videos" --max-videos 30 --output-file "training/fusion_training_features.xlsx"
```

With runtime logs (console + optional file):

```bash
python training/build_fusion_dataset.py --input-folder "D:/path/to/videos" --max-videos 30 --log-level INFO --log-file "training/dataset_build.log"
```

If the folder contains `metadata.json` with labels, they are auto-filled in the `label` column.

You can also pass a custom metadata path:

```bash
python training/build_fusion_dataset.py --input-folder "D:/path/to/videos" --max-videos 30 --metadata-file "metadata.json"
```

Optional:
- add `--recursive` if videos are inside subfolders
- output can also be `.csv`

What it writes:
- one row per video
- module features (`score`, `gate`, `reliability`, `weight`, status flags)
- quality features (`blur`, `lighting`, `noise`, `motion`, `overall`)
- heuristic fusion outputs (`final_score`, `final_confidence`, decision)
- `label` column (auto-filled when metadata labels are found)

Save behavior:
- the output file is checkpoint-saved after every processed video
- if the run is interrupted, processed rows remain available in the file

## 2) Label the Dataset
Open the generated file and fill `label` column with one of:
- `real` or `fake`
- `0` or `1`

## 3) Train Fusion Meta-Model

Command:

```bash
python training/train_fusion_model.py --dataset "training/fusion_training_features.xlsx"
```

Outputs:
- `models/fusion_meta_model.joblib`
- `models/fusion_meta_metrics.json`

## Model Used
A robust stacked ensemble for tabular features:
- RandomForest
- HistGradientBoosting
- LogisticRegression branch
- LogisticRegression meta-classifier

This model is designed for small/medium labeled sets and can improve over heuristic fusion once enough labeled data is added.
