from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a robust fusion meta-model from labeled fusion feature dataset."
    )
    parser.add_argument("--dataset", required=True, help="Path to labeled .xlsx or .csv file")
    parser.add_argument(
        "--label-column",
        default="label",
        help="Column containing labels (default: label)",
    )
    parser.add_argument(
        "--model-output",
        default="models/fusion_meta_model.joblib",
        help="Path to save trained model artifact",
    )
    parser.add_argument(
        "--metrics-output",
        default="models/fusion_meta_metrics.json",
        help="Path to save evaluation metrics JSON",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split size (default: 0.2)")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    return parser.parse_args()


def read_dataset(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_excel(path)


def normalize_labels(series: pd.Series) -> np.ndarray:
    mapping = {
        "real": 0,
        "fake": 1,
        "0": 0,
        "1": 1,
        0: 0,
        1: 1,
    }
    normalized = series.astype(str).str.strip().str.lower().map(mapping)
    if normalized.isna().any():
        bad_values = series[normalized.isna()].unique().tolist()
        raise ValueError(
            "Unsupported label values found. Use one of: real, fake, 0, 1. "
            f"Found: {bad_values}"
        )
    return normalized.to_numpy(dtype=np.int64)


def choose_feature_columns(df: pd.DataFrame, label_column: str) -> list[str]:
    ignore_columns = {
        label_column,
        "video_name",
        "video_path",
        "generated_at",
        "error",
        "heuristic_decision",
        "spatial_status",
        "rppg_status",
        "temporal_status",
    }

    numeric_cols = []
    for col in df.columns:
        if col in ignore_columns:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)

    if not numeric_cols:
        raise ValueError("No numeric feature columns found in dataset.")

    return numeric_cols


def build_model(random_state: int) -> object:
    base_estimators = [
        (
            "rf",
            RandomForestClassifier(
                n_estimators=450,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        (
            "hgb",
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_depth=6,
                max_iter=350,
                random_state=random_state,
            ),
        ),
        (
            "lr",
            make_pipeline(
                RobustScaler(),
                LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ),
    ]

    stacked = StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(max_iter=4000, class_weight="balanced"),
        stack_method="predict_proba",
        passthrough=True,
        cv=5,
        n_jobs=-1,
    )

    return make_pipeline(SimpleImputer(strategy="median"), stacked)


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset).resolve()

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    df = read_dataset(dataset_path)
    if args.label_column not in df.columns:
        raise ValueError(f"Label column '{args.label_column}' not found in dataset")

    df = df[df[args.label_column].notna() & (df[args.label_column].astype(str).str.strip() != "")].copy()
    if len(df) < 12:
        raise ValueError("Not enough labeled rows. Add more labeled videos before training.")

    y = normalize_labels(df[args.label_column])
    feature_columns = choose_feature_columns(df, args.label_column)
    X = df[feature_columns].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    model = build_model(args.random_state)
    model.fit(X_train, y_train)

    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(np.int64)

    metrics = {
        "rows_total": int(len(df)),
        "rows_train": int(len(X_train)),
        "rows_test": int(len(X_test)),
        "features": feature_columns,
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, prob)) if len(np.unique(y_test)) > 1 else 0.0,
    }

    model_output = Path(args.model_output).resolve()
    metrics_output = Path(args.metrics_output).resolve()
    model_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": model,
        "feature_columns": feature_columns,
        "label_mapping": {"real": 0, "fake": 1},
        "threshold": 0.5,
    }
    joblib.dump(artifact, model_output)

    with open(metrics_output, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[INFO] Model saved: {model_output}")
    print(f"[INFO] Metrics saved: {metrics_output}")
    print(
        "[INFO] Metrics => "
        f"acc={metrics['accuracy']:.4f}, f1={metrics['f1']:.4f}, auc={metrics['roc_auc']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
