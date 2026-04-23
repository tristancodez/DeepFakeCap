from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
from pathlib import Path
import sys
import time

import pandas as pd

PROJECT_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_BACKEND_DIR))

from app.services.fusion_inference import fusion_predictor  # noqa: E402


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
logger = logging.getLogger("fusion-dataset-builder")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate fusion training features from a folder of videos."
    )
    parser.add_argument("--input-folder", required=True, help="Folder containing videos")
    parser.add_argument(
        "--output-file",
        default="fusion_training_features.xlsx",
        help="Output path (.xlsx or .csv)",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=30,
        help="Maximum videos to process (default: 30)",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search videos recursively in input folder",
    )
    parser.add_argument(
        "--metadata-file",
        default="metadata.json",
        help="Metadata JSON filename/path with labels (default: metadata.json in input folder)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console log level (default: INFO)",
    )
    parser.add_argument(
        "--log-file",
        default="",
        help="Optional path to write logs to file",
    )
    return parser.parse_args()


def setup_logging(log_level: str, log_file: str) -> None:
    level = getattr(logging, log_level.upper(), logging.INFO)

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        file_path = Path(log_file).resolve()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(file_path, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def find_videos(folder: Path, recursive: bool) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    files = [p for p in folder.glob(pattern) if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
    return sorted(files)


def _normalize_label(raw: object) -> str | None:
    if raw is None:
        return None

    value = str(raw).strip().lower()
    if value in {"fake", "1", "deepfake", "manipulated"}:
        return "fake"
    if value in {"real", "0", "authentic", "original"}:
        return "real"
    return None


def load_metadata_labels(input_folder: Path, metadata_arg: str) -> dict[str, str]:
    metadata_path = Path(metadata_arg)
    if not metadata_path.is_absolute():
        metadata_path = input_folder / metadata_arg

    if not metadata_path.exists():
        logger.warning("Metadata file not found: %s. Labels will remain blank.", metadata_path)
        return {}

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        logger.warning("Could not read metadata file %s: %s", metadata_path, exc)
        return {}

    labels: dict[str, str] = {}

    # Expected common structure:
    # {
    #   "video_name.mp4": {"label": "FAKE"},
    #   ...
    # }
    if isinstance(data, dict):
        for key, value in data.items():
            label_value: object | None = None
            if isinstance(value, dict):
                label_value = value.get("label")
            else:
                label_value = value

            normalized = _normalize_label(label_value)
            if normalized is not None:
                labels[str(key)] = normalized

    logger.info("Loaded %d labels from metadata: %s", len(labels), metadata_path)
    return labels


def build_row(video_path: Path, result: dict[str, object], elapsed_s: float) -> dict[str, object]:
    modules = result["modules"]
    quality = result["quality"]

    row: dict[str, object] = {
        "video_name": video_path.name,
        "video_path": str(video_path),
        "heuristic_final_score": float(result["final_score"]),
        "heuristic_final_confidence": float(result["final_confidence"]),
        "heuristic_decision": str(result["decision"]),
        "process_time_sec": round(elapsed_s, 4),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }

    for module_name in ("spatial", "rppg", "temporal"):
        mod = modules[module_name]
        status = str(mod["status"])
        row[f"{module_name}_score"] = float(mod["score"])
        row[f"{module_name}_gate"] = float(mod["gate"])
        row[f"{module_name}_reliability"] = float(mod["reliability"])
        row[f"{module_name}_weight"] = float(mod["weight"])
        row[f"{module_name}_status"] = status
        row[f"{module_name}_ok"] = 1 if status == "ok" else 0

    for key, value in quality.items():
        row[f"quality_{key}"] = float(value)

    return row


def rows_to_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if "label" not in df.columns:
        df.insert(0, "label", "")
    else:
        cols = ["label"] + [c for c in df.columns if c != "label"]
        df = df[cols]
    return df


def write_output(df: pd.DataFrame, output_file: Path) -> Path:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_file.suffix.lower()

    if suffix == ".csv":
        df.to_csv(output_file, index=False)
        return output_file

    if suffix != ".xlsx":
        output_file = output_file.with_suffix(".xlsx")

    df.to_excel(output_file, index=False)
    return output_file


def main() -> int:
    args = parse_args()
    setup_logging(args.log_level, args.log_file)

    input_folder = Path(args.input_folder).resolve()
    output_file = Path(args.output_file).resolve()

    if not input_folder.exists() or not input_folder.is_dir():
        logger.error("Invalid input folder: %s", input_folder)
        return 1

    videos = find_videos(input_folder, args.recursive)
    if not videos:
        logger.error("No videos found in input folder.")
        return 1

    videos = videos[: max(1, args.max_videos)]
    logger.info("Found %d videos for feature generation.", len(videos))

    metadata_labels = load_metadata_labels(input_folder, args.metadata_file)

    rows: list[dict[str, object]] = []

    for idx, video in enumerate(videos, start=1):
        logger.info("(%d/%d) Processing: %s", idx, len(videos), video.name)
        started = time.perf_counter()
        try:
            result = fusion_predictor.predict_video(video)
            elapsed = time.perf_counter() - started
            row = build_row(video, result, elapsed)
            row["label"] = metadata_labels.get(video.name, "")
            rows.append(row)
            logger.info(
                "Done: score=%.4f, conf=%.4f, t=%.2fs",
                result["final_score"],
                result["final_confidence"],
                elapsed,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - started
            logger.warning("Failed for %s: %s (t=%.2fs)", video.name, exc, elapsed)
            rows.append(
                {
                    "label": metadata_labels.get(video.name, ""),
                    "video_name": video.name,
                    "video_path": str(video),
                    "error": str(exc),
                    "process_time_sec": round(elapsed, 4),
                    "generated_at": datetime.now().isoformat(timespec="seconds"),
                }
            )

        checkpoint_df = rows_to_df(rows)
        written_path = write_output(checkpoint_df, output_file)
        logger.info("Checkpoint saved (%d rows): %s", len(checkpoint_df), written_path)

    final_df = rows_to_df(rows)
    written_path = write_output(final_df, output_file)

    logger.info("Feature dataset written to: %s", written_path)
    logger.info("Labels were auto-filled from metadata.json when available.")
    logger.info("Review/fix label column if needed, then train meta-model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
