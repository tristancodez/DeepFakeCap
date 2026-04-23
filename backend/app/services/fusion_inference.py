from pathlib import Path
import logging

import cv2
import numpy as np

from app.services.rppg_inference import rppg_predictor
from app.services.spatial_inference import predictor
from app.services.temporal_inference import temporal_predictor

logger = logging.getLogger(__name__)


class FusionPredictor:
    """Adaptive gated fusion across Spatial, rPPG, and Temporal modules."""

    @staticmethod
    def _clip01(value: float) -> float:
        return float(np.clip(value, 0.0, 1.0))

    @staticmethod
    def _scale(value: float, low: float, high: float) -> float:
        if high <= low:
            return 0.0
        return float(np.clip((value - low) / (high - low), 0.0, 1.0))

    def _estimate_video_quality(self, video_path: Path, target_fps: int = 4, max_frames: int = 96) -> dict[str, float]:
        cap = cv2.VideoCapture(str(video_path))
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if src_fps <= 0:
            src_fps = float(target_fps)
        step = max(1, int(round(src_fps / target_fps)))

        blur_vals: list[float] = []
        brightness_vals: list[float] = []
        noise_vals: list[float] = []
        motion_vals: list[float] = []

        prev_gray: np.ndarray | None = None
        idx = 0

        while len(blur_vals) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            if idx % step != 0:
                idx += 1
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_f = gray.astype(np.float32)

            blur_vals.append(float(cv2.Laplacian(gray_f, cv2.CV_32F).var()))
            brightness_vals.append(float(np.mean(gray_f) / 255.0))

            smooth = cv2.GaussianBlur(gray_f, (5, 5), 0)
            noise_vals.append(float(np.std(gray_f - smooth) / 255.0))

            if prev_gray is not None:
                motion_vals.append(float(np.mean(cv2.absdiff(gray, prev_gray)) / 255.0))
            prev_gray = gray

            idx += 1

        cap.release()

        if not blur_vals:
            raise ValueError("Unable to sample video frames for fusion quality gating")

        blur = float(np.mean(blur_vals))
        brightness = float(np.mean(brightness_vals))
        noise = float(np.mean(noise_vals))
        motion = float(np.mean(motion_vals)) if motion_vals else 0.0

        blur_quality = self._scale(blur, 25.0, 130.0)
        lighting_quality = self._clip01(1.0 - (abs(brightness - 0.52) / 0.52))
        noise_quality = self._clip01(1.0 - (abs(noise - 0.028) / 0.05))
        motion_quality = self._scale(motion, 0.008, 0.10)

        overall_quality = self._clip01(
            0.35 * blur_quality
            + 0.25 * lighting_quality
            + 0.20 * noise_quality
            + 0.20 * motion_quality
        )

        return {
            "blur_quality": blur_quality,
            "lighting_quality": lighting_quality,
            "noise_quality": noise_quality,
            "motion_quality": motion_quality,
            "overall_quality": overall_quality,
        }

    def _compute_base_gates(self, quality: dict[str, float]) -> dict[str, float]:
        g_spatial = self._clip01(
            0.55 * quality["blur_quality"]
            + 0.20 * quality["lighting_quality"]
            + 0.15 * quality["noise_quality"]
            + 0.10 * quality["motion_quality"]
        )
        g_rppg = self._clip01(
            0.45 * quality["lighting_quality"]
            + 0.30 * quality["noise_quality"]
            + 0.20 * quality["motion_quality"]
            + 0.05 * quality["blur_quality"]
        )
        g_temporal = self._clip01(
            0.50 * quality["motion_quality"]
            + 0.25 * quality["blur_quality"]
            + 0.15 * quality["noise_quality"]
            + 0.10 * quality["lighting_quality"]
        )

        return {
            "spatial": g_spatial,
            "rppg": g_rppg,
            "temporal": g_temporal,
        }

    def _run_modules(self, video_path: Path) -> dict[str, dict[str, float | int | str]]:
        modules: dict[str, dict[str, float | int | str]] = {}

        try:
            spatial = predictor.predict_video(video_path)
            rel = self._clip01((1.0 - float(spatial["spatial_confidence"]) / 0.25) * self._clip01(float(spatial["num_frames"]) / 40.0))
            modules["spatial"] = {
                "score": float(spatial["spatial_score"]),
                "reliability": rel,
                "num_frames": int(spatial["num_frames"]),
                "status": "ok",
            }
        except Exception as exc:
            logger.warning("[fusion] Spatial module failed: %s", exc)
            modules["spatial"] = {"score": 0.5, "reliability": 0.0, "num_frames": 0, "status": f"failed: {exc}"}

        try:
            rppg = rppg_predictor.predict_video(video_path)
            rel = self._clip01(float(rppg["rppg_confidence"]) * self._clip01(float(rppg["num_frames"]) / 120.0))
            modules["rppg"] = {
                "score": float(rppg["rppg_score"]),
                "reliability": rel,
                "num_frames": int(rppg["num_frames"]),
                "status": "ok",
            }
        except Exception as exc:
            logger.warning("[fusion] rPPG module failed: %s", exc)
            modules["rppg"] = {"score": 0.5, "reliability": 0.0, "num_frames": 0, "status": f"failed: {exc}"}

        try:
            temporal = temporal_predictor.predict_video(video_path)
            rel = self._clip01(float(temporal["temporal_confidence"]) * self._clip01(float(temporal["num_frames"]) / 100.0))
            modules["temporal"] = {
                "score": float(temporal["temporal_score"]),
                "reliability": rel,
                "num_frames": int(temporal["num_frames"]),
                "status": "ok",
            }
        except Exception as exc:
            logger.warning("[fusion] Temporal module failed: %s", exc)
            modules["temporal"] = {"score": 0.5, "reliability": 0.0, "num_frames": 0, "status": f"failed: {exc}"}

        return modules

    def predict_video(self, video_path: Path) -> dict[str, object]:
        logger.info("[fusion] Starting gated fusion for video: %s", video_path)
        quality = self._estimate_video_quality(video_path)
        logger.info(
            "[fusion] Quality gates: blur=%.3f light=%.3f noise=%.3f motion=%.3f overall=%.3f",
            quality["blur_quality"],
            quality["lighting_quality"],
            quality["noise_quality"],
            quality["motion_quality"],
            quality["overall_quality"],
        )

        base_gates = self._compute_base_gates(quality)
        modules = self._run_modules(video_path)

        raw_weights: dict[str, float] = {}
        for name in ["spatial", "rppg", "temporal"]:
            reliability = float(modules[name]["reliability"])
            gate = base_gates[name]
            raw_weights[name] = gate * (0.30 + 0.70 * reliability)

        weight_sum = float(sum(raw_weights.values()))
        if weight_sum <= 1e-8:
            raise ValueError("Fusion failed: all module weights collapsed to zero")

        weights = {name: value / weight_sum for name, value in raw_weights.items()}
        final_score = float(
            sum(weights[name] * float(modules[name]["score"]) for name in ["spatial", "rppg", "temporal"])
        )

        weighted_reliability = float(
            sum(weights[name] * float(modules[name]["reliability"]) for name in ["spatial", "rppg", "temporal"])
        )
        gate_balance = 1.0 - float(np.std(list(weights.values())))
        final_confidence = self._clip01(
            0.45 * weighted_reliability + 0.35 * float(quality["overall_quality"]) + 0.20 * gate_balance
        )

        module_reports: dict[str, dict[str, float | str]] = {}
        for name in ["spatial", "rppg", "temporal"]:
            module_reports[name] = {
                "score": float(modules[name]["score"]),
                "gate": float(base_gates[name]),
                "reliability": float(modules[name]["reliability"]),
                "weight": float(weights[name]),
                "status": str(modules[name]["status"]),
            }

        decision = "fake" if final_score >= 0.5 else "real"

        logger.info(
            "[fusion] Weights: spatial=%.3f rppg=%.3f temporal=%.3f",
            weights["spatial"],
            weights["rppg"],
            weights["temporal"],
        )
        logger.info(
            "[fusion] Final: score=%.4f confidence=%.4f decision=%s",
            final_score,
            final_confidence,
            decision,
        )

        return {
            "final_score": final_score,
            "final_confidence": final_confidence,
            "decision": decision,
            "modules": module_reports,
            "quality": quality,
        }


fusion_predictor = FusionPredictor()
