from pathlib import Path
import logging

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger = logging.getLogger(__name__)


class TemporalPredictor:
    """Temporal deepfake detector using motion consistency and flicker analysis."""

    def __init__(self, target_fps: int = 12, max_seconds: int = 25) -> None:
        self._mtcnn = MTCNN(keep_all=False, device=device)
        self._target_fps = target_fps
        self._max_seconds = max_seconds

    def _extract_face_sequence(self, video_path: Path) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        logger.info("[temporal] Extracting face sequence from video: %s", video_path)
        cap = cv2.VideoCapture(str(video_path))
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if src_fps <= 0:
            src_fps = float(self._target_fps)

        step = max(1, int(round(src_fps / self._target_fps)))
        max_frames = self._target_fps * self._max_seconds

        sequence: list[np.ndarray] = []
        trajectory: list[np.ndarray] = []
        detector_probs: list[float] = []
        idx = 0
        processed = 0

        while len(sequence) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            processed += 1

            if idx % step != 0:
                idx += 1
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes, probs = self._mtcnn.detect(rgb)
            if boxes is None or probs is None or probs[0] < 0.90:
                idx += 1
                continue

            x1, y1, x2, y2 = boxes[0]
            h, w, _ = rgb.shape
            x1 = int(max(0, min(w - 1, x1)))
            y1 = int(max(0, min(h - 1, y1)))
            x2 = int(max(0, min(w, x2)))
            y2 = int(max(0, min(h, y2)))
            if x2 - x1 < 50 or y2 - y1 < 50:
                idx += 1
                continue

            cx = ((x1 + x2) * 0.5) / max(w, 1)
            cy = ((y1 + y2) * 0.5) / max(h, 1)
            face_area = ((x2 - x1) * (y2 - y1)) / max(w * h, 1)

            face = rgb[y1:y2, x1:x2]
            gray = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)
            gray = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
            sequence.append(gray)
            trajectory.append(np.array([cx, cy, face_area], dtype=np.float32))
            detector_probs.append(float(probs[0]))
            idx += 1

            if len(sequence) % 20 == 0:
                logger.info(
                    "[temporal] Accepted %d face frames (processed raw: %d)",
                    len(sequence),
                    processed,
                )

        cap.release()
        logger.info("[temporal] Sequence extraction complete with %d frames", len(sequence))
        if not sequence:
            return sequence, np.empty((0, 3), dtype=np.float32), np.array([], dtype=np.float32)

        return (
            sequence,
            np.array(trajectory, dtype=np.float32),
            np.array(detector_probs, dtype=np.float32),
        )

    @staticmethod
    def _flow_metrics(prev_frame: np.ndarray, curr_frame: np.ndarray) -> tuple[float, float]:
        prev = prev_frame.astype(np.uint8)
        curr = curr_frame.astype(np.uint8)

        flow = cv2.calcOpticalFlowFarneback(
            prev,
            curr,
            None,
            0.5,
            3,
            21,
            3,
            5,
            1.2,
            0,
        )

        h, w = prev.shape
        grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (grid_x + flow[..., 0]).astype(np.float32)
        map_y = (grid_y + flow[..., 1]).astype(np.float32)

        warped_prev = cv2.remap(
            prev,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

        warp_error = float(np.mean(np.abs(curr.astype(np.float32) - warped_prev.astype(np.float32))) / 255.0)

        flow_mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        motion_level = float(np.mean(flow_mag))

        return warp_error, motion_level

    @staticmethod
    def _flicker_index(face_sequence: list[np.ndarray]) -> float:
        if len(face_sequence) < 12:
            return 1.0

        luminance = np.array([np.mean(frame) for frame in face_sequence], dtype=np.float32)
        luminance = luminance - np.mean(luminance)

        kernel = np.ones(9, dtype=np.float32) / 9.0
        smooth = np.convolve(luminance, kernel, mode="same")
        residual = luminance - smooth

        spectrum = np.abs(np.fft.rfft(residual))
        if len(spectrum) < 4:
            return 1.0

        high_band = spectrum[int(len(spectrum) * 0.35) :]
        total_energy = float(np.sum(spectrum) + 1e-8)
        high_energy = float(np.sum(high_band))

        return float(np.clip(high_energy / total_energy, 0.0, 1.0))

    @staticmethod
    def _detector_instability(trajectory: np.ndarray, detector_probs: np.ndarray) -> float:
        if len(trajectory) < 8:
            return 1.0

        centers = trajectory[:, :2]
        scales = trajectory[:, 2]

        center_acc = np.linalg.norm(np.diff(centers, n=2, axis=0), axis=1)
        scale_acc = np.abs(np.diff(scales, n=2))

        center_jitter = float(np.mean(center_acc))
        scale_jitter = float(np.mean(scale_acc))

        conf_std = float(np.std(detector_probs)) if len(detector_probs) > 1 else 0.0
        conf_drop = float(np.clip((0.95 - float(np.mean(detector_probs))) / 0.12, 0.0, 1.0))

        center_anom = float(np.clip((center_jitter - 0.0010) / 0.0050, 0.0, 1.0))
        scale_anom = float(np.clip((scale_jitter - 0.0008) / 0.0040, 0.0, 1.0))
        conf_var_anom = float(np.clip((conf_std - 0.006) / 0.030, 0.0, 1.0))

        return float(np.clip(0.45 * center_anom + 0.25 * scale_anom + 0.20 * conf_var_anom + 0.10 * conf_drop, 0.0, 1.0))

    @staticmethod
    def _scale_range(value: float, low: float, high: float) -> float:
        if high <= low:
            return 0.0
        return float(np.clip((value - low) / (high - low), 0.0, 1.0))

    @staticmethod
    def _hf_jitter_index(face_sequence: list[np.ndarray]) -> float:
        if len(face_sequence) < 10:
            return 1.0

        energies: list[float] = []
        for frame in face_sequence:
            lap = cv2.Laplacian(frame, cv2.CV_32F, ksize=3)
            energies.append(float(np.mean(np.abs(lap))))

        energy_arr = np.array(energies, dtype=np.float32)
        return float(np.std(energy_arr) / (np.mean(energy_arr) + 1e-6))

    def predict_video(self, video_path: Path) -> dict[str, float | int]:
        logger.info("[temporal] Starting prediction for video: %s", video_path)
        sequence, trajectory, detector_probs = self._extract_face_sequence(video_path)
        if len(sequence) < 24:
            logger.warning("[temporal] Not enough usable frames: %d", len(sequence))
            raise ValueError("Insufficient face frames for temporal analysis")

        warp_errors: list[float] = []
        motion_levels: list[float] = []

        progress_step = max(1, (len(sequence) - 1) // 5)
        for i in range(1, len(sequence)):
            warp_error, motion_level = self._flow_metrics(sequence[i - 1], sequence[i])
            warp_errors.append(warp_error)
            motion_levels.append(motion_level)

            if i % progress_step == 0 or i == len(sequence) - 1:
                logger.info("[temporal] Processed %d/%d frame transitions", i, len(sequence) - 1)

        warp_arr = np.array(warp_errors, dtype=np.float32)
        motion_arr = np.array(motion_levels, dtype=np.float32)

        warp_mean = float(np.mean(warp_arr))
        motion_mean = float(np.mean(motion_arr))
        motion_std = float(np.std(motion_arr))

        flicker = self._flicker_index(sequence)
        hf_jitter = self._hf_jitter_index(sequence)
        detector_anomaly = self._detector_instability(trajectory, detector_probs)

        motion_irregularity = float(motion_std / (motion_mean + 1e-6))
        warp_jitter = float(np.std(warp_arr))

        # Absolute cue calibration (dataset-agnostic heuristics):
        # real clips usually stay near lower range, fake artifacts push upper range.
        warp_anomaly = self._scale_range(warp_mean, 0.040, 0.100)
        jitter_anomaly = self._scale_range(warp_jitter, 0.008, 0.030)
        motion_anomaly = self._scale_range(motion_irregularity, 0.38, 0.92)
        flicker_anomaly = self._scale_range(flicker, 0.16, 0.44)
        hf_anomaly = self._scale_range(hf_jitter, 0.10, 0.30)

        weighted_anomaly = (
            0.30 * warp_anomaly
            + 0.16 * jitter_anomaly
            + 0.16 * motion_anomaly
            + 0.14 * flicker_anomaly
            + 0.10 * hf_anomaly
            + 0.14 * detector_anomaly
        )
        peak_anomaly = max(
            warp_anomaly,
            jitter_anomaly,
            motion_anomaly,
            flicker_anomaly,
            hf_anomaly,
            detector_anomaly,
        )
        strong_cues = sum(
            1
            for x in [
                warp_anomaly,
                jitter_anomaly,
                motion_anomaly,
                flicker_anomaly,
                hf_anomaly,
                detector_anomaly,
            ]
            if x > 0.75
        )

        temporal_score = float(np.clip(0.70 * weighted_anomaly + 0.30 * peak_anomaly, 0.0, 1.0))
        if strong_cues >= 2:
            temporal_score = float(np.clip(temporal_score + 0.08, 0.0, 1.0))

        transition_count = len(sequence) - 1
        sample_reliability = float(np.clip(transition_count / 90.0, 0.0, 1.0))
        metric_agreement = 1.0 - float(
            np.std(
                [
                    warp_anomaly,
                    jitter_anomaly,
                    motion_anomaly,
                    flicker_anomaly,
                    hf_anomaly,
                    detector_anomaly,
                ]
            )
        )
        evidence_strength = float(np.mean([warp_anomaly, jitter_anomaly, motion_anomaly, flicker_anomaly, hf_anomaly, detector_anomaly]))
        temporal_confidence = float(np.clip(0.55 * sample_reliability + 0.30 * metric_agreement + 0.15 * evidence_strength, 0.0, 1.0))
        if peak_anomaly < 0.35:
            temporal_confidence = min(temporal_confidence, 0.78)

        result = {
            "temporal_score": temporal_score,
            "temporal_confidence": temporal_confidence,
            "warp_error": warp_mean,
            "flicker_index": flicker,
            "num_frames": int(len(sequence)),
        }
        logger.info(
            "[temporal] Cue summary: warp_anom=%.3f jitter_anom=%.3f motion_anom=%.3f flicker_anom=%.3f hf_anom=%.3f det_anom=%.3f",
            warp_anomaly,
            jitter_anomaly,
            motion_anomaly,
            flicker_anomaly,
            hf_anomaly,
            detector_anomaly,
        )
        logger.info(
            "[temporal] Completed prediction: score=%.4f confidence=%.4f warp=%.4f flicker=%.4f hf_jitter=%.4f",
            result["temporal_score"],
            result["temporal_confidence"],
            result["warp_error"],
            result["flicker_index"],
            hf_jitter,
        )
        return result


temporal_predictor = TemporalPredictor()
