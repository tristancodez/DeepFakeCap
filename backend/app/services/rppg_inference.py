from pathlib import Path
import importlib
import logging

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger = logging.getLogger(__name__)


class RPPGPredictor:
    """rPPG-based deepfake scoring using POS pulse extraction and coherence metrics."""

    def __init__(self, target_fps: int = 30, max_seconds: int = 20) -> None:
        self._mtcnn = MTCNN(keep_all=False, device=device)
        self._target_fps = target_fps
        self._max_seconds = max_seconds

    def _extract_roi_traces(self, video_path: Path) -> tuple[np.ndarray, np.ndarray]:
        logger.info("[rppg] Extracting ROI traces from video: %s", video_path)
        cap = cv2.VideoCapture(str(video_path))
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if src_fps <= 0:
            src_fps = float(self._target_fps)

        step = max(1, int(round(src_fps / self._target_fps)))
        max_frames = self._target_fps * self._max_seconds

        traces: list[np.ndarray] = []
        timestamps: list[float] = []

        idx = 0
        accepted = 0
        processed_frames = 0
        while accepted < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            processed_frames += 1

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

            if x2 - x1 < 40 or y2 - y1 < 40:
                idx += 1
                continue

            face = rgb[y1:y2, x1:x2]
            region_means = self._region_rgb_means(face)
            traces.append(region_means)
            timestamps.append(float(idx / src_fps))

            accepted += 1
            idx += 1

            if accepted % 30 == 0:
                logger.info(
                    "[rppg] Accepted %d face frames (processed raw frames: %d)",
                    accepted,
                    processed_frames,
                )

        cap.release()
        logger.info(
            "[rppg] Trace extraction finished with %d accepted face frames",
            accepted,
        )

        if not traces:
            return np.array([], dtype=np.float32), np.empty((0, 3, 3), dtype=np.float32)

        return np.array(timestamps, dtype=np.float32), np.array(traces, dtype=np.float32)

    @staticmethod
    def _region_rgb_means(face: np.ndarray) -> np.ndarray:
        h, w, _ = face.shape

        def clip_slice(y0: float, y1: float, x0: float, x1: float) -> np.ndarray:
            ys = int(max(0, min(h - 1, y0 * h)))
            ye = int(max(1, min(h, y1 * h)))
            xs = int(max(0, min(w - 1, x0 * w)))
            xe = int(max(1, min(w, x1 * w)))
            roi = face[ys:ye, xs:xe]
            if roi.size == 0:
                return face
            return roi

        forehead = clip_slice(0.16, 0.38, 0.25, 0.75)
        left_cheek = clip_slice(0.52, 0.82, 0.08, 0.42)
        right_cheek = clip_slice(0.52, 0.82, 0.58, 0.92)

        return np.stack(
            [
                np.mean(forehead, axis=(0, 1)),
                np.mean(left_cheek, axis=(0, 1)),
                np.mean(right_cheek, axis=(0, 1)),
            ],
            axis=0,
        )

    @staticmethod
    def _bandpass(signal_in: np.ndarray, fs: float) -> np.ndarray:
        scipy_signal = _get_scipy_signal()
        low, high = 0.7, 4.0
        nyquist = max(0.5, fs / 2.0)
        wn_low = max(1e-4, low / nyquist)
        wn_high = min(0.99, high / nyquist)

        if wn_low >= wn_high:
            return signal_in

        b, a = scipy_signal.butter(3, [wn_low, wn_high], btype="band")
        if len(signal_in) < 30:
            return signal_in
        return scipy_signal.filtfilt(b, a, signal_in)

    def _pos_pulse(self, rgb_trace: np.ndarray, fs: float) -> np.ndarray | None:
        if rgb_trace.shape[0] < int(2.5 * fs):
            return None

        eps = 1e-8
        normalized = rgb_trace / (np.mean(rgb_trace, axis=0, keepdims=True) + eps)
        window = int(1.6 * fs)

        pulse = np.zeros(normalized.shape[0], dtype=np.float32)
        overlap_count = np.zeros(normalized.shape[0], dtype=np.float32)

        for start in range(0, normalized.shape[0] - window):
            chunk = normalized[start : start + window].T
            proj = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]]) @ chunk
            s1, s2 = proj[0], proj[1]
            alpha = np.std(s1) / (np.std(s2) + eps)
            h = s1 + alpha * s2
            h = h - np.mean(h)

            pulse[start : start + window] += h.astype(np.float32)
            overlap_count[start : start + window] += 1.0

        valid = overlap_count > 0
        pulse[valid] = pulse[valid] / overlap_count[valid]
        pulse = self._bandpass(pulse, fs)
        pulse = pulse - np.mean(pulse)
        pulse_std = np.std(pulse) + eps
        pulse = pulse / pulse_std
        return pulse

    @staticmethod
    def _hr_and_snr(pulse: np.ndarray, fs: float) -> tuple[float, float]:
        scipy_signal = _get_scipy_signal()
        if len(pulse) < 64:
            return 0.0, -20.0

        freqs, psd = scipy_signal.welch(pulse, fs=fs, nperseg=min(len(pulse), 256))
        band = (freqs >= 0.7) & (freqs <= 4.0)
        if not np.any(band):
            return 0.0, -20.0

        band_freqs = freqs[band]
        band_psd = psd[band]

        peak_idx = int(np.argmax(band_psd))
        peak_freq = float(band_freqs[peak_idx])
        peak_power = float(band_psd[peak_idx])

        mask_noise = np.abs(band_freqs - peak_freq) > 0.12
        noise_power = float(np.mean(band_psd[mask_noise])) if np.any(mask_noise) else 1e-8
        snr_db = 10.0 * np.log10((peak_power + 1e-8) / (noise_power + 1e-8))

        return peak_freq * 60.0, float(snr_db)

    @staticmethod
    def _effective_fs(timestamps: np.ndarray) -> float:
        if len(timestamps) < 2:
            return 30.0
        dt = np.diff(timestamps)
        dt = dt[dt > 0]
        if len(dt) == 0:
            return 30.0
        return float(1.0 / np.median(dt))

    def predict_video(self, video_path: Path) -> dict[str, float | int]:
        logger.info("[rppg] Starting prediction for video: %s", video_path)
        timestamps, traces = self._extract_roi_traces(video_path)
        if len(timestamps) < 80:
            logger.warning("[rppg] Not enough frames for analysis: %d", len(timestamps))
            raise ValueError("Insufficient face frames for rPPG analysis")

        fs = self._effective_fs(timestamps)
        logger.info("[rppg] Effective sampling rate: %.2f Hz", fs)

        pulses: list[np.ndarray] = []
        hr_values: list[float] = []
        snr_values: list[float] = []

        for region_idx in range(traces.shape[1]):
            pulse = self._pos_pulse(traces[:, region_idx, :], fs)
            if pulse is None:
                logger.info("[rppg] Region %d skipped due to short signal", region_idx)
                continue

            hr, snr = self._hr_and_snr(pulse, fs)
            if hr <= 0:
                logger.info("[rppg] Region %d skipped due to invalid HR", region_idx)
                continue

            pulses.append(pulse)
            hr_values.append(hr)
            snr_values.append(snr)
            logger.info("[rppg] Region %d HR=%.1f bpm SNR=%.2f dB", region_idx, hr, snr)

        if len(pulses) < 2:
            logger.warning("[rppg] Stable pulse count too low: %d", len(pulses))
            raise ValueError("Unable to estimate stable rPPG signal")

        correlations: list[float] = []
        for i in range(len(pulses)):
            for j in range(i + 1, len(pulses)):
                a = pulses[i]
                b = pulses[j]
                min_len = min(len(a), len(b))
                if min_len < 60:
                    continue
                corr = np.corrcoef(a[:min_len], b[:min_len])[0, 1]
                if np.isnan(corr):
                    continue
                correlations.append(float(np.abs(corr)))

        if not correlations:
            logger.warning("[rppg] Correlation stage produced no valid pairs")
            raise ValueError("Low inter-region signal coherence")

        coherence = float(np.clip(np.mean(correlations), 0.0, 1.0))
        mean_snr = float(np.mean(snr_values))
        snr_quality = float(np.clip((mean_snr + 5.0) / 18.0, 0.0, 1.0))

        hr_std = float(np.std(hr_values))
        hr_stability = float(np.clip(1.0 - (hr_std / 18.0), 0.0, 1.0))

        quality = 0.45 * coherence + 0.35 * snr_quality + 0.20 * hr_stability
        fake_score = float(np.clip(1.0 - quality, 0.0, 1.0))

        result = {
            "rppg_score": fake_score,
            "rppg_confidence": float(np.clip(quality, 0.0, 1.0)),
            "estimated_hr_bpm": float(np.mean(hr_values)),
            "num_frames": int(len(timestamps)),
        }
        logger.info(
            "[rppg] Completed prediction: score=%.4f confidence=%.4f hr=%.2f",
            result["rppg_score"],
            result["rppg_confidence"],
            result["estimated_hr_bpm"],
        )
        return result


rppg_predictor = RPPGPredictor()


def _get_scipy_signal():
    try:
        scipy_signal = importlib.import_module("scipy.signal")
    except ImportError as exc:
        raise RuntimeError(
            "SciPy is required for rPPG module. Install with: python -m pip install scipy==1.13.1"
        ) from exc
    return scipy_signal
