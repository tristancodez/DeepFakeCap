# Temporal Module README

## Purpose
The Temporal module detects deepfake inconsistencies across time, not just per-frame content.

## Implementation
- File: `backend/app/services/temporal_inference.py`
- Uses face-tracked frame sequences and motion consistency metrics.

## Pipeline
1. Sample face sequence (`target_fps=12`, `max_seconds=25`).
2. Build grayscale 224x224 face stream.
3. Compute temporal cues:
  - Optical flow warp error
  - Motion irregularity and jitter
  - Flicker index (high-frequency temporal energy)
  - High-frequency detail jitter
  - Detector instability from trajectory/confidence dynamics
4. Convert cue values to anomaly scores.
5. Combine anomalies into final temporal fake score.

## Output
- `temporal_score`: fake probability from temporal evidence.
- `temporal_confidence`: confidence based on sample reliability and cue agreement.
- `warp_error`: average frame warping residual.
- `flicker_index`: temporal flicker indicator.
- `num_frames`: frames used.

## Strengths
- Captures inter-frame artifacts missed by spatial models.
- Useful for face-swap jitter and temporal incoherence.

## Failure Modes
- Very stable or very short clips can reduce temporal evidence.
- No/partial face visibility across frames.

## API
- Endpoint: `POST /api/v1/predict/temporal`
- Input: multipart form-data with `file`.
