# rPPG Module README

## Purpose
The rPPG module checks physiological consistency in the face region. Real videos usually preserve pulse-like color changes; fake videos often distort them.

## Implementation
- File: `backend/app/services/rppg_inference.py`
- Core method: POS (Plane-Orthogonal-to-Skin) pulse extraction.
- Supporting signal analysis from SciPy:
  - Butterworth bandpass
  - Welch PSD

## Pipeline
1. Sample face frames at target temporal rate (`target_fps=30`).
2. Extract RGB traces from forehead, left cheek, and right cheek.
3. Normalize traces and compute POS pulse signal.
4. Bandpass filter in physiological band (0.7 Hz to 4.0 Hz).
5. Estimate heart-rate peak and signal-to-noise ratio.
6. Measure cross-region correlation consistency.
7. Convert quality cues into fake score.

## Output
- `rppg_score`: fake probability (`1 - physiological quality`).
- `rppg_confidence`: physiological signal quality score.
- `estimated_hr_bpm`: estimated heart rate.
- `num_frames`: valid frames used.

## Strengths
- Adds cross-domain evidence beyond texture artifacts.
- Useful when visual artifacts are subtle.

## Failure Modes
- Low light, motion blur, fast head movement.
- Insufficient visible skin region.
- Very short clips.

## API
- Endpoint: `POST /api/v1/predict/rppg`
- Input: multipart form-data with `file`.
