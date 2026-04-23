# Gates README

## Purpose
Gates dynamically adjust trust in each module based on clip quality and module reliability.

## Where It Lives
- File: `backend/app/services/fusion_inference.py`
- Methods:
  - `_estimate_video_quality`
  - `_compute_base_gates`

## Quality Signals Used
- `blur_quality`: sharpness proxy from Laplacian variance.
- `lighting_quality`: brightness closeness to mid-range.
- `noise_quality`: residual noise profile from smoothed frame difference.
- `motion_quality`: average frame-to-frame intensity change.
- `overall_quality`: weighted blend of the above.

## Base Gate Logic
Three gates are generated:
- Spatial gate: more sensitive to blur/detail quality.
- rPPG gate: more sensitive to lighting/noise/motion stability.
- Temporal gate: more sensitive to motion plus detail quality.

## Reliability Adjustment
Each module also contributes its own reliability estimate:
- Spatial: lower prediction variance and enough face frames increase reliability.
- rPPG: stronger physiological confidence and enough frames increase reliability.
- Temporal: stronger temporal confidence and enough frames increase reliability.

## Final Weight Formula
For each module:
- raw weight = gate * (0.30 + 0.70 * reliability)
- normalized weight = raw weight / sum(all raw weights)

This prevents a weak module from dominating fusion when quality is poor.
