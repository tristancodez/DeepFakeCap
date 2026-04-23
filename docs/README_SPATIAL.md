# Spatial Module README

## Purpose
The Spatial module detects frame-level visual artifacts in faces and converts them into a video-level deepfake probability.

## Implementation
- File: `backend/app/services/spatial_inference.py`
- Models:
  - ResNeXt50 binary head
  - Xception binary head
- Weights loaded from Spatial root:
  - `resnext.pth`
  - `model.pth`

## Pipeline
1. Sample video frames (`fps=3`).
2. Detect a single face in each sampled frame using MTCNN.
3. Preprocess face to 299x299 and normalize.
4. Run both models.
5. Ensemble score = average sigmoid output of both models.
6. Aggregate frame scores to video-level output.

## Output
- `spatial_score`: mean fake probability across valid face frames.
- `spatial_confidence`: standard deviation of frame probabilities.
- `num_frames`: number of valid face frames used.

## Strengths
- Strong for texture-level synthesis artifacts.
- Fast enough for demo use.

## Failure Modes
- No visible face.
- Very low-quality, over-compressed, or dark videos.
- Heavy pose/occlusion.

## API
- Endpoint: `POST /api/v1/predict/spatial`
- Input: multipart form-data with `file`.
