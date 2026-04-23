# Multi-Modal Deepfake Detection (Spatial + rPPG + Temporal + Fusion)

This project exposes a modular deepfake detection backend and a React frontend demo.

## Architecture
- Spatial module: visual artifact detector from face frames.
- rPPG module: physiological consistency detector from skin color dynamics.
- Temporal module: inter-frame motion consistency detector.
- Gates: quality-aware trust assignment to each module.
- Fusion: weighted integration of all module scores.

## Project Structure
- `backend/` FastAPI server and module services.
- `frontend/` React demo UI.
- `docs/` module-level documentation.
- root model files (`model.pth`, `resnext.pth`) used by spatial inference.

## Detailed Module Docs
- Spatial: `docs/README_SPATIAL.md`
- rPPG: `docs/README_RPPG.md`
- Temporal: `docs/README_TEMPORAL.md`
- Gates: `docs/README_GATES.md`
- Fusion: `docs/README_FUSION.md`

## Backend Setup
From `Spatial/backend`:

1. Create and activate virtual environment.
2. Install requirements:
   `python -m pip install -r requirements.txt`
3. Install local pytorchcv wheel:
   `python -m pip install ../pytorchcv-0.0.55-py2.py3-none-any.whl`
4. Start server:
   `python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000`

## Trainable Fusion Meta-Model Workflow
You can train a learned fusion model (instead of only heuristic fusion) using your own videos.

From `Spatial/backend`:

1. Generate feature dataset from videos (example: 30 videos):
   `python training/build_fusion_dataset.py --input-folder "D:/path/to/videos" --max-videos 30 --output-file "training/fusion_training_features.xlsx"`
2. Open the generated file and fill `label` column (`real`/`fake` or `0`/`1`).
3. Train the fusion meta-model:
   `python training/train_fusion_model.py --dataset "training/fusion_training_features.xlsx"`
4. Artifacts generated:
   - `backend/models/fusion_meta_model.joblib`
   - `backend/models/fusion_meta_metrics.json`

Detailed instructions: `backend/training/README.md`

## Frontend Setup
From `Spatial/frontend`:

1. Install dependencies:
   `npm install`
2. Start dev server:
   `npm run dev`

Frontend expects backend at `http://127.0.0.1:8000/api/v1`.

## API Endpoints
- `GET /api/v1/health`
- `POST /api/v1/predict/spatial`
- `POST /api/v1/predict/rppg`
- `POST /api/v1/predict/temporal`
- `POST /api/v1/predict/fusion`

All predict endpoints accept multipart form-data with `file` as input video.

## Demo Workflow
1. Start backend and frontend.
2. Upload one video in UI.
3. Choose module (`Spatial`, `rPPG`, `Temporal`, or `Fusion`).
4. Review output score and confidence.
5. For panel/demo explanation, use Fusion mode and inspect module weights.

## Notes
- This implementation is demo-focused and modular for future extension.
- You can plug in additional modules later and include them in fusion.
