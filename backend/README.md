# Spatial Backend (FastAPI)

## Run

1. Create and activate a virtual environment.
2. Install dependencies:
   python -m pip install -r requirements.txt
3. Install local wheel from Spatial root:
   python -m pip install ../pytorchcv-0.0.55-py2.py3-none-any.whl
4. Start API server:
   python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

## Endpoints

- `GET /api/v1/health`
- `POST /api/v1/predict/spatial` (multipart form-data with `file` as video)
- `POST /api/v1/predict/rppg` (multipart form-data with `file` as video)
- `POST /api/v1/predict/temporal` (multipart form-data with `file` as video)
- `POST /api/v1/predict/fusion` (adaptive gated fusion across all three modules)
