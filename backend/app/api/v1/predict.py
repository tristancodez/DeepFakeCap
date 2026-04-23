from pathlib import Path
import logging
import tempfile
import time

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas.prediction import (
    FusionPredictionResponse,
    RPPGPredictionResponse,
    SpatialPredictionResponse,
    TemporalPredictionResponse,
)
from app.services.fusion_inference import fusion_predictor
from app.services.rppg_inference import rppg_predictor
from app.services.spatial_inference import predictor
from app.services.temporal_inference import temporal_predictor

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/predict/spatial", response_model=SpatialPredictionResponse)
async def predict_spatial(file: UploadFile = File(...)) -> SpatialPredictionResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing file name")

    logger.info("[spatial] Request received for file: %s", file.filename)

    suffix = Path(file.filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        temp_path = Path(tmp_file.name)
        content = await file.read()
        tmp_file.write(content)
    logger.info("[spatial] Uploaded file saved to temp path: %s", temp_path)

    try:
        started = time.perf_counter()
        result = predictor.predict_video(temp_path)
        elapsed = time.perf_counter() - started
        logger.info("[spatial] Prediction completed in %.2fs", elapsed)
        return SpatialPredictionResponse(**result)
    except ValueError as exc:
        logger.warning("[spatial] Validation error: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("[spatial] Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
            logger.info("[spatial] Temp file cleaned up")


@router.post("/predict/rppg", response_model=RPPGPredictionResponse)
async def predict_rppg(file: UploadFile = File(...)) -> RPPGPredictionResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing file name")

    logger.info("[rppg] Request received for file: %s", file.filename)

    suffix = Path(file.filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        temp_path = Path(tmp_file.name)
        content = await file.read()
        tmp_file.write(content)
    logger.info("[rppg] Uploaded file saved to temp path: %s", temp_path)

    try:
        started = time.perf_counter()
        result = rppg_predictor.predict_video(temp_path)
        elapsed = time.perf_counter() - started
        logger.info("[rppg] Prediction completed in %.2fs", elapsed)
        return RPPGPredictionResponse(**result)
    except ValueError as exc:
        logger.warning("[rppg] Validation error: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("[rppg] Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
            logger.info("[rppg] Temp file cleaned up")


@router.post("/predict/temporal", response_model=TemporalPredictionResponse)
async def predict_temporal(file: UploadFile = File(...)) -> TemporalPredictionResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing file name")

    logger.info("[temporal] Request received for file: %s", file.filename)

    suffix = Path(file.filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        temp_path = Path(tmp_file.name)
        content = await file.read()
        tmp_file.write(content)
    logger.info("[temporal] Uploaded file saved to temp path: %s", temp_path)

    try:
        started = time.perf_counter()
        result = temporal_predictor.predict_video(temp_path)
        elapsed = time.perf_counter() - started
        logger.info("[temporal] Prediction completed in %.2fs", elapsed)
        return TemporalPredictionResponse(**result)
    except ValueError as exc:
        logger.warning("[temporal] Validation error: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("[temporal] Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
            logger.info("[temporal] Temp file cleaned up")


@router.post("/predict/fusion", response_model=FusionPredictionResponse)
async def predict_fusion(file: UploadFile = File(...)) -> FusionPredictionResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing file name")

    logger.info("[fusion] Request received for file: %s", file.filename)

    suffix = Path(file.filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        temp_path = Path(tmp_file.name)
        content = await file.read()
        tmp_file.write(content)
    logger.info("[fusion] Uploaded file saved to temp path: %s", temp_path)

    try:
        started = time.perf_counter()
        result = fusion_predictor.predict_video(temp_path)
        elapsed = time.perf_counter() - started
        logger.info("[fusion] Prediction completed in %.2fs", elapsed)
        return FusionPredictionResponse(**result)
    except ValueError as exc:
        logger.warning("[fusion] Validation error: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("[fusion] Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
            logger.info("[fusion] Temp file cleaned up")
