from pydantic import BaseModel


class SpatialPredictionResponse(BaseModel):
    spatial_score: float
    spatial_confidence: float
    num_frames: int


class RPPGPredictionResponse(BaseModel):
    rppg_score: float
    rppg_confidence: float
    estimated_hr_bpm: float
    num_frames: int


class TemporalPredictionResponse(BaseModel):
    temporal_score: float
    temporal_confidence: float
    warp_error: float
    flicker_index: float
    num_frames: int


class FusionModuleReport(BaseModel):
    score: float
    gate: float
    reliability: float
    weight: float
    status: str


class FusionQualityReport(BaseModel):
    blur_quality: float
    lighting_quality: float
    noise_quality: float
    motion_quality: float
    overall_quality: float


class FusionPredictionResponse(BaseModel):
    final_score: float
    final_confidence: float
    decision: str
    modules: dict[str, FusionModuleReport]
    quality: FusionQualityReport


class ErrorResponse(BaseModel):
    error: str
