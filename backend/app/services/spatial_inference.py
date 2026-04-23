from pathlib import Path
import logging

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from facenet_pytorch import MTCNN
from pytorchcv.model_provider import get_model
from torchvision import transforms

from app.core.settings import RESNEXT_PATH, XCEPTION_PATH


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger = logging.getLogger(__name__)


class SpatialPredictor:
    def __init__(self) -> None:
        self._mtcnn = MTCNN(keep_all=False, device=device)
        self._transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((299, 299)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        self._model_r = None
        self._model_x = None

    def _load_models(self) -> None:
        if self._model_r is not None and self._model_x is not None:
            logger.info("[spatial] Models already loaded, reusing cached models")
            return

        if not RESNEXT_PATH.exists() or not XCEPTION_PATH.exists():
            raise RuntimeError("Model weights not found in Spatial root")

        logger.info("[spatial] Loading models on device: %s", device)

        model_r = models.resnext50_32x4d(weights=None)
        model_r.fc = nn.Linear(model_r.fc.in_features, 1)
        state_dict_r = torch.load(RESNEXT_PATH, map_location=device)
        model_r.load_state_dict(state_dict_r, strict=False)
        model_r = model_r.to(device)
        model_r.eval()

        model_x = get_model("xception", pretrained=False)
        if hasattr(model_x, "output"):
            model_x.output = nn.Linear(model_x.output.in_features, 1)
        elif hasattr(model_x, "fc"):
            model_x.fc = nn.Linear(model_x.fc.in_features, 1)

        state_dict_x = torch.load(XCEPTION_PATH, map_location=device)
        cleaned_state_dict = {}
        for key, value in state_dict_x.items():
            cleaned_state_dict[key[7:] if key.startswith("module.") else key] = value

        model_x.load_state_dict(cleaned_state_dict, strict=False)
        model_x = model_x.to(device)
        model_x.eval()

        self._model_r = model_r
        self._model_x = model_x
        logger.info("[spatial] Models loaded successfully")

    def _extract_frames(self, video_path: Path, fps: int = 3) -> list[np.ndarray]:
        cap = cv2.VideoCapture(str(video_path))
        frame_rate = cap.get(cv2.CAP_PROP_FPS)
        if frame_rate <= 0:
            frame_rate = fps
        interval = max(1, int(frame_rate / fps))

        frames: list[np.ndarray] = []
        count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if count % interval == 0:
                frames.append(frame)
            count += 1

        cap.release()
        return frames

    def _get_face_tensor(self, frame: np.ndarray) -> torch.Tensor | None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face = self._mtcnn(rgb)
        if face is None:
            return None

        face_np = face.permute(1, 2, 0).cpu().numpy()
        face_np = (face_np * 255).astype(np.uint8)
        return self._transform(face_np)

    def _predict_frame(self, frame: np.ndarray) -> float | None:
        assert self._model_r is not None and self._model_x is not None

        face_tensor = self._get_face_tensor(frame)
        if face_tensor is None:
            return None

        batch = face_tensor.unsqueeze(0).to(device)
        with torch.no_grad():
            pred_r = torch.sigmoid(self._model_r(batch))
            pred_x = torch.sigmoid(self._model_x(batch))
            pred = (pred_r + pred_x) / 2
        return float(pred.item())

    def predict_video(self, video_path: Path) -> dict[str, float | int]:
        logger.info("[spatial] Starting prediction for video: %s", video_path)
        self._load_models()
        frames = self._extract_frames(video_path)
        logger.info("[spatial] Extracted %d sampled frames", len(frames))

        preds: list[float] = []
        progress_step = max(1, len(frames) // 5)
        for idx, frame in enumerate(frames, start=1):
            score = self._predict_frame(frame)
            if score is not None:
                preds.append(score)
            if idx % progress_step == 0 or idx == len(frames):
                logger.info("[spatial] Processed %d/%d sampled frames", idx, len(frames))

        if not preds:
            logger.warning("[spatial] No valid face predictions generated")
            raise ValueError("No faces detected")

        preds_np = np.array(preds, dtype=np.float32)
        result = {
            "spatial_score": float(np.mean(preds_np)),
            "spatial_confidence": float(np.std(preds_np)),
            "num_frames": int(len(preds_np)),
        }
        logger.info("[spatial] Completed with %d face-positive frames", len(preds_np))
        return result


predictor = SpatialPredictor()
