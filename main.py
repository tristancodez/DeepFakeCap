# =========================
# INSTALL REQUIREMENTS
# =========================
# pip install torch torchvision opencv-python facenet-pytorch numpy
# pip install pytorchcv-0.0.55-py2.py3-none-any.whl

# =========================
# IMPORTS
# =========================
import torch
import torch.nn as nn
import numpy as np
import cv2
import torchvision.models as models
from torchvision import transforms
from facenet_pytorch import MTCNN
from pytorchcv.model_provider import get_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# FACE DETECTOR
# =========================
mtcnn = MTCNN(keep_all=False, device=device)

# =========================
# PREPROCESSING
# =========================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
])

# =========================
# LOAD MODELS (FIXED)
# =========================
def load_models():

    # ===== ResNeXt (FIXED) =====
    model_r = models.resnext50_32x4d(pretrained=False)
    model_r.fc = nn.Linear(model_r.fc.in_features, 1)

    state_dict = torch.load("resnext.pth", map_location=device)
    model_r.load_state_dict(state_dict, strict=False)  # KEY FIX

    model_r = model_r.to(device)
    model_r.eval()


    # ===== Xception (FIXED) =====
    model_x = get_model("xception", pretrained=False)

    # Fix classifier
    if hasattr(model_x, "output"):
        model_x.output = nn.Linear(model_x.output.in_features, 1)
    elif hasattr(model_x, "fc"):
        model_x.fc = nn.Linear(model_x.fc.in_features, 1)

    state_dict = torch.load("model.pth", map_location=device)

    # Some checkpoints save with "module." prefix → remove it
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v

    model_x.load_state_dict(new_state_dict, strict=False)

    model_x = model_x.to(device)
    model_x.eval()

    return model_r, model_x


# =========================
# FRAME EXTRACTION
# =========================
def extract_frames(video_path, fps=3):
    cap = cv2.VideoCapture(video_path)
    frames = []

    frame_rate = cap.get(cv2.CAP_PROP_FPS)
    interval = max(1, int(frame_rate / fps))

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


# =========================
# FACE CROP + PREPROCESS
# =========================
def get_face(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face = mtcnn(rgb)

    if face is None:
        return None

    # Convert to numpy → apply transform
    face = face.permute(1, 2, 0).cpu().numpy()
    face = (face * 255).astype(np.uint8)

    face = transform(face)

    return face


# =========================
# SINGLE FRAME PREDICTION
# =========================
def predict_frame(frame, model_r, model_x):
    face = get_face(frame)

    if face is None:
        return None

    x = face.unsqueeze(0).to(device)

    with torch.no_grad():
        pr = torch.sigmoid(model_r(x))
        px = torch.sigmoid(model_x(x))

        pred = (pr + px) / 2  # ensemble

    return pred.item()


# =========================
# VIDEO PREDICTION
# =========================
def predict_video(video_path, model_r, model_x):
    frames = extract_frames(video_path)

    preds = []

    for f in frames:
        p = predict_frame(f, model_r, model_x)
        if p is not None:
            preds.append(p)

    if len(preds) == 0:
        return {"error": "No faces detected"}

    preds = np.array(preds)

    return {
        "spatial_score": float(np.mean(preds)),
        "spatial_confidence": float(np.std(preds)),
        "num_frames": len(preds)
    }


# =========================
# MAIN
# =========================

import os

if __name__ == "__main__":
    video_path = "video2.mp4"

    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        exit()

    model_r, model_x = load_models()

    result = predict_video(video_path, model_r, model_x)

    print("\n===== RESULT =====")
    print(result)