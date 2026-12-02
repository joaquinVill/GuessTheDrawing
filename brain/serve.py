import argparse
import binascii
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from PIL import UnidentifiedImageError
from pydantic import BaseModel
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from dataset import ROOT
from model import create_scratch_model
from preprocess import prepare_canvas
from gradcam import explain_prediction, render_overlay


DEFAULT_CHECKPOINT = ROOT / "artifacts/runs/scratch-50/best.pt"


class DrawingRequest(BaseModel):
    image: str


class Prediction(BaseModel):
    label: str
    confidence: float


class PredictionResponse(BaseModel):
    predictions: list[Prediction]
    gradCam: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = getattr(app.state, "checkpoint_path", DEFAULT_CHECKPOINT)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("training_steps", 0) <= 0 or checkpoint.get("config", {}).get("smoke"):
        raise ValueError("Choose a trained checkpoint, not an initialization or smoke run.")
    classes = checkpoint["class_names"]
    if len(classes) != checkpoint["num_classes"] or len(classes) < 5:
        raise ValueError("Checkpoint must contain at least five correctly mapped output classes.")
    model = create_scratch_model(checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to("cpu").eval()
    preprocessing = checkpoint["preprocessing"]["scratch"]
    app.state.transform = transforms.Compose([
        transforms.Resize(tuple(checkpoint["input_size"][1:]), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(preprocessing["mean"], preprocessing["std"]),
    ])
    app.state.model = model
    app.state.classes = classes
    app.state.lock = Lock()
    app.state.info = {
        "status": "ready", "device": "cpu", "checkpoint": str(path),
        "epoch": checkpoint["epoch"], "classes": classes,
    }
    # Discard optimizer/history tensors; only the inference model stays resident.
    del checkpoint
    logging.getLogger("uvicorn.error").info("Loaded %s once on CPU (epoch %s).", path, app.state.info["epoch"])
    yield
    del app.state.model


app = FastAPI(title="Guess My Drawing inference", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict:
    return request.app.state.info


@app.post("/predict", response_model=PredictionResponse)
def predict(body: DrawingRequest, request: Request) -> PredictionResponse:
    try:
        bitmap, geometry = prepare_canvas(body.image)
    except (ValueError, binascii.Error, UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    state = request.app.state
    tensor = state.transform(bitmap).unsqueeze(0)  # CPU float32 [1, 1, 224, 224].
    with state.lock:
        probabilities, heatmap = explain_prediction(state.model, tensor)
        confidence, indices = probabilities.topk(5)
    overlay = render_overlay(heatmap, geometry)
    return PredictionResponse(gradCam=overlay, predictions=[
        Prediction(label=state.classes[index], confidence=float(value))
        for value, index in zip(confidence.tolist(), indices.tolist())
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the trained drawing CNN locally on CPU.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")
    app.state.checkpoint_path = args.checkpoint.resolve()
    uvicorn.run(app, host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
