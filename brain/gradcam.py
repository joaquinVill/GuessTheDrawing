import base64
import io

import numpy as np
import torch
from PIL import Image
from torch import nn

from preprocess import CanvasGeometry


def explain_prediction(model: nn.Module, tensor: torch.Tensor) -> tuple[torch.Tensor, np.ndarray]:
    """Explain the top class using Grad-CAM on ResNet-18's final residual block."""
    features: list[torch.Tensor] = []

    def capture(_module, _inputs, output):
        features.append(output)

    handle = model.layer4[-1].register_forward_hook(capture)
    try:
        # Evaluation mode stays enabled; only gradients for the explanation are needed.
        with torch.enable_grad():
            logits = model(tensor)
            probabilities = logits.softmax(dim=1)[0]
            target = int(probabilities.topk(5).indices[0])
            gradients = torch.autograd.grad(logits[0, target], features[0])[0]
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            heatmap = (weights * features[0]).sum(dim=1)[0].clamp(min=0)
            maximum = heatmap.max().item()
            if maximum > 0:
                heatmap = heatmap / maximum
            return probabilities.detach().cpu(), heatmap.detach().float().cpu().numpy()
    finally:
        # No hooks, graph references, or parameter gradients accumulate between requests.
        handle.remove()


def render_overlay(heatmap: np.ndarray, geometry: CanvasGeometry) -> str:
    """Map coarse model evidence back to the original canvas and color its ink."""
    left, top, right, bottom = geometry.crop_bounds
    bitmap_map = Image.fromarray(heatmap.astype(np.float32)).resize((28, 28), Image.Resampling.BILINEAR)
    # Invert the actual crop/fit/centering transform, including the supersampled path.
    projected = bitmap_map.transform(
        (right - left, bottom - top), Image.Transform.EXTENT,
        geometry.bitmap_box, resample=Image.Resampling.BILINEAR,
    )
    strength = np.clip(np.asarray(projected), 0, 1)
    ink = np.asarray(geometry.ink, dtype=np.float32) / 255
    rgba = np.zeros((*strength.shape, 4), dtype=np.uint8)
    rgba[..., 0] = 255
    rgba[..., 1] = (210 - 165 * strength).astype(np.uint8)
    rgba[..., 2] = 35
    rgba[..., 3] = (220 * strength * ink).astype(np.uint8)
    overlay = Image.new("RGBA", geometry.canvas_size, (0, 0, 0, 0))
    overlay.paste(Image.fromarray(rgba), (left, top))
    output = io.BytesIO()
    overlay.save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")
