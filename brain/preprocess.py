import base64
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter, ImageOps


@dataclass
class CanvasGeometry:
    canvas_size: tuple[int, int]
    crop_bounds: tuple[int, int, int, int]
    bitmap_box: tuple[float, float, float, float]
    ink: Image.Image


def prepare_canvas(image: str) -> tuple[Image.Image, CanvasGeometry]:
    """Convert white-background canvas PNGs to centered, light-on-black bitmaps."""
    encoded = image.removeprefix("data:image/png;base64,")
    image_bytes = base64.b64decode(encoded, validate=True)
    with Image.open(io.BytesIO(image_bytes)) as source:
        rgba = source.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        grayscale = Image.alpha_composite(white, rgba).convert("L")
    ink = ImageOps.invert(grayscale)
    canvas_size = ink.size
    bounds = ink.getbbox()
    if bounds is None:
        raise ValueError("Draw something before requesting a prediction.")
    ink = ink.crop(bounds)
    # Estimate line width before shrinking thin canvas strokes below a pixel.
    scale = 8
    drawing = ImageOps.contain(ink, (24 * scale, 24 * scale), method=Image.Resampling.LANCZOS)
    enlarged = Image.new("L", (28 * scale, 28 * scale), 0)
    left = (enlarged.width - drawing.width) // 2
    top = (enlarged.height - drawing.height) // 2
    enlarged.paste(drawing, (left, top))
    geometry = CanvasGeometry(
        canvas_size, bounds,
        (left / scale, top / scale, (left + drawing.width) / scale, (top + drawing.height) / scale),
        ink,
    )
    pixels = np.asarray(enlarged, dtype=np.float32) / 255
    dy, dx = np.gradient(pixels)
    # For line-like shapes, twice the ink area / edge length approximates width.
    width = 2 * pixels.sum() / max(float(np.hypot(dx, dy).sum()), 1e-6)
    # Google's bitmap renderer: 256-unit drawings, line diameter 16, padding 16.
    # https://github.com/googlecreativelab/quickdraw-dataset/issues/19#issuecomment-402247262
    target_width = 16 * 28 / (256 + 2 * 16 + 16)
    radius = max(0, int((target_width * scale - width) / 2))
    if radius:
        # Work at subpixel resolution; a 3×3 filter at 28px would be too aggressive.
        enlarged = enlarged.filter(ImageFilter.MaxFilter(2 * radius + 1))
        return enlarged.resize((28, 28), Image.Resampling.LANCZOS), geometry
    # Preserve the existing rasterization when strokes are already thick enough.
    drawing = ImageOps.contain(ink, (24, 24), method=Image.Resampling.LANCZOS)
    bitmap = Image.new("L", (28, 28), 0)
    left = (28 - drawing.width) // 2
    top = (28 - drawing.height) // 2
    bitmap.paste(drawing, (left, top))
    geometry.bitmap_box = (left, top, left + drawing.width, top + drawing.height)
    return bitmap, geometry


def canvas_bitmap(image: str) -> Image.Image:
    return prepare_canvas(image)[0]
