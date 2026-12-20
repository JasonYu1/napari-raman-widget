"""Save the brightfield evidence for a single rejected survey move."""

from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path
from uuid import uuid4

import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont


_PANEL_WIDTH = 800
_PANEL_HEIGHT = 650
_MARGIN = 18
_START = "#54D9F2"
_PREDICTED = "#FFB000"
_DETECTED = "#F465C6"
_BACKGROUND = "#171B21"
_INK = "#F2F5F8"


def _font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _display_limits(before, after):
    images = [before] if after is None else [before, after]
    samples = np.concatenate([image.ravel()[::8] for image in images])
    low, high = np.percentile(samples, [1, 99])
    if high <= low:
        low = min(image.min() for image in images)
        high = max(image.max() for image in images)
    return float(low), float(high)


def _preview(image, low, high):
    height, width = image.shape
    scale = min(_PANEL_WIDTH / width, _PANEL_HEIGHT / height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if high > low:
        pixels = (image.astype(np.float64) - low) * (255 / (high - low))
        pixels = pixels.clip(0, 255).astype(np.uint8)
    else:
        pixels = np.full(image.shape, 127, np.uint8)
    return Image.fromarray(pixels).resize(size, Image.Resampling.BILINEAR).convert("RGB")


def _in_frame(tip, shape):
    y, x = tip
    return 0 <= y < shape[0] and 0 <= x < shape[1]


def _mark(panel, tip, shape, color):
    if tip is None:
        return
    draw = ImageDraw.Draw(panel)
    y, x = tip
    px = (x + 0.5) * panel.width / shape[1] - 0.5
    py = (y + 0.5) * panel.height / shape[0] - 0.5
    if not _in_frame(tip, shape):
        # An outward arrow on the edge keeps an off-camera prediction distinct
        # from an actual detection at the last image pixel.
        edge_x = float(np.clip(px, 1, max(1, panel.width - 2)))
        edge_y = float(np.clip(py, 1, max(1, panel.height - 2)))
        angle = math.atan2(py - edge_y, px - edge_x)
        u, v = math.cos(angle), math.sin(angle)
        base_x, base_y = edge_x - 15 * u, edge_y - 15 * v
        draw.polygon([(edge_x, edge_y), (base_x - 6*v, base_y + 6*u),
                      (base_x + 6*v, base_y - 6*u)], fill=color, outline="black")
        return
    px, py = round(px), round(py)
    if color == _PREDICTED:
        # Leave the center open so a coincident detection can still be seen.
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            line = [(px + 9*dx, py + 9*dy), (px + 17*dx, py + 17*dy)]
            draw.line(line, fill="black", width=5)
            draw.line(line, fill=color, width=3)
    else:
        draw.ellipse((px-8, py-8, px+8, py+8), outline="black", width=5)
        draw.ellipse((px-7, py-7, px+7, py+7), outline=color, width=3)
        draw.ellipse((px-2, py-2, px+2, py+2), fill=color, outline="black")


def _caption(label, tip, shape):
    if tip is None:
        return f"{label} unavailable"
    y, x = tip
    suffix = " (outside image)" if shape is not None and not _in_frame(tip, shape) else ""
    return f"{label}  Y {y:.1f}   X {x:.1f} px{suffix}"


def _comparison(before, after, data):
    low, high = _display_limits(before, after)
    first = _preview(before, low, high)
    _mark(first, data["start_tip_yx"], before.shape, _START)
    second = None
    after_shape = None
    if after is not None:
        after_shape = after.shape
        second = _preview(after, low, high)
        _mark(second, data["predicted_tip_yx"], after_shape, _PREDICTED)
        _mark(second, data["detected_tip_yx"], after_shape, _DETECTED)

    reason_lines = textwrap.wrap(data["reason"], width=132)
    header_y = 60 + 23 * len(reason_lines)
    image_y = header_y + 31
    footer_y = image_y + max(first.height, second.height if second else 0) + 13
    width = 2 * _PANEL_WIDTH + 3 * _MARGIN
    canvas = Image.new("RGB", (width, footer_y + 93), _BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    title, body = _font(24), _font(18)
    draw.text((_MARGIN, 12),
              f"Survey field {data['field_number']}  /  Trench {data['trench_index']}  /  "
              f"Centering attempt {data['attempt']}", font=title, fill=_INK)
    for i, line in enumerate(reason_lines):
        draw.text((_MARGIN, 47 + 23*i), line, font=body, fill=_INK)
    right_x = _PANEL_WIDTH + 2*_MARGIN
    draw.text((_MARGIN, header_y), "Before stage move", font=body, fill=_INK)
    draw.text((right_x, header_y), "After stage move", font=body, fill=_INK)
    canvas.paste(first, (_MARGIN, image_y))
    if second is None:
        draw.text((right_x, image_y + 16), "No after image acquired", font=body, fill=_INK)
    else:
        canvas.paste(second, (right_x, image_y))
    draw.text((_MARGIN, footer_y),
              _caption("Starting tip", data["start_tip_yx"], before.shape), fill=_START, font=body)
    draw.text((right_x, footer_y),
              _caption("Predicted tip", data["predicted_tip_yx"], after_shape), fill=_PREDICTED, font=body)
    draw.text((right_x, footer_y + 25),
              _caption("Detected tip", data["detected_tip_yx"], after_shape), fill=_DETECTED, font=body)
    error = data["tip_error_px"]
    error_text = "unavailable" if error is None else f"{error:.2f} px"
    draw.text((right_x, footer_y + 50),
              f"Tip error {error_text}    Survey limit {data['tip_tolerance_px']:g} px",
              fill=_INK, font=body)
    return canvas


def save_skipped_trench_images(
    output_dir, *, field_number, trench_index, attempt, reason, before, after,
    start_tip_yx, predicted_tip_yx, detected_tip_yx, tip_tolerance_px, requested_shift_yx,
) -> Path:
    """Publish raw TIFFs, a marked PNG and YX measurements for one skipped move."""
    before = np.asarray(before)
    after = None if after is None else np.asarray(after)
    positions = {
        "start_tip_yx": start_tip_yx,
        "predicted_tip_yx": predicted_tip_yx,
        "detected_tip_yx": detected_tip_yx,
        "requested_shift_yx": requested_shift_yx,
    }
    tip_error = None
    if predicted_tip_yx is not None and detected_tip_yx is not None:
        difference = np.subtract(detected_tip_yx, predicted_tip_yx, dtype=float)
        tip_error = float(np.linalg.norm(difference))
    data = {
        "field_number": int(field_number), "trench_index": int(trench_index),
        "attempt": int(attempt), "reason": str(reason),
        "before_shape_yx": list(before.shape),
        "after_shape_yx": None if after is None else list(after.shape),
        "tip_tolerance_px": float(tip_tolerance_px), "tip_error_px": tip_error,
        **{key: None if point is None else [float(v) for v in point]
           for key, point in positions.items()},
    }
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    prefix = f"field_{field_number:03d}_trench_{trench_index:02d}_attempt_{attempt:02d}"
    destination = root / f"{prefix}_{uuid4().hex}"
    # Stage beside the destination to inherit the survey folder's permissions.
    # Publish only after all of the files have been written.
    staged = root / f".pending-{destination.name}"
    staged.mkdir()
    try:
        tifffile.imwrite(staged / "before.tif", before, photometric="minisblack")
        if after is not None:
            tifffile.imwrite(staged / "after.tif", after, photometric="minisblack")
        _comparison(before, after, data).save(staged / "comparison.png")
        (staged / "measurements.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        staged.rename(destination)
    finally:
        if staged.exists():
            for pending_file in staged.iterdir():
                pending_file.unlink()
            staged.rmdir()
    return destination
