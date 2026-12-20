"""Shared Cellpose settings for unenhanced, already cropped trench images."""

from __future__ import annotations

from typing import Any

import numpy as np
from skimage.transform import rescale

DEFAULT_CELLPOSE_DIAMETER_PX = 40.0
DEFAULT_CELLPOSE_CELLPROB_THRESHOLD = 0.0
TRENCH_RECOVERY_DIAMETER_PX = 32.0
TRENCH_RECOVERY_CELLPROB_THRESHOLD = -2.0
TRENCH_CONTEXT_CELLPROB_THRESHOLD = -4.0


def segment_cellpose_region(
    image: np.ndarray,
    model: Any,
    *,
    scale: int = 4,
    diameter_px: float = DEFAULT_CELLPOSE_DIAMETER_PX,
    cellprob_threshold: float = DEFAULT_CELLPOSE_CELLPROB_THRESHOLD,
) -> np.ndarray:
    """Downscale and normalize BF without contrast enhancement or sharpening.

    ``diameter_px`` is expressed in pixels of ``image`` before downscaling.
    Callers that enlarge an image must enlarge this diameter by the same factor.
    """
    frame = np.asarray(image)
    if frame.ndim != 2 or not frame.size:
        raise ValueError("Cellpose image must be a nonempty two-dimensional image")
    scale = int(scale)
    if scale < 1:
        raise ValueError("scale must be at least one")
    if not np.isfinite(diameter_px) or diameter_px <= 0:
        raise ValueError("diameter_px must be finite and positive")
    if not np.isfinite(cellprob_threshold):
        raise ValueError("cellprob_threshold must be finite")
    scaled = rescale(frame, 1 / scale, anti_aliasing=True)
    value_range = float(scaled.max() - scaled.min())
    if value_range > 0:
        scaled = (scaled - scaled.min()) / value_range
    else:
        scaled = np.zeros_like(scaled, dtype=float)
    masks, _, _ = model.cp.eval(
        scaled,
        batch_size=1024,
        channels=[[0, 0]],
        diameter=float(diameter_px) / scale,
        flow_threshold=0.6,
        cellprob_threshold=float(cellprob_threshold),
        normalize=False,
    )
    return np.asarray(masks)


class CellposeRegionSegmenter:
    """Reuse an upstream segmenter's lazy model with the trench defaults."""

    def __init__(self, delegate: Any) -> None:
        self.delegate = delegate

    def segment(
        self,
        image: np.ndarray,
        scale: int = 4,
        crop: bool = False,
        **_: Any,
    ) -> np.ndarray:
        if crop:
            raise ValueError("CellposeRegionSegmenter requires an already cropped region")
        return segment_cellpose_region(image, self.delegate.model, scale=scale)

    def segment_recovery(self, image: np.ndarray, *, scale: int) -> np.ndarray:
        """Look for smaller or fainter cells in the same registered trench crop."""
        return segment_cellpose_region(
            image, self.delegate.model, scale=scale,
            diameter_px=TRENCH_RECOVERY_DIAMETER_PX,
            cellprob_threshold=TRENCH_RECOVERY_CELLPROB_THRESHOLD,
        )

    def segment_context_recovery(self, image: np.ndarray, *, scale: int) -> np.ndarray:
        """Detect faint cells using the surrounding unmodified brightfield."""
        return segment_cellpose_region(
            image, self.delegate.model, scale=scale,
            diameter_px=TRENCH_RECOVERY_DIAMETER_PX,
            cellprob_threshold=TRENCH_CONTEXT_CELLPROB_THRESHOLD,
        )
