"""Cellpose input preparation for learned microfluidic trenches.

The upstream Raman engine normally crops Cellpose input to a circle.  In
trench-constrained mode that circle is both redundant and harmful: it can cut
through the closed head or include the walls between adjacent trenches.  This
adapter keeps the upstream segmenter's public ``segment`` contract while
replacing the circular crop with one trench's registered, cap-aware interior.
Live acquisition supplies the tracker's current alignment and locked trench
identity. Standalone calls choose the trench nearest the circle center.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from .circularity_merge import merge_cellpose_labels
from .trench_tracking import (
    DEFAULT_TRENCH_CONFIG,
    TrenchFrameContext,
    TrenchTrackingConfig,
    nearest_trench_index,
    registered_trench_geometry,
)

__all__ = ["TrenchCellposeSegmenter"]

# Two passes can disagree by a few edge pixels on neighboring cells.
_MAX_RECOVERY_OVERLAP = 0.10


def _scaled_shape(shape: tuple[int, int], scale: int) -> tuple[int, int]:
    return tuple(
        np.maximum(1, np.round(np.asarray(shape) / scale).astype(int))
    )


def _sample_mask(mask: np.ndarray, output_shape: tuple[int, int]) -> np.ndarray:
    """Sample a full-resolution boolean mask at output-pixel centers."""

    source = np.asarray(mask, dtype=bool)
    if source.shape == output_shape:
        return source.copy()
    rows = np.floor(
        (np.arange(output_shape[0]) + 0.5)
        * source.shape[0]
        / output_shape[0]
    ).astype(int)
    columns = np.floor(
        (np.arange(output_shape[1]) + 0.5)
        * source.shape[1]
        / output_shape[1]
    ).astype(int)
    rows = np.clip(rows, 0, source.shape[0] - 1)
    columns = np.clip(columns, 0, source.shape[1] - 1)
    return source[np.ix_(rows, columns)]


def _aligned_bounds(
    mask: np.ndarray,
    scale: int,
    padding: int,
) -> tuple[int, int, int, int]:
    pixels = np.argwhere(mask)
    if not len(pixels):
        raise ValueError("registered trench contains no safe pixels")
    lower = np.maximum(pixels.min(axis=0) - padding, 0)
    upper = np.minimum(pixels.max(axis=0) + padding + 1, mask.shape)
    y0 = int(np.floor(lower[0] / scale) * scale)
    x0 = int(np.floor(lower[1] / scale) * scale)
    y1 = int(np.ceil(upper[0] / scale) * scale)
    x1 = int(np.ceil(upper[1] / scale) * scale)
    y1 = min(mask.shape[0], max(y0 + scale, y1))
    x1 = min(mask.shape[1], max(x0 + scale, x1))
    return y0, y1, x0, x1


def _clipped_cellpose_labels(
    labels: np.ndarray, safe_crop: np.ndarray, *, require_majority_inside: bool = False,
) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Cellpose delegate returned an invalid label image")
    if np.any(labels < 0):
        raise ValueError("Cellpose labels cannot be negative")
    allowed = _sample_mask(safe_crop, labels.shape)
    clipped = np.where(allowed, labels, 0)
    if require_majority_inside:
        for value, area in zip(*np.unique(labels, return_counts=True)):
            if value and 2 * np.count_nonzero(clipped == value) < area:
                clipped[clipped == value] = 0
    return merge_cellpose_labels(clipped, allowed_mask=allowed)


def _context_recovery_crop(frame, safe, scale, segment):
    """Keep the raw surroundings for inference, then clip to the selected trench."""
    y0, y1, x0, x1 = _aligned_bounds(safe, scale, 16)
    raw = frame[y0:y1, x0:x1].astype(np.float32, copy=True)
    labels = _clipped_cellpose_labels(
        segment(raw, scale=scale), safe[y0:y1, x0:x1], require_majority_inside=True,
    )
    if labels.shape != _scaled_shape(raw.shape, scale):
        raise ValueError("Context Cellpose mask does not match the input scale")
    return (y0 // scale, x0 // scale), labels


def _add_recovery_labels(primary: np.ndarray, recovery: np.ndarray) -> np.ndarray:
    """Append distinct connected instances, preserving every primary outline."""
    if recovery.shape != primary.shape:
        raise ValueError("Recovery and primary Cellpose masks must have the same shape")
    output = primary.astype(np.uint32, copy=True)
    next_label = int(output.max(initial=0)) + 1
    values, counts = np.unique(primary, return_counts=True)
    areas = dict(zip(values, counts))
    for value in np.unique(recovery):
        if value == 0:
            continue
        candidate = recovery == value
        covered = primary[candidate]
        overlaps = covered[covered != 0]
        if overlaps.size > _MAX_RECOVERY_OVERLAP * covered.size:
            continue
        owners, intersections = np.unique(overlaps, return_counts=True)
        if any(
            count > _MAX_RECOVERY_OVERLAP * areas[owner]
            for owner, count in zip(owners, intersections)
        ):
            continue
        available = candidate & (primary == 0)
        if ndi.label(available)[1] != 1:
            continue
        output[available] = next_label
        next_label += 1
    return output


class TrenchCellposeSegmenter:
    """Replace a circular Cellpose ROI with the single central trench.

    ``delegate`` is the reusable upstream Cellpose segmenter. A shared frame
    context retains the live acquisition's original trench; otherwise the
    circle center selects the containing or nearest trench. Its radius never
    clips the input. Geometry failures return an empty label image, allowing the
    downstream trench tracker to hold the previous safe point.
    """

    def __init__(
        self,
        delegate: Any,
        config: TrenchTrackingConfig = DEFAULT_TRENCH_CONFIG,
        *,
        bud_segmenter=None,
    ) -> None:
        if not callable(getattr(delegate, "segment", None)):
            raise TypeError("delegate must provide a callable segment method")
        self.delegate = delegate
        self.config = config
        self.bud_segmenter = bud_segmenter
        self._frame_context: TrenchFrameContext | None = None

    @contextmanager
    def using_frame_context(self, context: TrenchFrameContext):
        """Share the live tracker's alignment with upstream segment callers."""
        previous = self._frame_context
        self._frame_context = context
        try:
            yield
        finally:
            self._frame_context = previous

    def segment(
        self,
        img: np.ndarray,
        scale: int = 4,
        crop: bool = True,
        circle_center: tuple[float, float] | None = None,
        circle_radius: float = 100,
        crop_padding: int = 4,
        *,
        frame_context: TrenchFrameContext | None = None,
        recovery_label_ids: set[int] | None = None,
    ) -> np.ndarray:
        """Segment the selected trench and optionally report supplemental label IDs."""

        del crop, circle_radius
        if recovery_label_ids is not None:
            recovery_label_ids.clear()
        frame = np.asarray(img)
        if frame.ndim != 2:
            raise ValueError("img must be a two-dimensional image")
        scale = int(scale)
        if scale < 1:
            raise ValueError("scale must be at least one")
        if crop_padding < 0:
            raise ValueError("crop_padding cannot be negative")

        output = np.zeros(_scaled_shape(frame.shape, scale), dtype=np.uint32)
        context = self._frame_context if frame_context is None else frame_context
        if context is not None:
            if context.image_shape_yx is not None and context.image_shape_yx != frame.shape:
                raise ValueError("shared trench geometry does not match the image shape")
            if context.config is not None and context.config != self.config:
                raise ValueError("shared trench geometry uses a different configuration")
        geometry = (
            registered_trench_geometry(frame, self.config)
            if context is None else context.geometry
        )
        if not geometry.geometry_valid:
            return output
        center = (
            (np.asarray(frame.shape) - 1) / 2
            if circle_center is None
            else circle_center
        )
        index = (
            nearest_trench_index(geometry.trench_masks, center)
            if context is None else context.selected_trench_index
        )
        if index is None:
            return output
        if not 0 <= index < len(geometry.safe_masks):
            raise ValueError("selected trench index is outside the shared geometry")
        if np.asarray(geometry.safe_masks[index]).shape != frame.shape:
            raise ValueError("shared trench geometry does not match the image shape")
        if not np.any(geometry.safe_masks[index]):
            return output
        if self.bud_segmenter is not None:
            buds = self.bud_segmenter.segment_trench(frame, geometry, index, config=self.config)
            return output if buds is None else buds.labels_at_scale(scale)

        next_label = 1
        padding = max(int(crop_padding), 2 * scale)
        safe = geometry.safe_masks[index]
        y0, y1, x0, x1 = _aligned_bounds(safe, scale, padding)
        safe_crop = safe[y0:y1, x0:x1]
        image_crop = frame[y0:y1, x0:x1].astype(np.float32, copy=True)
        neutral = float(np.median(image_crop[safe_crop]))
        image_crop[~safe_crop] = neutral

        primary = self.delegate.segment(
            image_crop,
            scale=scale,
            crop=False,
            circle_center=None,
            circle_radius=np.inf,
            crop_padding=crop_padding,
        )
        labels = _clipped_cellpose_labels(primary, safe_crop)
        last_primary = int(labels.max(initial=0))
        recover = getattr(self.delegate, "segment_recovery", None)
        if callable(recover):
            try:
                recovery = _clipped_cellpose_labels(recover(image_crop, scale=scale), safe_crop)
                labels = _add_recovery_labels(labels, recovery)
            except (RuntimeError, ValueError) as error:
                warnings.warn(
                    f"Trench Cellpose recovery failed. Using primary masks. {error}",
                    RuntimeWarning, stacklevel=2,
                )
        relabeled = np.zeros(labels.shape, dtype=np.uint32)
        for value in np.unique(labels):
            if value == 0:
                continue
            relabeled[labels == value] = next_label
            if recovery_label_ids is not None and value > last_primary:
                recovery_label_ids.add(next_label)
            next_label += 1

        target_y0 = y0 // scale
        target_x0 = x0 // scale
        target_y1 = min(output.shape[0], target_y0 + relabeled.shape[0])
        target_x1 = min(output.shape[1], target_x0 + relabeled.shape[1])
        source_y1 = target_y1 - target_y0
        source_x1 = target_x1 - target_x0
        destination = output[target_y0:target_y1, target_x0:target_x1]
        source = relabeled[:source_y1, :source_x1]
        destination[source != 0] = source[source != 0]

        context_recovery = getattr(self.delegate, "segment_context_recovery", None)
        if callable(context_recovery):
            try:
                (y, x), extra = _context_recovery_crop(frame, safe, scale, context_recovery)
                region = output[y:y + extra.shape[0], x:x + extra.shape[1]]
                combined = _add_recovery_labels(region, extra[:region.shape[0], :region.shape[1]])
                if recovery_label_ids is not None:
                    recovery_label_ids.update(range(next_label, int(combined.max(initial=0)) + 1))
                region[:] = combined
            except (RuntimeError, ValueError) as error:
                warnings.warn(
                    f"Trench Cellpose context recovery failed. Using earlier masks. {error}",
                    RuntimeWarning, stacklevel=2,
                )

        return output
