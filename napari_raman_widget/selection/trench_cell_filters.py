"""Whole-mask quality filters used only when selecting trench cell targets.

Tip distance is the mask centroid's inward axial distance from the flat closed
tip, in full-resolution camera pixels. Circularity is 4*pi*area/perimeter**2,
using the four-direction Crofton perimeter of the unchanged input outline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.measure import perimeter_crofton

from napari_raman_widget.trench_tracking import (
    DEFAULT_TRENCH_CONFIG,
    TrenchPose,
    TrenchTrackingConfig,
    reference_lattice_vertices,
)


DEFAULT_MIN_TIP_DISTANCE_PX = 30.0
DEFAULT_MIN_CIRCULARITY = 0.65


@dataclass(frozen=True)
class TrenchCellMeasurements:
    center_yx: np.ndarray
    tip_distance_px: float
    circularity: float


def validate_trench_cell_filters(
    minimum_tip_distance_px: float,
    minimum_circularity: float,
) -> None:
    """Validate selection thresholds; zero disables the respective filter."""
    if not np.isfinite(minimum_tip_distance_px) or minimum_tip_distance_px < 0:
        raise ValueError("Minimum trench tip distance must be finite and nonnegative")
    if not np.isfinite(minimum_circularity) or not 0 <= minimum_circularity <= 1:
        raise ValueError("Minimum mask circularity must be finite and between 0 and 1")


def _shape(image_shape) -> tuple[int, int]:
    values = np.asarray(image_shape, dtype=float)
    if (values.shape != (2,) or not np.all(np.isfinite(values))
            or np.any(values <= 0) or np.any(values != np.floor(values))):
        raise ValueError("Image shape must contain two positive integer dimensions")
    return int(values[0]), int(values[1])


def _trench_masks(geometry, image_shape):
    masks = tuple(np.asarray(mask, dtype=bool) for mask in geometry.trench_masks)
    if any(mask.shape != image_shape for mask in masks):
        raise ValueError("Registered trench masks must match the camera image shape")
    return masks


def _tip_axis(geometry, trench_index: int, image_shape, trench_mask, config):
    pose = getattr(geometry, "pose", None)
    if (isinstance(pose, TrenchPose)
            and image_shape == config.reference_image_shape_yx):
        reference = reference_lattice_vertices(config)
        if 0 <= trench_index < len(reference):
            vertices = pose.apply(reference[trench_index], image_shape)
            tip = (vertices[0] + vertices[5]) / 2.0
            shoulder = (vertices[1] + vertices[4]) / 2.0
            direction = shoulder - tip
            return tip, direction / np.linalg.norm(direction)

    # Injected synthetic geometries may provide only masks. Their closed end
    # is the left end; PCA preserves the inward direction after rotation.
    pixels = np.argwhere(trench_mask)
    if len(pixels) < 2:
        raise ValueError("Trench mask must contain enough pixels to determine its axis")
    center = pixels.mean(axis=0)
    centered = pixels - center
    _, vectors = np.linalg.eigh(centered.T @ centered)
    direction = vectors[:, -1]
    if direction[1] < 0 or (direction[1] == 0 and direction[0] < 0):
        direction = -direction
    tip = center + direction * float(np.min(centered @ direction))
    return tip, direction


def measure_trench_cell(
    mask: np.ndarray,
    geometry,
    trench_index: int,
    image_shape: tuple[int, int],
    *,
    config: TrenchTrackingConfig = DEFAULT_TRENCH_CONFIG,
) -> TrenchCellMeasurements:
    """Measure an entire binary mask without clipping, filling, or reshaping it.

    Native mask pixel centers are mapped to the full camera coordinates.
    Circularity is measured in native pixels, so changing an isotropic label
    scale does not introduce a units-dependent area/perimeter factor.
    """
    shape = _shape(image_shape)
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("Cell mask must be a nonempty two-dimensional mask")
    pixels = np.nonzero(binary)
    if not len(pixels[0]):
        raise ValueError("Cell mask must be a nonempty two-dimensional mask")
    masks = _trench_masks(geometry, shape)
    if not 0 <= trench_index < len(masks):
        raise ValueError("Trench index is outside the registered geometry")
    axis = _tip_axis(geometry, trench_index, shape, masks[trench_index], config)
    return _measure_pixels(binary, pixels, shape, axis)


def _measure_pixels(binary, pixels, image_shape, tip_axis):
    """Measure only the label bounding box while retaining image coordinates."""
    rows, columns = pixels
    shape = image_shape
    scale = np.asarray(shape, dtype=float) / binary.shape
    center = (np.asarray((rows.mean(), columns.mean())) + 0.5) * scale - 0.5
    tip, direction = tip_axis
    distance = float((center - tip) @ direction)
    cropped = binary[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    # Crofton adds its own zero border, so a tight crop preserves the entire
    # original outline and avoids traversing a full BF frame for each cell.
    perimeter = float(perimeter_crofton(cropped, directions=4))
    circularity = (
        float(np.clip(4.0 * np.pi * len(rows) / perimeter**2, 0.0, 1.0))
        if perimeter > 0 else 0.0
    )
    return TrenchCellMeasurements(center, distance, circularity)


def filter_trench_selection_labels(
    labels: np.ndarray,
    geometry,
    image_shape: tuple[int, int],
    *,
    minimum_tip_distance_px: float = DEFAULT_MIN_TIP_DISTANCE_PX,
    minimum_circularity: float = DEFAULT_MIN_CIRCULARITY,
    config: TrenchTrackingConfig = DEFAULT_TRENCH_CONFIG,
) -> np.ndarray:
    """Keep or reject entire source labels, preserving every retained pixel.

    Each label is assigned to its largest-overlap trench. Its center must lie
    inside that trench. Geometry failure returns no eligible labels. Filters
    are selection criteria, not modifications to the Cellpose input or masks.
    """
    validate_trench_cell_filters(minimum_tip_distance_px, minimum_circularity)
    shape = _shape(image_shape)
    source = np.asarray(labels)
    if (source.ndim != 2 or not np.issubdtype(source.dtype, np.integer)
            or np.any(source < 0) or min(source.shape) == 0):
        raise ValueError("Selection labels must be a nonnegative two-dimensional integer image")
    output = np.zeros_like(source)
    if not geometry.geometry_valid:
        return output
    masks = _trench_masks(geometry, shape)
    if not masks:
        return output
    scale = np.asarray(shape, dtype=float) / source.shape
    rows = np.minimum(((np.arange(source.shape[0]) + 0.5) * scale[0]).astype(int), shape[0] - 1)
    columns = np.minimum(((np.arange(source.shape[1]) + 0.5) * scale[1]).astype(int), shape[1] - 1)
    sampled = tuple(mask[np.ix_(rows, columns)] for mask in masks)
    axes = {}
    for value in np.unique(source):
        if value == 0:
            continue
        cell = source == value
        pixels = np.nonzero(cell)
        cell_rows, cell_columns = pixels
        bounds = np.s_[cell_rows.min():cell_rows.max() + 1,
                       cell_columns.min():cell_columns.max() + 1]
        local_cell = cell[bounds]
        overlaps = [int(np.count_nonzero(local_cell & mask[bounds])) for mask in sampled]
        index = int(np.argmax(overlaps))
        if overlaps[index] == 0:
            continue
        if index not in axes:
            axes[index] = _tip_axis(geometry, index, shape, masks[index], config)
        measurements = _measure_pixels(cell, pixels, shape, axes[index])
        pixel = np.rint(measurements.center_yx).astype(int)
        if (np.any(pixel < 0) or np.any(pixel >= shape)
                or not masks[index][tuple(pixel)]):
            continue
        if (minimum_tip_distance_px > 0
                and measurements.tip_distance_px < minimum_tip_distance_px):
            continue
        if minimum_circularity > 0 and measurements.circularity < minimum_circularity:
            continue
        output[cell] = value
    return output
