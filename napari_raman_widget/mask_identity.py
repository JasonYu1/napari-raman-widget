"""Associate unchanged Cellpose outlines with the last trusted cell mask."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

from .cell_identity import DISTANCE_PENALTY_PER_PX2

if TYPE_CHECKING:
    from .trench_tracking import TrenchPose


MINIMUM_MASK_IOU = 0.25
MINIMUM_PRIOR_COVERAGE = 0.50
MINIMUM_IOU_MARGIN = 0.10
MINIMUM_TRACKED_AREA_RATIO = 0.50
OTHER_TARGET_MERGE_COVERAGE = 0.50
MAXIMUM_AIM_STEP_PX = 35.0


@dataclass(frozen=True)
class CellMaskCandidate:
    label: int
    source_label: int
    mask: np.ndarray
    center_yx: np.ndarray
    area_px: float


@dataclass(frozen=True)
class CellLanding:
    cell: CellMaskCandidate
    point_yx: np.ndarray
    cost: float


def _fractional_edge_points(labels, safe, previous, radius):
    """Find reachable slivers of pixels when the disk contains no sample center."""
    axes = []
    for value, size, native_size in zip(previous, safe.shape, labels.shape):
        start = max(0, int(np.floor(value - radius)) - 1)
        stop = min(size, int(np.ceil(value + radius)) + 1)
        if stop <= start:
            return {}
        # Within each interval both the camera pixel and the label pixel are constant.
        first = int(np.floor(start * native_size / size))
        last = int(np.ceil(stop * native_size / size))
        native_edges = np.arange(first, last + 1) * size / native_size
        edges = np.union1d(np.arange(start, stop + 1), np.clip(native_edges, start, stop))
        lower, upper = edges[:-1], edges[1:]
        # The upper edge belongs to the next pixel. Leave room for normalized
        # camera coordinates to make a floating-point round trip during acquisition.
        axes.append(np.clip(value, lower, np.maximum(lower, upper - 8 * np.spacing(upper))))
    y, x = axes
    distance_sq = (y[:, None] - previous[0]) ** 2 + (x - previous[1]) ** 2
    valid = (distance_sq <= radius ** 2) & safe[np.ix_(y.astype(int), x.astype(int))]
    native_y = (y * labels.shape[0] / safe.shape[0]).astype(int)
    native_x = (x * labels.shape[1] / safe.shape[1]).astype(int)
    local = labels[np.ix_(native_y, native_x)]
    points = {}
    for label in np.unique(local[valid]):
        if label:
            iy, ix = np.nonzero(valid & (local == label))
            closest = np.argmin(distance_sq[iy, ix])
            points[label] = np.array([y[iy[closest]], x[ix[closest]]])
    return points


def reachable_cell_landings(
    labels: np.ndarray, candidates: list[CellMaskCandidate], previous: np.ndarray,
    safe: np.ndarray, prior_mask: np.ndarray | None, reserved_labels: set[int],
    area_range: tuple[float, float], radius: float, pattern_scores: dict[int, float] | None = None,
) -> list[CellLanding]:
    """Find one actual on-cell aim per eligible outline in the camera-space disk."""
    shape = np.asarray(safe.shape)
    lower = np.clip(np.ceil(previous - radius).astype(int), 0, shape)
    upper = np.clip(np.floor(previous + radius).astype(int) + 1, 0, shape)
    yy, xx = np.ogrid[lower[0]:upper[0], lower[1]:upper[1]]
    inside = ((yy - previous[0]) ** 2 + (xx - previous[1]) ** 2 <= radius ** 2)
    inside &= safe[lower[0]:upper[0], lower[1]:upper[1]]
    native_y, native_x = yy * labels.shape[0] // shape[0], xx * labels.shape[1] // shape[1]
    local_labels = labels[native_y, native_x]
    # Prefer one segmentation pixel inside the outline when the disk reaches
    # that far. The boundary is still eligible when it is the only way onto a cell.
    interior = inside.copy()
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        y, x = native_y + dy, native_x + dx
        interior &= (y >= 0) & (y < labels.shape[0]) & (x >= 0) & (x < labels.shape[1])
        interior &= labels[np.clip(y, 0, labels.shape[0]-1), np.clip(x, 0, labels.shape[1]-1)] == local_labels
    current_label = label_at_point(labels, previous, safe.shape)
    prior_area = np.count_nonzero(prior_mask) if prior_mask is not None else 0

    def safe_point(point):
        pixel = np.floor(point).astype(int)
        return np.all((pixel >= 0) & (pixel < shape)) and safe[tuple(pixel)]

    options = []
    fractional = None
    pattern_scores = pattern_scores or {}
    for cell in candidates:
        if cell.label in reserved_labels or not area_range[0] <= cell.area_px <= area_range[1]:
            continue
        center = cell.center_yx
        owns_previous = current_label == cell.label and safe_point(previous)
        if owns_previous:
            point = previous
        elif (np.linalg.norm(center - previous) <= radius and safe_point(center)
              and label_at_point(labels, center, safe.shape) == cell.label):
            point = center
        else:
            on_cell = (local_labels == cell.label) & inside
            interior_pixels = on_cell & interior
            pixels = np.argwhere(interior_pixels if interior_pixels.any() else on_cell) + lower
            if len(pixels):
                point = pixels[np.argmin(np.sum((pixels - center) ** 2, axis=1))]
            else:
                if fractional is None:
                    fractional = _fractional_edge_points(labels, safe, previous, radius)
                if cell.label not in fractional:
                    continue
                point = fractional[cell.label]
        overlap = 0.0
        if prior_area:
            intersection = np.count_nonzero(prior_mask & cell.mask)
            union = prior_area + np.count_nonzero(cell.mask) - intersection
            overlap = intersection / union
        if cell.label in pattern_scores:
            cost = -pattern_scores[cell.label]
        else:
            cost = 0.0 if owns_previous else 1.0 - overlap
        # Pattern scores here are raw. Penalize the actual proposed Raman move once.
        cost += DISTANCE_PENALTY_PER_PX2 * float(np.sum((point - previous) ** 2))
        options.append(CellLanding(cell, point.copy(), cost))
    return options


def assign_cell_landings(options: list[list[CellLanding]]) -> dict[int, CellLanding]:
    """Place the most marks possible, then favor image matches and mask continuity."""
    labels = sorted({option.cell.label for row in options for option in row})
    if not labels:
        return {}
    count = len(options)
    columns = {label: i for i, label in enumerate(labels)}
    costs = np.full((count, len(labels) + count), np.inf)
    landings = {}
    for i, row in enumerate(options):
        for option in row:
            j = columns[option.cell.label]
            costs[i, j] = option.cost
            landings[i, j] = option
    # One fewer on-cell aim must cost more than any rearrangement of valid landings.
    eligible = costs[np.isfinite(costs)]
    costs[:, len(labels):] = eligible.max() + (count - 1) * np.ptp(eligible) + 1.0
    rows, chosen = linear_sum_assignment(costs)
    return {i: landings[i, j] for i, j in zip(rows, chosen) if j < len(labels)}


def label_at_point(
    labels: np.ndarray, point_yx: np.ndarray, image_shape: tuple[int, int],
) -> int:
    pixel = np.floor(
        np.asarray(point_yx) * np.asarray(labels.shape) / image_shape
    ).astype(int)
    if np.any(pixel < 0) or np.any(pixel >= labels.shape):
        return 0
    return int(labels[tuple(pixel)])


def cell_mask_candidates(
    labels: np.ndarray,
    allowed: np.ndarray,
    image_shape: tuple[int, int],
) -> tuple[np.ndarray, list[CellMaskCandidate]]:
    """Clip and split labels at their native resolution without reshaping cells.

    ``allowed`` has the same shape as ``labels``. Centroids and areas use
    full-resolution camera coordinates, including the pixel-center offset.
    """
    output = np.zeros(labels.shape, dtype=np.uint32)
    scale = np.asarray(image_shape) / labels.shape
    area_factor = float(np.prod(scale))
    candidates = []
    for source_label in np.unique(labels):
        if source_label == 0:
            continue
        components, count = ndi.label((labels == source_label) & allowed)
        for component in range(1, count + 1):
            mask = components == component
            if not np.any(mask):
                continue
            label = len(candidates) + 1
            output[mask] = label
            center = (np.asarray(ndi.center_of_mass(mask)) + 0.5) * scale - 0.5
            candidates.append(CellMaskCandidate(
                label, int(source_label), mask, center,
                float(np.count_nonzero(mask) * area_factor),
            ))
    return output, candidates


def warp_cell_mask(
    mask: np.ndarray,
    old_pose: TrenchPose,
    new_pose: TrenchPose,
    residual_yx: np.ndarray,
    image_shape: tuple[int, int],
    output_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Move a trusted mask by shared geometry, then local BF displacement.

    Inverse mapping samples pixel centers once with nearest-neighbor
    interpolation. Independent source/destination scales also support a
    change in Cellpose image resolution between frames.
    """
    output_shape = mask.shape if output_shape is None else output_shape
    source_scale = np.asarray(image_shape) / mask.shape
    output_scale = np.asarray(image_shape) / output_shape

    def source_coordinate(output_pixel):
        current = (
            (np.asarray(output_pixel) + 0.5) * output_scale - 0.5
            - np.asarray(residual_yx)
        )
        previous = old_pose.apply(new_pose.inverse(current, image_shape), image_shape)
        return (previous + 0.5) / source_scale - 0.5

    origin = source_coordinate((0.0, 0.0))
    matrix = np.column_stack((
        source_coordinate((1.0, 0.0)) - origin,
        source_coordinate((0.0, 1.0)) - origin,
    ))
    return ndi.affine_transform(
        mask.astype(np.uint8), matrix, origin, output_shape=output_shape,
        order=0, mode="constant", cval=0, prefilter=False,
    ).astype(bool)


def select_cell_mask(
    prior_mask: np.ndarray, candidates: list[CellMaskCandidate],
    *, minimum_area_px: float = 0.0, reserved_labels: frozenset[int] = frozenset(),
) -> tuple[CellMaskCandidate | None, str]:
    """Rank eligible outlines against the transported footprint of the same cell."""
    if not candidates:
        return None, "missing_cellpose_mask"
    prior_area = int(np.count_nonzero(prior_mask))
    scored = []
    excluded = set()
    for candidate in candidates:
        intersection = int(np.count_nonzero(prior_mask & candidate.mask))
        coverage = intersection / prior_area if prior_area else 0.0
        candidate_area = int(np.count_nonzero(candidate.mask))
        union = prior_area + candidate_area - intersection
        iou = intersection / union if union else 0.0
        blocked = candidate.label in reserved_labels
        too_small = candidate.area_px < minimum_area_px
        if blocked or too_small:
            if blocked and coverage >= MINIMUM_PRIOR_COVERAGE:
                excluded.add("raman_marked_cell")
            # A shrunken outline can sit entirely inside its predecessor while
            # covering less than half of it. Report that size rejection explicitly.
            if too_small and (coverage >= MINIMUM_PRIOR_COVERAGE or (
                iou >= MINIMUM_MASK_IOU and intersection >= MINIMUM_PRIOR_COVERAGE * candidate_area
            )):
                excluded.add("cell_area_below_minimum")
                if coverage < MINIMUM_PRIOR_COVERAGE:
                    excluded.add("mask_identity_overlap")
            continue
        scored.append((iou, coverage, candidate))
    scored.sort(key=lambda item: (-item[0], item[2].label))
    if not scored:
        return None, "+".join(sorted(excluded)) or "mask_identity_overlap"
    iou, prior_coverage, candidate = scored[0]
    if iou < MINIMUM_MASK_IOU or prior_coverage < MINIMUM_PRIOR_COVERAGE:
        return None, "+".join(sorted(excluded)) or "mask_identity_overlap"
    runner_up_iou = scored[1][0] if len(scored) > 1 else 0.0
    if iou - runner_up_iou < MINIMUM_IOU_MARGIN:
        return None, "mask_identity_ambiguous"
    return candidate, "accepted"
