"""Conservative pairwise joining of split Cellpose labels.

Circularity is measured on the supplied (native segmentation) grid. A pair
qualifies only when its combined circularity improves by at least 10% over
the *more circular* original mask. Each original label participates once, so
one accepted pair cannot trigger a cascade through neighboring cells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import perimeter_crofton

DEFAULT_MIN_RELATIVE_CIRCULARITY_IMPROVEMENT = 0.10

_CROSS = ndi.generate_binary_structure(2, 1)
_SQUARE = np.ones((3, 3), dtype=bool)

__all__ = [
    "DEFAULT_MIN_RELATIVE_CIRCULARITY_IMPROVEMENT",
    "merge_cellpose_labels",
]


@dataclass(frozen=True)
class _Object:
    bounds: tuple[int, int, int, int]
    circularity: float
    allowed_region: int


@dataclass(frozen=True)
class _Pair:
    gain: float
    first: int
    second: int
    bounds: tuple[int, int, int, int]
    bridge_yx: np.ndarray


def _circularity(mask: np.ndarray) -> float:
    area = int(np.count_nonzero(mask))
    perimeter = float(perimeter_crofton(mask, directions=4))
    return min(1.0, 4.0 * np.pi * area / perimeter**2) if perimeter else 0.0


def _objects(labels: np.ndarray, regions: np.ndarray | None) -> dict[int, _Object]:
    """Collect tight bounds without allocating an array indexed by label ID."""
    rows, columns = np.nonzero(labels)
    if not len(rows):
        return {}
    values = labels[rows, columns]
    order = np.argsort(values, kind="stable")
    values, rows, columns = values[order], rows[order], columns[order]
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    ids = values[starts]
    ymin, ymax = np.minimum.reduceat(rows, starts), np.maximum.reduceat(rows, starts)
    xmin, xmax = np.minimum.reduceat(columns, starts), np.maximum.reduceat(columns, starts)
    result = {}
    for value, y0, y1, x0, x1 in zip(ids, ymin, ymax, xmin, xmax):
        bounds = (int(y0), int(y1) + 1, int(x0), int(x1) + 1)
        crop = np.s_[bounds[0]:bounds[1], bounds[2]:bounds[3]]
        mask = labels[crop] == value
        region = 1
        if regions is not None:
            overlaps = np.unique(regions[crop][mask])
            # Labels straddling a boundary, lying outside the allowed region,
            # or covering multiple trenches remain unchanged.
            region = int(overlaps[0]) if len(overlaps) == 1 else 0
        result[int(value)] = _Object(bounds, _circularity(mask), region)
    return result


def _neighbor_pairs(labels: np.ndarray) -> list[tuple[int, int]]:
    """Find touching labels and labels with one intervening native pixel."""
    height, width = labels.shape
    pieces = []
    # These offsets cover every pair whose cross-shaped dilations overlap,
    # plus every four-connected direct contact. No all-label pair scan.
    for dy, dx in ((0, 1), (1, 0), (0, 2), (2, 0), (1, 1), (1, -1)):
        y0, y1 = max(0, -dy), min(height, height - dy)
        x0, x1 = max(0, -dx), min(width, width - dx)
        if y0 >= y1 or x0 >= x1:
            continue
        first = labels[y0:y1, x0:x1]
        second = labels[y0+dy:y1+dy, x0+dx:x1+dx]
        valid = (first != 0) & (second != 0) & (first != second)
        if np.any(valid):
            a, b = first[valid], second[valid]
            pieces.append(np.column_stack((np.minimum(a, b), np.maximum(a, b))))
    if not pieces:
        return []
    unique = np.unique(np.concatenate(pieces), axis=0)
    return [(int(a), int(b)) for a, b in unique]


def merge_cellpose_labels(
    labels: np.ndarray,
    *,
    allowed_mask: np.ndarray | None = None,
    minimum_relative_improvement: float = DEFAULT_MIN_RELATIVE_CIRCULARITY_IMPROVEMENT,
) -> np.ndarray:
    """Join disjoint neighboring pairs whose circularity improves sufficiently.

    ``(C_combined - max(C_first, C_second)) / max(C_first, C_second)`` must
    reach ``minimum_relative_improvement``. Crofton perimeter uses four
    directions. The input and all unmerged labels are preserved, including
    their dtype and IDs; the smaller ID represents an accepted pair.

    Directly touching pairs preserve all foreground pixels. A one-pixel
    separator may be filled only at the shared interface, within one connected
    allowed region, without covering another label, and adding at most 5% of
    the original pair's area. Greatest gain wins conflicts, with label IDs as
    the deterministic tie breaker. Newly merged masks are never reconsidered.
    """
    source = np.asarray(labels)
    if (source.ndim != 2 or not np.issubdtype(source.dtype, np.integer)
            or np.any(source < 0)):
        raise ValueError("Cellpose labels must be a nonnegative two-dimensional integer image")
    threshold = float(minimum_relative_improvement)
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Minimum relative circularity improvement must be finite and nonnegative")
    allowed = None if allowed_mask is None else np.asarray(allowed_mask, dtype=bool)
    if allowed is not None and allowed.shape != source.shape:
        raise ValueError("Allowed merge region must match the label image")
    output = source.copy()
    if not source.size or not np.any(source):
        return output
    if allowed is not None and not np.any(allowed):
        return output

    regions = None if allowed is None else ndi.label(allowed, structure=_CROSS)[0]
    objects = _objects(source, regions)
    candidates = []
    for first, second in _neighbor_pairs(source):
        a, b = objects[first], objects[second]
        if not a.allowed_region or a.allowed_region != b.allowed_region:
            continue
        baseline = max(a.circularity, b.circularity)
        if baseline <= 1e-12:
            continue
        # One zero-pixel border preserves full-image closing behavior while
        # restricting each pair's shape computations to its local bounds.
        y0 = max(0, min(a.bounds[0], b.bounds[0]) - 1)
        y1 = min(source.shape[0], max(a.bounds[1], b.bounds[1]) + 1)
        x0 = max(0, min(a.bounds[2], b.bounds[2]) - 1)
        x1 = min(source.shape[1], max(a.bounds[3], b.bounds[3]) + 1)
        bounds = (y0, y1, x0, x1)
        crop = source[y0:y1, x0:x1]
        mask_a, mask_b = crop == first, crop == second
        dilated_a = ndi.binary_dilation(mask_a, structure=_CROSS)
        touching = bool(np.any(dilated_a & mask_b))
        union = mask_a | mask_b
        bridge = np.zeros(union.shape, dtype=bool)
        if not touching:
            interface = dilated_a & ndi.binary_dilation(mask_b, structure=_CROSS) & (crop == 0)
            if allowed is not None:
                interface &= allowed[y0:y1, x0:x1]
            if not np.any(interface):
                continue
            bridge = ndi.binary_closing(union, structure=_SQUARE) & interface
        if np.count_nonzero(bridge) > .05 * np.count_nonzero(union):
            continue
        combined = union | bridge
        if ndi.label(combined, structure=_CROSS)[1] != 1:
            continue
        gain = (_circularity(combined) - baseline) / baseline
        if gain < threshold:
            continue
        bridge_yx = np.argwhere(bridge) + np.asarray((y0, x0))
        candidates.append(_Pair(gain, first, second, bounds, bridge_yx))

    used = set()
    for pair in sorted(candidates, key=lambda pair: (-pair.gain, pair.first, pair.second)):
        if pair.first in used or pair.second in used:
            continue
        if len(pair.bridge_yx):
            rows, columns = pair.bridge_yx.T
            # Two otherwise disjoint candidate pairs can request the same
            # background pixel. Do not overwrite an already accepted bridge.
            if np.any(output[rows, columns] != 0):
                continue
            output[rows, columns] = pair.first
        y0, y1, x0, x1 = pair.bounds
        local_source = source[y0:y1, x0:x1]
        output[y0:y1, x0:x1][local_source == pair.second] = pair.first
        used.update((pair.first, pair.second))
    return output
