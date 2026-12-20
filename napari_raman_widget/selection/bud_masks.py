"""Combine native bud masks from the registered trenches selected for an FOV."""

import numpy as np
from scipy import ndimage as ndi

from ..bud_segmentation import BudTrenchSegmenter
from ..trench_tracking import DEFAULT_TRENCH_CONFIG, TrenchTrackingConfig


_segmenter = BudTrenchSegmenter()


def segment_bud_selection(
    image, geometry, *, region=None, trench_indices=None,
    config: TrenchTrackingConfig = DEFAULT_TRENCH_CONFIG,
):
    labels = np.zeros(image.shape, dtype=np.uint32)
    indices = range(len(geometry.safe_masks)) if trench_indices is None else trench_indices
    offset = 0
    for index in indices:
        if region is not None and not np.any(geometry.safe_masks[index] & region):
            continue
        buds = _segmenter.segment_trench(image, geometry, index, config=config)
        if buds is None:
            continue
        native = buds.camera_labels
        inside = native != 0
        labels[inside] = native[inside].astype(np.uint32) + offset
        offset += int(native.max())
    return labels


def native_owner(labels, point):
    """Require the displayed camera pixel and the actual Raman sampling pixel to agree."""
    point = np.asarray(point, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        return 0
    shape = np.asarray(labels.shape)
    rounded = np.floor(point + .5).astype(int)
    # The engine normalizes Napari's YX pair by (camera width, camera height)
    # and multiplies back before flooring. At exact integer edges this matters.
    sampled = np.floor((point / shape[::-1]) * shape[::-1]).astype(int)
    if np.any(sampled < 0) or np.any(rounded >= shape) or np.any(sampled >= shape):
        return 0
    label = int(labels[tuple(sampled)])
    return label if label and label == labels[tuple(rounded)] else 0


def native_label_centers(labels):
    """Return a camera-space aim for each mask, including concave and hollow cells."""
    y, x = np.nonzero(labels)
    if not len(y):
        return {}
    values = labels[y, x]
    order = np.argsort(values, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(values[order])) + 1)
    centers = {}
    for group in groups:
        label = int(values[group[0]])
        rows, cols = y[group], x[group]
        center = np.array([rows.mean(), cols.mean()])
        if native_owner(labels, center) != label:
            # Prefer a small interior margin to a pixel on the edge of a hole.
            top, left = rows.min(), cols.min()
            mask = labels[top:rows.max()+1, left:cols.max()+1] == label
            depth = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
            inside = depth[rows-top, cols-left] >= 2
            if inside.any():
                rows, cols = rows[inside], cols[inside]
            k = np.argmin((rows - center[0]) ** 2 + (cols - center[1]) ** 2)
            center = np.array([rows[k], cols[k]], dtype=float)
            if native_owner(labels, center) != label:
                center += .125
        centers[label] = center
    return centers


def most_centered_native_aims(labels, *, N, center, radius, exclusion_mask, source_labels=None):
    """Rank only safe on-cell aims within the requested selection radius."""
    if N <= 0:
        return np.empty((0, 2))
    allowed = np.where(exclusion_mask, 0, labels) if exclusion_mask is not None else labels
    reference = np.asarray(labels.shape) / 2 if center is None else np.asarray(center)
    centers = native_label_centers(allowed).values()
    ranked = sorted(centers, key=lambda c: np.linalg.norm(c - reference))
    selected, occupied = [], set()
    for aim in ranked:
        if len(selected) == N or np.linalg.norm(aim - reference) > radius:
            break
        owner = native_owner(source_labels if source_labels is not None else allowed, aim)
        if owner and owner not in occupied:
            selected.append(aim)
            occupied.add(owner)
    return np.asarray(selected).reshape(-1, 2)
