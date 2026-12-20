"""One-shot refinement of Raman cell targets from fresh segmentations."""

from __future__ import annotations

import time
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.transform import resize
from tqdm.auto import tqdm

from napari_raman_widget.cellpose_segmentation import (
    DEFAULT_CELLPOSE_CELLPROB_THRESHOLD,
    DEFAULT_CELLPOSE_DIAMETER_PX,
    segment_cellpose_region,
)
from napari_raman_widget.circularity_merge import merge_cellpose_labels
from napari_raman_widget.selection.bud_masks import native_label_centers, native_owner, segment_bud_selection
from napari_raman_widget.trench_tracking import (
    DEFAULT_TRENCH_CONFIG,
    TrenchTrackingConfig,
    filter_labels_to_trenches,
    geometry_with_bud_outlines,
    registered_trench_geometry,
)

__all__ = [
    "refine_cell_source_points",
    "refine_points_to_label_centers",
]


class _ReusableCellposeSegmenter:
    """Match ``segment_single_img`` while reusing one loaded model."""

    def __init__(self, cellpose_model: str) -> None:
        self.cellpose_model = str(cellpose_model)
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from cellpose.models import Cellpose

            self._model = Cellpose(model_type=self.cellpose_model, gpu=False)
        return self._model

    def __call__(
        self,
        image: np.ndarray,
        *,
        scale: int = 4,
        crop: bool = True,
        circle_center: tuple[float, float] | None = None,
        circle_radius: float = 100,
        diameter_px: float = 50.0,
        cellprob_threshold: float = -2.0,
        **_: Any,
    ) -> np.ndarray:
        image = np.asarray(image)
        scale = max(1, int(scale))
        if crop:
            if circle_center is None:
                circle_center = tuple(np.asarray(image.shape) / 2)
            yy, xx = np.ogrid[: image.shape[0], : image.shape[1]]
            cy, cx = circle_center
            inside = (yy - cy) ** 2 + (xx - cx) ** 2 <= circle_radius**2
            image = image.copy()
            image[~inside] = image.min()

        return segment_cellpose_region(
            image,
            self.model,
            scale=scale,
            diameter_px=diameter_px,
            cellprob_threshold=cellprob_threshold,
        )


_CELLPOSE_SEGMENTERS: dict[str, _ReusableCellposeSegmenter] = {}


def _reusable_cellpose_segmenter(model_name: str) -> _ReusableCellposeSegmenter:
    """Load each requested Cellpose model at most once per process."""
    normalized = str(model_name or "cyto2")
    segmenter = _CELLPOSE_SEGMENTERS.get(normalized)
    if segmenter is None:
        print(f"Loading Cellpose model {normalized!r} (cached after this run)...")
        segmenter = _ReusableCellposeSegmenter(normalized)
        _CELLPOSE_SEGMENTERS[normalized] = segmenter
    return segmenter


def refine_points_to_label_centers(
    points_yx: np.ndarray,
    label_mask: np.ndarray,
    *,
    max_distance: float = 80.0,
    exclusive: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Snap points to the center of their cell, or a nearby cell.

    A point inside a labeled object is moved to that object's center of mass.
    A background point is moved to the nearest labeled-object center only when
    it is within ``max_distance`` pixels. Points without a suitable match are
    left unchanged.

    Returns the refined ``(y, x)`` coordinates and a Boolean match mask.
    """
    points = np.asarray(points_yx, dtype=float)
    mask = np.asarray(label_mask)

    if points.size == 0:
        return np.empty((0, 2), dtype=float), np.empty(0, dtype=bool)
    points = np.atleast_2d(points)
    if points.shape[1] != 2:
        raise ValueError("points_yx must have shape (N, 2)")
    if mask.ndim != 2:
        raise ValueError("label_mask must be two-dimensional")
    if max_distance < 0:
        raise ValueError("max_distance cannot be negative")

    aims = native_label_centers(mask)
    if not aims:
        return points.copy(), np.zeros(len(points), dtype=bool)
    label_values = np.asarray(list(aims))
    centers = np.asarray(list(aims.values()))

    refined = points.copy()
    matched = np.zeros(len(points), dtype=bool)
    height, width = mask.shape
    if exclusive:
        # Directly marked cells remain reserved, including a cell with
        # duplicate manual marks. Only unmarked cells can recover a lost aim.
        dimensions = np.asarray(mask.shape[::-1])
        pixels = np.floor((points / dimensions) * dimensions).astype(int)
        inside = np.all((pixels >= 0) & (pixels < mask.shape), axis=1)
        owners = np.zeros(len(points), dtype=mask.dtype)
        owners[inside] = mask[tuple(pixels[inside].T)]
        for i in np.flatnonzero(owners):
            if np.count_nonzero(owners == owners[i]) == 1:
                refined[i], matched[i] = aims[int(owners[i])], True
        rows = np.flatnonzero(owners == 0)
        available = centers[~np.isin(label_values, owners)]
        if len(rows) and len(available):
            distances = np.linalg.norm(points[rows, None] - available, axis=2)
            valid = np.isfinite(distances) & (distances <= max_distance)
            if valid.any():
                # One additional reachable cell takes priority over distance.
                held = (1 + np.max(distances[valid])) * (1 + len(rows))
                costs = np.column_stack((np.where(valid, distances, np.inf), np.full((len(rows), len(rows)), held)))
                for i, j in zip(*linear_sum_assignment(costs)):
                    if j < len(available):
                        refined[rows[i]], matched[rows[i]] = available[j], True
        return refined, matched

    for point_index, point_yx in enumerate(points):
        pixel_yx = np.rint(point_yx).astype(int)
        point_label = 0
        if (
            0 <= pixel_yx[0] < height
            and 0 <= pixel_yx[1] < width
        ):
            point_label = mask[pixel_yx[0], pixel_yx[1]]

        label_matches = np.flatnonzero(label_values == point_label)
        if point_label != 0 and len(label_matches):
            center_index = int(label_matches[0])
        else:
            distances = np.linalg.norm(centers - point_yx, axis=1)
            center_index = int(np.argmin(distances))
            if distances[center_index] > max_distance:
                continue

        refined[point_index] = centers[center_index]
        matched[point_index] = True

    return refined, matched


def _acquire_mask(
    core: Any,
    *,
    center_yx: tuple[float, float],
    radius: float,
    cellpose_model: str,
    segmentation_scale: int,
    cellpose_upsample: int,
    segmenter: Callable[..., np.ndarray] | None,
    pillar_shape_filter: Any | None = None,
    constrain_trenches: bool = False,
    trench_tracking_config: TrenchTrackingConfig = DEFAULT_TRENCH_CONFIG,
) -> np.ndarray:
    core.snapImage()
    core.waitForSystem()
    image = np.asarray(core.getImage())

    def scaled_segmenter(segment_image: np.ndarray, **kwargs: Any) -> np.ndarray:
        kwargs["scale"] = int(segmentation_scale)
        scaled_mask = np.asarray(segmenter(segment_image, **kwargs))
        if scaled_mask.shape == segment_image.shape:
            return scaled_mask
        return resize(
            scaled_mask,
            segment_image.shape,
            order=0,
            preserve_range=True,
            anti_aliasing=False,
        ).astype(scaled_mask.dtype, copy=False)

    trench_geometry = None
    if constrain_trenches:
        trench_geometry = registered_trench_geometry(image, config=trench_tracking_config)
        if not trench_geometry.geometry_valid:
            raise RuntimeError(
                "Learned trench geometry was not recognized during "
                f"refinement (score={trench_geometry.geometry_score:.3f})"
            )
        safe_union = np.asarray(trench_geometry.safe_union, dtype=bool)
        if safe_union.shape != image.shape or not np.any(safe_union):
            raise RuntimeError(
                "Learned trench geometry contains no safe refinement pixels"
            )
        if segmenter is None:
            restored = segment_bud_selection(image, trench_geometry, config=trench_tracking_config)
            trench_geometry = geometry_with_bud_outlines(trench_geometry, restored)
            safe_union = trench_geometry.safe_union
        else:
            # Preserve the existing custom-segmenter contract.
            segment_image = image.astype(np.float32, copy=True)
            segment_image[~safe_union] = float(np.median(image[safe_union]))
            factor = max(1, int(cellpose_upsample))
            enlarged = np.repeat(np.repeat(segment_image, factor, axis=0), factor, axis=1)
            enlarged_mask = scaled_segmenter(
                enlarged, cellpose_model=cellpose_model, crop=False,
                circle_center=None, circle_radius=np.inf,
                diameter_px=DEFAULT_CELLPOSE_DIAMETER_PX * factor,
                cellprob_threshold=DEFAULT_CELLPOSE_CELLPROB_THRESHOLD,
            )
            restored = enlarged_mask[::factor, ::factor][:image.shape[0], :image.shape[1]]
    else:
        # ``segment_single_img`` only masks the outside of its circle; it still
        # sends the entire camera frame through Cellpose. Crop the actual array
        # so a small refinement radius results in proportionally less work.
        factor = max(1, int(cellpose_upsample))
        center = np.asarray(center_yx, dtype=float)
        crop_radius = max(float(radius), 1.0) + 4.0
        y0 = max(0, int(np.floor(center[0] - crop_radius)))
        y1 = min(image.shape[0], int(np.ceil(center[0] + crop_radius + 1)))
        x0 = max(0, int(np.floor(center[1] - crop_radius)))
        x1 = min(image.shape[1], int(np.ceil(center[1] + crop_radius + 1)))
        crop = image[y0:y1, x0:x1]
        if crop.size == 0:
            raise ValueError("The refinement circle does not overlap the image")

        enlarged = np.repeat(np.repeat(crop, factor, axis=0), factor, axis=1)
        local_center = (
            float((center[0] - y0) * factor),
            float((center[1] - x0) * factor),
        )
        enlarged_mask = scaled_segmenter(
            enlarged,
            cellpose_model=cellpose_model,
            circle_center=local_center,
            circle_radius=float(radius) * factor,
        )
        restored_crop = enlarged_mask[::factor, ::factor]
        restored_crop = restored_crop[: crop.shape[0], : crop.shape[1]]
        restored = np.zeros(image.shape, dtype=restored_crop.dtype)
        restored[y0:y1, x0:x1] = restored_crop
    if pillar_shape_filter is not None:
        shape_result = pillar_shape_filter.filter(
            restored,
            image_shape=image.shape,
        )
        restored = shape_result.filtered_labels
    if constrain_trenches:
        restored = np.where(safe_union, restored, 0)
        if segmenter is not None:
            restored = merge_cellpose_labels(restored, allowed_mask=safe_union)
        trench_result = filter_labels_to_trenches(
            image,
            restored,
            config=trench_tracking_config,
            pose_override=trench_geometry.pose,
            geometry=trench_geometry,
        )
        if not trench_result.geometry_valid:
            raise RuntimeError(
                "Learned trench geometry was not recognized during "
                f"refinement (score={trench_result.geometry_score:.3f})"
            )
        # Clipping can split an outline. Bud gives each physical detection
        # one native ID, which is the unit of exclusive Raman ownership.
        restored = (np.where(trench_result.filtered_labels, restored, 0)
                    if segmenter is None else trench_result.filtered_labels)
    return restored


def refine_cell_source_points(
    core: Any,
    source: Any,
    sequence: Any,
    *,
    center_yx: tuple[float, float],
    radius: float,
    max_distance: float = 80.0,
    cellpose_model: str = "cyto2",
    channel_group: str | None = "Channel",
    channel: str | None = "BF",
    stage_settle_time: float = 0.5,
    segmentation_scale: int = 4,
    cellpose_upsample: int = 1,
    show_progress: bool = True,
    segmenter: Callable[..., np.ndarray] | None = None,
    point_refiner: Callable[[np.ndarray], np.ndarray] | None = None,
    suppress_pillars: bool = False,
    pillar_shape_filter: Any | None = None,
    constrain_trenches: bool = False,
    trench_tracking_config: TrenchTrackingConfig = DEFAULT_TRENCH_CONFIG,
) -> dict[str, int]:
    """Acquire each selected FOV and refine its cell-layer points in place.

    Only ``source`` is changed; autofocus/background sources and stage
    positions are untouched. Repeated positions share one acquired mask. The
    starting XY position and channel are restored before returning.
    """
    if int(segmentation_scale) < 1:
        raise ValueError("segmentation_scale must be at least one")

    if segmenter is None and not constrain_trenches:
        segmenter = _reusable_cellpose_segmenter(cellpose_model)
    if pillar_shape_filter is None and suppress_pillars:
        from napari_raman_widget.engine_compat import make_pillar_shape_filter

        pillar_shape_filter = make_pillar_shape_filter(True)

    point_data = np.asarray(source._points.data, dtype=float)
    if point_data.size == 0:
        raise ValueError("The cells layer does not contain any points")
    point_data = np.atleast_2d(point_data)
    if point_data.shape[1] < 3:
        raise ValueError(
            "The cells layer must contain position, y, and x coordinates"
        )

    stage_positions = list(sequence.stage_positions or ())
    if not stage_positions:
        raise ValueError("The selection does not contain stage positions")

    position_indices = point_data[:, 1].astype(int)
    invalid = sorted(
        {
            int(index)
            for index in position_indices
            if index < 0 or index >= len(stage_positions)
        }
    )
    if invalid:
        raise ValueError(
            "Cell points refer to positions outside the selection: "
            + ", ".join(map(str, invalid))
        )

    original_xy = None
    original_channel = None
    try:
        original_xy = tuple(core.getXYPosition())
    except Exception:
        pass
    if channel_group and channel:
        try:
            original_channel = core.getCurrentConfig(channel_group)
        except Exception:
            pass

    updated = point_data.copy()
    matched_total = 0
    masks_by_xy: dict[tuple[float, float], np.ndarray] = {}

    try:
        try:
            core.stopSequenceAcquisition()
        except Exception:
            pass

        if channel_group and channel:
            core.setConfig(channel_group, channel)
            core.waitForSystem()

        selected_positions = sorted(set(position_indices))
        for position_index in tqdm(
            selected_positions,
            desc="Refining cell targets",
            unit="position",
            file=sys.stdout,
            disable=not show_progress,
        ):
            stage_position = stage_positions[position_index]
            stage_xy = (float(stage_position.x), float(stage_position.y))

            if stage_xy not in masks_by_xy:
                core.setXYPosition(*stage_xy)
                core.waitForSystem()
                if stage_settle_time > 0:
                    time.sleep(stage_settle_time)
                masks_by_xy[stage_xy] = _acquire_mask(
                    core,
                    center_yx=center_yx,
                    radius=radius,
                    cellpose_model=cellpose_model,
                    segmentation_scale=int(segmentation_scale),
                    cellpose_upsample=cellpose_upsample,
                    segmenter=segmenter,
                    pillar_shape_filter=pillar_shape_filter,
                    constrain_trenches=constrain_trenches,
                    trench_tracking_config=trench_tracking_config,
                )

            rows = np.flatnonzero(position_indices == position_index)
            refined, matched = refine_points_to_label_centers(
                updated[rows, -2:],
                masks_by_xy[stage_xy],
                max_distance=max_distance,
                exclusive=constrain_trenches,
            )
            if point_refiner is not None and np.any(matched):
                safe_refined = np.asarray(refined[matched], dtype=float).copy()
                extra_refined = np.asarray(
                    point_refiner(safe_refined),
                    dtype=float,
                )
                if extra_refined.shape != safe_refined.shape:
                    raise ValueError("point_refiner must preserve point shape")
                if constrain_trenches:
                    mask = masks_by_xy[stage_xy]
                    for index, (safe_point, candidate) in enumerate(
                        zip(safe_refined, extra_refined, strict=True)
                    ):
                        safe_label = native_owner(mask, safe_point)
                        if not safe_label or native_owner(mask, candidate) != safe_label:
                            extra_refined[index] = safe_point
                refined[matched] = extra_refined
            updated[rows, -2:] = refined
            matched_total += int(np.count_nonzero(matched))
    finally:
        if channel_group and original_channel:
            try:
                core.setConfig(channel_group, original_channel)
                core.waitForSystem()
            except Exception:
                pass
        if original_xy is not None:
            try:
                core.setXYPosition(*original_xy)
                core.waitForSystem()
            except Exception:
                pass

    moved = int(
        np.count_nonzero(
            np.linalg.norm(updated[:, -2:] - point_data[:, -2:], axis=1)
            > 1e-6
        )
    )
    source._points.data = updated
    return {
        "total": int(len(updated)),
        "matched": matched_total,
        "moved": moved,
        "unmatched": int(len(updated) - matched_total),
    }
