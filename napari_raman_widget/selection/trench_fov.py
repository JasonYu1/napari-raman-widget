"""Bounded, cancellable discovery of occupied trenches before an MDA.

This worker contains no Qt/viewer operations. Hardware is accessed only by
``run_trench_survey``; image processing and all motion can be replaced with
deterministic fakes in tests. It never starts, stops, or modifies an MDA.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from napari_raman_widget.acquisition.control import AcquisitionCancelled, check_cancelled
from napari_raman_widget.mask_identity import (
    MINIMUM_TRACKED_AREA_RATIO, CellMaskCandidate, cell_mask_candidates, select_cell_mask, warp_cell_mask,
)
from napari_raman_widget.trench_tracking import (
    DEFAULT_TRENCH_CONFIG, RegisteredTrenchGeometry, TrenchPose,
    TrenchTrackingConfig, geometry_with_bud_outlines, reference_lattice_vertices, registered_trench_geometry,
)
from .trench_cell_filters import (
    DEFAULT_MIN_TIP_DISTANCE_PX,
    DEFAULT_MIN_CIRCULARITY,
    filter_trench_selection_labels,
    validate_trench_cell_filters,
)


@dataclass(frozen=True)
class TrenchSurveySettings:
    center_yx: tuple[float, float]
    radius_px: float
    x_range_um: float = 100.0
    y_range_um: float = 20.0
    x_step_um: float = 50.0
    y_step_um: float = 10.0
    max_fovs: int = 10
    min_cells: int = 2
    minimum_tip_distance_px: float = DEFAULT_MIN_TIP_DISTANCE_PX
    minimum_circularity: float = DEFAULT_MIN_CIRCULARITY
    max_cells_per_fov: int = 2
    centering_tolerance_px: float = 40.0
    max_corrections: int = 2
    max_centering_move_um: float = 100.0
    cellpose_model: str = "cyto2"
    upsample: int = 1
    stage_settle_time: float = 0.2
    image_settle_time: float = 0.0
    background_clearance_px: float = 50.0
    include_background: bool = True
    tip_motion_tolerance_px: float = 80.0
    max_cells: int | None = None

    def __post_init__(self) -> None:
        _coordinate(self.center_yx, "circle center")
        validate_trench_cell_filters(self.minimum_tip_distance_px, self.minimum_circularity)
        for name in ("radius_px", "x_step_um", "y_step_um",
                     "centering_tolerance_px", "max_centering_move_um", "tip_motion_tolerance_px"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("x_range_um", "y_range_um", "stage_settle_time",
                     "image_settle_time", "background_clearance_px"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name, minimum in (("max_fovs", 1), ("min_cells", 1),
                              ("max_cells_per_fov", 1), ("upsample", 1),
                              ("max_corrections", 0)):
            value = getattr(self, name)
            if not np.isfinite(value) or int(value) != value or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.max_cells is not None and (
            isinstance(self.max_cells, bool)
            or not isinstance(self.max_cells, (int, np.integer))
            or self.max_cells < self.min_cells
        ):
            raise ValueError(
                f"Maximum cells per trench must be a whole number of at least {self.min_cells}"
            )
        if self.max_corrections > 5:
            raise ValueError("At most five centering corrections are supported")
        if len(_survey_offsets(self)) > 1000:
            raise ValueError("Survey exceeds 1000 fields; reduce ranges or increase spacing")

    def exceeds_cell_maximum(self, count: int) -> bool:
        return self.max_cells is not None and count > self.max_cells


@dataclass(frozen=True)
class TrenchFOV:
    stage_xyz: tuple[float, float, float]
    image: np.ndarray
    labels: np.ndarray
    cell_points_yx: np.ndarray
    background_yx: np.ndarray | None
    anchor_yx: np.ndarray
    trench_anchor_stage_xy: np.ndarray
    trench_index: int
    geometry_score: float
    centering_error_px: float


@dataclass(frozen=True)
class TrenchSurveyResult:
    fovs: tuple[TrenchFOV, ...]
    origin_xyz: tuple[float, float, float]
    stopped: bool
    surveyed_fields: int
    messages: tuple[str, ...]


@dataclass
class _TrenchCells:
    index: int
    labels: np.ndarray
    candidates: list[CellMaskCandidate]
    anchor_yx: np.ndarray
    aims: dict[int, np.ndarray]

    @property
    def leftmost(self) -> CellMaskCandidate:
        return min(self.candidates, key=lambda cell: (cell.center_yx[1], cell.center_yx[0]))


def _coordinate(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (2,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain two finite coordinates")
    return result


def _axis_offsets(extent: float, step: float) -> np.ndarray:
    count = int(np.floor(extent / step))
    if count > 500:
        raise ValueError("Survey exceeds 1000 fields; reduce ranges or increase spacing")
    values = np.arange(-count, count + 1, dtype=float) * step
    return np.unique(np.r_[values, -extent, extent])


def _survey_offsets(settings: TrenchSurveySettings) -> list[np.ndarray]:
    """Visit the current field first; all survey tile centers stay in bounds."""
    xs = _axis_offsets(settings.x_range_um, settings.x_step_um)
    ys = _axis_offsets(settings.y_range_um, settings.y_step_um)
    if len(xs) * len(ys) > 1000:
        raise ValueError("Survey exceeds 1000 fields; reduce ranges or increase spacing")
    return sorted((np.array((x, y)) for y in ys for x in xs),
                  key=lambda point: (float(point @ point), point[1], point[0]))


def _ensure_idle(core: Any) -> None:
    running = getattr(getattr(core, "mda", None), "is_running", False)
    if bool(running() if callable(running) else running):
        raise RuntimeError("Trench survey cannot use hardware while an MDA is running")
    sequence_running = getattr(core, "isSequenceRunning", None)
    if sequence_running is not None and sequence_running():
        raise RuntimeError("Trench survey requires the live camera sequence to be idle")


def _hardware_gate(core: Any):
    access = getattr(core, "_napari_raman_core_access", None)
    return access.exclusive() if access is not None else nullcontext()


def _delay(seconds: float, cancel_check: Callable[[], bool] | None) -> None:
    end = time.monotonic() + seconds
    while True:
        check_cancelled(cancel_check)
        remaining = end - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.05, remaining))


def _acquire(core, xy, settings, cancel_check):
    """Move, settle, and copy one frame while reserving shared core access."""
    with _hardware_gate(core):
        _ensure_idle(core)
        check_cancelled(cancel_check)
        core.setXYPosition(float(xy[0]), float(xy[1]))
        core.waitForSystem()
        _delay(settings.stage_settle_time, cancel_check)
        check_cancelled(cancel_check)
        core.snapImage()
        core.waitForSystem()
        image = np.array(core.getImage(), copy=True)
        actual_xy = _coordinate(core.getXYPosition(), "stage readback")
        if np.linalg.norm(actual_xy - xy) > 1.0:
            raise RuntimeError("Stage readback is more than 1 um from the requested XY")
        _delay(settings.image_settle_time, cancel_check)
    if image.ndim != 2 or not np.all(np.isfinite(image)):
        raise ValueError("Trench survey requires a finite two-dimensional BF image")
    center = np.asarray(settings.center_yx)
    if np.any(center < 0) or np.any(center >= image.shape):
        raise ValueError("Selection circle center lies outside the BF image")
    return image, actual_xy


def survey_trench_config(
    image_shape: tuple[int, int] = DEFAULT_TRENCH_CONFIG.reference_image_shape_yx,
    *,
    config: TrenchTrackingConfig | None = None,
) -> TrenchTrackingConfig:
    """Registration bounds shared by discovery and its later MDA tracking.

    A centered FOV can have any phase within one lattice pitch. Preserve all
    cell identity/movement defaults while allowing that wider initialization.
    """
    if len(image_shape) != 2 or any(int(value) <= 0 for value in image_shape):
        raise ValueError("Trench survey requires a two-dimensional image shape")
    if config is None:
        config = DEFAULT_TRENCH_CONFIG
    height, width = image_shape
    return replace(
        config,
        maximum_global_shift_yx=(config.pitch_px / 2 + 2, width / 2),
        match_roi_yx=(0, height, 0, width),
    )


def survey_trench_geometry(
    image: np.ndarray, *, config: TrenchTrackingConfig | None = None,
) -> RegisteredTrenchGeometry:
    """Allow every lattice phase during discovery, without changing defaults."""
    return registered_trench_geometry(image, survey_trench_config(image.shape, config=config))


def _vertices(geometry, index, shape, config):
    if isinstance(geometry.pose, TrenchPose) and shape == config.reference_image_shape_yx:
        reference = reference_lattice_vertices(config)
        if index < len(reference):
            return geometry.pose.apply(reference[index], shape)
    return None


def _anchor(geometry, index, shape, config):
    vertices = _vertices(geometry, index, shape, config)
    if vertices is not None:
        # The fixed flat-tip midpoint stays invariant even when the raster
        # mask is clipped at an image boundary.
        return (vertices[0] + vertices[5]) / 2.0
    return np.argwhere(geometry.trench_masks[index]).mean(axis=0)


def _visible(geometry, index, shape, config):
    vertices = _vertices(geometry, index, shape, config)
    if vertices is None:
        coordinates = np.argwhere(geometry.trench_masks[index])
        if not len(coordinates):
            return False
        vertices = np.vstack((coordinates.min(axis=0), coordinates.max(axis=0)))
    # A clipped trench cannot establish which cell is truly leftmost.
    return bool(np.all(vertices >= 1) and np.all(vertices < np.asarray(shape) - 1))


def _cells(image, geometry, index, segmenter, settings, config=DEFAULT_TRENCH_CONFIG):
    from .bud_masks import native_label_centers

    allowed = np.asarray(geometry.safe_masks[index], dtype=bool)
    if segmenter is None:
        from .bud_masks import segment_bud_selection

        raw = segment_bud_selection(image, geometry, trench_indices=(index,), config=config)
        geometry = geometry_with_bud_outlines(geometry, raw, (index,))
        allowed = geometry.safe_masks[index]
    else:
        raw = np.asarray(segmenter(image, allowed))
    if raw.shape != image.shape or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("Trench segmenter must return integer labels at BF resolution")
    raw = filter_trench_selection_labels(
        raw, geometry, image.shape,
        minimum_tip_distance_px=settings.minimum_tip_distance_px,
        minimum_circularity=settings.minimum_circularity,
        config=config,
    )
    labels, candidates = cell_mask_candidates(raw, allowed, image.shape)
    kept = []
    for cell in candidates:
        pixel = tuple(np.rint(cell.center_yx).astype(int))
        if config.minimum_cell_area_px <= cell.area_px <= config.maximum_cell_area_px and allowed[pixel]:
            kept.append(cell)
        else:
            labels[cell.mask] = 0
    # Clipping a single Cellpose label can disconnect it. Such fragments must
    # never turn one detected object into the required two-cell occupancy.
    by_source = {}
    for cell in sorted(kept, key=lambda candidate: -candidate.area_px):
        if cell.source_label not in by_source:
            by_source[cell.source_label] = cell
        else:
            labels[cell.mask] = 0
    kept = list(by_source.values())
    return _TrenchCells(
        index, labels, kept, _anchor(geometry, index, image.shape, config), native_label_centers(labels),
    )


def _stage_anchor(stage_xy, anchor_yx, center, pixel_to_stage):
    correction = _coordinate(pixel_to_stage((anchor_yx - center)[::-1]), "calibration output")
    return stage_xy - correction


def _duplicate_tolerance(pixel_to_stage, pitch_px):
    # A quarter of a trench pitch, expressed in stage coordinates, is small
    # enough to distinguish neighboring trenches but tolerates registration noise.
    zero = _coordinate(pixel_to_stage(np.zeros(2)), "calibration output")
    jacobian = np.column_stack([
        _coordinate(pixel_to_stage(offset), "calibration output") - zero
        for offset in (np.array((1., 0.)), np.array((0., 1.)))
    ])
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    if singular_values[-1] <= 1e-8 or singular_values[0] / singular_values[-1] > 1e6:
        raise ValueError("Pixel-to-stage calibration must have two independent usable axes")
    vector = _coordinate(pixel_to_stage(np.array((0., pitch_px))),
                         "calibration output") - zero
    tolerance = float(np.linalg.norm(vector)) * 0.25
    if not np.isfinite(tolerance) or tolerance <= 1e-8:
        raise ValueError("Pixel-to-stage calibration has no usable trench-axis scale")
    return tolerance


def _match_trench(old_geometry, old_cells, geometry, shift_yx):
    expected = ndi.shift(old_geometry.trench_masks[old_cells.index].astype(np.uint8),
                         shift_yx, order=0, mode="constant", cval=0, prefilter=False).astype(bool)
    scored = []
    for index, mask in enumerate(geometry.trench_masks):
        union = np.count_nonzero(expected | mask)
        score = np.count_nonzero(expected & mask) / union if union else 0.0
        scored.append((score, index))
    scored.sort(reverse=True)
    if not scored or scored[0][0] < 0.3:
        return None
    if len(scored) > 1 and scored[0][0] - scored[1][0] < 0.1:
        return None
    return scored[0][1]


def _warp_anchor_mask(mask, old_geometry, old_cells, geometry, cells, observed_shift):
    shape = mask.shape
    if isinstance(old_geometry.pose, TrenchPose) and isinstance(geometry.pose, TrenchPose):
        transported = geometry.pose.apply(old_geometry.pose.inverse(old_cells.anchor_yx, shape), shape)
        residual = cells.anchor_yx - transported
        return warp_cell_mask(mask, old_geometry.pose, geometry.pose, residual, shape)
    return ndi.shift(mask.astype(np.uint8), observed_shift, order=0,
                     mode="constant", cval=0, prefilter=False).astype(bool)


def _center_candidate(core, settings, tile_xy, image, geometry, cells,
                      origin_z, pixel_to_stage, segmenter, geometry_detector,
                      cancel_check, report, already_surveyed, field_number, skipped_image_dir, *, config):
    center = np.asarray(settings.center_yx, dtype=float)
    previous_cell = cells.leftmost
    stage_xy = tile_xy.copy()
    survey_trench_index = cells.index

    def skip(message):
        report(message)
        if skipped_image_dir is None:
            return
        try:
            from .trench_skip_images import save_skipped_trench_images

            saved = save_skipped_trench_images(
                skipped_image_dir, field_number=field_number, trench_index=survey_trench_index,
                attempt=attempt + 1, reason=message, before=image, after=next_image,
                start_tip_yx=cells.anchor_yx, predicted_tip_yx=cells.anchor_yx + shift_yx,
                detected_tip_yx=detected_tip, tip_tolerance_px=settings.tip_motion_tolerance_px,
                requested_shift_yx=shift_yx,
            )
        except Exception as exc:
            report(f"Could not save skipped trench images in {skipped_image_dir}: {exc}")
        else:
            report(f"Skipped trench images saved to {saved}")

    for attempt in range(settings.max_corrections + 1):
        check_cancelled(cancel_check)
        next_image = None
        detected_tip = None
        shift_yx = center - cells.aims[previous_cell.label]
        correction = _coordinate(pixel_to_stage(-shift_yx[::-1]), "calibration output")
        destination = stage_xy - correction
        if (np.linalg.norm(correction) > settings.max_centering_move_um
                or np.linalg.norm(destination - tile_xy) > settings.max_centering_move_um):
            return skip("Skipped trench: required centering move exceeds the configured limit")
        next_image, actual_xy = _acquire(core, destination, settings, cancel_check)
        if np.linalg.norm(actual_xy - tile_xy) > settings.max_centering_move_um + 0.01:
            raise RuntimeError("Stage readback exceeds the configured centering bound")
        check_cancelled(cancel_check)
        next_geometry = geometry_detector(next_image)
        if not next_geometry.geometry_valid:
            return skip("Skipped trench: geometry was not recognized after centering")
        index = _match_trench(geometry, cells, next_geometry, shift_yx)
        if index is None:
            return skip("Skipped trench: same fully visible trench could not be verified")
        if not _visible(next_geometry, index, next_image.shape, config):
            detected_tip = _anchor(next_geometry, index, next_image.shape, config)
            return skip("Skipped trench: same fully visible trench could not be verified")
        next_cells = _cells(next_image, next_geometry, index, segmenter, settings, config)
        detected_tip = next_cells.anchor_yx
        count = len(next_cells.candidates)
        if count < settings.min_cells:
            return skip(f"Skipped trench: {count} valid cell(s) remained "
                        f"after centering; minimum={settings.min_cells}")
        if settings.exceeds_cell_maximum(count):
            return skip(f"Skipped trench: {count} valid cells after centering; "
                        f"maximum={settings.max_cells}")
        observed_shift = next_cells.anchor_yx - cells.anchor_yx
        tip_error_px = np.linalg.norm(observed_shift - shift_yx)
        if tip_error_px > settings.tip_motion_tolerance_px:
            return skip(
                f"Skipped trench: observed movement disagrees with the centering prediction "
                f"(tip error={tip_error_px:.2f} px, limit={settings.tip_motion_tolerance_px:g} px, "
                f"predicted YX=({shift_yx[0]:.1f}, {shift_yx[1]:.1f}) px, "
                f"observed YX=({observed_shift[0]:.1f}, {observed_shift[1]:.1f}) px)"
            )
        prior = _warp_anchor_mask(previous_cell.mask, geometry, cells,
                                  next_geometry, next_cells, observed_shift)
        matched, reason = select_cell_mask(
            prior, next_cells.candidates,
            minimum_area_px=MINIMUM_TRACKED_AREA_RATIO * previous_cell.area_px,
        )
        if matched is None:
            return skip(f"Skipped trench: original leftmost cell could not be verified ({reason})")
        if matched.label != next_cells.leftmost.label:
            return skip("Skipped trench: a different cell is now leftmost")
        merged = False
        for other in cells.candidates:
            if other.label == previous_cell.label:
                continue
            other_mask = _warp_anchor_mask(other.mask, geometry, cells,
                                          next_geometry, next_cells, observed_shift)
            if np.count_nonzero(other_mask):
                coverage = np.count_nonzero(matched.mask & other_mask) / np.count_nonzero(other_mask)
                if coverage >= 0.5:
                    merged = True
                    break
        if merged:
            return skip("Skipped trench: leftmost cell mask merged with another previously detected cell")
        matched_aim = next_cells.aims[matched.label]
        error = float(np.linalg.norm(matched_aim - center))
        report(f"Center verification {attempt + 1}: error={error:.2f} px, cells={len(next_cells.candidates)}")
        if error <= min(settings.centering_tolerance_px, settings.radius_px):
            from .automatic import (
                _circle_selection_mask, _trench_background_point,
            )
            circle = _circle_selection_mask(next_image.shape, tuple(center), settings.radius_px)
            others = [cell for cell in next_cells.candidates if cell.label != matched.label
                      and np.linalg.norm(next_cells.aims[cell.label] - center) <= settings.radius_px]
            others.sort(key=lambda cell: np.linalg.norm(next_cells.aims[cell.label] - center))
            selected = [matched] + others[:settings.max_cells_per_fov - 1]
            background = None
            if settings.include_background:
                trench_union = np.logical_or.reduce(next_geometry.trench_masks)
                try:
                    background, fallback_reason = _trench_background_point(
                        next_image, next_geometry,
                        next_cells.labels, trench_union, circle,
                        threshold=settings.background_clearance_px, center=tuple(center),
                        config=survey_trench_config(next_image.shape, config=config))
                except ValueError as error:
                    return skip(f"Skipped trench: {error}")
                if fallback_reason is not None:
                    report(f"Background fallback at Y={background[0]:.1f}, X={background[1]:.1f} "
                           f"(250 px left of circle center); {fallback_reason}; keeping trench")
                elif not circle[tuple(background.astype(int))]:
                    report("Background placed outside the left outer device wall and selection circle")
            anchor_stage_xy = _stage_anchor(actual_xy, detected_tip, center, pixel_to_stage)
            if already_surveyed(anchor_stage_xy):
                return skip("Skipped duplicate physical trench after centering verification")
            return TrenchFOV(
                (float(actual_xy[0]), float(actual_xy[1]), origin_z),
                next_image.copy(), next_cells.labels.copy(),
                np.stack([next_cells.aims[cell.label] for cell in selected]), background,
                matched_aim.copy(),
                anchor_stage_xy,
                index, float(next_geometry.geometry_score), error,
            )
        if attempt == settings.max_corrections:
            return skip("Skipped trench: centering tolerance was not reached within the correction limit")
        image, geometry, cells, previous_cell = next_image, next_geometry, next_cells, matched
        stage_xy = actual_xy


def run_trench_survey(
    core: Any, settings: TrenchSurveySettings, *,
    pixel_to_stage: Callable[[np.ndarray], np.ndarray],
    progress: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    segmenter: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    geometry_detector: Callable[[np.ndarray], RegisteredTrenchGeometry] | None = None,
    skipped_image_dir: str | Path | None = None,
    trench_tracking_config: TrenchTrackingConfig | None = None,
) -> TrenchSurveyResult:
    """Create verified trench FOVs using the current focused BF plane.

    ``pixel_to_stage`` maps XY pixel offsets to stage corrections, which are
    *subtracted* from stage XY, matching the existing click-to-center tool.
    Survey ranges bound tile centers. Each centering excursion is additionally
    bounded by ``max_centering_move_um`` from its survey tile. Only verified
    fields survive cancellation. The original stage XY is restored on exit.
    If supplied, skipped_image_dir receives the available BF frames and tip
    measurements for each rejected centering attempt.
    The trench configuration sets the lattice used for detection and centering.
    """
    _ensure_idle(core)
    center = np.asarray(settings.center_yx, dtype=float)
    offsets = _survey_offsets(settings)
    config = trench_tracking_config if trench_tracking_config is not None else DEFAULT_TRENCH_CONFIG
    tolerance_um = _duplicate_tolerance(pixel_to_stage, config.pitch_px)
    if geometry_detector is None:
        geometry_detector = partial(survey_trench_geometry, config=config)
    with _hardware_gate(core):
        _ensure_idle(core)
        origin_xy = _coordinate(core.getXYPosition(), "stage position")
        get_z = getattr(core, "getPosition", None)
        if not callable(get_z):
            raise ValueError("Trench survey requires a readable current focus position")
        origin_z = float(get_z())
        if not np.isfinite(origin_z):
            raise ValueError("Current focus position is not finite")
    origin = (float(origin_xy[0]), float(origin_xy[1]), origin_z)
    fovs: list[TrenchFOV] = []
    anchors: list[np.ndarray] = []
    messages: list[str] = []
    surveyed = 0
    stopped = False
    moved = False

    def already_surveyed(anchor_xy):
        return any(np.linalg.norm(anchor_xy - old) < tolerance_um for old in anchors)

    def report(message):
        messages.append(message)
        print(f"[trench FOV survey] {message}")
        if progress is not None:
            progress(surveyed, len(offsets), f"{len(fovs)}/{settings.max_fovs} FOVs: {message}")

    try:
        for offset in offsets:
            check_cancelled(cancel_check)
            moved = True
            image, tile_xy = _acquire(core, origin_xy + offset, settings, cancel_check)
            surveyed += 1
            check_cancelled(cancel_check)
            geometry = geometry_detector(image)
            if not geometry.geometry_valid:
                report(f"Survey field {surveyed}: trench geometry not recognized")
                continue
            report(f"Survey field {surveyed}: geometry={geometry.geometry_score:.3f}")
            for index in range(len(geometry.safe_masks)):
                check_cancelled(cancel_check)
                if not _visible(geometry, index, image.shape, config):
                    continue
                physical_anchor = _stage_anchor(
                    tile_xy, _anchor(geometry, index, image.shape, config), center, pixel_to_stage)
                if already_surveyed(physical_anchor):
                    continue
                cells = _cells(image, geometry, index, segmenter, settings, config)
                count = len(cells.candidates)
                if count < settings.min_cells:
                    continue
                if settings.exceeds_cell_maximum(count):
                    report(f"Skipped trench {index}: {count} valid cells before centering; "
                           f"maximum={settings.max_cells}")
                    continue
                report(f"Trench {index}: {count} cells; centering leftmost cell")
                fov = _center_candidate(
                    core, settings, tile_xy, image, geometry, cells, origin_z,
                    pixel_to_stage, segmenter, geometry_detector, cancel_check, report,
                    already_surveyed, surveyed, skipped_image_dir, config=config)
                if fov is None:
                    continue
                fovs.append(fov)
                anchors.extend((physical_anchor, fov.trench_anchor_stage_xy))
                report(f"Saved FOV {len(fovs)} at XY=({fov.stage_xyz[0]:.3f}, {fov.stage_xyz[1]:.3f}); "
                       f"center error={fov.centering_error_px:.2f} px")
                if len(fovs) >= settings.max_fovs:
                    break
            if len(fovs) >= settings.max_fovs:
                break
    except AcquisitionCancelled:
        stopped = True
        report(f"Stopped with {len(fovs)} verified FOVs")
    finally:
        # A different caller starting an MDA is never a reason to interrupt it.
        # UI coordination normally prevents this; the guard also covers scripts.
        if moved:
            try:
                with _hardware_gate(core):
                    _ensure_idle(core)
                    core.setXYPosition(float(origin_xy[0]), float(origin_xy[1]))
                    core.waitForSystem()
            except RuntimeError as error:
                report(f"Could not restore survey origin: {error}")
                raise
    return TrenchSurveyResult(tuple(fovs), origin, stopped, surveyed, tuple(messages))
