"""Conservative tracking inside the learned run-35 trench lattice.

Every trench uses one fixed closed rectangle-with-trapezoid-head primitive.
Runtime registration fits only a single rotation and translation shared by the
whole lattice.  No wall or trench is learned independently during an
experiment.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from skimage.draw import line, polygon
from skimage.feature import match_template
from skimage.filters import sobel
from skimage.morphology import (
    binary_closing,
    binary_erosion,
    disk,
    remove_small_holes,
)
from skimage.registration import phase_cross_correlation
from skimage.segmentation import watershed
from skimage.transform import probabilistic_hough_line

from .cell_identity import CellReference, cell_reference, match_cell, rank_pattern_scores
from .channel_registration import ChannelWallReference, TrenchPose
from .mask_identity import (
    MAXIMUM_AIM_STEP_PX,
    MINIMUM_TRACKED_AREA_RATIO,
    OTHER_TARGET_MERGE_COVERAGE,
    CellMaskCandidate,
    assign_cell_landings,
    cell_mask_candidates,
    label_at_point,
    reachable_cell_landings,
    select_cell_mask,
    warp_cell_mask,
)

__all__ = [
    "DEFAULT_TRENCH_CONFIG",
    "ConstrainedTrenchTracker",
    "TrenchConstraintTracker",
    "TrenchFrameContext",
    "RegisteredTrenchGeometry",
    "TrenchPose",
    "TrenchSelectionResult",
    "TrenchTarget",
    "TrenchTargetResult",
    "TrenchTrackingConfig",
    "TrenchUpdate",
    "filter_labels_to_trenches",
    "nearest_trench_index",
    "registered_trench_geometry",
    "reference_lattice_vertices",
]


@dataclass(frozen=True)
class TrenchTrackingConfig:
    """Fixed learned geometry and conservative acceptance thresholds."""

    reference_image_shape_yx: tuple[int, int] = (1024, 1344)
    canonical_patch_shape_yx: tuple[int, int] = (93, 660)
    canonical_polygon_yx: tuple[tuple[float, float], ...] = (
        (25.25, 188.5),
        (5.5, 306.0),
        (5.5, 622.0),
        (62.0, 622.0),
        (62.0, 306.0),
        (42.25, 188.5),
        (25.25, 188.5),
    )
    reference_anchor_yx: tuple[float, float] = (470.0, 500.0)
    lattice_indices: tuple[int, ...] = tuple(range(-4, 6))
    pitch_px: float = 92.5
    default_angle_deg: float = 4.215
    # An ideal closed-outline reference scores about 0.54 on good run-35
    # images; the known bad p003 geometry fails registration.
    minimum_geometry_score: float = 0.45
    maximum_step_px: float = MAXIMUM_AIM_STEP_PX
    # BF estimates cell motion. The motion-warped trusted mask establishes
    # ownership independently of whichever current label contains that feature.
    track_cell_appearance: bool = True
    wall_clearance_px: int = 4
    # The closed-end wall and its phase-contrast halo cannot contain a yeast
    # cell.  Exclude a cap extending this many flat-tip lengths inward toward
    # the trapezoid shoulder.  The learned short edge is 17 px, so the default
    # no-cell depth is 8.5 full-resolution pixels.
    tip_exclusion_depth_multiplier: float = 0.5
    minimum_cell_area_px: float = 300.0
    # Full Cellpose mother-cell outlines in run_40 exceed the old 2600 px
    # cap. Areas are measured in full-resolution pixels at every scale.
    maximum_cell_area_px: float = 4000.0
    minimum_area_ratio: float = MINIMUM_TRACKED_AREA_RATIO
    maximum_area_ratio: float = 2.50
    # Legacy overlap gate, used only with track_cell_appearance=False.
    # Appearance mode uses overlap after compensating geometry and BF motion.
    minimum_identity_overlap: float = 0.25
    minimum_template_score: float = 0.30
    maximum_cell_radius_px: int = 27
    template_radius_px: int = 18
    maximum_seed_projection_px: float = 5.0
    maximum_incremental_shift_yx: tuple[float, float] = (25.0, 35.0)
    # Center-cell selection can translate the device laterally by hundreds of
    # pixels.  The closed-end geometry and confidence gate still decide
    # whether that wider initial registration is trustworthy.
    maximum_global_shift_yx: tuple[float, float] = (25.0, 300.0)
    match_roi_yx: tuple[int, int, int, int] = (0, 1024, 480, 1180)
    # Distance beyond the learned open end in native camera pixels. This extends
    # the cell-admission region; the reference walls used for registration stay physical.
    opening_extension_px: float = 28.

    def __post_init__(self) -> None:
        vertices = np.asarray(self.canonical_polygon_yx, dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 2:
            raise ValueError("canonical_polygon_yx must have shape (N, 2)")
        if len(vertices) < 4 or not np.allclose(vertices[0], vertices[-1]):
            raise ValueError("canonical trench polygon must be explicitly closed")
        if any(value <= 0 for value in self.reference_image_shape_yx):
            raise ValueError("reference image dimensions must be positive")
        if not self.lattice_indices or not np.isfinite(self.pitch_px) or self.pitch_px <= 0:
            raise ValueError("the trench lattice must have a finite positive pitch")
        if not 0 < self.minimum_geometry_score <= 1:
            raise ValueError("minimum_geometry_score must be in (0, 1]")
        if self.maximum_step_px <= 0 or self.wall_clearance_px < 0:
            raise ValueError("step and wall-clearance limits are invalid")
        if self.tip_exclusion_depth_multiplier < 0:
            raise ValueError("tip_exclusion_depth_multiplier cannot be negative")
        if not np.isfinite(self.opening_extension_px) or self.opening_extension_px < 0:
            raise ValueError("opening_extension_px must be finite and nonnegative")
        if not 0 < self.minimum_cell_area_px <= self.maximum_cell_area_px:
            raise ValueError("cell area bounds are invalid")
        if not 0 < self.minimum_area_ratio <= self.maximum_area_ratio:
            raise ValueError("cell area-ratio bounds are invalid")
        if self.maximum_area_ratio < MINIMUM_TRACKED_AREA_RATIO:
            raise ValueError("maximum area ratio is below the 50% tracking minimum")
        if not 0 < self.minimum_identity_overlap <= 1:
            raise ValueError("minimum_identity_overlap must be in (0, 1]")

    def minimum_retained_area(self, previous_area_px: float) -> float:
        """Honor the 50% floor and any stricter configured ratio."""
        return max(MINIMUM_TRACKED_AREA_RATIO, self.minimum_area_ratio) * previous_area_px

    @property
    def aim_step_limit_px(self) -> float:
        return min(MAXIMUM_AIM_STEP_PX, self.maximum_step_px)


DEFAULT_TRENCH_CONFIG = TrenchTrackingConfig()


def _point(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (2,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain two finite YX coordinates")
    return result


@dataclass(frozen=True)
class RegisteredTrenchGeometry:
    """Current trench masks. Wall-aligned poses can measure device-relative motion."""

    trench_masks: tuple[np.ndarray, ...]
    safe_masks: tuple[np.ndarray, ...]
    geometry_valid: bool
    geometry_score: float
    pose: TrenchPose | None
    wall_aligned: bool = False

    @property
    def safe_union(self) -> np.ndarray:
        """Return the union of all cap-aware, wall-cleared trench interiors."""

        if not self.safe_masks:
            return np.zeros((0, 0), dtype=bool)
        return np.logical_or.reduce(self.safe_masks)


def geometry_with_bud_outlines(geometry, labels, indices=None):
    """Carry the measured pixels of each admitted native label into later filters."""
    if not isinstance(geometry, RegisteredTrenchGeometry) or geometry.pose is None:
        return geometry
    raw, safe = list(geometry.trench_masks), list(geometry.safe_masks)
    for i in range(len(safe)) if indices is None else indices:
        # Each ID in the segmented field identifies one registered trench's object.
        owners = np.unique(labels[safe[i]])
        owners = owners[owners != 0]
        if len(owners):
            outlines = np.isin(labels, owners)
            safe[i] = safe[i] | outlines
        raw[i] = raw[i] | safe[i]
    return replace(geometry, trench_masks=tuple(raw), safe_masks=tuple(safe))


@dataclass(frozen=True)
class TrenchFrameContext:
    """One current-frame alignment shared by segmentation and tracking.

    The selected index belongs to the learned lattice, so it follows that
    trench as the registered device moves away from the selection circle.
    """

    position: int
    time_index: int
    geometry: RegisteredTrenchGeometry
    selected_trench_index: int | None
    image_shape_yx: tuple[int, int] | None = None
    config: TrenchTrackingConfig | None = None


@dataclass(frozen=True)
class TrenchTarget:
    """One proposed live point update; ``token`` must remain stable."""

    token: Hashable
    previous_yx: tuple[float, float] | np.ndarray
    proposed_yx: tuple[float, float] | np.ndarray | None = None


@dataclass(frozen=True)
class TrenchTargetResult:
    """A camera aim and optional consecutive cell displacement in channel YX pixels."""

    token: Hashable
    point_yx: np.ndarray
    accepted: bool
    reason: str
    trench_index: int | None
    step_px: float
    area_px: float
    template_score: float
    identity_reason: str | None = None
    channel_motion_yx: tuple[float, float] | None = None


@dataclass(frozen=True)
class TrenchUpdate:
    """Corrected points and segmentation safe for downstream consumers."""

    points_yx: np.ndarray
    labels: np.ndarray
    results: tuple[TrenchTargetResult, ...]
    geometry_valid: bool
    geometry_score: float
    pose: TrenchPose | None

    @property
    def accepted(self) -> np.ndarray:
        return np.asarray([result.accepted for result in self.results], dtype=bool)

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(result.reason for result in self.results)


@dataclass(frozen=True)
class TrenchSelectionResult:
    """Cellpose labels restricted to one registered safe trench lattice."""

    filtered_labels: np.ndarray
    safe_interior_mask: np.ndarray
    geometry_valid: bool
    geometry_score: float
    pose: TrenchPose | None

    @property
    def exclusion_mask(self) -> np.ndarray:
        """Return pixels that automated cell targets must not occupy."""

        return ~np.asarray(self.safe_interior_mask, dtype=bool)


@dataclass
class _TargetState:
    trench_index: int
    canonical_point_yx: np.ndarray
    previous_template: np.ndarray
    previous_area_px: float
    canonical_cell_yx: np.ndarray


@dataclass
class _InitialAppearance:
    """First in-trench observation of a target without a verified cell mask."""

    trench_index: int
    canonical_point_yx: np.ndarray
    reference: CellReference | None


@dataclass
class _AppearanceState:
    trench_index: int
    # The image feature used for identity stays independent of mask centering.
    canonical_point_yx: np.ndarray
    reference: CellReference
    canonical_aim_yx: np.ndarray
    previous_area_px: float
    previous_mask: np.ndarray
    previous_pose: TrenchPose
    previous_time_index: int


@dataclass
class _AppearanceProposal:
    target: TrenchTarget
    result: TrenchTargetResult
    candidate: CellMaskCandidate | None
    next_state: _AppearanceState | None
    prior_mask: np.ndarray
    pattern_scores: dict[int, float] = field(default_factory=dict)


@dataclass
class _PositionState:
    pose: TrenchPose | None = None
    response: np.ndarray | None = None
    wall_reference: ChannelWallReference | None = None
    motion_time: int | None = None
    confirmed_centers: dict[Hashable, np.ndarray] = field(default_factory=dict)
    selected_trench_index: int | None = None
    targets: dict[Hashable, _TargetState] = field(default_factory=dict)
    appearance_targets: dict[Hashable, _AppearanceState] = field(default_factory=dict)
    initial_appearances: dict[Hashable, _InitialAppearance] = field(default_factory=dict)
    # A tentative outline supplies the last assigned area, while the BF
    # reference and ownership footprint still come from a verified outline.
    tentative_areas: dict[Hashable, float] = field(default_factory=dict)


def _canonical_to_raw_patch(
    points_yx: np.ndarray,
    patch_shape_yx: tuple[int, int],
    angle_deg: float,
) -> np.ndarray:
    center_y = (patch_shape_yx[0] - 1) / 2.0
    center_x = (patch_shape_yx[1] - 1) / 2.0
    points = np.asarray(points_yx, dtype=float)
    delta_y, delta_x = points[:, 0] - center_y, points[:, 1] - center_x
    angle = np.deg2rad(angle_deg)
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    return np.column_stack(
        (
            center_y + cosine * delta_y + sine * delta_x,
            center_x - sine * delta_y + cosine * delta_x,
        )
    )


@lru_cache(maxsize=None)
def reference_lattice_vertices(
    config: TrenchTrackingConfig = DEFAULT_TRENCH_CONFIG,
) -> np.ndarray:
    """Return the ten exact run-35 reference polygons in full-image YX."""

    raw_patch = _canonical_to_raw_patch(
        np.asarray(config.canonical_polygon_yx, dtype=float),
        config.canonical_patch_shape_yx,
        config.default_angle_deg,
    )
    origin = np.asarray(
        (
            config.reference_anchor_yx[0] - config.canonical_patch_shape_yx[0] // 2,
            config.reference_anchor_yx[1],
        )
    )
    base = raw_patch + origin
    angle = np.deg2rad(config.default_angle_deg)
    repeat = np.asarray(
        (config.pitch_px * np.cos(angle), -config.pitch_px * np.sin(angle))
    )
    vertices = np.stack(
        [base + float(index) * repeat for index in config.lattice_indices]
    )
    vertices.setflags(write=False)
    return vertices


@lru_cache(maxsize=None)
def _reference_response(config: TrenchTrackingConfig) -> np.ndarray:
    response = np.zeros(config.reference_image_shape_yx, dtype=np.float32)
    for vertices in reference_lattice_vertices(config):
        for start, stop in zip(vertices[:-1], vertices[1:], strict=True):
            rows, columns = line(
                *np.rint(start).astype(int), *np.rint(stop).astype(int)
            )
            valid = (
                (rows >= 0)
                & (rows < response.shape[0])
                & (columns >= 0)
                & (columns < response.shape[1])
            )
            response[rows[valid], columns[valid]] = 1.0
    response = ndi.gaussian_filter(response, sigma=1.4)
    response /= float(np.max(response))
    response.setflags(write=False)
    return response


def _wall_response(image: np.ndarray) -> np.ndarray:
    work = np.asarray(image, dtype=np.float32)
    smooth = ndi.gaussian_filter(work, sigma=(1.2, 1.8))
    vertical = np.abs(ndi.sobel(smooth, axis=0))
    horizontal = np.abs(ndi.sobel(smooth, axis=1))
    scale = float(np.percentile(vertical, 99.5))
    if not np.isfinite(scale) or scale <= 0:
        return np.zeros(work.shape, dtype=np.float32)
    strength = np.clip(vertical / scale, 0.0, 1.0)
    orientation = vertical / (vertical + horizontal + np.finfo(np.float32).eps)
    return np.asarray(strength * orientation**2, dtype=np.float32)


def _angle(response: np.ndarray) -> float:
    lines = probabilistic_hough_line(
        response > 0.18,
        threshold=12,
        line_length=80,
        line_gap=12,
        rng=0,
    )
    values, weights = [], []
    for (x0, y0), (x1, y1) in lines:
        dx, dy = float(x1 - x0), float(y1 - y0)
        if dx == 0:
            continue
        value = float(np.degrees(np.arctan2(dy, dx)))
        value = value - 180 if value > 90 else value + 180 if value < -90 else value
        length = float(np.hypot(dx, dy))
        if abs(value) <= 12 and length >= 80:
            values.append(value)
            weights.append(length)
    if not values:
        raise RuntimeError("No sufficiently long trench-wall lines were detected")
    order = np.argsort(values)
    ordered = np.asarray(values)[order]
    cumulative = np.cumsum(np.asarray(weights)[order])
    return float(ordered[np.searchsorted(cumulative, cumulative[-1] / 2)])


def _roi(array: np.ndarray, config: TrenchTrackingConfig) -> np.ndarray:
    y0, y1, x0, x1 = config.match_roi_yx
    return array[y0:y1, x0:x1]


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    left, right = np.asarray(left).ravel(), np.asarray(right).ravel()
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return 0.0 if denominator == 0 else float(np.dot(left, right) / denominator)


def _global_pose(response: np.ndarray, config: TrenchTrackingConfig) -> TrenchPose:
    reference = _reference_response(config)
    initial = float(np.clip(_angle(reference) - _angle(response), -8.0, 8.0))
    best: tuple[float, np.ndarray, float] | None = None
    for angle in np.linspace(initial - 1.25, initial + 1.25, 11):
        if abs(angle) > 8:
            continue
        rotated = ndi.rotate(reference, angle, reshape=False, order=1, mode="constant")
        shift, _, _ = phase_cross_correlation(
            _roi(response, config),
            _roi(rotated, config),
            upsample_factor=2,
            normalization=None,
        )
        shift = np.asarray(shift, dtype=float)
        shift[0] -= np.round(shift[0] / config.pitch_px) * config.pitch_px
        if np.any(np.abs(shift) > config.maximum_global_shift_yx):
            continue
        aligned = ndi.shift(rotated, shift, order=1, mode="constant")
        score = _cosine(_roi(response, config), _roi(aligned, config))
        if best is None or score > best[0]:
            best = score, shift, float(angle)
    if best is None:
        raise RuntimeError("Rigid trench-template registration failed")
    score, shift, angle = best
    return TrenchPose(angle, (float(shift[0]), float(shift[1])), float(score))


def _incremental_pose(
    response: np.ndarray,
    previous_response: np.ndarray,
    previous_pose: TrenchPose,
    config: TrenchTrackingConfig,
) -> TrenchPose | None:
    return _relative_pose(
        response, previous_response, previous_pose, config, (0.0, -0.25, 0.25),
    )


def _relative_pose(
    response: np.ndarray,
    previous_response: np.ndarray,
    previous_pose: TrenchPose,
    config: TrenchTrackingConfig,
    angle_offsets: Sequence[float],
) -> TrenchPose | None:
    """Update around the last pose without renumbering the periodic lattice."""
    best = None
    reference = _reference_response(config)
    for angle_delta in angle_offsets:
        angle = previous_pose.angle_deg + float(angle_delta)
        if abs(angle) > 8.0:
            continue
        rotated_previous = (
            previous_response if angle_delta == 0 else ndi.rotate(
                previous_response, angle_delta, reshape=False, order=1,
                mode="constant",
            )
        )
        delta, _, _ = phase_cross_correlation(
            _roi(response, config), _roi(rotated_previous, config),
            upsample_factor=2, normalization=None,
        )
        delta = np.asarray(delta, dtype=float)
        # The closest periodic solution is safe only within the incremental
        # bound. The accumulated transform is never folded back to one pitch.
        delta[0] -= np.round(delta[0] / config.pitch_px) * config.pitch_px
        if np.any(np.abs(delta) > config.maximum_incremental_shift_yx):
            continue
        radians = np.deg2rad(angle_delta)
        cosine, sine = np.cos(radians), np.sin(radians)
        prior_y, prior_x = previous_pose.shift_yx
        shift = np.asarray((
            cosine * prior_y - sine * prior_x,
            sine * prior_y + cosine * prior_x,
        )) + delta
        rotated = ndi.rotate(reference, angle, reshape=False, order=1, mode="constant")
        aligned = ndi.shift(rotated, shift, order=1, mode="constant")
        score = _cosine(_roi(response, config), _roi(aligned, config))
        if score < config.minimum_geometry_score:
            continue
        if best is None or score > best.score + 0.001:
            best = TrenchPose(angle, (float(shift[0]), float(shift[1])), score)
    return best


def _recover_pose(
    response: np.ndarray,
    previous_pose: TrenchPose,
    config: TrenchTrackingConfig,
) -> TrenchPose | None:
    """Relocalize against the template near the last trusted lattice pose."""
    reference = ndi.rotate(
        _reference_response(config), previous_pose.angle_deg,
        reshape=False, order=1, mode="constant",
    )
    reference = ndi.shift(reference, previous_pose.shift_yx, order=1, mode="constant")
    return _relative_pose(
        response, reference, previous_pose, config,
        (0.0, -0.25, 0.25, -0.5, 0.5, -0.75, 0.75, -1.0, 1.0),
    )


def _polygon_mask(shape: tuple[int, int], vertices_yx: np.ndarray) -> np.ndarray:
    result = np.zeros(shape, dtype=bool)
    rows, columns = polygon(vertices_yx[:-1, 0], vertices_yx[:-1, 1], shape=shape)
    result[rows, columns] = True
    return result


def safe_trench_interior(shape, vertices, config, opening_extension_px):
    """Rasterize one trunk or outlet corridor using the learned sidewalls and tip."""
    tip = (vertices[0] + vertices[5]) / 2.
    inward = (vertices[1] + vertices[4]) / 2. - tip
    axis_length = float(np.linalg.norm(inward))
    tip_length = float(np.linalg.norm(vertices[5] - vertices[0]))
    if axis_length <= 0 or tip_length <= 0:
        raise ValueError("trench tip and shoulder geometry must be non-degenerate")
    inward /= axis_length
    polygon_yx = np.asarray(vertices, dtype=float).copy()
    polygon_yx[[2, 3]] += opening_extension_px * inward
    pad = config.wall_clearance_px + 2
    lo = np.maximum(0, np.floor(polygon_yx.min(axis=0)).astype(int) - pad)
    hi = np.minimum(shape, np.ceil(polygon_yx.max(axis=0)).astype(int) + pad + 1)
    result = np.zeros(shape, dtype=bool)
    if np.any(hi <= lo):
        return result
    safe = _polygon_mask(tuple(hi-lo), polygon_yx-lo)
    if config.wall_clearance_px:
        safe = binary_erosion(safe, footprint=disk(config.wall_clearance_px))
    rows, columns = np.ogrid[lo[0]:hi[0], lo[1]:hi[1]]
    axial_depth = (rows - tip[0]) * inward[0] + (columns - tip[1]) * inward[1]
    safe &= axial_depth >= config.tip_exclusion_depth_multiplier * tip_length
    result[lo[0]:hi[0], lo[1]:hi[1]] = safe
    return result


def _pose_trench_masks(
    pose: TrenchPose,
    config: TrenchTrackingConfig,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Return raw and cap-aware safe masks for one registered lattice pose."""

    shape = config.reference_image_shape_yx
    vertices = pose.apply(reference_lattice_vertices(config), shape)
    trench_masks: list[np.ndarray] = []
    safe_masks: list[np.ndarray] = []
    for polygon_yx in vertices:
        trench_masks.append(_polygon_mask(shape, polygon_yx))
        safe_masks.append(safe_trench_interior(shape, polygon_yx, config, config.opening_extension_px))
    return tuple(trench_masks), tuple(safe_masks)


def registered_trench_geometry(
    image: np.ndarray,
    config: TrenchTrackingConfig = DEFAULT_TRENCH_CONFIG,
    *,
    pose_override: TrenchPose | None = None,
) -> RegisteredTrenchGeometry:
    """Register the fixed lattice and return cap-aware masks for ``image``.

    Geometry failures are represented by ``geometry_valid=False`` and empty
    mask tuples.  This lets Cellpose preprocessing and downstream filtering
    share exactly the same fail-closed geometry decision.
    """

    frame = np.asarray(image)
    if frame.ndim != 2:
        raise ValueError("image must be two-dimensional")
    if frame.shape != config.reference_image_shape_yx:
        return RegisteredTrenchGeometry((), (), False, 0.0, None)

    pose = pose_override
    if pose is None:
        try:
            pose = _global_pose(_wall_response(frame), config)
        except RuntimeError:
            pose = None
    geometry_valid = bool(
        pose is not None
        and np.isfinite(pose.score)
        and pose.score >= config.minimum_geometry_score
    )
    if not geometry_valid or pose is None:
        return RegisteredTrenchGeometry(
            (),
            (),
            False,
            0.0 if pose is None else float(pose.score),
            pose,
        )

    trench_masks, safe_masks = _pose_trench_masks(pose, config)
    return RegisteredTrenchGeometry(
        trench_masks,
        safe_masks,
        True,
        float(pose.score),
        pose,
    )


def nearest_trench_index(
    trench_masks: Sequence[np.ndarray],
    center_yx: tuple[float, float] | np.ndarray,
) -> int | None:
    """Choose the containing trench, or the nearest interior across a wall.

    Use raw trench interiors so a center in the excluded tip cap still selects
    that trench. Circular radius and existing cell targets play no part.
    """

    center = _point(center_yx, "trench selection center")
    pixel = np.rint(center).astype(int)
    nearest = None
    minimum_distance = np.inf
    for index, mask in enumerate(trench_masks):
        if (
            0 <= pixel[0] < mask.shape[0]
            and 0 <= pixel[1] < mask.shape[1]
            and mask[tuple(pixel)]
        ):
            return index
        coordinates = np.argwhere(mask)
        if not len(coordinates):
            continue
        distance = float(np.min(np.sum((coordinates - center) ** 2, axis=1)))
        if distance < minimum_distance:
            nearest = index
            minimum_distance = distance
    return nearest


@lru_cache(maxsize=None)
def _reference_polygon_masks(config: TrenchTrackingConfig) -> tuple[np.ndarray, ...]:
    masks = tuple(
        _polygon_mask(config.reference_image_shape_yx, vertices)
        for vertices in reference_lattice_vertices(config)
    )
    for mask in masks:
        mask.setflags(write=False)
    return masks


def _nearest_allowed(
    point_yx: np.ndarray,
    allowed: np.ndarray,
    maximum_distance: float,
) -> tuple[np.ndarray, bool]:
    row, column = np.rint(point_yx).astype(int)
    if (
        0 <= row < allowed.shape[0]
        and 0 <= column < allowed.shape[1]
        and allowed[row, column]
    ):
        return np.asarray(point_yx, dtype=float), True
    coordinates = np.argwhere(allowed)
    if len(coordinates) == 0:
        return np.asarray(point_yx, dtype=float), False
    distances = np.linalg.norm(coordinates - point_yx, axis=1)
    nearest = int(np.argmin(distances))
    return (
        coordinates[nearest].astype(float),
        bool(distances[nearest] <= maximum_distance),
    )


def _feature(image: np.ndarray) -> np.ndarray:
    # Rejected updates must not progressively high-pass the stored template.
    work = np.array(image, dtype=np.float32, copy=True)
    work -= ndi.gaussian_filter(work, sigma=7.0)
    scale = float(np.percentile(np.abs(work), 99.0))
    return np.clip(work / scale, -1.0, 1.0) if scale > 0 else work


def _extract_template(
    image: np.ndarray,
    point_yx: np.ndarray,
    radius: int,
) -> np.ndarray | None:
    center = np.rint(point_yx).astype(int)
    y0, y1 = center[0] - radius, center[0] + radius + 1
    x0, x1 = center[1] - radius, center[1] + radius + 1
    if y0 < 0 or x0 < 0 or y1 > image.shape[0] or x1 > image.shape[1]:
        return None
    return np.asarray(image[y0:y1, x0:x1], dtype=np.float32).copy()


def _template_candidate(
    previous_template: np.ndarray,
    image: np.ndarray,
    predicted_yx: np.ndarray,
    config: TrenchTrackingConfig,
) -> tuple[np.ndarray, float, bool]:
    radius = config.template_radius_px
    limit = config.aim_step_limit_px
    search = int(np.ceil(limit))
    center = np.rint(predicted_yx).astype(int)
    y0, y1 = center[0] - radius - search, center[0] + radius + search + 1
    x0, x1 = center[1] - radius - search, center[1] + radius + search + 1
    if y0 < 0 or x0 < 0 or y1 > image.shape[0] or x1 > image.shape[1]:
        return predicted_yx.copy(), 0.0, False
    response = match_template(
        _feature(image[y0:y1, x0:x1]),
        _feature(previous_template),
        pad_input=False,
    )
    y, x = np.ogrid[:response.shape[0], :response.shape[1]]
    ranked = rank_pattern_scores(
        response, y - search + center[0] - predicted_yx[0],
        x - search + center[1] - predicted_yx[1], limit,
    )
    if not np.any(np.isfinite(ranked)):
        return predicted_yx.copy(), 0.0, False
    peak = np.unravel_index(ranked.argmax(), ranked.shape)
    score = float(response[peak])
    candidate = center.astype(float) + np.asarray(peak, dtype=float) - search
    return candidate, score, bool(score >= config.minimum_template_score)


def _cell_watershed(
    image: np.ndarray,
    seed_yx: np.ndarray,
    allowed: np.ndarray,
    config: TrenchTrackingConfig,
) -> np.ndarray:
    seed, valid_seed = _nearest_allowed(
        seed_yx, allowed, config.maximum_seed_projection_px
    )
    if not valid_seed:
        return np.zeros(image.shape, dtype=bool)
    center = np.rint(seed).astype(int)
    crop_radius = config.maximum_cell_radius_px + 6
    y0, y1 = (
        max(0, center[0] - crop_radius),
        min(image.shape[0], center[0] + crop_radius + 1),
    )
    x0, x1 = (
        max(0, center[1] - crop_radius),
        min(image.shape[1], center[1] + crop_radius + 1),
    )
    crop = np.asarray(image[y0:y1, x0:x1], dtype=np.float32)
    allowed_crop = allowed[y0:y1, x0:x1]
    yy, xx = np.indices(crop.shape)
    local_y, local_x = float(seed[0] - y0), float(seed[1] - x0)
    radius = np.hypot(yy - local_y, xx - local_x)
    valid = allowed_crop & (radius <= config.maximum_cell_radius_px)
    if not np.any(valid):
        return np.zeros(image.shape, dtype=bool)
    gradient = sobel(ndi.gaussian_filter(crop, sigma=1.2))
    scale = float(np.percentile(gradient[valid], 99.0))
    if scale > 0:
        gradient = np.clip(gradient / scale, 0.0, 1.0)
    cost = gradient + 0.35 * (radius / config.maximum_cell_radius_px) ** 3
    markers = np.zeros(crop.shape, dtype=np.uint8)
    boundary = valid & ~binary_erosion(valid, footprint=disk(2))
    markers[boundary | ((radius >= config.maximum_cell_radius_px - 2) & valid)] = 2
    # Write the seed last, so a near-wall cell is not erased by the boundary.
    markers[(radius <= 3.5) & valid] = 1
    if not np.any(markers == 1) or not np.any(markers == 2):
        return np.zeros(image.shape, dtype=bool)
    segmented = watershed(cost, markers=markers, mask=valid) == 1
    segmented = binary_closing(segmented, footprint=disk(2)) & valid
    segmented = remove_small_holes(segmented, area_threshold=64) & valid
    components, count = ndi.label(segmented)
    if count == 0:
        return np.zeros(image.shape, dtype=bool)
    row = int(np.clip(round(local_y), 0, components.shape[0] - 1))
    column = int(np.clip(round(local_x), 0, components.shape[1] - 1))
    component = int(components[row, column])
    if component == 0:
        return np.zeros(image.shape, dtype=bool)
    result = np.zeros(image.shape, dtype=bool)
    result[y0:y1, x0:x1] = components == component
    return result


def _sample_mask(mask: np.ndarray, output_shape: tuple[int, int]) -> np.ndarray:
    if mask.shape == output_shape:
        return np.asarray(mask, dtype=bool).copy()
    rows = np.floor(
        (np.arange(output_shape[0]) + 0.5) * mask.shape[0] / output_shape[0]
    ).astype(int)
    columns = np.floor(
        (np.arange(output_shape[1]) + 0.5) * mask.shape[1] / output_shape[1]
    ).astype(int)
    rows = np.clip(rows, 0, mask.shape[0] - 1)
    columns = np.clip(columns, 0, mask.shape[1] - 1)
    return np.asarray(mask[np.ix_(rows, columns)], dtype=bool)


def _point_in_mask(point: np.ndarray, mask: np.ndarray) -> bool:
    pixel = np.floor(point).astype(int)
    return bool(
        np.all(pixel >= 0)
        and np.all(pixel < mask.shape)
        and mask[tuple(pixel)]
    )


def _proposed_component(
    labels: np.ndarray,
    point: np.ndarray,
    allowed: np.ndarray,
) -> np.ndarray:
    """Resolve a proposal to one connected cell, without snapping to a neighbor.

    Label IDs may change at every frame. Coordinate conversion follows the
    upstream tracker's floor convention, including non-integer image scaling.
    Split components after clipping to the safe trench so an attached wall or
    disconnected island cannot connect the target to another cell.
    """

    pixel = np.floor(point * np.asarray(labels.shape) / allowed.shape).astype(int)
    empty = np.zeros(allowed.shape, dtype=bool)
    if np.any(pixel < 0) or np.any(pixel >= labels.shape):
        return empty
    value = int(labels[tuple(pixel)])
    if value == 0:
        return empty
    # Full-resolution pixels belong to their floor-indexed segmentation pixel.
    ys = np.floor(
        np.arange(allowed.shape[0]) * labels.shape[0] / allowed.shape[0]
    ).astype(int)
    xs = np.floor(
        np.arange(allowed.shape[1]) * labels.shape[1] / allowed.shape[1]
    ).astype(int)
    foreground = (labels[np.ix_(ys, xs)] == value) & allowed
    components, _ = ndi.label(foreground)
    if not _point_in_mask(point, foreground):
        return empty
    component = components[tuple(np.floor(point).astype(int))]
    return components == component


def _safe_labels(
    image_shape: tuple[int, int],
    safe_union: np.ndarray,
    accepted_masks: Sequence[np.ndarray],
    current_labels: np.ndarray | None,
    config: TrenchTrackingConfig,
) -> np.ndarray:
    base = None if current_labels is None else np.asarray(current_labels)
    if base is not None:
        if base.ndim != 2 or not np.issubdtype(base.dtype, np.integer):
            raise ValueError("current_labels must be a two-dimensional integer mask")
        if np.any(base < 0):
            raise ValueError("current_labels cannot contain negative values")
    output_shape = image_shape if base is None else base.shape
    labels = np.zeros(output_shape, dtype=np.uint32)
    next_label = 1
    for mask in accepted_masks:
        sampled = _sample_mask(mask, output_shape) & (labels == 0)
        if np.any(sampled):
            labels[sampled] = next_label
            next_label += 1
    if base is None:
        return labels

    allowed = _sample_mask(safe_union, output_shape)
    represented_base_labels = {
        int(value) for value in np.unique(base[labels != 0]) if value != 0
    }
    area_factor = (image_shape[0] / output_shape[0]) * (
        image_shape[1] / output_shape[1]
    )
    for raw_label in np.unique(base):
        if raw_label == 0 or int(raw_label) in represented_base_labels:
            continue
        components, count = ndi.label((base == raw_label) & allowed & (labels == 0))
        for index in range(1, count + 1):
            component = components == index
            area = float(np.count_nonzero(component) * area_factor)
            if config.minimum_cell_area_px <= area <= config.maximum_cell_area_px:
                labels[component] = next_label
                next_label += 1
    return labels


def filter_labels_to_trenches(
    image: np.ndarray,
    label_mask: np.ndarray,
    config: TrenchTrackingConfig = DEFAULT_TRENCH_CONFIG,
    *,
    pose_override: TrenchPose | None = None,
    geometry: RegisteredTrenchGeometry | None = None,
) -> TrenchSelectionResult:
    """Keep only cell-sized label components inside safe learned trenches.

    A single rotation and translation registers the complete fixed run-35
    lattice.  Every Cellpose label is intersected with the union of the
    registered trapezoids eroded by ``wall_clearance_px`` and with the learned
    closed-tip no-cell cap removed.  Connected components are then relabeled
    independently and retained only when their full-resolution area satisfies
    the configured cell bounds.

    Geometry failures are fail-closed: the returned label image and safe mask
    are empty, so no automated cell target can be selected from that frame.
    """

    frame = np.asarray(image)
    labels = np.asarray(label_mask)
    if frame.ndim != 2:
        raise ValueError("image must be two-dimensional")
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("label_mask must be a two-dimensional integer mask")
    if np.any(labels < 0):
        raise ValueError("label_mask cannot contain negative values")

    empty_labels = np.zeros(labels.shape, dtype=np.uint32)
    empty_safe = np.zeros(labels.shape, dtype=bool)
    if frame.shape != config.reference_image_shape_yx:
        return TrenchSelectionResult(
            empty_labels,
            empty_safe,
            False,
            0.0,
            None,
        )

    if geometry is None:
        geometry = registered_trench_geometry(frame, config, pose_override=pose_override)
    if not geometry.geometry_valid or geometry.pose is None:
        return TrenchSelectionResult(
            empty_labels,
            empty_safe,
            False,
            geometry.geometry_score,
            geometry.pose,
        )

    safe_union = geometry.safe_union
    filtered = _safe_labels(
        config.reference_image_shape_yx,
        safe_union,
        (),
        labels,
        config,
    )
    safe_at_label_scale = _sample_mask(safe_union, labels.shape)
    return TrenchSelectionResult(
        filtered,
        safe_at_label_scale,
        True,
        geometry.geometry_score,
        geometry.pose,
    )


class TrenchConstraintTracker:
    """Apply fixed-trench segmentation and motion gates to live targets."""

    def __init__(
        self,
        config: TrenchTrackingConfig = DEFAULT_TRENCH_CONFIG,
    ) -> None:
        self.config = config
        self._positions: dict[int, _PositionState] = {}

    def reset(self) -> None:
        """Forget pose and target state at the start of a new acquisition."""

        self._positions.clear()

    def prepare_frame(
        self,
        position: int,
        time_index: int,
        image: np.ndarray,
        *,
        trench_center_yx: tuple[float, float] | np.ndarray | None = None,
        pose_override: TrenchPose | None = None,
    ) -> TrenchFrameContext:
        """Align once, retaining the initially selected trench for this run.

        Pass the returned context to both Cellpose preprocessing and
        :meth:`update`. A failed alignment contains empty current masks;
        the last trusted pose remains available only for later recovery.
        """
        frame = np.asarray(image)
        if frame.ndim != 2:
            raise ValueError("image must be two-dimensional")
        if trench_center_yx is not None:
            _point(trench_center_yx, "trench selection center")
        state = self._positions.setdefault(int(position), _PositionState())
        if frame.shape != self.config.reference_image_shape_yx:
            geometry = RegisteredTrenchGeometry((), (), False, 0.0, None)
        else:
            state, pose, valid = self._pose(position, frame, pose_override)
            if valid and pose is not None:
                # The broad lattice fit locates the device. Each refinement
                # uses the same exterior wall templates, avoiding accumulated
                # drift along the parallel sides of the trenches.
                wall_aligned = pose_override is not None
                if pose_override is None:
                    if state.wall_reference is None:
                        state.wall_reference = ChannelWallReference.capture(
                            frame, reference_lattice_vertices(self.config), pose,
                        )
                        wall_aligned = state.wall_reference is not None
                    else:
                        refined = state.wall_reference.register(frame, pose)
                        if refined is not None:
                            pose, wall_aligned = refined, True
                            state.pose = refined
                masks, safe_masks = _pose_trench_masks(pose, self.config)
                geometry = RegisteredTrenchGeometry(
                    masks, safe_masks, True, float(pose.score), pose, wall_aligned,
                )
                if state.selected_trench_index is None and trench_center_yx is not None:
                    state.selected_trench_index = nearest_trench_index(
                        masks, trench_center_yx,
                    )
            else:
                geometry = RegisteredTrenchGeometry(
                    (), (), False, 0.0 if pose is None else float(pose.score), pose,
                )
        return TrenchFrameContext(
            int(position), int(time_index), geometry, state.selected_trench_index,
            tuple(frame.shape), self.config,
        )

    def _pose(
        self,
        position: int,
        image: np.ndarray,
        override: TrenchPose | None,
    ) -> tuple[_PositionState, TrenchPose | None, bool]:
        state = self._positions.setdefault(int(position), _PositionState())
        response = _wall_response(image)
        pose = override
        if pose is None and state.pose is not None and state.response is not None:
            pose = _incremental_pose(response, state.response, state.pose, self.config)
        if pose is None:
            if state.pose is not None:
                # A fresh absolute fit folds the repeated device to another
                # lattice row after sufficient drift. Recovery must retain
                # the original trench numbering as well as the pose history.
                pose = _recover_pose(response, state.pose, self.config)
            else:
                try:
                    pose = _global_pose(response, self.config)
                except RuntimeError:
                    pose = None
        valid = bool(
            pose is not None
            and np.isfinite(pose.score)
            and pose.score >= self.config.minimum_geometry_score
        )
        if valid:
            state.pose = pose
            state.response = response
        return state, pose, valid

    @staticmethod
    def _held_result(
        target: TrenchTarget,
        point: np.ndarray,
        reason: str,
        trench_index: int | None,
        template_score: float = 0.0,
    ) -> TrenchTargetResult:
        # A rejected update must not move the microscope target, including
        # when the proposed wall-registration correction is itself uncertain.
        del point
        return TrenchTargetResult(
            token=target.token,
            point_yx=np.asarray(target.previous_yx, dtype=float).copy(),
            accepted=False,
            reason=reason,
            trench_index=trench_index,
            step_px=0.0,
            area_px=0.0,
            template_score=template_score,
        )

    def _appearance_proposal(
        self, target, target_state, initial, previous, frame, allowed, trench_index,
        pose, candidate_labels, candidates, time_index, reserved_labels, last_area,
    ) -> _AppearanceProposal:
        """Propose ownership and exact COM without changing trusted history."""
        prior = np.zeros(candidate_labels.shape, dtype=bool)
        pattern_scores = {}
        score = 1.0
        radius = self.config.aim_step_limit_px
        minimum_area = self.config.minimum_retained_area(last_area) if last_area is not None else 0.0

        def held(reason, candidate=None):
            return _AppearanceProposal(
                target, self._held_result(
                    target, previous, reason, trench_index, score,
                ), candidate, None, prior, pattern_scores,
            )

        if target_state is None:
            seed = previous.copy()
            predicted_aim = previous.copy()
            if initial is not None:
                if initial.reference is None:
                    return held("missing_initial_reference")
                predicted_aim = pose.apply(initial.canonical_point_yx, frame.shape)
                match = match_cell(
                    initial.reference, frame, predicted_aim, radius,
                )
                score = match.score
                pattern_scores = match.scores_by_cell(
                    candidate_labels, frame.shape, match.point_yx, previous, radius,
                )
                if not match.accepted:
                    return held("cell_appearance")
                seed = match.point_yx
            initial_label = label_at_point(candidate_labels, seed, frame.shape)
            candidate = next(
                (item for item in candidates if item.label == initial_label), None,
            )
            if candidate is None:
                return held("missing_initial_mask")
            if candidate.label in reserved_labels:
                return held("raman_marked_cell")
            if candidate.area_px < minimum_area:
                return held("cell_area_below_minimum")
        else:
            predicted = pose.apply(target_state.canonical_point_yx, frame.shape)
            predicted_aim = pose.apply(target_state.canonical_aim_yx, frame.shape)
            match = match_cell(
                target_state.reference, frame, predicted,
                radius,
            )
            score = match.score
            seed = match.point_yx
            pattern_scores = match.scores_by_cell(
                candidate_labels, frame.shape, predicted_aim + (seed - predicted), previous, radius,
            )
            # A failed BF match still supplies a geometry-only footprint for
            # checking whether another target would claim this cell.
            residual = seed - predicted if match.accepted else np.zeros(2)
            prior = warp_cell_mask(
                target_state.previous_mask, target_state.previous_pose, pose,
                residual, frame.shape, candidate_labels.shape,
            )
            if not match.accepted:
                return held("cell_appearance")
            candidate, reason = select_cell_mask(
                prior, candidates, minimum_area_px=minimum_area, reserved_labels=reserved_labels,
            )
            if candidate is None:
                return held(reason)

        center = candidate.center_yx
        step = float(np.linalg.norm(center - predicted_aim))
        area = candidate.area_px
        ratio = area / last_area if last_area is not None else 1.0
        gates = {
            "maximum_step": step <= radius,
            "camera_step": np.linalg.norm(center - previous) <= radius,
            "feature_in_trench": _point_in_mask(seed, allowed),
            "centroid_in_cell": (
                label_at_point(candidate_labels, center, frame.shape) == candidate.label
            ),
            "same_trench_interior": _point_in_mask(center, allowed),
            "cell_area": self.config.minimum_cell_area_px <= area
            <= self.config.maximum_cell_area_px,
            "area_continuity": ratio <= self.config.maximum_area_ratio,
        }
        failed = [name for name, passed in gates.items() if not passed]
        reference = cell_reference(frame, seed, radius)
        if reference is None:
            failed.append("template_bounds")
        if failed:
            return held("+".join(failed), candidate)
        next_state = _AppearanceState(
            trench_index, pose.inverse(seed, frame.shape), reference,
            pose.inverse(center, frame.shape), area, candidate.mask.copy(), pose,
            int(time_index),
        )
        return _AppearanceProposal(
            target, TrenchTargetResult(
                target.token, center, True, "accepted", trench_index, step, area, score,
            ), candidate, next_state, prior, pattern_scores,
        )

    def _land_uncertain_targets(
        self, results, previous_points, parked_marks, labels, candidates, safe_masks,
        last_areas, proposals, selected_trench, restrict_to_selected,
    ):
        """Assign free outlines together after verifying as many identities as possible."""
        pending = [
            i for i, result in enumerate(results)
            if not result.accepted and result.trench_index is not None
            and (not restrict_to_selected or result.trench_index == selected_trench)
        ]
        # Make equal-cost ties reproducible when a user reorders point rows.
        pending.sort(key=lambda i: (*previous_points[i], str(results[i].token)))
        if not pending or not candidates:
            return {}
        shape = safe_masks[0].shape
        claimed = {
            label_at_point(labels, result.point_yx, shape) for result in results if result.accepted
        }
        options = []
        for index in pending:
            last_area = last_areas[index]
            lower, upper = self.config.minimum_cell_area_px, self.config.maximum_cell_area_px
            if last_area is not None:
                lower = max(lower, self.config.minimum_retained_area(last_area))
                upper = min(upper, self.config.maximum_area_ratio * last_area)
            reserved = claimed.union(label for j, label in parked_marks.items() if j != index)
            proposal = proposals[index] if proposals is not None else None
            options.append(reachable_cell_landings(
                labels, candidates, previous_points[index], safe_masks[results[index].trench_index],
                proposal.prior_mask if proposal else None, reserved, (lower, upper),
                self.config.aim_step_limit_px, proposal.pattern_scores if proposal else None,
            ))
        assigned = {}
        for row, landing in assign_cell_landings(options).items():
            i = pending[row]
            prior_result = results[i]
            results[i] = replace(
                prior_result, point_yx=landing.point_yx, accepted=True, reason="on_cell_fallback",
                step_px=float(np.linalg.norm(landing.point_yx - previous_points[i])),
                area_px=landing.cell.area_px, identity_reason=prior_result.reason,
            )
            assigned[i] = landing.cell
        return assigned

    def _appearance_updates(
        self, position_state, targets, previous_points, frame, pose, base_labels,
        trench_masks, safe_masks, safe_union, selected_trench, restrict_to_selected,
        time_index, recovery_label_ids,
    ) -> tuple[list[TrenchTargetResult], list[np.ndarray]]:
        """Resolve all active targets together before committing any mask."""
        candidate_labels, candidates = cell_mask_candidates(
            base_labels, _sample_mask(safe_union, base_labels.shape), frame.shape,
        )
        proposals = []
        last_areas = []
        first_observations = {}
        marked_labels = [label_at_point(candidate_labels, pt, frame.shape) for pt in previous_points]
        # New and manually moved marks have no established identity that could
        # independently confirm their departure. Reserve their current masks.
        fixed_marks = {j: label for j, label in enumerate(marked_labels)
                       if label and targets[j].token not in position_state.appearance_targets}
        for index, (target, previous) in enumerate(zip(targets, previous_points, strict=True)):
            state = position_state.appearance_targets.get(target.token)
            initial = position_state.initial_appearances.get(target.token)
            last_area = position_state.tentative_areas.get(
                target.token, state.previous_area_px if state is not None else None,
            )
            last_areas.append(last_area)
            reserved_labels = frozenset(label for j, label in fixed_marks.items() if j != index)
            history = state or initial
            trench_index = history.trench_index if history is not None else next(
                (index for index, mask in enumerate(trench_masks)
                 if _point_in_mask(previous, mask)), selected_trench,
            )
            reason = None
            if trench_index is None:
                reason = "outside_trench"
            elif restrict_to_selected and trench_index != selected_trench:
                reason = "outside_selected_trench"
            if reason is not None:
                proposals.append(_AppearanceProposal(
                    target, self._held_result(target, previous, reason, trench_index),
                    None, None, np.zeros(base_labels.shape, dtype=bool),
                ))
                continue
            if history is None:
                first_observations[target.token] = (trench_index, previous)
            proposals.append(self._appearance_proposal(
                target, state, initial, previous, frame, safe_masks[trench_index], trench_index,
                pose, candidate_labels, candidates, time_index, reserved_labels, last_area,
            ))

        conflicts: dict[int, set[str]] = {}
        for index, proposal in enumerate(proposals):
            candidate = proposal.candidate
            if candidate is None:
                if marked_labels[index] and any(
                    j != index and label == marked_labels[index] and not proposals[j].result.accepted
                    for j, label in enumerate(marked_labels)
                ):
                    conflicts.setdefault(index, set()).update((
                        proposal.result.reason, "duplicate_mask_ownership",
                    ))
                continue
            for other_index, other in enumerate(proposals):
                if index == other_index:
                    continue
                if other.candidate is not None and other.candidate.label == candidate.label:
                    conflicts.setdefault(index, set()).add("duplicate_mask_ownership")
                    conflicts.setdefault(other_index, set()).add("duplicate_mask_ownership")
                other_area = int(np.count_nonzero(other.prior_mask))
                if other_area and (
                    np.count_nonzero(candidate.mask & other.prior_mask) / other_area
                    >= OTHER_TARGET_MERGE_COVERAGE
                ):
                    conflicts.setdefault(index, set()).add("merged_mask_ownership")
                    conflicts.setdefault(other_index, set()).add("merged_mask_ownership")

        results = [p.result for p in proposals]
        for i, reasons in conflicts.items():
            if marked_labels[i] and marked_labels.count(marked_labels[i]) > 1:
                reasons.add("raman_marked_cell")
            results[i] = self._held_result(
                proposals[i].target, previous_points[i], "+".join(sorted(reasons)),
                results[i].trench_index, results[i].template_score,
            )
        # A previous aim only blocks another destination if its owner actually
        # stays there. Replan any collision with a held mark before committing.
        initial_results = results
        parked_marks = {}
        while True:
            results = initial_results.copy()
            for j, result in enumerate(results):
                if result.accepted and any(
                    owner != j and label == proposals[j].candidate.label
                    for owner, label in parked_marks.items()
                ):
                    results[j] = self._held_result(
                        targets[j], previous_points[j], "raman_marked_cell",
                        result.trench_index, result.template_score,
                    )
            fallback = self._land_uncertain_targets(
                results, previous_points, parked_marks, candidate_labels, candidates, safe_masks,
                last_areas, proposals, selected_trench, restrict_to_selected,
            )
            occupied = {label_at_point(candidate_labels, r.point_yx, frame.shape)
                        for r in results if r.accepted}
            collisions = {j: marked_labels[j] for j, r in enumerate(results)
                          if not r.accepted and marked_labels[j] in occupied}
            if not collisions:
                break
            parked_marks.update(collisions)
        # A mark parked during conflict resolution may itself have found a
        # destination. Fill any freed cells while preserving all final claims.
        while any(results[j].accepted for j in parked_marks):
            parked_marks = {j: marked_labels[j] for j, r in enumerate(results) if not r.accepted}
            filled = self._land_uncertain_targets(
                results, previous_points, parked_marks, candidate_labels, candidates, safe_masks,
                last_areas, proposals, selected_trench, restrict_to_selected,
            )
            fallback.update(filled)
            if not filled:
                break
        accepted_masks = []
        for index, proposal in enumerate(proposals):
            result = results[index]
            if result.accepted:
                cell = fallback.get(index, proposal.candidate)
                accepted_masks.append(cell.mask)
                if index in fallback or cell.source_label in recovery_label_ids:
                    if index not in fallback:
                        results[index] = replace(result, reason="recovery_mask")
                    position_state.tentative_areas[proposal.target.token] = result.area_px
                else:
                    position_state.appearance_targets[proposal.target.token] = proposal.next_state
                    position_state.initial_appearances.pop(proposal.target.token, None)
                    position_state.tentative_areas.pop(proposal.target.token, None)
            if (
                proposal.target.token in first_observations
                and proposal.target.token not in position_state.appearance_targets
            ):
                # Retain the initial BF anchor across misses and recovery-only
                # matches. A faint fragment must not become the identity reference.
                trench_index, point = first_observations[proposal.target.token]
                position_state.initial_appearances[proposal.target.token] = _InitialAppearance(
                    trench_index, pose.inverse(point, frame.shape),
                    cell_reference(frame, point, self.config.aim_step_limit_px),
                )
        return results, accepted_masks

    @staticmethod
    def _channel_motion(state, geometry, time_index, results, *, appearance):
        """Measure consecutive confirmed mask centers in the fixed device frame."""
        current = {}
        for i, result in enumerate(results):
            if not geometry.wall_aligned or result.reason != "accepted" or not result.accepted:
                continue
            if appearance:
                center = state.appearance_targets[result.token].canonical_aim_yx
            else:
                # The first physical aim can be the user's click off center.
                center = state.targets[result.token].canonical_cell_yx.mean(axis=0)
            current[result.token] = center
            if state.motion_time == time_index - 1 and result.token in state.confirmed_centers:
                delta = center - state.confirmed_centers[result.token]
                results[i] = replace(result, channel_motion_yx=tuple(delta))
        state.motion_time, state.confirmed_centers = time_index, current

    def update(
        self,
        position: int,
        time_index: int,
        image: np.ndarray,
        targets: Sequence[TrenchTarget],
        current_labels: np.ndarray | None = None,
        label_scale: float = 1.0,
        *,
        pose_override: TrenchPose | None = None,
        trench_center_yx: tuple[float, float] | np.ndarray | None = None,
        frame_context: TrenchFrameContext | None = None,
        recovery_label_ids: frozenset[int] = frozenset(),
    ) -> TrenchUpdate:
        """Return safe point updates and a filtered current segmentation.

        ``label_scale`` is validated for compatibility with the engine API;
        exact full-resolution area conversion uses the observed image and mask
        shapes, so non-integer rescaling remains safe.

        ``trench_center_yx`` selects one trench on the first valid frame.
        Its lattice identity persists until reset even when the device drifts
        away from the original circle center. ``frame_context`` reuses the
        exact current-frame geometry already supplied to segmentation.

        A target whose first in-trench observation has no accepted mask
        retains that observation's BF patch. Initial ownership on a later
        frame requires matching the patch at the registered target location.
        With current labels, a reciprocal BF match moves the last trusted
        mask into this frame. Overlap identifies its current Cellpose outline
        independently of the label under the BF feature. The exact outline's
        centroid becomes the aim only after ownership, trench and movement
        checks. Uncertain targets use available cells in the camera-space step
        radius. An unplaced target holds its exact previous aim. Both outcomes
        preserve the trusted mask, pose and BF history for later recovery.
        A mask from the sensitive pass may supply this frame's aim. Only a
        primary-pass mask can replace the trusted mask and brightfield reference.
        """

        frame = np.asarray(image)
        if frame.ndim != 2:
            raise ValueError("image must be two-dimensional")
        if not np.isscalar(label_scale) or float(label_scale) <= 0:
            raise ValueError("label_scale must be positive")
        if frame_context is not None:
            if pose_override is not None:
                raise ValueError("frame_context and pose_override are mutually exclusive")
            if (frame_context.position, frame_context.time_index) != (
                int(position), int(time_index),
            ):
                raise ValueError("frame_context belongs to a different position or time")
            if frame_context.image_shape_yx is not None and frame_context.image_shape_yx != frame.shape:
                raise ValueError("frame_context belongs to a different image shape")
            if frame_context.config is not None and frame_context.config != self.config:
                raise ValueError("frame_context belongs to a different trench configuration")
        target_list = list(targets)
        previous_points = [
            _point(target.previous_yx, "previous_yx") for target in target_list
        ]
        for target in target_list:
            if target.proposed_yx is not None:
                _point(target.proposed_yx, "proposed_yx")

        expected_shape = self.config.reference_image_shape_yx
        base_labels = None if current_labels is None else np.asarray(current_labels)
        if base_labels is not None and (
            base_labels.ndim != 2
            or not np.issubdtype(base_labels.dtype, np.integer)
            or np.any(base_labels < 0)
        ):
            raise ValueError(
                "current_labels must be a two-dimensional nonnegative integer mask"
            )
        output_shape = (
            frame.shape if current_labels is None else np.asarray(current_labels).shape
        )
        position_state = self._positions.setdefault(int(position), _PositionState())
        active_tokens = {target.token for target in target_list}
        for history in (position_state.initial_appearances, position_state.tentative_areas):
            for token in history.keys() - active_tokens:
                del history[token]
        if frame.shape != expected_shape:
            position_state.confirmed_centers.clear()
            results = tuple(
                self._held_result(target, point, "geometry_shape", None)
                for target, point in zip(target_list, previous_points, strict=True)
            )
            return TrenchUpdate(
                np.asarray(previous_points, dtype=float).reshape(-1, 2),
                np.zeros(output_shape, dtype=np.uint32),
                results,
                False,
                0.0,
                None,
            )

        if frame_context is None:
            frame_context = self.prepare_frame(
                position, time_index, frame,
                trench_center_yx=trench_center_yx, pose_override=pose_override,
            )
        geometry = frame_context.geometry
        pose, geometry_valid = geometry.pose, geometry.geometry_valid
        use_appearance = self.config.track_cell_appearance and base_labels is not None
        target_states = (
            position_state.appearance_targets if use_appearance
            else position_state.targets
        )
        if not geometry_valid or pose is None:
            position_state.confirmed_centers.clear()
            results = []
            for target, previous in zip(target_list, previous_points, strict=True):
                target_state = target_states.get(target.token)
                trench_index = target_state.trench_index if target_state is not None else None
                results.append(
                    self._held_result(
                        target,
                        previous,
                        "geometry_confidence",
                        trench_index,
                    )
                )
            return TrenchUpdate(
                np.asarray([result.point_yx for result in results]).reshape(-1, 2),
                np.zeros(output_shape, dtype=np.uint32),
                tuple(results),
                False,
                0.0 if pose is None else float(pose.score),
                pose,
            )

        trench_masks, safe_masks = geometry.trench_masks, geometry.safe_masks
        selected_trench = frame_context.selected_trench_index
        restrict_to_selected = trench_center_yx is not None or selected_trench is not None
        if not restrict_to_selected:
            safe_union = np.logical_or.reduce(safe_masks)
        elif selected_trench is None:
            safe_union = np.zeros(expected_shape, dtype=bool)
        else:
            safe_union = safe_masks[selected_trench]
        if use_appearance:
            results, accepted_masks = self._appearance_updates(
                position_state, target_list, previous_points, frame, pose, base_labels,
                trench_masks, safe_masks, safe_union, selected_trench,
                restrict_to_selected, time_index, recovery_label_ids,
            )
            self._channel_motion(position_state, geometry, time_index, results, appearance=True)
            labels = _safe_labels(
                expected_shape, safe_union, accepted_masks, current_labels, self.config,
            )
            return TrenchUpdate(
                np.asarray([result.point_yx for result in results], dtype=float).reshape(-1, 2),
                labels, tuple(results), True, float(pose.score), pose,
            )
        reference_masks = _reference_polygon_masks(self.config)

        results: list[TrenchTargetResult] = []
        accepted_masks: list[np.ndarray] = []
        last_areas = []
        for index, (target, previous) in enumerate(zip(target_list, previous_points, strict=True)):
            target_state = target_states.get(target.token)
            previous_area = position_state.tentative_areas.get(
                target.token, target_state.previous_area_px if target_state is not None else None,
            )
            last_areas.append(previous_area)
            if target_state is None:
                canonical = pose.inverse(previous, expected_shape)
                pixel = np.rint(canonical).astype(int)
                trench_index = next(
                    (
                        index
                        for index, mask in enumerate(reference_masks)
                        if 0 <= pixel[0] < expected_shape[0]
                        and 0 <= pixel[1] < expected_shape[1]
                        and mask[tuple(pixel)]
                    ),
                    None,
                )
                predicted = previous.copy()
            else:
                trench_index = target_state.trench_index
                predicted = np.asarray(
                    pose.apply(target_state.canonical_point_yx, expected_shape)
                )

            if trench_index is None:
                results.append(
                    self._held_result(target, previous, "outside_trench", None)
                )
                continue

            if restrict_to_selected and trench_index != selected_trench:
                results.append(
                    self._held_result(
                        target, previous, "outside_selected_trench", trench_index
                    )
                )
                continue

            allowed = safe_masks[trench_index]
            matched_cell = None
            prior_pixels = None
            visible_pixels = None
            if base_labels is not None:
                # The particle tracker already chose a cell. Refine its
                # interior, rather than starting a second unrestricted tracker.
                anchor = (
                    predicted
                    if target.proposed_yx is None
                    else np.asarray(target.proposed_yx, dtype=float)
                )
                # At initialization the user-selected cell is authoritative.
                if target_state is None:
                    anchor = previous
                matched_cell = _proposed_component(base_labels, anchor, allowed)
                if not np.any(matched_cell):
                    results.append(
                        self._held_result(
                            target, previous, "missing_proposed_cell", trench_index,
                        )
                    )
                    continue
                if target_state is not None:
                    # Compare geometry, not numeric label IDs. Keep the last
                    # accepted footprint across missed/ambiguous frames.
                    prior_pixels = np.rint(pose.apply(
                        target_state.canonical_cell_yx, expected_shape,
                    )).astype(int)
                    in_frame = np.all(
                        (prior_pixels >= 0) & (prior_pixels < expected_shape), axis=1,
                    )
                    visible_pixels = prior_pixels[in_frame]
                    overlap = np.count_nonzero(matched_cell[
                        visible_pixels[:, 0], visible_pixels[:, 1],
                    ]) / len(prior_pixels)
                    # If the old cell is still segmented at its registered
                    # location, an assignment to another cell is ambiguous.
                    prior_cell = _proposed_component(base_labels, predicted, allowed)
                    prior_radius = np.sqrt(target_state.previous_area_px / np.pi)
                    identity_conflict = (
                        overlap < self.config.minimum_identity_overlap
                        or (
                            np.any(prior_cell)
                            and (
                                not _point_in_mask(predicted, matched_cell)
                                or np.linalg.norm(anchor - predicted) > prior_radius
                            )
                        )
                    )
                    if identity_conflict:
                        results.append(
                            self._held_result(
                                target, previous, "cell_identity", trench_index,
                            )
                        )
                        continue
                seed, template_valid = anchor.copy(), True
                # No independent template search in this path.
                template_score = 0.0
            elif target_state is None:
                seed, template_valid = _nearest_allowed(
                    predicted, allowed, self.config.maximum_seed_projection_px
                )
                template_score = 1.0 if template_valid else 0.0
            else:
                seed, template_score, template_valid = _template_candidate(
                    target_state.previous_template,
                    frame,
                    predicted,
                    self.config,
                )
            if not template_valid:
                results.append(
                    self._held_result(
                        target,
                        previous,
                        "template_confidence",
                        trench_index,
                        template_score,
                    )
                )
                continue

            cell_mask = _cell_watershed(
                frame,
                seed,
                allowed if matched_cell is None else matched_cell,
                self.config,
            )
            if not np.any(cell_mask):
                results.append(
                    self._held_result(
                        target,
                        previous,
                        "empty_cell_mask",
                        trench_index,
                        template_score,
                    )
                )
                continue

            owner = cell_mask if matched_cell is None else matched_cell
            if any(
                j != index and _point_in_mask(point, owner)
                for j, point in enumerate(previous_points)
            ) or any(result.accepted and _point_in_mask(result.point_yx, owner) for result in results):
                results.append(self._held_result(
                    target, previous, "raman_marked_cell", trench_index, template_score,
                ))
                continue

            center = np.asarray(ndi.center_of_mass(cell_mask), dtype=float)
            area = float(np.count_nonzero(cell_mask))
            step = float(np.linalg.norm(center - predicted))
            row, column = np.rint(center).astype(int)
            center_inside = bool(
                0 <= row < frame.shape[0]
                and 0 <= column < frame.shape[1]
                and allowed[row, column]
            )
            clearance = (
                float(
                    ndi.distance_transform_edt(trench_masks[trench_index])[row, column]
                )
                if center_inside
                else 0.0
            )
            ratio = 1.0 if previous_area is None else area / previous_area
            keep_initial = target_state is None and int(time_index) == 0 and _point_in_mask(previous, cell_mask)
            gates = {
                "maximum_step": step <= self.config.aim_step_limit_px,
                "camera_step": keep_initial or np.linalg.norm(center - previous) <= self.config.aim_step_limit_px,
                "same_trench_interior": center_inside,
                "between_walls": clearance >= self.config.wall_clearance_px,
                "cell_area": (
                    self.config.minimum_cell_area_px
                    <= area
                    <= self.config.maximum_cell_area_px
                ),
                "area_continuity": (
                    previous_area is None
                    or (area >= self.config.minimum_retained_area(previous_area)
                        and ratio <= self.config.maximum_area_ratio)
                ),
            }
            if matched_cell is not None:
                # A merged/concave raw mask must not let refinement move the
                # aim into a different lobe or put its COM outside the cell.
                refinement_radius = np.sqrt(area / np.pi)
                gates["same_cell"] = bool(
                    _point_in_mask(seed, cell_mask)
                    and _point_in_mask(center, cell_mask)
                    and _point_in_mask(center, matched_cell)
                    and np.linalg.norm(center - seed) <= refinement_radius
                    and not np.any(cell_mask & ~matched_cell)
                )
                if prior_pixels is not None and visible_pixels is not None:
                    # A merged Cellpose object may overlap the old cell even
                    # when its refined sub-region belongs to a neighbor.
                    retained = np.count_nonzero(cell_mask[
                        visible_pixels[:, 0], visible_pixels[:, 1],
                    ]) / len(prior_pixels)
                    gates["cell_identity"] = (
                        retained >= self.config.minimum_identity_overlap
                    )
            failed = [name for name, passed in gates.items() if not passed]
            accepted = not failed
            if accepted:
                # Preserve the trusted user-selected anchor at t0.  Later
                # frames use the center of the constrained segmentation.
                point = previous.copy() if keep_initial else center
                template = _extract_template(
                    frame, point, self.config.template_radius_px
                )
                if template is None:
                    accepted = False
                    failed = ["template_bounds"]
                else:
                    position_state.targets[target.token] = _TargetState(
                        trench_index,
                        np.asarray(pose.inverse(point, expected_shape)),
                        template,
                        area,
                        np.asarray(pose.inverse(np.argwhere(cell_mask), expected_shape)),
                    )
                    accepted_masks.append(cell_mask)
                    position_state.tentative_areas.pop(target.token, None)
            if not accepted:
                point = previous.copy()
            results.append(
                TrenchTargetResult(
                    target.token,
                    np.asarray(point, dtype=float).copy(),
                    accepted,
                    "accepted" if accepted else "+".join(failed),
                    trench_index,
                    step if accepted else 0.0,
                    area if accepted else 0.0,
                    template_score,
                )
            )

        if base_labels is not None and any(not result.accepted for result in results):
            candidate_labels, candidates = cell_mask_candidates(
                base_labels, _sample_mask(safe_union, base_labels.shape), frame.shape,
            )
            marked = {j: label_at_point(candidate_labels, pt, frame.shape)
                      for j, pt in enumerate(previous_points)}
            fallback = self._land_uncertain_targets(
                results, previous_points, marked, candidate_labels, candidates, safe_masks,
                last_areas, None, selected_trench, restrict_to_selected,
            )
            for index, cell in fallback.items():
                accepted_masks.append(cell.mask)
                position_state.tentative_areas[results[index].token] = cell.area_px
        self._channel_motion(position_state, geometry, time_index, results, appearance=False)
        labels = _safe_labels(
            expected_shape,
            safe_union,
            accepted_masks,
            current_labels,
            self.config,
        )
        return TrenchUpdate(
            np.asarray([result.point_yx for result in results], dtype=float).reshape(
                -1, 2
            ),
            labels,
            tuple(results),
            True,
            float(pose.score),
            pose,
        )


# A descriptive alias retained for callers that used the prototype name.
ConstrainedTrenchTracker = TrenchConstraintTracker
