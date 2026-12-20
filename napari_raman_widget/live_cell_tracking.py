"""Raman engine safeguards and live point-layer compatibility.

``RamanEngine.update_aim`` reads a point layer, performs comparatively slow
segmentation/tracking work, and later writes one result for every point it
read.  A user can edit the live napari layer during that interval.  Assigning
the stale result directly then either raises a shape mismatch or overwrites a
manual edit.

This module wraps an engine class without changing or monkeypatching the
installed ``raman-mda-engine`` package.  Each aiming update runs against a
private point-data proxy.  Its result is merged back into the live layer only
for rows that are still identical to the rows in the original snapshot.
Consequently, additions survive, deletions are not resurrected, and a manual
move wins over an in-flight tracking result.

All cell tracking uses a configurable movement limit in full-resolution pixels,
defaulting to 35 px per tracking refresh. Trench tracking checks both movement
after registration and the actual camera displacement of the Raman aim.

The wrapper also rejects invalid autofocus results and, after the first time
point, focus changes beyond a configurable maximum from the last accepted Z
position. Rejected results restore that previous position immediately; the
default limit is 8.5 um. At t=0, any finite focus shift is allowed.
Positions that skip autofocus reuse the latest accepted baseline of the
preceding autofocus position on every time point, before applying Z offsets.

An opt-in trench guard follows one fixed learned trapezoid lattice, shares its
current alignment with segmentation, and retains the trench initially nearest
the selection circle's center. It associates current cell masks with the last
accepted mask after compensating for device and cell motion, then aims at the
selected mask's exact center of mass. Uncertain aims use an eligible unclaimed
cell within 35 camera pixels, or hold their previous position when none is reachable.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import lru_cache
from threading import Lock, RLock
from typing import Any, Callable

import numpy as np
from qtpy.QtCore import QCoreApplication, QObject, QThread, Qt, Signal, Slot

from .engine_recovery import ConfigurationReloader
from .cellpose_segmentation import CellposeRegionSegmenter
from .trench_segmentation import TrenchCellposeSegmenter
from .trench_tracking import (
    DEFAULT_TRENCH_CONFIG,
    TrenchConstraintTracker,
    TrenchFrameContext,
    TrenchTarget,
)

__all__ = ["make_live_cell_engine_type"]


DEFAULT_MAX_AUTOFOCUS_Z_SHIFT_UM = 8.5
DEFAULT_LASER_AUTOFOCUS_EXPOSURE_MS = 0.1
DEFAULT_MAX_TRACKING_MOVEMENT_PX = DEFAULT_TRENCH_CONFIG.maximum_step_px


@dataclass
class _Invocation:
    """One synchronous call dispatched to the Qt application thread."""

    callback: Callable[[], Any]
    result: Any = None
    error: BaseException | None = None


class _LayerCallBridge(QObject):
    """Serialize short napari layer operations on the GUI thread."""

    requested = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        app = QCoreApplication.instance()
        if app is not None and self.thread() != app.thread():
            self.moveToThread(app.thread())
        self.requested.connect(self._execute, Qt.BlockingQueuedConnection)

    @Slot(object)
    def _execute(self, invocation: _Invocation) -> None:
        try:
            invocation.result = invocation.callback()
        except BaseException as error:  # re-raised in the requesting thread
            invocation.error = error

    def call(self, callback: Callable[[], Any]) -> Any:
        app = QCoreApplication.instance()
        if app is None or QThread.currentThread() == self.thread():
            return callback()

        invocation = _Invocation(callback)
        self.requested.emit(invocation)
        if invocation.error is not None:
            raise invocation.error
        return invocation.result


class _PointDataProxy:
    """Expose frozen point data while delegating other layer attributes."""

    def __init__(self, layer: Any, data: np.ndarray) -> None:
        self._layer = layer
        self._data = np.array(data, copy=True)

    @property
    def data(self) -> np.ndarray:
        return self._data

    @data.setter
    def data(self, value: Any) -> None:
        self._data = np.array(value, copy=True)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._layer, name)


class _DeferredAimUpdates:
    """Delay the base engine's pre-safeguard notification until final merge.

    Writers and the live display subscribe to the original signaler. Other
    signals still pass through; only aiming records are deferred synchronously.
    """

    def __init__(self, events: Any) -> None:
        self._events = events
        self.pending: list[tuple[Any, ...]] = []

    @property
    def aimUpdated(self) -> _DeferredAimUpdates:
        return self

    def emit(self, *args: Any) -> None:
        self.pending.append(args)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._events, name)


@dataclass(frozen=True)
class _PointUpdateSession:
    source: Any
    layer: Any
    before: np.ndarray
    proxy: _PointDataProxy
    tentative_rows: dict[int, str] = field(default_factory=dict, compare=False)
    channel_motion: dict[int, tuple[float, float] | None] = field(default_factory=dict, compare=False)
    revisions: tuple[int, ...] | None = None
    committed_rows: dict[int, int | None] = field(default_factory=dict, compare=False)
    target_tokens: dict[int, tuple[int, int]] = field(default_factory=dict, compare=False)
    conflicted_rows: set[int] = field(default_factory=set, compare=False)
    selection_boundaries: dict[int, str] = field(default_factory=dict, compare=False)


class _VerifiedAims(set):
    """Accepted live YX coordinates with their corresponding napari point revisions."""

    def __init__(self):
        super().__init__()
        self.revisions: set[int] = set()


@dataclass(frozen=True)
class _TrenchPointRow:
    """One cell row whose proposed coordinate needs trench validation."""

    session: _PointUpdateSession
    row_index: int
    token: tuple[int, int]


@dataclass(frozen=True)
class _FrozenAnchorSource:
    """A source containing the transformed pattern for one cell anchor."""

    name: str
    anchor: np.ndarray
    transformer: Any
    previous_anchor: np.ndarray | None = None
    origin: Any = None
    sampling_points: np.ndarray | None = None
    tracking_status: str = ""
    point_number: int = 0

    def get_mda_points(self, event: Any, transform: bool = True) -> np.ndarray:
        del event
        points = np.array(self.anchor, dtype=float, copy=True).reshape(1, 2)
        if transform:
            if self.sampling_points is not None:
                return self.sampling_points.copy()
            return np.asarray(self.transformer.transform(points), dtype=float)
        return points


def _copy_point_data(layer: Any) -> np.ndarray:
    data = np.asarray(layer.data)
    if data.ndim != 2:
        raise ValueError("Point layer data must be a two-dimensional array.")
    return np.array(data, copy=True)


def _point_layer(source: Any) -> Any | None:
    layer = getattr(source, "_points", None)
    if layer is None or not hasattr(layer, "data"):
        return None
    if not callable(getattr(source, "get_mda_points", None)):
        return None
    return layer


def _rows_equal(left: np.ndarray, right: np.ndarray) -> bool:
    try:
        return bool(np.array_equal(left, right, equal_nan=True))
    except TypeError:
        return bool(np.array_equal(left, right))


def _matching_live_rows(session: _PointUpdateSession, live: np.ndarray) -> dict[int, int]:
    """Find original point rows which still exist, unedited, in the live layer."""
    before = np.asarray(session.before)
    after = np.asarray(session.proxy.data)

    if before.shape != after.shape or before.shape[1:] != live.shape[1:]:
        return {}

    if session.revisions is not None:
        indices = {rev: i for i, rev in enumerate(session.layer.trench_point_revisions())}
        matches = {i: indices[r] for i, r in enumerate(session.revisions) if r in indices}
    elif _rows_equal(before, live):
        matches = {i: i for i in range(len(before))}
    else:
        # Plain third-party layers do not supply point revisions. Match against
        # the original live snapshot and leave ambiguous duplicate rows alone.
        original_keys = list(map(tuple, before))
        live_keys = list(map(tuple, live))
        original_counts, live_counts = Counter(original_keys), Counter(live_keys)
        indices = {key: i for i, key in enumerate(live_keys) if live_counts[key] == 1}
        matches = {i: indices[key] for i, key in enumerate(original_keys)
                   if key in indices and original_counts[key] == 1}
    return {i: j for i, j in matches.items() if _rows_equal(before[i], live[j])}


def _merge_tracked_rows(session: _PointUpdateSession) -> dict[int, int]:
    """Merge unchanged rows and return their snapshot-to-live index mapping."""
    live = _copy_point_data(session.layer)
    matches = _matching_live_rows(session, live)
    before, after = session.before, session.proxy.data
    changed = False
    for i, j in matches.items():
        if not _rows_equal(before[i, -2:], after[i, -2:]):
            live[j, -2:] = after[i, -2:]
            changed = True
    if changed:
        session.layer.data = live
    return matches


def _hold_for_live_cell_edits(sessions, accepted_rows, position, camera_shape, masks, live_sources):
    """Reserve newly added or edited live marks before committing any layer's moves."""
    if camera_shape is None:
        return
    reserved = []
    captured_layers = set()
    eligible = set()
    for session in sessions:
        if not _is_splittable_cell_source(session.source):
            continue
        captured_layers.add(id(session.layer))
        live = _copy_point_data(session.layer)
        matches = _matching_live_rows(session, live)
        eligible.update((id(session), i) for i in matches)
        unchanged = set(matches.values())
        for j in np.flatnonzero(live[:, session.source._pos_idx] == position):
            if j not in unchanged:
                reserved.append(live[j, -2:])
    for source in live_sources:
        if _is_splittable_cell_source(source) and id(source._points) not in captured_layers:
            live = _copy_point_data(source._points)
            reserved.extend(live[live[:, source._pos_idx] == position, -2:])
    if not reserved:
        return

    # Each mask uses its own sampling grid. A rescue outline and its original
    # native mask both reserve the cell. Subpixel coincidence covers background.
    scales = [(mask, np.asarray(mask.shape) / camera_shape) for mask in masks if mask is not None]

    def location(yx):
        ids = tuple(int(_sample_mask_labels(mask, (yx * scale)[None])[0]) for mask, scale in scales)
        return yx, ids

    frontier = [location(yx) for yx in reserved]
    proposals = [(session, i, location(session.proxy.data[i, -2:]))
                 for session, i in accepted_rows if (id(session), i) in eligible]
    while frontier:
        next_frontier = []
        for session, i, (aim, owners) in proposals:
            if i in session.conflicted_rows:
                continue
            if any(np.linalg.norm(aim - other) < 1
                   or np.array_equal(np.floor(aim), np.floor(other))
                   or any(a and a == b for a, b in zip(owners, other_owners))
                   for other, other_owners in frontier):
                prior = session.before[i, -2:]
                session.proxy.data[i, -2:] = prior
                session.conflicted_rows.add(i)
                # This hold may now occupy a third target's proposed cell.
                next_frontier.append(location(prior))
        frontier = next_frontier


def _merge_and_report_tracking(
    sessions: list[_PointUpdateSession],
    accepted_rows: list[tuple[_PointUpdateSession, int]],
    position: int,
    time_index: int,
    *,
    camera_shape=None,
    masks=(),
    live_sources=(),
    reported_boundaries=None,
) -> tuple[list[str], dict[int, set[tuple[float, float]]]]:
    """Return tracking messages and accepted cell aims that survived the merge."""

    messages = []
    verified = {}
    _hold_for_live_cell_edits(sessions, accepted_rows, position, camera_shape, masks, live_sources)
    for session in sessions:
        matches = _merge_tracked_rows(session)
        live_after = _copy_point_data(session.layer)
        matches = {i: j for i, j in matches.items() if j < len(live_after)
                   and _rows_equal(live_after[j], session.proxy.data[i])}
        revisions = session.layer.trench_point_revisions() if session.revisions is not None else None
        session.committed_rows.update({i: revisions[j] if revisions is not None else None
                                       for i, j in matches.items()})
        for i, reason in session.selection_boundaries.items():
            if i not in matches or i in session.conflicted_rows:
                continue
            boundary_key = (session.target_tokens[i], reason)
            if reported_boundaries is not None:
                if boundary_key in reported_boundaries:
                    continue
                reported_boundaries.add(boundary_key)
            position_index = session.source._pos_idx
            number = int(np.count_nonzero(live_after[:matches[i] + 1, position_index] == position))
            y, x = session.before[i, -2:]
            messages.append(
                f"[trench selection] p={position}, t={time_index}: {session.source.name} "
                f"point {number} starts a new selection ({reason}) from ({y:.2f}, {x:.2f}) YX px"
            )
        for accepted_session, row_index in accepted_rows:
            if accepted_session is not session:
                continue
            original = session.before[row_index]
            updated = session.proxy.data[row_index]
            # Concurrent moves/deletions win over tracking. An accepted
            # proposal that was not applied must not be called a success.
            if row_index not in matches:
                session.tentative_rows.pop(row_index, None)
                continue
            position_index = session.source._pos_idx
            point_number = int(np.count_nonzero(
                session.before[:row_index + 1, position_index] == position
            ))
            if row_index in session.conflicted_rows:
                messages.append(
                    f"[trench safeguard] p={position}, t={time_index}: {session.source.name} "
                    f"point {point_number} held; destination reserved after a live selection change"
                )
                continue
            movement = float(np.linalg.norm(updated[-2:] - original[-2:]))
            if not np.isfinite(movement):
                continue
            tentative = session.tentative_rows.get(row_index)
            if not tentative and _is_splittable_cell_source(session.source):
                key = id(session.source)
                if key not in verified:
                    verified[key] = _VerifiedAims() if revisions is not None else set()
                verified[key].add(tuple(updated[-2:]))
                if revisions is not None:
                    verified[key].revisions.add(revisions[matches[row_index]])
            status = f"tentative ({tentative})" if tentative else "updated"
            motion_message = f"moved {movement:.2f} px"
            if row_index in session.channel_motion:
                delta = session.channel_motion[row_index]
                cell_motion = (
                    f"cell moved {np.linalg.norm(delta):.2f} px relative to channel"
                    if delta is not None else "cell motion unavailable"
                )
                motion_message = f"{cell_motion}, camera aim moved {movement:.2f} px"
            messages.append(
                f"[tracking] p={position}, t={time_index}: "
                f"{session.source.name} point {point_number} {status}; "
                f"{motion_message}"
            )
    return messages, verified


def _is_splittable_cell_source(source: Any) -> bool:
    return (
        "cell" in str(getattr(source, "name", "")).lower()
        and _point_layer(source) is not None
        and hasattr(source, "_pos_idx")
        and hasattr(source, "_img_shape")
        and callable(getattr(getattr(source, "transformer", None), "transform", None))
    )


def _split_cell_sources(
    sources: list[Any],
    event: Any,
    previous_points: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray, bool, int | None]]] | None = None,
    verified_points: dict[int, set[tuple[float, float]]] | None = None,
) -> list[Any]:
    """Freeze point-backed cell sources as one source per live anchor."""

    position = event.index.get("p", 0)
    split_sources: list[Any] = []
    for source in sources:
        if not _is_splittable_cell_source(source):
            if verified_points is None or "cell" not in str(getattr(source, "name", "")).lower():
                split_sources.append(source)
            continue

        data = _copy_point_data(source._points)
        position_index = int(source._pos_idx)
        image_shape = np.asarray(source._img_shape, dtype=float)
        if (
            position_index < 0
            or position_index >= data.shape[1]
            or image_shape.shape != (2,)
            or np.any(image_shape <= 0)
        ):
            if verified_points is None:
                split_sources.append(source)
            continue

        indices = np.flatnonzero(data[:, position_index] == position)
        rows = data[indices]
        if len(rows) == 0:
            # Preserve the base engine's established empty-source behavior.
            if verified_points is None:
                split_sources.append(source)
            continue

        anchors = rows[:, -2:] / image_shape
        verified = (verified_points or {}).get(id(source), ())
        allowed = getattr(verified, "revisions", None)
        get_revisions = getattr(source._points, "trench_point_revisions", None)
        revisions = get_revisions() if verified_points is not None and callable(get_revisions) else None
        counts = Counter(map(tuple, rows[:, -2:])) if verified else {}
        for number, (row, anchor) in enumerate(zip(rows, anchors, strict=True), 1):
            previous = anchor.copy()
            status = "pending"
            revision = revisions[indices[number - 1]] if revisions is not None else None
            for tracked, before, tentative, tracked_revision in (previous_points or {}).get((id(source), position), []):
                if (tracked_revision is None or tracked_revision == revision) and _rows_equal(row[-2:], tracked):
                    previous = before / image_shape
                    if tentative or _rows_equal(before, tracked):
                        status = "uncertain"
                    break
            yx = tuple(row[-2:])
            if yx in verified and (allowed is None or revision in allowed):
                # After a live edit superimposes two marks we can still expose
                # this location once, but cannot attribute it to a unique row.
                status = "verified" if counts[yx] == 1 else "uncertain"
            split_sources.append(_FrozenAnchorSource(
                name=str(source.name),
                anchor=anchor,
                transformer=source.transformer,
                previous_anchor=np.asarray(previous, dtype=float).copy(),
                origin=source,
                tracking_status=status if verified_points is not None else "",
                point_number=number,
            ))

    return split_sources


def _sample_mask_labels(labels: np.ndarray | None, pixels: np.ndarray) -> np.ndarray:
    result = np.zeros(len(pixels), dtype=int)
    if labels is not None:
        inside = np.all((pixels >= 0) & (pixels < labels.shape), axis=1)
        indices = np.floor(pixels[inside]).astype(int)
        result[inside] = labels[indices[:, 0], indices[:, 1]]
    return result


def _restrict_pattern_to_anchor_label(
    source: _FrozenAnchorSource, event: Any, labels: np.ndarray,
    camera_xy: np.ndarray, scale: float,
) -> _FrozenAnchorSource | None:
    """Use the tracker's exact mask scaling and the acquisition engine's index check."""
    # The source normalizes YX against (width, height); undo that before
    # mapping full-resolution YX into the actual (possibly rounded) mask shape.
    mask_ratio = np.asarray(labels.shape) / camera_xy[::-1]
    owner = _sample_mask_labels(labels, source.anchor.reshape(1, 2) * camera_xy * mask_ratio)[0]
    if not owner:
        return None
    pattern = source.get_mda_points(event).reshape(-1, 2)
    full_yx = pattern * camera_xy
    selected = pattern[
        (_sample_mask_labels(labels, full_yx * mask_ratio) == owner)
        & (_sample_mask_labels(labels, full_yx / scale) == owner)
    ]
    return replace(source, sampling_points=selected) if len(selected) else None


def _plan_trench_raman(sources, event, labels, camera_xy, scale, report, *, ownership_labels=None):
    """Reserve Raman-marked cells before planning a held anchor's exposure."""
    indexed = [(i, s) for i, s in enumerate(sources) if isinstance(s, _FrozenAnchorSource)]
    if not indexed:
        return sources
    anchors = np.array([s.anchor * camera_xy for _, s in indexed])
    image_shape = camera_xy[::-1]
    ratio = np.asarray(labels.shape) / image_shape if labels is not None else 1
    owners = _sample_mask_labels(labels, anchors * ratio)
    # A merged outline can exceed the size limit for aiming and still
    # contain two parked marks. Reserve that outline once for exposure.
    raw_owners = _sample_mask_labels(ownership_labels, anchors * ratio)
    statuses = np.array([s.tracking_status for _, s in indexed])
    verified = statuses == "verified"
    scheduled = np.zeros(len(indexed), dtype=bool)
    final = {i: s for i, s in enumerate(sources) if not isinstance(s, _FrozenAnchorSource)}
    occupied_pixels = set()
    prefix = f"[Raman] p={event.index.get('p', 0)}, t={event.index.get('t', 0)}"
    # Plan verified patterns first, then restore the original acquisition order.
    for j in sorted(range(len(indexed)), key=lambda n: not verified[n]):
        index, source = indexed[j]
        if source.tracking_status == "pending":
            continue  # Still reserve the live mark until its first refresh.
        anchor = anchors[j]
        if not np.all((anchor >= 0) & (anchor < image_shape)):
            continue
        others = np.arange(len(indexed)) != j
        same_cell = (owners[j] != 0) & (owners == owners[j])
        same_cell |= (raw_owners[j] != 0) & (raw_owners == raw_owners[j])
        same_pixel = np.all(np.floor(anchors) == np.floor(anchor), axis=1)
        near_anchor = np.linalg.norm(anchors - anchor, axis=1) < 1.0
        shared_mark = others & (same_cell | same_pixel | near_anchor)
        # Verified shots keep precedence. A pending edit reserves its mark
        # against held targets. Among equally uncertain targets sharing a
        # mark, schedule the first eligible pattern exactly once.
        reserved = scheduled if verified[j] else (scheduled | (statuses != "uncertain"))
        target = f"{source.name} point {source.point_number}"
        if np.any(shared_mark & reserved):
            report(f"{prefix}: {target} skipped; conflict with another Raman target")
            continue
        if verified[j]:
            if labels is None:
                continue
            site = _restrict_pattern_to_anchor_label(source, event, labels, camera_xy, scale)
            if site is None:
                continue
            pattern = site.sampling_points
        else:
            pattern = source.get_mda_points(event).reshape(-1, 2)
        pixels = pattern * camera_xy
        keep = np.all((pixels >= 0) & (pixels < image_shape), axis=1)
        if not verified[j]:
            # A held anchor can occupy background. Keep its pattern off other
            # cells, including recently added or manually corrected Raman marks.
            keep &= _sample_mask_labels(labels, pixels * ratio) == owners[j]
            if ownership_labels is not None:
                keep &= _sample_mask_labels(ownership_labels, pixels * ratio) == raw_owners[j]
            for other in anchors[others & ~shared_mark]:
                keep &= ~np.all(np.floor(pixels) == np.floor(other), axis=1)
                keep &= np.linalg.norm(pixels - other, axis=1) >= 1.0
        candidate_indices = np.flatnonzero(keep)
        for k in candidate_indices:
            if tuple(np.floor(pixels[k]).astype(int)) in occupied_pixels:
                keep[k] = False
        selected = pattern[keep]
        if not verified[j]:
            report(f"{prefix}: {target} uncertain at "
                   f"({anchor[0]:.2f}, {anchor[1]:.2f}) YX px; "
                   f"{len(selected)}/{len(pattern)} sampling points eligible")
        if len(selected):
            scheduled[j] = True
            name = source.name if verified[j] else f"{source.name}_uncertain"
            final[index] = replace(source, name=name, sampling_points=selected)
            occupied_pixels.update(map(tuple, np.floor(pixels[keep]).astype(int)))
    return [final[i] for i in sorted(final)]


def _cell_points_and_target(
    sources: list[Any],
    position: int,
) -> tuple[np.ndarray, tuple[Any, Any, int] | None]:
    """Return live full-resolution cell points and the first writable layer."""

    point_sets: list[np.ndarray] = []
    target: tuple[Any, Any, int] | None = None
    for source in sources:
        if "cell" not in str(getattr(source, "name", "")).lower():
            continue
        layer = _point_layer(source)
        position_index = getattr(source, "_pos_idx", None)
        if layer is None or not isinstance(position_index, (int, np.integer)):
            continue

        data = _copy_point_data(layer)
        position_index = int(position_index)
        if position_index < 0 or position_index >= data.shape[1]:
            continue
        if target is None:
            target = (source, layer, position_index)
        rows = data[data[:, position_index] == position]
        if len(rows):
            point_sets.append(np.array(rows[:, -2:], dtype=float, copy=True))

    if not point_sets:
        return np.empty((0, 2), dtype=float), target
    return np.vstack(point_sets), target


def _represented_labels(
    labels: np.ndarray,
    points_yx: np.ndarray,
    scale: float,
) -> set[int]:
    """Return foreground labels containing full-resolution live points."""

    if len(points_yx) == 0:
        return set()
    points_yx = np.asarray(points_yx, dtype=float)
    finite = np.isfinite(points_yx).all(axis=1)
    pixels = np.zeros((len(points_yx), 2), dtype=int)
    pixels[finite] = np.floor(points_yx[finite] / scale).astype(int)
    in_bounds = (
        finite
        & (pixels[:, 0] >= 0)
        & (pixels[:, 0] < labels.shape[0])
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < labels.shape[1])
    )
    if not np.any(in_bounds):
        return set()
    return {
        int(value)
        for value in labels[pixels[in_bounds, 0], pixels[in_bounds, 1]]
        if value != 0
    }


def _append_new_targets(
    *,
    sources: list[Any],
    position: int,
    target: tuple[Any, Any, int],
    label_mask: np.ndarray,
    label_ids: np.ndarray,
    points_yx: np.ndarray,
    scale: float,
) -> int:
    """Atomically deduplicate and append proposed targets to a live layer."""

    live_points, _ = _cell_points_and_target(sources, position)
    represented = _represented_labels(label_mask, live_points, scale)
    keep = np.zeros(len(label_ids), dtype=bool)
    for i, label_id in enumerate(label_ids):
        if label_id > 0 and int(label_id) not in represented:
            keep[i] = True
            represented.add(int(label_id))
    points_yx = np.asarray(points_yx, dtype=float)[keep]
    if len(points_yx) == 0:
        return 0

    _, layer, position_index = target
    data = _copy_point_data(layer)
    dimensions = data.shape[1]
    if dimensions < 2 or position_index >= dimensions:
        return 0

    if len(data):
        template = np.array(data[0], dtype=float, copy=True)
    else:
        template = np.zeros(dimensions, dtype=float)
    rows = np.repeat(template[None, :], len(points_yx), axis=0)
    rows[:, position_index] = position
    rows[:, -2:] = points_yx

    add = getattr(layer, "add", None)
    if callable(add):
        add(rows)
    else:
        layer.data = np.vstack([data, rows])
    return len(rows)


@lru_cache(maxsize=None)
def make_live_cell_engine_type(base_engine_type: type) -> type:
    """Return an instance-local live-cell wrapper for ``base_engine_type``.

    The generated subclass accepts local cell-discovery and learned-trench
    safeguards in addition to the base constructor's arguments.  Both are
    applied before the concurrency-safe point merge reaches a live layer.
    """

    class LiveCellEngine(base_engine_type):
        def __init__(
            self,
            *args: Any,
            auto_add_new_cells: bool = False,
            raman_interval_timepoints: int = 1,
            constrain_trench_tracking: bool = False,
            trench_tracking_config: Any | None = None,
            maximum_tracking_movement_px: float = DEFAULT_MAX_TRACKING_MOVEMENT_PX,
            maximum_autofocus_z_shift_um: float = (
                DEFAULT_MAX_AUTOFOCUS_Z_SHIFT_UM
            ),
            laser_autofocus_exposure_ms: float = DEFAULT_LASER_AUTOFOCUS_EXPOSURE_MS,
            tracking_log: Callable[[str], None] | None = None,
            configuration_reload_release_delay_s: float = 2.0,
            **kwargs: Any,
        ) -> None:
            if (isinstance(raman_interval_timepoints, bool)
                    or not isinstance(raman_interval_timepoints, (int, np.integer))
                    or raman_interval_timepoints < 1):
                raise ValueError("raman_interval_timepoints must be a positive integer")
            self._raman_interval_timepoints = int(raman_interval_timepoints)
            self._off_cycle_focus_event = None
            focus_exposure = float(laser_autofocus_exposure_ms)
            if not np.isfinite(focus_exposure) or focus_exposure <= 0:
                raise ValueError("laser_autofocus_exposure_ms must be finite and positive")
            self._laser_autofocus_exposure_ms = focus_exposure
            self._in_laser_autofocus = ContextVar("in_laser_autofocus", default=False)
            maximum_shift = float(maximum_autofocus_z_shift_um)
            if not np.isfinite(maximum_shift) or maximum_shift <= 0:
                raise ValueError(
                    "maximum_autofocus_z_shift_um must be finite and positive"
                )
            self._maximum_autofocus_z_shift_um = maximum_shift
            maximum_movement = float(maximum_tracking_movement_px)
            if not np.isfinite(maximum_movement) or maximum_movement <= 0:
                raise ValueError(
                    "maximum_tracking_movement_px must be finite and positive"
                )
            self._maximum_tracking_movement_px = maximum_movement
            self._tracking_log = tracking_log
            # The writer resolves its unique run directory when the sequence starts.
            self.tracking_writer = None
            self._tracking_file_lock = Lock()
            self._retarget_cleanups: list[Callable[[], None]] = []
            release_delay = float(configuration_reload_release_delay_s)
            if not np.isfinite(release_delay) or release_delay < 0:
                raise ValueError(
                    "configuration_reload_release_delay_s must be finite and non-negative"
                )
            self._configuration_reload_release_delay_s = release_delay
            self._auto_add_new_cells = bool(auto_add_new_cells)
            self._constrain_trench_tracking = bool(
                constrain_trench_tracking
            )
            self._trench_tracker = None
            self._trench_point_colors = None
            if self._constrain_trench_tracking:
                from .selection.layers import TrenchPointColors

                self._trench_point_colors = TrenchPointColors()
                trench_config = (
                    DEFAULT_TRENCH_CONFIG
                    if trench_tracking_config is None
                    else trench_tracking_config
                )
                self._trench_tracker = TrenchConstraintTracker(
                    replace(trench_config, maximum_step_px=maximum_movement)
                )
            self._trench_live_targets: dict[
                tuple[int, int], dict[tuple[int, int], np.ndarray]
            ] = {}
            self._next_trench_target_token = 0
            self._trench_target_revisions: dict[tuple[int, int], dict[int, tuple[int, int]]] = {}
            self._trench_selection_logs: dict[int, tuple[int, set]] = {}
            self._live_cell_lock = RLock()
            self._raman_previous_points = {}
            self._verified_raman_points: dict[int, dict[int, set[tuple[float, float]]]] = {}
            self._trench_ownership_labels: dict[int, np.ndarray] = {}
            self._last_aim_updates = {}
            # Some engine versions call setup_sequence from their constructor.
            self._bud_tracker = None
            self._live_layer_bridge = _LayerCallBridge()
            super().__init__(*args, **kwargs)
            if self._raman_interval_timepoints > 1 or getattr(self, "_refocus_every", 1) > 1:
                # Decide each time point and plane in software. A hardware
                # sequence can combine several visits into just one setup call.
                self.use_hardware_sequencing = False
            core = getattr(self, "_mmc", None)
            self._configuration_reloader = (
                ConfigurationReloader(core, self._report_tracking)
                if core is not None else None
            )
            self._trench_cellpose_segmenter = None
            base_segmenter = getattr(self, "_cellpose_segmenter", None)
            if (
                self._constrain_trench_tracking
                and callable(getattr(base_segmenter, "segment", None))
            ):
                bud_segmenter = None
                if self._trench_tracker.config.track_cell_appearance:
                    from .bud_segmentation import BudTrenchSegmenter
                    from .bud_tracking import BudTrenchTracker

                    bud_segmenter = BudTrenchSegmenter()

                    track_config = getattr(self, "_tracking_config", None)
                    if track_config in ("", "particle_config.json"):
                        track_config = None  # Resolve the default against the packaged motion model.
                    self._bud_tracker = BudTrenchTracker(track_config, recovery_segment=bud_segmenter.recover_cell)
                    # Acquisition, including its pattern validator, indexes the native masks.
                    self._scale = 1
                self._trench_cellpose_segmenter = TrenchCellposeSegmenter(
                    CellposeRegionSegmenter(base_segmenter),
                    self._trench_tracker.config,
                    bud_segmenter=bud_segmenter,
                )
                self._cellpose_segmenter = self._trench_cellpose_segmenter
                # The circle center chooses a single registered trench;
                # the circle radius must not clip the Cellpose input.
                if hasattr(self, "_segment_crop"):
                    self._segment_crop = False

        @property
        def auto_add_new_cells(self) -> bool:
            return self._auto_add_new_cells

        @property
        def constrain_trench_tracking(self) -> bool:
            return self._constrain_trench_tracking

        @property
        def maximum_autofocus_z_shift_um(self) -> float:
            return self._maximum_autofocus_z_shift_um

        @property
        def maximum_tracking_movement_px(self) -> float:
            return self._maximum_tracking_movement_px

        def _report_tracking(self, message: str) -> None:
            """Report tracking and retain a timestamped history for trench runs."""

            print(message, flush=True)
            directory = getattr(self.tracking_writer, "_aiming_path", None)
            if self._constrain_trench_tracking and directory is not None:
                try:
                    with self._tracking_file_lock:
                        stamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
                        with (directory / "tracking.log").open("a", encoding="utf-8") as stream:
                            stream.write(f"{stamp} {message}\n")
                except OSError as error:
                    print(f"[tracking log] Could not save tracking history: {error}", flush=True)
            if self._tracking_log is not None:
                try:
                    self._tracking_log(message + "\n")
                except Exception as error:
                    # A log display failure must not interrupt acquisition.
                    print(f"[tracking log] Could not update log panel: {error}", flush=True)

        def reload(self, N: int = 100) -> None:
            """Retain the engine's full reload while excluding other core I/O."""
            if self._configuration_reloader is None:
                raise RuntimeError("No Micro-Manager core is available for reload")
            self._configuration_reloader.reload(
                getattr(self, "_config_file", None),
                attempts=N,
                post_unload_delay=self._configuration_reload_release_delay_s,
            )

        def request_shutdown(self) -> None:
            """Interrupt recovery waits before the widget releases hardware."""
            if self._configuration_reloader is not None:
                self._configuration_reloader.request_shutdown()
            parent_shutdown = getattr(super(), "request_shutdown", None)
            if callable(parent_shutdown):
                parent_shutdown()

        def _cell_raman_due(self, event: Any) -> bool:
            return int(event.index.get("t", 0)) % self._raman_interval_timepoints == 0

        def setup_event(self, event: Any) -> Any:
            if self._cell_raman_due(event):
                return self._setup_with_focus_baseline(event)

            # The parent selects the event channel before updating focus/aim.
            # Even an RM-only sequence needs a safe imaging event for that work.
            if getattr(event.channel, "config", "").upper() == "RM":
                event = event.replace(channel=event.channel.replace(config="BF"))
            segment_channel = getattr(self, "_segment_channel", None)
            use_bf = str(segment_channel).upper() == "RM"
            t, p = event.index.get("t", 0), event.index.get("p", 0)
            refresh = (
                (t, p) != self._last_pos
                and t % self._refocus_every == 0
                and (self._segment_and_track or (self._autofocus and p in self._autofocus_p))
            )
            self._off_cycle_focus_event = event
            try:
                if use_bf:
                    self._segment_channel = "BF"
                result = self._setup_with_focus_baseline(event)
                if refresh and event.channel is not None:
                    # The focus scan or segmentation snap may have left its own
                    # preset selected. Restore the imaging path before a camera snap.
                    self.try_set_config(event.channel.group, event.channel.config)
                return result
            finally:
                if use_bf:
                    self._segment_channel = segment_channel
                self._off_cycle_focus_event = None

        def exec_event(self, event: Any) -> Any:
            if self._cell_raman_due(event):
                yield from super().exec_event(event)
                return
            channel = getattr(event.channel, "config", "")
            if channel.upper() == "RM":
                # Setup has refreshed any scheduled focus and aims using BF.
                # An RM slot with no illumination has no RM image to publish.
                return
            if getattr(self, "_rm_meta", None) and channel == self._rm_channel:
                # The upstream spectroscopy branch also switches the camera to
                # BF. Bypass the entire branch on a camera-only visit. A single
                # camera event has at most one image; restore before yielding it.
                self._rm_channel = None
                try:
                    frames = tuple(super().exec_event(event))
                finally:
                    self._rm_channel = channel
                yield from frames
            else:
                yield from super().exec_event(event)

        def _setup_with_focus_baseline(self, event: Any) -> Any:
            """Refresh skipped positions from their preceding autofocus baseline."""
            if not bool(getattr(self, "_autofocus", False)):
                return super().setup_event(event)
            position = int(event.index.get("p", 0))
            time_index = int(event.index.get("t", 0))
            autofocus_positions = tuple(getattr(self, "_autofocus_p", ()))
            reuse_focus = (
                (time_index, position) != getattr(self, "_last_pos", None)
                and position not in autofocus_positions
            )
            if reuse_focus:
                baselines = self._last_best_z
                available = [
                    candidate for candidate in autofocus_positions
                    if candidate < position
                    and (value := baselines.get(candidate)) is not None
                    and np.isfinite(value)
                ]
                if available:
                    reference = max(available)
                    baselines[position] = float(baselines[reference])
                    self._report_tracking(
                        f"[autofocus reuse] p={position}, t={time_index}: "
                        f"using p={reference} focus Z "
                        f"{baselines[position]:.3f} um before plane offsets"
                    )
                elif (
                    baselines.get(position) is None
                    or not np.isfinite(baselines[position])
                ):
                    # No preceding focus is available. Seed this position
                    # from its own sequence plane, never a later position's
                    # cached Z left over from the previous time point.
                    baseline = event.z_pos
                    if baseline is None:
                        baseline = self.try_get_ZPosition()
                    elif "z" in event.index:
                        baseline -= self._z_rel[event.index["z"]]
                    baselines[position] = float(baseline)

            result = super().setup_event(event)
            if reuse_focus and "z" not in event.index:
                # The base engine only reapplies imaging Z when a z index
                # exists. Do not leave an unstacked event at the temporary
                # Raman/segmentation offset used while preparing the event.
                self.try_set_ZPosition(self._last_best_z[position])
            return result

        def _laser_focus_hold_reason(self, event: Any, point: Any) -> str | None:
            """Check the actual focus site against marked anchors, patterns and last known cell masks."""
            camera_xy = np.asarray((self._image_x, self._image_y), dtype=float)
            focus = np.asarray(point, dtype=float).reshape(1, 2) * camera_xy
            if not np.all((focus >= 0) & (focus < camera_xy[::-1])):
                return "the autofocus point is outside the camera image"
            sources = [source for source in self.aiming_sources if "cell" in source.name.lower()]
            if not sources:
                return None
            position = event.index.get("p", 0)
            anchors, _ = _cell_points_and_target(sources, position)
            sites = [anchors]
            for source in sources:
                pattern = np.asarray(source.get_mda_points(event), dtype=float).reshape(-1, 2)
                sites.append(pattern * camera_xy)
            targets = np.concatenate(sites)
            if not len(targets):
                return None
            if (np.any(np.all(np.floor(targets) == np.floor(focus), axis=1))
                    or np.any(np.linalg.norm(targets - focus, axis=1) < 1.0)):
                return "the autofocus point overlaps a Raman target"
            for mask in (self._trench_ownership_labels.get(position),
                         getattr(self, "_last_segments", {}).get(position)):
                if mask is not None:
                    ratio = np.asarray(mask.shape) / camera_xy[::-1]
                    label = _sample_mask_labels(mask, focus * ratio)[0]
                    if label and np.any(_sample_mask_labels(mask, targets * ratio) == label):
                        return "the autofocus point lies inside a targeted cell's last known mask"
            return None

        def try_setExp(self, exp: float, *args: Any, **kwargs: Any) -> Any:
            # The base laser scan programs the camera on each coarse plane.
            # The fine scan uses that same camera setting for every snap.
            if self._in_laser_autofocus.get():
                exp = self._laser_autofocus_exposure_ms
            return super().try_setExp(exp, *args, **kwargs)

        @contextmanager
        def _autofocus_camera_exposure(self):
            if getattr(self, "_autofocus_object", None) != "laser":
                yield
                return
            read_exposure = getattr(self._mmc, "getExposure", None)
            previous = read_exposure() if callable(read_exposure) else None
            token = self._in_laser_autofocus.set(True)
            try:
                yield
            finally:
                self._in_laser_autofocus.reset(token)
                if previous is not None:
                    super().try_setExp(previous)

        def autofocus_w_raman(
            self,
            last_z: float,
            *args: Any,
            **kwargs: Any,
        ) -> tuple[Any, Any, Any]:
            """Reject invalid results; apply the Z-jump limit after t=0."""
            # The base engine passes (last_z, pt, t, p), either positionally
            # or by keyword. Only an explicit t=0 exempts the jump limit;
            # calls without a time index retain the existing safeguard.
            time_index = kwargs.get("t", args[1] if len(args) >= 2 else None)
            first_timepoint = time_index == 0
            focus_event = self._off_cycle_focus_event
            if focus_event is not None and getattr(self, "_autofocus_object", None) != "software":
                point = args[0] if args else kwargs["pt"]
                reason = self._live_layer_bridge.call(lambda: self._laser_focus_hold_reason(focus_event, point))
                if reason:
                    self._report_tracking(
                        f"[autofocus] p={focus_event.index.get('p', 0)}, t={time_index}: "
                        f"kept previous focus because {reason}"
                    )
                    self.try_set_ZPosition(last_z)
                    return last_z, last_z, None
            with self._autofocus_camera_exposure():
                initial_z, best_z, result = super().autofocus_w_raman(
                    last_z,
                    *args,
                    **kwargs,
                )
            shift = abs(float(best_z) - float(last_z))
            finite_shift = bool(np.isfinite(shift))
            if (
                not finite_shift
                or (
                    not first_timepoint
                    and shift > self._maximum_autofocus_z_shift_um
                )
            ):
                self.try_set_ZPosition(last_z)
                reason = (
                    "focus shift is not finite"
                    if not finite_shift
                    else (
                        f"shift of {shift:.3f} um exceeds "
                        f"{self._maximum_autofocus_z_shift_um:.3f} um"
                    )
                )
                print(
                    "[autofocus safeguard] rejected "
                    f"{float(best_z):.3f} um: {reason}; "
                    f"restored previous Z {float(last_z):.3f} um"
                )
                best_z = last_z

            return initial_z, best_z, result

        def _capture_point_sessions(self) -> list[_PointUpdateSession]:
            source_layers = [
                (source, layer)
                for source in self.aiming_sources
                if (layer := _point_layer(source)) is not None
            ]
            snapshots = self._live_layer_bridge.call(
                lambda: [
                    (_copy_point_data(layer), layer.trench_point_revisions()
                     if self._constrain_trench_tracking
                     and callable(getattr(layer, "trench_point_revisions", None)) else None)
                    for _, layer in source_layers
                ]
            )
            return [
                _PointUpdateSession(
                    source=source,
                    layer=layer,
                    before=snapshot,
                    proxy=_PointDataProxy(layer, snapshot),
                    revisions=revisions,
                )
                for (source, layer), (snapshot, revisions) in zip(
                    source_layers,
                    snapshots,
                    strict=True,
                )
            ]

        def _tokens_for_trench_points(
            self,
            source: Any,
            position: int,
            points_yx: np.ndarray,
            revisions: list[int] | None = None,
        ) -> list[tuple[int, int]]:
            """Match current rows to stable target tokens by their live point."""

            registry_key = (id(source), int(position))
            previous = dict(self._trench_live_targets.get(registry_key, {}))
            current_revisions = self._trench_target_revisions.get(registry_key)
            available = set(previous)
            tokens: list[tuple[int, int]] = []
            for number, point in enumerate(np.asarray(points_yx, dtype=float), start=1):
                matching_token = None
                matching_distance = np.inf
                if revisions is not None and current_revisions is not None:
                    matching_token = current_revisions.get(revisions[number - 1])
                    if matching_token in available:
                        matching_distance = float(np.linalg.norm(previous[matching_token] - point))
                elif np.isfinite(point).all():
                    for token in available:
                        distance = float(
                            np.linalg.norm(previous[token] - point)
                        )
                        if distance < matching_distance:
                            matching_token = token
                            matching_distance = distance
                # A manual move intentionally starts a new target identity;
                # row reordering and deletion still preserve exact matches.
                if matching_token is None or matching_distance > 0.5:
                    matching_token = (
                        id(source),
                        self._next_trench_target_token,
                    )
                    self._next_trench_target_token += 1
                else:
                    available.remove(matching_token)
                tokens.append(matching_token)
            return tokens

        def _trench_point_rows(
            self,
            sessions: list[_PointUpdateSession],
            position: int,
        ) -> list[_TrenchPointRow]:
            """Collect cell rows for one position, excluding background aims."""

            rows: list[_TrenchPointRow] = []
            for session in sessions:
                if "cell" not in str(
                    getattr(session.source, "name", "")
                ).lower():
                    continue
                position_index = getattr(session.source, "_pos_idx", None)
                if not isinstance(position_index, (int, np.integer)):
                    continue
                position_index = int(position_index)
                before = np.asarray(session.before)
                proposed = np.asarray(session.proxy.data)
                if (
                    before.ndim != 2
                    or proposed.shape != before.shape
                    or before.shape[1] < 2
                    or position_index < 0
                    or position_index >= before.shape[1]
                ):
                    continue
                indices = np.flatnonzero(before[:, position_index] == position)
                if not indices.size:
                    self._trench_live_targets.pop((id(session.source), int(position)), None)
                    self._trench_target_revisions.pop((id(session.source), int(position)), None)
                    continue
                previous = self._trench_live_targets.get((id(session.source), int(position)), {})
                tokens = self._tokens_for_trench_points(
                    session.source,
                    position,
                    before[indices, -2:],
                    [session.revisions[i] for i in indices] if session.revisions is not None else None,
                )
                session.target_tokens.update(zip(indices, tokens, strict=True))
                if previous:
                    session.selection_boundaries.update({
                        i: "new or moved layer point" for i in indices if session.target_tokens[i] not in previous
                    })
                rows.extend(
                    _TrenchPointRow(session, int(row_index), token)
                    for row_index, token in zip(indices, tokens, strict=True)
                )
            return rows

        def _remember_trench_points(
            self,
            rows: list[_TrenchPointRow],
            position: int,
            points_yx: np.ndarray,
        ) -> None:
            by_source: dict[
                int, dict[tuple[int, int], np.ndarray]
            ] = {}
            for row, point in zip(rows, points_yx, strict=True):
                by_source.setdefault(id(row.session.source), {})[row.token] = (
                    np.asarray(point, dtype=float).copy()
                )
            for source_id, points in by_source.items():
                self._trench_live_targets[(source_id, int(position))] = points

        def _safe_previous_labels(
            self,
            position: int,
            previous_mask: np.ndarray | None,
        ) -> np.ndarray | None:
            current = getattr(self, "_last_segments", {}).get(position)
            if current is None:
                return None
            current_array = np.asarray(current)
            if current_array.ndim != 2:
                return None
            if previous_mask is not None:
                previous = np.asarray(previous_mask)
                if (
                    previous.shape == current_array.shape
                    and np.issubdtype(previous.dtype, np.integer)
                ):
                    return np.array(previous, copy=True)
            return np.zeros(current_array.shape, dtype=np.uint16)

        def _hold_trench_updates(
            self,
            *,
            rows: list[_TrenchPointRow],
            position: int,
            previous_mask: np.ndarray | None,
            error: Exception,
        ) -> None:
            """Fail closed if the learned-geometry guard itself errors."""

            held_points = []
            for row in rows:
                point = np.asarray(
                    row.session.before[row.row_index, -2:],
                    dtype=float,
                )
                row.session.proxy.data[row.row_index, -2:] = point
                held_points.append(point)
            if held_points:
                self._remember_trench_points(
                    rows,
                    position,
                    np.asarray(held_points, dtype=float),
                )
            safe_labels = self._safe_previous_labels(position, previous_mask)
            if safe_labels is not None:
                self._last_segments[position] = safe_labels
                if not isinstance(getattr(self, "_tracks", None), dict):
                    self._tracks = {}
                self._tracks[position] = np.stack(
                    (safe_labels, safe_labels),
                )
            self._report_tracking(
                "[trench safeguard] failed closed at "
                f"p={position}: {type(error).__name__}: {error}"
            )

        def _apply_tracking_movement_limit(
            self,
            sessions: list[_PointUpdateSession],
            position: int,
            event: Any,
        ) -> list[tuple[_PointUpdateSession, int]]:
            """Hold excessive ordinary tracking updates before live-layer merge.

            Trench tracking enforces registered motion and camera-space step
            limits before committing the target state.
            """

            if self._constrain_trench_tracking:
                return []
            held = 0
            accepted_rows = []
            for session in sessions:
                if "autofocus" in str(getattr(session.source, "name", "")).lower():
                    continue
                position_index = getattr(session.source, "_pos_idx", None)
                if not isinstance(position_index, (int, np.integer)):
                    continue
                before = np.asarray(session.before)
                proposed = np.asarray(session.proxy.data)
                if (
                    before.ndim != 2
                    or before.shape[1] < 2
                    or before.shape != proposed.shape
                    or not 0 <= position_index < before.shape[1] - 2
                ):
                    continue
                indices = np.flatnonzero(before[:, position_index] == position)
                # Point-layer YX coordinates are full resolution regardless of
                # the engine's segmentation scale.
                previous_yx = np.asarray(before[indices, -2:], dtype=float)
                proposed_yx = np.asarray(proposed[indices, -2:], dtype=float)
                movement = np.linalg.norm(proposed_yx - previous_yx, axis=1)
                rejected = (
                    ~np.isfinite(movement)
                    | (movement > self._maximum_tracking_movement_px)
                )
                proposed[indices[rejected], -2:] = previous_yx[rejected]
                held += int(np.count_nonzero(rejected))
                if "cell" in str(getattr(session.source, "name", "")).lower():
                    accepted_rows.extend(
                        (session, int(index)) for index in indices[~rejected]
                    )
            if held:
                self._report_tracking(
                    "[tracking safeguard] "
                    f"p={position}, t={event.index.get('t', 0)}: held {held} "
                    "target(s) with invalid movement or a jump above "
                    f"{self._maximum_tracking_movement_px:g} px"
                )
            return accepted_rows

        def _apply_trench_constraints(
            self,
            *,
            position: int,
            event: Any,
            tracking_step: int,
            image: np.ndarray,
            sessions: list[_PointUpdateSession],
            previous_mask: np.ndarray | None,
            frame_context: TrenchFrameContext | None = None,
            recovery_label_ids: frozenset[int] = frozenset(),
            bud_frame=None,
        ) -> list[tuple[_PointUpdateSession, int]]:
            """Refine each proposed cell inside its connected trench-safe mask."""

            if not self._constrain_trench_tracking:
                return []
            if self._trench_tracker is None:
                raise RuntimeError("trench constraint tracker is unavailable")
            time_index = int(event.index.get("t", 0))
            rows = self._trench_point_rows(sessions, position)
            has_cell_source = any(
                "cell" in str(getattr(session.source, "name", "")).lower()
                for session in sessions
            )
            if not rows and not has_cell_source:
                return []
            targets = [
                TrenchTarget(
                    token=row.token,
                    previous_yx=np.asarray(
                        row.session.before[row.row_index, -2:],
                        dtype=float,
                    ).copy(),
                    proposed_yx=np.asarray(
                        row.session.proxy.data[row.row_index, -2:],
                        dtype=float,
                    ).copy(),
                )
                for row in rows
            ]
            current_labels = getattr(self, "_last_segments", {}).get(
                position
            )
            trench_center = getattr(self, "_circle_center", None)
            if trench_center is None:
                trench_center = (np.asarray(image.shape) - 1) / 2
            try:
                if self._bud_tracker is not None:
                    update = self._bud_tracker.update(
                        frame_context, image, current_labels, targets,
                        strip_image=bud_frame.strip_image if bud_frame is not None else None,
                        strip_labels=bud_frame.strip_labels if bud_frame is not None else None,
                        strip_to_camera_xy=bud_frame.strip_to_camera_xy if bud_frame is not None else None,
                        outline_safe_mask=getattr(bud_frame, "safe_mask", None),
                        strip_safe_mask=getattr(bud_frame, "strip_support", None),
                    )
                else:
                    update = self._trench_tracker.update(
                        position=int(position), time_index=tracking_step, image=np.asarray(image),
                        targets=targets, current_labels=current_labels,
                        label_scale=float(getattr(self, "_scale", 1.0)),
                        trench_center_yx=trench_center, frame_context=frame_context,
                        recovery_label_ids=recovery_label_ids,
                    )
                points = np.asarray(update.points_yx, dtype=float)
                if points.shape != (len(rows), 2) or not np.isfinite(
                    points
                ).all():
                    raise ValueError(
                        "trench tracker returned invalid point coordinates"
                    )
                labels = np.asarray(update.labels)
                if (
                    labels.ndim != 2
                    or not np.issubdtype(labels.dtype, np.integer)
                    or np.any(labels < 0)
                ):
                    raise ValueError(
                        "trench tracker returned an invalid label image"
                    )
            except Exception as error:
                if self._bud_tracker is not None:
                    # Keep this frame's native ownership for duplicate checks.
                    # No prior-frame outline is evidence for a current exposure.
                    self._trench_ownership_labels[position] = current_labels
                self._hold_trench_updates(
                    rows=rows,
                    position=position,
                    previous_mask=None if self._bud_tracker is not None else previous_mask,
                    error=error,
                )
                return []

            for row, point in zip(rows, points, strict=True):
                row.session.proxy.data[row.row_index, -2:] = point
            self._remember_trench_points(rows, position, points)
            self._last_segments[position] = np.array(labels, copy=True)
            if frame_context is not None and update.geometry_valid and current_labels is not None:
                self._trench_ownership_labels[position] = np.asarray(current_labels)

            if previous_mask is None or np.asarray(previous_mask).shape != labels.shape:
                prior_labels = np.zeros_like(labels)
            else:
                prior_labels = np.asarray(previous_mask, dtype=labels.dtype)
            # Mark this as an untracked, constrained pair.  Auto-add then uses
            # its conservative label-ID-independent proximity fallback.
            if not isinstance(getattr(self, "_tracks", None), dict):
                self._tracks = {}
            self._tracks[position] = np.stack((prior_labels, labels))

            accepted = np.asarray(update.accepted, dtype=bool)
            for row, result in zip(rows, update.results, strict=True):
                row.session.channel_motion[row.row_index] = result.channel_motion_yx
                boundary = getattr(result, "identity_reason", None)
                if boundary in ("manual_reseed", "ownership_reanchor"):
                    row.session.selection_boundaries[row.row_index] = boundary
            tentative_reasons = {
                "recovery_mask": "recovery mask", "on_cell_fallback": "on-cell fallback",
                "flanking_neighbors": "flanking neighbors", "coherent_texture_edge": "off-center texture match",
            }
            for row, reason in zip(rows, update.reasons, strict=True):
                if reason in tentative_reasons:
                    row.session.tentative_rows[row.row_index] = tentative_reasons[reason]
            held = int(len(accepted) - np.count_nonzero(accepted))
            if held or not bool(update.geometry_valid):
                lost = []
                for row, reason, passed in zip(rows, update.reasons, accepted, strict=True):
                    if not passed:
                        source = row.session.source
                        number = np.count_nonzero(
                            row.session.before[:row.row_index + 1, source._pos_idx] == position
                        )
                        lost.append(f"{source.name} point {number} lost ({reason})")
                self._report_tracking(
                    "[trench safeguard] "
                    f"p={position}, t={time_index}: held {held}/{len(rows)} "
                    f"target(s); geometry={float(update.geometry_score):.3f}; "
                    f"{', '.join(lost) or 'geometry'}"
                )
            return [
                (row.session, row.row_index)
                for row, passed in zip(rows, accepted, strict=True)
                if passed
            ]

        def _clear_trench_display(self) -> None:
            for cleanup in self._retarget_cleanups:
                cleanup()
            self._retarget_cleanups.clear()
            if self._trench_point_colors is not None:
                self._trench_point_colors.restore()

        def _update_trench_point_colors(self, source, layer, position: int) -> None:
            """Update one cell layer on the GUI thread after resolving live edits."""
            if self._trench_point_colors is None:
                return
            verified = self._verified_raman_points.get(position, {}).get(id(source), set())
            try:
                self._trench_point_colors.update(layer, source._pos_idx, position, verified)
            except Exception as error:
                # Failure to display status must not cancel the scheduled exposure.
                self._report_tracking(f"[tracking display] Could not color points: {error}")

        def _refresh_trench_display(self, sessions, position: int) -> None:
            if self._trench_point_colors is not None:
                def paint():
                    for session in sessions:
                        if _is_splittable_cell_source(session.source):
                            self._update_trench_point_colors(session.source, session.layer, position)
                self._live_layer_bridge.call(paint)

        def _install_retarget_loggers(self) -> None:
            from .selection.layers import register_trench_retarget_logger

            self._clear_trench_display()
            for source in self.aiming_sources:
                if not _is_splittable_cell_source(source):
                    continue

                def on_drag(position, before, after, source=source, layer=source._points):
                    self._update_trench_point_colors(source, layer, position)
                    self._report_tracking(
                        f"[manual retarget] p={position}: {source.name} "
                        f"({before[0]:.2f}, {before[1]:.2f}) -> "
                        f"({after[0]:.2f}, {after[1]:.2f}) YX px"
                    )

                self._retarget_cleanups.append(register_trench_retarget_logger(
                    source._points, source._pos_idx, on_drag,
                ))

        def setup_sequence(self, *args: Any, **kwargs: Any) -> Any:
            result = super().setup_sequence(*args, **kwargs)
            if self._trench_tracker is not None:
                self._trench_tracker.reset()
            if self._bud_tracker is not None:
                self._bud_tracker.reset()
            self._trench_live_targets.clear()
            self._trench_target_revisions.clear()
            self._trench_selection_logs.clear()
            self._next_trench_target_token = 0
            self._raman_previous_points.clear()
            self._verified_raman_points.clear()
            self._trench_ownership_labels.clear()
            self._last_aim_updates.clear()
            if self._constrain_trench_tracking:
                self._live_layer_bridge.call(self._install_retarget_loggers)
            return result

        def teardown_sequence(self, *args: Any, **kwargs: Any) -> Any:
            try:
                return super().teardown_sequence(*args, **kwargs)
            finally:
                if self._trench_point_colors is not None:
                    self._live_layer_bridge.call(self._clear_trench_display)

        def _after_live_aim_update(
            self,
            *,
            pos: int,
            event: Any,
            image: np.ndarray,
            use_same_img: bool,
            previous_mask: np.ndarray | None,
        ) -> None:
            """Run optional discovery after tracked rows reach live layers."""

            del image
            time_index = int(event.index.get("t", 0))
            if (
                not self._auto_add_new_cells
                or bool(getattr(self, "_batch", False))
                or time_index <= 0
                or use_same_img
                or previous_mask is None
            ):
                return

            current = getattr(self, "_last_segments", {}).get(pos)
            if current is None:
                return
            previous = np.asarray(previous_mask)
            current = np.asarray(current)
            if (
                previous.ndim != 2
                or current.ndim != 2
                or previous.shape != current.shape
                or not np.issubdtype(previous.dtype, np.integer)
                or not np.issubdtype(current.dtype, np.integer)
            ):
                return

            cell_points, target = self._live_layer_bridge.call(
                lambda: _cell_points_and_target(
                    list(self.aiming_sources),
                    pos,
                )
            )
            if target is None:
                return

            tracked_labels = None
            candidate = getattr(self, "_tracks", {}).get(pos)
            if candidate is not None:
                candidate = np.asarray(candidate)
                raw_pair = np.stack([previous, current])
                if (
                    candidate.shape == raw_pair.shape
                    and np.issubdtype(candidate.dtype, np.integer)
                    and not np.any(candidate < 0)
                    and not np.array_equal(candidate, raw_pair)
                ):
                    tracked_labels = np.array(candidate, copy=True)

            from .new_cell_targets import find_new_cell_targets

            label_ids, new_points = find_new_cell_targets(
                previous,
                current,
                cell_points,
                scale=float(getattr(self, "_scale", 1.0)),
                tracked_labels=tracked_labels,
                center_yx=getattr(self, "_circle_center", None),
                **({"minimum_area": int(np.ceil(self._trench_tracker.config.minimum_cell_area_px))}
                   if self._bud_tracker is not None else {}),
            )
            if len(new_points) == 0:
                return

            label_mask = current if tracked_labels is None else tracked_labels[1]
            added_count = self._live_layer_bridge.call(
                lambda: _append_new_targets(
                    sources=list(self.aiming_sources),
                    position=pos,
                    target=target,
                    label_mask=label_mask,
                    label_ids=label_ids,
                    points_yx=new_points,
                    scale=float(getattr(self, "_scale", 1.0)),
                )
            )
            if added_count:
                print(
                    f"[auto-add] added {added_count} new cell target(s) "
                    f"at p={pos}, t={time_index}"
                )

        def _publish_final_aim_updates(
            self,
            deferred: _DeferredAimUpdates,
            position: int,
            event: Any,
        ) -> None:
            """Record final masks and points, including concurrent live edits."""

            def final_points() -> np.ndarray:
                points = []
                for source in self.aiming_sources:
                    if "autofocus" in str(source.name).lower():
                        continue
                    layer = _point_layer(source)
                    if layer is not None:
                        data = _copy_point_data(layer)
                        selected = data[:, source._pos_idx] == position
                        points.append(data[selected, -2:])
                    else:
                        normalized = source.get_mda_points(event, transform=False)
                        points.append(
                            np.asarray(normalized) * [self._image_x, self._image_y]
                        )
                return np.vstack(points) if points else np.empty((0, 2))

            merged_points = self._live_layer_bridge.call(final_points)
            final_labels = np.array(self._last_segments[position], copy=True)
            for saved_event, saved_image, _, _, previous_points in deferred.pending:
                self.raman_events.aimUpdated.emit(
                    saved_event, saved_image, final_labels,
                    merged_points.copy(), previous_points,
                )

        def update_aim(
            self,
            pos: int,
            event: Any,
            img: np.ndarray,
            use_same_img: bool = False,
        ) -> Any:
            with self._live_cell_lock:
                self._verified_raman_points.pop(pos, None)
                self._trench_ownership_labels.pop(pos, None)
                prior = getattr(self, "_last_segments", {}).get(pos)
                previous_mask = (
                    None if prior is None else np.array(prior, copy=True)
                )
                sessions = self._capture_point_sessions()
                for session in sessions:
                    session.source._points = session.proxy

                original_events = getattr(self, "raman_events", None)
                aim_signal = getattr(original_events, "aimUpdated", None)
                deferred = (
                    _DeferredAimUpdates(original_events)
                    if callable(getattr(aim_signal, "emit", None))
                    else None
                )
                if deferred is not None:
                    self.raman_events = deferred
                succeeded = False
                trench_frame = None
                bud_frame = None
                recovery_labels = set()
                time_index = int(event.index.get("t", 0))
                # Motion models link consecutive scheduled observations. A missed
                # scheduled observation still creates a gap in this index.
                tracking_step = time_index // getattr(self, "_refocus_every", 1)
                try:
                    if self._trench_cellpose_segmenter is not None:
                        trench_center = getattr(self, "_circle_center", None)
                        if trench_center is None:
                            trench_center = (np.asarray(img.shape) - 1) / 2
                        trench_frame = self._trench_tracker.prepare_frame(
                            position=int(pos),
                            time_index=tracking_step,
                            image=np.asarray(img),
                            trench_center_yx=trench_center,
                        )
                    if self._bud_tracker is not None:
                        try:
                            bud_frame = self._trench_cellpose_segmenter.bud_segmenter.segment_trench(
                                img, trench_frame.geometry, trench_frame.selected_trench_index,
                                config=self._trench_tracker.config,
                            )
                        except (OSError, RuntimeError, ValueError) as error:
                            self._report_tracking(f"[bud segmentation] p={pos}, t={time_index}: {error}")
                        labels = (bud_frame.camera_labels if bud_frame is not None
                                  else np.zeros(img.shape, dtype=np.uint32))
                        self._last_segments[pos] = labels
                        points = [
                            np.asarray(source.get_mda_points(event, transform=False))
                            * [self._image_x, self._image_y]
                            for source in self.aiming_sources
                            if "autofocus" not in str(source.name).lower()
                        ]
                        previous_points = np.vstack(points) if points else np.empty((0, 2))
                        if deferred is not None:
                            self.raman_events.aimUpdated.emit(
                                event, img, labels, previous_points, previous_points,
                            )
                        result = None
                    else:
                        context = (
                            self._trench_cellpose_segmenter.using_frame_context(trench_frame)
                            if trench_frame is not None else nullcontext()
                        )
                        with context:
                            result = super().update_aim(
                                pos,
                                event,
                                img,
                                use_same_img=False if trench_frame is not None else use_same_img,
                            )
                    succeeded = True
                finally:
                    if deferred is not None:
                        self.raman_events = original_events
                    for session in sessions:
                        session.source._points = session.layer
                    if not succeeded:
                        self._refresh_trench_display(sessions, pos)

                if succeeded:
                    accepted_rows = self._apply_trench_constraints(
                        position=pos,
                        event=event,
                        tracking_step=tracking_step,
                        image=img,
                        sessions=sessions,
                        previous_mask=previous_mask,
                        frame_context=trench_frame,
                        recovery_label_ids=frozenset(recovery_labels),
                        bud_frame=bud_frame,
                    )
                    accepted_rows.extend(
                        self._apply_tracking_movement_limit(sessions, pos, event)
                    )
                    if self._trench_selection_logs.get(pos, (None,))[0] != time_index:
                        self._trench_selection_logs[pos] = (time_index, set())
                    tracking_messages, verified = self._live_layer_bridge.call(
                        lambda: _merge_and_report_tracking(
                            sessions, accepted_rows, pos,
                            time_index,
                            camera_shape=img.shape if self._constrain_trench_tracking else None,
                            masks=(getattr(self, "_last_segments", {}).get(pos), self._trench_ownership_labels.get(pos)),
                            live_sources=self.aiming_sources,
                            reported_boundaries=self._trench_selection_logs[pos][1],
                        )
                    )
                    for session in sessions:
                        source = session.source
                        if not _is_splittable_cell_source(source):
                            continue
                        before, after = session.before, session.proxy.data
                        if before.shape == after.shape:
                            indices = np.flatnonzero(before[:, source._pos_idx] == pos)
                            registry = self._trench_live_targets.get((id(source), int(pos)), {})
                            for i in session.conflicted_rows:
                                registry.pop(session.target_tokens.get(i), None)
                            if session.revisions is not None and session.target_tokens:
                                self._trench_target_revisions[(id(source), int(pos))] = {
                                    session.committed_rows[i]: session.target_tokens[i]
                                    for i in indices if i in session.committed_rows and i in session.target_tokens
                                    and i not in session.conflicted_rows
                                }
                            self._raman_previous_points[(id(source), pos)] = [
                                (after[i, -2:].copy(), before[i, -2:].copy(),
                                 i in session.tentative_rows, session.committed_rows[i])
                                for i in indices if i in session.committed_rows
                            ]
                    if self._constrain_trench_tracking:
                        self._verified_raman_points[pos] = verified
                    self._after_live_aim_update(
                        pos=pos,
                        event=event,
                        image=img,
                        use_same_img=use_same_img,
                        previous_mask=previous_mask,
                    )
                    self._refresh_trench_display(sessions, pos)
                    if deferred is not None and deferred.pending:
                        self._publish_final_aim_updates(deferred, pos, event)
                        self._last_aim_updates[pos] = (deferred, event)
                    for message in tracking_messages:
                        self._report_tracking(message)
                return result

        def _raman_sources_for_acquisition(self, event: Any) -> tuple[list[Any], bool]:
            """Plan verified or held trench aims and retain the ordinary fallback."""
            position = int(event.index.get("p", 0))
            mask = getattr(self, "_last_segments", {}).get(position)
            tracking = bool(getattr(self, "_segment_and_track", False))
            if tracking and self._constrain_trench_tracking:
                # A missing entry means no completed tracking refresh on this
                # position (or the last update raised). A held or tentative
                # aim must still match its completed refresh to be sampled.
                history = self._raman_previous_points if position in self._verified_raman_points else {}
                sources = _split_cell_sources(
                    list(self._sources), event, history,
                    verified_points=self._verified_raman_points.get(position, {}),
                )
                camera_xy = np.array([self._image_x, self._image_y], dtype=float)
                return _plan_trench_raman(
                    sources, event, mask, camera_xy, self._scale, self._report_tracking,
                    ownership_labels=self._trench_ownership_labels.get(position),
                ), False
            sources = _split_cell_sources(
                list(self._sources), event, self._raman_previous_points,
            )
            if not tracking:
                return sources, False
            if mask is None:
                return sources, False
            camera_scale = np.asarray([self._image_x, self._image_y], dtype=float)
            mask = np.asarray(mask)
            scale = float(self._scale)
            for source in sources:
                if "cell" not in str(source.name).lower():
                    continue
                points = np.asarray(source.get_mda_points(event), dtype=float).reshape(-1, 2)
                points = points[np.isfinite(points).all(axis=1)]
                indices = np.floor(points * camera_scale / scale).astype(int)
                inside = np.all((indices >= 0) & (indices < mask.shape), axis=1)
                indices = indices[inside]
                if len(indices) and np.any(mask[indices[:, 0], indices[:, 1]]):
                    return sources, False
            fallback = []
            for source in sources:
                if not isinstance(source, _FrozenAnchorSource):
                    if "cell" not in str(source.name).lower():
                        fallback.append(source)
                    continue
                anchor = source.previous_anchor
                if anchor is None or not np.isfinite(anchor).all():
                    continue
                candidate = replace(source, anchor=anchor.copy())
                pattern = np.asarray(candidate.get_mda_points(event), dtype=float)
                pixels = pattern * camera_scale
                if not len(pixels) or not np.isfinite(pixels).all():
                    continue
                if not np.all((pixels >= 0) & (pixels < np.asarray(mask.shape) * scale)):
                    continue
                # Respect live edits: only restore rows still at the frozen aim.
                origin = source.origin
                if origin is not None:
                    data = _copy_point_data(origin._points)
                    img_shape = np.asarray(origin._img_shape, dtype=float)
                    selected = data[:, origin._pos_idx] == position
                    changed = False
                    for index in np.flatnonzero(selected):
                        if np.allclose(
                            data[index, -2:], source.anchor * img_shape,
                            rtol=0, atol=1e-9,
                        ):
                            data[index, -2:] = anchor * img_shape
                            changed = True
                    if changed:
                        origin._points.data = data
                fallback.append(candidate)
            if not any("cell" in str(s.name).lower() for s in fallback):
                return sources, False
            return fallback, True

        def record_raman(self, event: Any) -> Any:
            # The upstream routine opens the shutter and primes the first cell
            # before collecting spectra. Gate the entire routine on timing.
            if not self._cell_raman_due(event):
                return None
            with self._live_cell_lock:
                original_sources = self._sources
                split_sources, use_previous = self._live_layer_bridge.call(
                    lambda: self._raman_sources_for_acquisition(event)
                )
                original_validation = getattr(self, "_segment_and_track", None)
                original_segments = None
                if self._constrain_trench_tracking and original_validation and not any(
                    "cell" in str(source.name).lower() for source in split_sources
                ):
                    self._report_tracking(
                        f"[Raman] p={event.index.get('p', 0)}, t={event.index.get('t', 0)}: "
                        "skipped acquisition; no eligible cell sampling points"
                    )
                    return None
                if use_previous:
                    position = int(event.index.get("p", 0))
                    self._report_tracking(
                        "[Raman fallback] "
                        f"p={position}, t={event.index.get('t', 0)}: "
                        "current masks missed all selected targets; "
                        "acquiring at previous positions"
                    )
                    saved = self._last_aim_updates.get(position)
                    if saved is not None and saved[1].index.get("t") == event.index.get("t"):
                        self._publish_final_aim_updates(saved[0], position, saved[1])
                    # Bypass only this failed label check for this acquisition.
                    # The base engine still applies voltage/hardware limits.
                    self._segment_and_track = False
                elif any(
                    isinstance(source, _FrozenAnchorSource) and source.tracking_status == "uncertain"
                    for source in split_sources
                ):
                    # The base engine only accepts nonzero mask pixels, even
                    # for scheduled, explicitly uncertain background exposures.
                    # Give its validator only the exact pre-approved sampling
                    # sites for this call. Keep the real segmentation and the
                    # base batch pattern reduction and voltage checks intact.
                    camera_xy = np.asarray([self._image_x, self._image_y])
                    shape = np.ceil(camera_xy[::-1] / self._scale).astype(int)
                    approved_sites = np.zeros(shape, dtype=np.uint8)
                    for source in split_sources:
                        if isinstance(source, _FrozenAnchorSource):
                            pixels = np.floor(source.sampling_points * camera_xy / self._scale).astype(int)
                            approved_sites[pixels[:, 0], pixels[:, 1]] = 1
                    position = int(event.index.get("p", 0))
                    original_segments = self._last_segments
                    self._last_segments = {**original_segments, position: approved_sites}
                self._sources = split_sources
                try:
                    return super().record_raman(event)
                finally:
                    self._sources = original_sources
                    if original_segments is not None:
                        self._last_segments = original_segments
                    if use_previous:
                        self._segment_and_track = original_validation

    LiveCellEngine.__name__ = f"LiveCell{base_engine_type.__name__}"
    LiveCellEngine.__qualname__ = LiveCellEngine.__name__
    LiveCellEngine.__module__ = __name__
    return LiveCellEngine
