"""Raman target tracking on native bud masks in a wall-registered trench."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock

import numpy as np
from scipy import ndimage as ndi

from . import bud_motion, bud_neighbors
from .bud_association import Choice, Evidence, Outline, TargetState, assign
from .bud_segmentation import _strip_mask
from .cell_identity import cell_reference, match_cell
from .channel_registration import TrenchPose
from .mask_identity import MAXIMUM_AIM_STEP_PX, warp_cell_mask
from .trench_tracking import DEFAULT_TRENCH_CONFIG, TrenchFrameContext, TrenchTarget, TrenchTargetResult, TrenchUpdate


def _crop(safe):
    y, x = np.nonzero(safe)
    lower = np.maximum(0, 2 * (np.array([y.min(), x.min()]) // 2 - 64))
    upper = np.minimum(safe.shape, 2 * (np.array([y.max(), x.max()]) // 2 + 65))
    return tuple(slice(int(a), int(b)) for a, b in zip(lower, upper))


class _Frame:
    def __init__(self, context, image, labels, safe, box, strip_image, strip_labels, affine, *, pose=None):
        self.time = context.time_index
        self.box = box
        self.offset = np.array([s.start for s in box])
        self.normalization = np.asarray(image.shape[::-1])
        self.image = np.array(image[box], copy=True)
        self.safe = np.array(safe[box], dtype=bool, copy=True)
        self.exact = np.where(self.safe, labels[box], 0)
        self.affine = np.asarray(affine, dtype=float).copy()
        self.strip = np.array(strip_labels, copy=True)
        self.texture = bud_motion.describe_strip(strip_image, self.strip)
        # Camera grid for footprint association. Its pixel centers lie between
        # pairs of native camera pixels. Keep full-resolution masks for landing.
        yy, xx = np.mgrid[:self.image.shape[0]:2, :self.image.shape[1]:2]
        self.grid = self.source_labels(xx + self.offset[1] + .5, yy + self.offset[0] + .5)
        self.grid[~self.safe[np.minimum(yy + 1, self.image.shape[0] - 1),
                             np.minimum(xx + 1, self.image.shape[1] - 1)]] = 0
        self.cells = {}
        for label, region in enumerate(ndi.find_objects(self.exact), 1):
            if region is None:
                continue
            y, x = np.where(self.exact[region] == label)
            mask = self.grid == label
            if not mask.any():
                continue
            center = np.array([y.mean() + region[0].start, x.mean() + region[1].start])
            self.cells[label] = Outline(label, mask, center, len(y))
        pose = context.geometry.pose if pose is None else pose
        pivot = (np.asarray(self.image.shape) - 1) / 2 + self.offset
        self.pose = TrenchPose(pose.angle_deg, tuple(pose.apply(pivot, image.shape) - pivot))

    @classmethod
    def registered_strip(cls, context, image, labels, safe):
        # The walls have already been registered on this native grid. The
        # straightened strip uses different coordinates from the physical aim.
        admitted = np.where(safe, labels, 0)
        box = tuple(slice(0, n) for n in image.shape)
        return cls(context, image, admitted, safe, box, image, admitted, np.eye(2, 3), pose=TrenchPose())

    def source_labels(self, camera_x, camera_y):
        dx, dy = camera_x - self.affine[0, 2], camera_y - self.affine[1, 2]
        rotation = self.affine[:, :2]
        u = np.floor(rotation[0, 0] * dx + rotation[1, 0] * dy + .5).astype(int)
        v = np.floor(rotation[0, 1] * dx + rotation[1, 1] * dy + .5).astype(int)
        h, w = self.strip.shape
        valid = (u >= 0) & (v >= 0) & (u < w) & (v < h)
        return np.where(valid, self.strip[np.clip(v, 0, h - 1), np.clip(u, 0, w - 1)], 0)

    def source_at(self, point):
        y, x = self.offset + point
        return int(self.source_labels(x, y))

    def sampling_pixel(self, point):
        camera = self.offset + point
        return np.floor((camera / self.normalization) * self.normalization).astype(int) - self.offset

    def exact_at(self, point):
        pixel = np.floor(point + .5).astype(int)
        instrument_pixel = self.sampling_pixel(point)
        if (np.any(instrument_pixel < 0) or np.any(instrument_pixel >= self.image.shape)
                or np.any(pixel < 0) or np.any(pixel >= self.image.shape)):
            return 0
        label = int(self.exact[tuple(pixel)])
        return label if label and label == self.exact[tuple(instrument_pixel)] and label == self.source_at(point) else 0


def _seed_outline(frame, local, config):
    cell = frame.cells.get(frame.exact_at(local))
    if (cell is None or not cell.contains(local)
            or not config.minimum_cell_area_px <= cell.area <= config.maximum_cell_area_px):
        return None
    return cell


def _seed(frame, aim, config):
    local = aim - frame.offset
    cell = _seed_outline(frame, local, config)
    if cell is None:
        return TargetState(local, None, local.copy(), None, np.empty((0, 2)), None), None
    points = bud_motion.seed_landmarks(frame.image, cell.mask)
    return TargetState(local, cell.area, cell.center, cell.mask, points, (frame.time, cell.label), cell.label), cell


def _register_footprint(mask, old, new):
    """Regrid the last footprint when wall registration changes the camera crop."""
    if mask is None:
        return None

    def source(grid_yx):
        yx = np.asarray(grid_yx) * 2 + .5
        channel = new.pose.inverse(yx, new.image.shape) + new.offset - old.offset
        return (old.pose.apply(channel, old.image.shape) - .5) / 2

    origin = source((0, 0))
    matrix = np.column_stack((source((1, 0)) - origin, source((0, 1)) - origin))
    return ndi.affine_transform(mask, matrix, origin, output_shape=new.grid.shape,
                                order=0, mode="constant", cval=0, prefilter=False)


def _transport(old, current, state, radius, axial):
    shape = current.image.shape
    expected = current.pose.apply(old.pose.inverse(state.center, shape), shape)
    previous, points = bud_motion.track_landmarks(old.image, current.image, state.points)
    shifts = points - previous
    if len(shifts):
        deviations = np.linalg.norm(shifts - np.median(shifts, axis=0), axis=1)
        good = deviations <= max(2.5, 2.5 * np.median(deviations))
        good &= np.linalg.norm(state.center + shifts[:, ::-1] - expected, axis=1) <= radius
        shifts, points = shifts[good], points[good]
    if len(shifts) >= 3:
        center = state.center + np.median(shifts, axis=0)[::-1]
        method = "landmarks"
    else:
        reference = cell_reference(old.image, state.center, radius)
        match = match_cell(reference, current.image, expected, radius) if reference is not None else None
        center, method = (match.point_yx, "brightfield") if match and match.accepted else (expected, "walls")
    shadow = None
    if state.shadow is not None:
        shadow = warp_cell_mask(state.shadow, old.pose, current.pose, center - expected, shape)
    default = Evidence(center, shadow, points, method)
    if not axial or state.shadow is None or state.area is None or len(state.points) < 4:
        return default

    best = None
    prior_count = np.count_nonzero(state.shadow)
    for source, (destination, du, dv) in axial.items():
        cell, target = old.cells.get(source), current.cells.get(destination)
        if cell is None or target is None or not .5 * state.area <= target.area <= 2.5 * state.area:
            continue
        shared = np.count_nonzero(state.shadow & cell.mask)
        iou = shared / max(1, prior_count + cell.count - shared)
        if iou >= .63 and np.linalg.norm(state.center - cell.center) <= 12 and (best is None or iou > best[0]):
            best = (iou, target, du, dv)
    if best is None or np.linalg.norm(center - best[1].center) <= 8:
        return default
    _, target, du, dv = best
    old_xy = (old.offset + state.center)[::-1]
    strip_xy = old.affine[:, :2].T @ (old_xy - old.affine[:, 2])
    new_xy = current.affine[:, :2] @ (strip_xy + [du, dv]) + current.affine[:, 2]
    before, moved = bud_motion.track_landmarks(old.image, current.image, state.points, (new_xy - old_xy)[::-1])
    if len(moved) < 4 or sum(target.contains(p[::-1]) for p in moved) < .70 * len(moved):
        return default
    center = state.center + np.median(moved - before, axis=0)[::-1]
    if np.linalg.norm(center - target.center) > 12:
        return default
    shadow = warp_cell_mask(state.shadow, old.pose, current.pose, center - expected, shape)
    return Evidence(center, shadow, moved, "trench_neighbors", target.label)


@dataclass
class _Position:
    frame: _Frame
    strip: _Frame
    anchor: TrenchPose
    observations: list[bud_motion.Observation]
    strip_observations: list[bud_motion.Observation]
    targets: dict[Hashable, TargetState]
    index: int
    verified: set[Hashable]
    last_update: TrenchUpdate
    last_inputs: dict


class BudTrenchTracker:
    """Stateful, causal tracker. Call once per position and acquired brightfield frame."""

    def __init__(self, config_path=None, *, recovery_segment=None):
        self.config_path = Path(config_path) if config_path is not None else (
            Path(__file__).parent / "resources" / "tracking" / "particle_config.json"
        )
        self.recovery_segment = recovery_segment
        self._positions = {}
        self._lock = Lock()

    def reset(self):
        with self._lock:
            self._positions.clear()

    @staticmethod
    def _held(context, labels, targets, reason):
        results = tuple(TrenchTargetResult(t.token, np.array(t.previous_yx, dtype=float), False, reason,
                                           context.selected_trench_index, 0., 0., 0.) for t in targets)
        points = np.array([r.point_yx for r in results]).reshape(-1, 2)
        return TrenchUpdate(points, labels, results, context.geometry.geometry_valid,
                            context.geometry.geometry_score, context.geometry.pose)

    def update(self, context: TrenchFrameContext, image, labels, targets: Sequence[TrenchTarget], *,
               strip_image, strip_labels, strip_to_camera_xy, outline_safe_mask=None,
               strip_safe_mask=None) -> TrenchUpdate:
        """Apply a single acquired brightfield observation and its native Bud segmentation."""
        with self._lock:
            return self._update_frame(context, image, labels, targets, strip_image, strip_labels,
                                      strip_to_camera_xy, outline_safe_mask, strip_safe_mask)

    def _update_frame(self, context, image, labels, targets, strip_image, strip_labels, strip_to_camera_xy,
                      outline_safe_mask, strip_safe_mask):
        geometry, index = context.geometry, context.selected_trench_index
        config = context.config or DEFAULT_TRENCH_CONFIG
        image, labels = np.asarray(image), np.asarray(labels)
        if (image.ndim != 2 or labels.shape != image.shape or not np.issubdtype(labels.dtype, np.integer)
                or labels.min(initial=0) < 0):
            raise ValueError("Bud labels must be a native-resolution integer camera image")
        if len({t.token for t in targets}) != len(targets):
            raise ValueError("Bud target tokens must be unique within a position")
        aims = [np.asarray(t.previous_yx, dtype=float) for t in targets]
        if any(a.shape != (2,) or not np.isfinite(a).all() for a in aims):
            raise ValueError("Bud target coordinates must be finite camera YX pairs")
        stored = self._positions.get(context.position)
        if stored is not None and context.time_index < stored.frame.time:
            return self._held(context, labels, targets, "already_processed_frame")
        if not geometry.geometry_valid or geometry.pose is None or index is None or not 0 <= index < len(geometry.safe_masks):
            return self._held(context, np.zeros_like(labels), targets, "unregistered_trench")
        safe = np.asarray(geometry.safe_masks[index], dtype=bool)
        if safe.shape != image.shape:
            raise ValueError("Registered safe mask and camera image shapes differ")
        if outline_safe_mask is not None:
            if np.shape(outline_safe_mask) != image.shape:
                raise ValueError("Bud outline mask and camera image shapes differ")
            safe = safe | ((labels != 0) & np.asarray(outline_safe_mask, dtype=bool))
        if not safe.any() or strip_image is None or strip_labels is None:
            return self._held(context, np.zeros_like(labels), targets, "missing_bud_strip")
        if np.shape(strip_image) != np.shape(strip_labels) or np.ndim(strip_image) != 2 or np.shape(strip_to_camera_xy) != (2, 3):
            raise ValueError("Bud strip image, labels and camera affine must describe the same strip")
        if stored is not None and stored.index != index:
            stored = None
        if stored is not None and context.time_index == stored.frame.time:
            return self._refresh(stored, targets, aims, config)
        box = stored.frame.box if stored else _crop(safe)
        shifted = np.count_nonzero(safe[box]) != np.count_nonzero(safe)
        if shifted:
            box = _crop(safe)
        frame = _Frame(context, image, labels, safe, box, strip_image, strip_labels, strip_to_camera_xy)
        if strip_safe_mask is None:
            strip_safe_mask = _strip_mask(safe, frame.affine, frame.strip.shape)
        elif np.shape(strip_safe_mask) != frame.strip.shape:
            raise ValueError("Bud strip support and labels must share their registered grid")
        strip = _Frame.registered_strip(context, np.asarray(strip_image), frame.strip, strip_safe_mask)
        # Keep the original camera-space motion proposals for ordinary Raman
        # association. The two all-cell rules need the exact registered native
        # centroids, which can differ after rotation and camera rasterization.
        anchor = stored.anchor if stored else geometry.pose
        observations = list(stored.observations) if stored else []
        for cell in frame.cells.values():
            registered = anchor.apply(geometry.pose.inverse(frame.offset + cell.center, image.shape), image.shape)
            observations.append(bud_motion.Observation(frame.time, cell.label, registered))
        strip_observations = list(stored.strip_observations) if stored else []
        for cell in strip.cells.values():
            strip_observations.append(bud_motion.Observation(frame.time, cell.label, cell.center))
        if stored is None:
            priors, choices, evidence = [], [], []
            for aim in aims:
                state, cell = _seed(frame, aim, config)
                priors.append(state)
                choices.append(Choice(cell, state.aim, cell is not None,
                                      reason="saved_seed" if cell is not None else "unassigned_seed"))
                evidence.append(Evidence(state.center, state.shadow, state.points, "seed"))
            # Existing marks on the same native mask have no unique seed identity.
            owners = [c.outline.label if c.outline is not None else None for c in choices]
            for i, owner in enumerate(owners):
                if owner is not None and owners.count(owner) > 1:
                    choices[i] = Choice(None, priors[i].aim, False, reason="duplicate_seed_ownership")
            edited = {}
        else:
            old = stored.frame
            priors, edited = self._incoming(stored, targets, aims, config)
            if frame.time == old.time + 1 and not shifted:
                links = bud_motion.btrack_links(observations, frame.time, image.shape, self.config_path,
                                                config.aim_step_limit_px) if targets else {}
                axial = bud_motion.neighbor_motion(old.texture, frame.texture) if targets else {}
                evidence = [_transport(old, frame, state, config.aim_step_limit_px, axial) for state in priors]
                models = [links.get(state.seed) for state in priors]
                corrections = {}
                if (any(s.native_label is not None for s in priors)
                        and stored.strip.image.shape == strip.image.shape
                        and min(len(stored.strip.cells), len(strip.cells)) >= 3):
                    strip_links = bud_motion.btrack_links(strip_observations, frame.time, strip.image.shape,
                                                         self.config_path, MAXIMUM_AIM_STEP_PX)
                    matched = bud_neighbors.frame_links(stored.strip, strip, strip_links, _transport)
                    corrections = {s: link for s, link in matched.items()
                                   if link.reason in ("coherent_texture", "flanking_neighbors")}
                choices = assign(frame, priors, evidence, models, config, self.recovery_segment,
                                 corrections=corrections)
            else:
                # A missed observation or new crop cannot supply a consecutive image
                # match. Move the footprint by the walls only and hold the physical aim.
                evidence, choices = [], []
                for state in priors:
                    center = frame.pose.apply(old.pose.inverse(state.center, old.image.shape) + old.offset - frame.offset,
                                              frame.image.shape)
                    shadow = _register_footprint(state.shadow, old, frame)
                    evidence.append(Evidence(center, shadow, np.empty((0, 2)), "walls"))
                    choices.append(Choice(None, state.aim + old.offset - frame.offset, False,
                                          reason="registration_crop_changed" if shifted else "missing_intermediate_frame"))

        states, results, verified = {}, [], set()
        output = np.zeros(image.shape, dtype=np.uint32)
        crop_labels = output[box]
        crop_labels[:] = frame.exact
        recovery_label = int(crop_labels.max(initial=0))
        for i, (target, state, ev, choice) in enumerate(zip(targets, priors, evidence, choices)):
            cell = choice.outline
            trusted = choice.supported and cell is not None and not cell.local
            corrected = choice.neighbor_link
            if trusted or corrected:
                points = bud_motion.seed_landmarks(frame.image, cell.mask) if stored else state.points
                seed = (frame.time, cell.label) if corrected else state.seed
                new_state = TargetState(choice.aim, cell.area, cell.center, cell.mask, points, seed, cell.label)
                if trusted:
                    verified.add(target.token)
            else:
                # A tentative on-cell landing still identifies the native mask
                # the user saw. Let a subsequent neighbor match follow that
                # mask while preserving the independently transported footprint.
                owner = (cell.label if choice.reason == "on_cell_fallback" and cell is not None
                         and not cell.local and frame.exact_at(choice.aim) == cell.label else None)
                new_state = TargetState(choice.aim, cell.area if cell else state.area, ev.center, ev.shadow,
                                        ev.points, state.seed, owner)
            states[target.token] = new_state
            if cell is not None and cell.local:
                recovery_label += 1
                native = cell.mask.repeat(2, axis=0).repeat(2, axis=1)[:crop_labels.shape[0], :crop_labels.shape[1]]
                crop_labels[native & frame.safe] = recovery_label
            motion = None
            if (stored and trusted and i not in edited and target.token in stored.verified
                    and geometry.wall_aligned and getattr(stored.frame, "wall_aligned", False)):
                previous_center = old.pose.inverse(state.center, old.image.shape)
                current_center = frame.pose.inverse(cell.center, frame.image.shape)
                motion = tuple(map(float, current_center - previous_center))
            point = choice.aim + frame.offset
            results.append(TrenchTargetResult(target.token, point, cell is not None, choice.reason, index,
                                              float(np.linalg.norm(point - aims[i])), cell.area if cell else 0.,
                                              choice.iou, edited.get(i, choice.reason), motion))
        frame.wall_aligned = geometry.wall_aligned
        update = TrenchUpdate(np.array([r.point_yx for r in results]).reshape(-1, 2), output, tuple(results),
                              True, geometry.geometry_score, geometry.pose)
        self._positions[context.position] = _Position(
            frame, strip, anchor, observations, strip_observations, states, index, verified, update,
            {t.token: a.copy() for t, a in zip(targets, aims)},
        )
        return update

    @staticmethod
    def _refresh(stored, targets, aims, config):
        """Repeat an acquired frame without advancing motion or overwriting an edit."""
        last = stored.last_update
        frame = stored.frame
        previous = {r.token: r for r in last.results}
        states, results, fresh = {}, [], set()
        for target, aim in zip(targets, aims):
            key = target.token
            result = previous.get(key)
            if result is not None and (np.linalg.norm(aim - result.point_yx) <= .5
                                       or np.linalg.norm(aim - stored.last_inputs[key]) <= .5):
                states[key] = stored.targets[key]
                results.append(result)
                continue
            state, cell = _seed(frame, aim, config)
            states[key] = state
            fresh.add(key)
            results.append(TrenchTargetResult(key, aim.copy(), cell is not None,
                                              "saved_seed" if cell is not None else "unassigned_seed",
                                              stored.index, 0., cell.area if cell else 0., 0., "manual_reseed"))
        # An actual edit supersedes automatically computed ownership. Where two
        # physical marks now occupy one outline, neither can be verified.
        owners = [frame.source_at(r.point_yx - frame.offset) for r in results]
        for i, (result, owner) in enumerate(zip(results, owners)):
            if owner and owners.count(owner) > 1 and any(r.token in fresh and o == owner for r, o in zip(results, owners)):
                states[result.token] = replace(states[result.token], native_label=None)
                results[i] = replace(result, accepted=False, reason="duplicate_seed_ownership",
                                     identity_reason="manual_reseed" if result.token in fresh else "duplicate_seed_ownership",
                                     area_px=0., channel_motion_yx=None)
        if fresh or set(previous) != set(states):
            # Remove recovery masks belonging to deleted or respecified targets.
            labels = np.zeros_like(last.labels)
            labels[frame.box] = frame.exact
            for r in results:
                if r.accepted and r.reason == "recovery_mask":
                    owner = last.labels[tuple(np.floor(r.point_yx).astype(int))]
                    if owner:
                        labels[last.labels == owner] = owner
        else:
            labels = last.labels
        result = replace(last, points_yx=np.array([r.point_yx for r in results]).reshape(-1, 2),
                         results=tuple(results), labels=labels)
        stored.verified = {r.token for r in results if r.accepted and
                           (r.token in fresh or r.token in stored.verified)}
        stored.targets = states
        stored.last_inputs = {t.token: a.copy() if t.token in fresh else stored.last_inputs[t.token]
                              for t, a in zip(targets, aims)}
        stored.last_update = result
        return result

    @staticmethod
    def _incoming(stored, targets, aims, config):
        frame = stored.frame
        old = [stored.targets.get(t.token) for t in targets]
        changed = {i: "manual_reseed" for i, state in enumerate(old) if state is None
                   or np.linalg.norm(frame.offset + state.aim - aims[i]) > .5}
        if changed:
            outlines = [_seed_outline(frame, a - frame.offset, config) for a in aims]
            saved = [cell.label if cell is not None else 0 for cell in outlines]
            if all(saved) and len(set(saved)) == len(saved):
                # An explicit edit can reclaim the prior outline of another target.
                # Follow only that conflict component through distinct observed seeds.
                owned = {r.token for r in stored.last_update.results if r.accepted}
                owners = [frame.exact_at(state.aim) if t.token in owned else 0 for t, state in zip(targets, old)]
                new_tokens = {i for i in changed if old[i] is None}
                pending = list(new_tokens or changed)
                visited = set(pending)
                while pending:
                    i = pending.pop()
                    for j, owner in enumerate(owners):
                        if j not in visited and owner == saved[i]:
                            visited.add(j)
                            changed[j] = "ownership_reanchor"
                            pending.append(j)
        states = [_seed(frame, a, config)[0] if i in changed else old[i] for i, a in enumerate(aims)]
        return states, changed
