"""Associate Raman marks jointly, keeping tentative aims separate from trusted footprints."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
import warnings

import numpy as np
from scipy import ndimage as ndi

from .cell_identity import DISTANCE_PENALTY_PER_PX2
from .cellpose_segmentation import DEFAULT_CELLPOSE_DIAMETER_PX
from .mask_identity import _fractional_edge_points


@dataclass(eq=False)
class Outline:
    label: int | tuple
    mask: np.ndarray
    center: np.ndarray
    area: int
    local: bool = False
    count: int = field(init=False)

    def __post_init__(self):
        self.count = int(np.count_nonzero(self.mask))

    def contains(self, point):
        y, x = np.floor(point / 2).astype(int)
        return 0 <= y < self.mask.shape[0] and 0 <= x < self.mask.shape[1] and bool(self.mask[y, x])


@dataclass
class TargetState:
    aim: np.ndarray
    area: float | None
    center: np.ndarray
    shadow: np.ndarray | None
    points: np.ndarray
    seed: tuple[int, int] | None
    # Native label owned on the immediately preceding frame. A parked aim can
    # coincide with an unrelated cell and must never establish this ownership.
    native_label: int | None = None


@dataclass
class Evidence:
    center: np.ndarray
    shadow: np.ndarray | None
    points: np.ndarray
    method: str
    axial_target: int | None = None


@dataclass(eq=False)
class Choice:
    outline: Outline | None
    aim: np.ndarray
    supported: bool
    score: float = 0.
    iou: float = 0.
    reason: str = ""
    native_owner: int = 0

    @property
    def neighbor_link(self):
        return self.reason in ("coherent_texture", "coherent_texture_edge", "flanking_neighbors")


def _landing(frame, cell, previous, center, supported, radius):
    def interior(p):
        pixel = frame.sampling_pixel(p)
        if np.any(pixel < 0) or np.any(pixel >= frame.image.shape):
            return False
        return frame.safe[tuple(pixel)] and cell.contains(p) and cell.contains(pixel)

    center_ok = supported and np.linalg.norm(cell.center - previous) <= radius and interior(cell.center)
    previous_ok = not supported and interior(previous)
    if center_ok and (cell.local or frame.exact_at(cell.center) == cell.label):
        return cell.center
    if previous_ok and (cell.local or frame.exact_at(previous) == cell.label):
        return previous
    low = np.maximum(0, np.ceil(previous - radius).astype(int))
    high = np.minimum(frame.image.shape, np.floor(previous + radius).astype(int) + 1)
    if np.any(high <= low):
        return None
    yy, xx = np.ogrid[low[0]:high[0], low[1]:high[1]]
    box = np.s_[low[0]:high[0], low[1]:high[1]]
    inside = cell.mask[yy // 2, xx // 2] & frame.safe[box]
    inside &= (yy - previous[0]) ** 2 + (xx - previous[1]) ** 2 <= radius ** 2
    # A normalized integer coordinate can round back just below the original
    # camera pixel. Verify the sample the acquisition engine actually reads.
    axes = []
    for axis in range(2):
        coordinate = np.arange(low[axis], high[axis]) + frame.offset[axis]
        value = np.floor(coordinate / frame.normalization[axis] * frame.normalization[axis]).astype(int)
        axes.append(value - frame.offset[axis])
    sampled_y, sampled_x = axes
    inside &= (sampled_y >= 0)[:, None] & (sampled_x >= 0)[None, :]
    sampled = np.ix_(np.maximum(0, sampled_y), np.maximum(0, sampled_x))
    inside &= frame.safe[sampled] & cell.mask[sampled[0] // 2, sampled[1] // 2]
    pixels = np.argwhere(inside) + low
    if not len(pixels):
        p = _fractional_edge_points(cell.mask, frame.safe, previous, radius).get(1)
        if p is not None:
            upper = np.floor(p) + 1 + frame.offset
            p = np.minimum(p, upper - 8 * np.spacing(upper) - frame.offset)
            if (np.linalg.norm(p - previous) <= radius and interior(p)
                    and (cell.local or frame.exact_at(p) == cell.label)):
                return p
        return None
    grid = pixels // 2
    # Test erosion only at reachable pixels rather than eroding the whole frame.
    y, x = grid.T
    deep = (y > 0) & (x > 0) & (y < cell.mask.shape[0] - 1) & (x < cell.mask.shape[1] - 1)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        deep &= cell.mask[np.clip(y + dy, 0, cell.mask.shape[0] - 1), np.clip(x + dx, 0, cell.mask.shape[1] - 1)]
    sample = pixels[deep] if deep.any() else pixels
    target = cell.center if supported else center
    aim = sample[np.argmin(np.sum((sample - target) ** 2, axis=1))].astype(float)
    # If the chosen association-grid center or edge straddled the native
    # outline, use the nearest reachable native pixel, retaining the same cell.
    if cell.local or (not (center_ok or previous_ok) and frame.exact_at(aim) == cell.label):
        return aim
    sample = np.argwhere(inside & (frame.exact[box] == cell.label) & (frame.exact[sampled] == cell.label)) + low
    return sample[np.argmin(np.sum((sample - target) ** 2, axis=1))].astype(float) if len(sample) else None


def candidates(frame, state, ev, model, neighbors, config, local=()):
    low, high = config.minimum_cell_area_px, config.maximum_cell_area_px
    if state.area is not None:
        low = max(low, config.minimum_retained_area(state.area))
        high = min(high, config.maximum_area_ratio * state.area)
    points = np.floor(ev.points[:, ::-1] / 2).astype(int)
    points = points[np.all((points >= 0) & (points < frame.grid.shape), axis=1)]
    n = len(points)
    nprior = np.count_nonzero(ev.shadow) if ev.shadow is not None else 0
    choices = []
    for cell in (*frame.cells.values(), *local):
        if not low <= cell.area <= high or np.linalg.norm(cell.center - state.aim) > config.aim_step_limit_px + np.sqrt(cell.area):
            continue
        hit = np.count_nonzero(cell.mask & ev.shadow) if nprior else 0
        iou = hit / (cell.count + nprior - hit)
        votes = int(np.count_nonzero(cell.mask[points[:, 0], points[:, 1]])) if n else 0
        fraction = votes / max(1, n)
        predicted = frame.cells.get(model)
        agrees = predicted is cell or (predicted is not None and predicted.contains(cell.center)
                                       and cell.contains(predicted.center))
        supported = (nprior > 0 and hit >= .5 * nprior and hit >= .5 * cell.count and iou >= .30
                     and (n < 4 or fraction >= .55)
                     and ((fraction >= .55 and n >= 3) or ev.method == "brightfield" or agrees or iou >= .6))
        if supported and any(o.shadow is not None and np.count_nonzero(o.shadow & cell.mask) >
                             .55 * np.count_nonzero(o.shadow) for o in neighbors):
            supported = False
        if not nprior and agrees and cell.contains(ev.center):
            supported = True
        if cell.local and not (supported and ((n >= 3 and fraction >= .60)
                                              or (ev.method == "brightfield" and iou >= .60))):
            continue
        aim = _landing(frame, cell, state.aim, ev.center, supported, config.aim_step_limit_px)
        if aim is None:
            continue
        supported = supported and np.linalg.norm(aim - cell.center) <= .01
        step_sq = np.sum((aim - state.aim) ** 2)
        score = (2 * iou + .65 * fraction + .20 * agrees + .12 * (not cell.local)
                 - DISTANCE_PENALTY_PER_PX2 * step_sq - .002 * np.sum((cell.center - ev.center) ** 2))
        if state.area:
            score -= .22 * abs(np.log(cell.area / state.area))
        if ev.axial_target is not None and (cell.label != ev.axial_target or iou < .40 or n < 4 or votes < .70 * n):
            continue
        if cell.local:
            reason = "recovery_mask"
        elif not supported:
            reason = "on_cell_fallback"
        elif ev.axial_target is not None:
            reason = "trench_neighbors"
        else:
            reason = "btrack_and_image" if predicted is cell else "image_supported_outline"
        choices.append(Choice(cell, aim, bool(supported), float(score), float(iou), reason, frame.source_at(aim)))
    choices.sort(key=lambda c: (c.supported, c.score), reverse=True)
    choices.append(Choice(None, state.aim, False, reason="held_at_previous_aim", native_owner=frame.source_at(state.aim)))
    return choices


def _occupied(frame, cell):
    if cell.local:
        return cell.mask
    shape = np.array(cell.mask.shape) * 2
    native = np.zeros(shape, bool)
    h, w = frame.exact.shape
    native[:h, :w] = frame.exact == cell.label
    return native.reshape(cell.mask.shape[0], 2, cell.mask.shape[1], 2).any(axis=(1, 3))


def _choose(frame, rows):
    if not rows:
        return []

    @lru_cache(maxsize=None)
    def occupied(outline):
        return _occupied(frame, outline)

    @lru_cache(maxsize=None)
    def compatible(a, b):
        if a.outline is None and b.outline is None:
            return True
        if a.native_owner and a.native_owner == b.native_owner:
            return False
        if a.outline is None:
            return not b.outline.contains(a.aim)
        if b.outline is None:
            return not a.outline.contains(b.aim)
        if not a.outline.local and not b.outline.local:
            return a.outline.label != b.outline.label
        return not np.any(occupied(a.outline) & occupied(b.outline))

    def value(choice):
        # Preserve verified Raman ownership first. Among equally verified
        # solutions, prefer the registered all-cell match over generic fallback.
        return np.array([int(choice.supported), int(choice.neighbor_link),
                         int(choice.outline is not None), choice.score])

    maxima = np.asarray([max((tuple(value(c)) for c in row)) for row in rows])
    suffix = np.vstack((maxima[::-1].cumsum(axis=0)[::-1], np.zeros(4)))
    best_score, best = None, []

    def visit(index, chosen, score):
        nonlocal best_score, best
        if best_score is not None and tuple(score + suffix[index]) <= best_score:
            return
        if index == len(rows):
            best_score, best = tuple(score), chosen.copy()
            return
        for choice in rows[index]:
            if all(compatible(choice, selected) for selected in chosen):
                chosen.append(choice)
                visit(index + 1, chosen, score + value(choice))
                chosen.pop()

    visit(0, [], np.zeros(4))
    return best


def _recovery_crop(frame, ev, method):
    if ev.shadow is None or not ev.shadow.any() or ev.method == "walls":
        return None
    pixels = np.transpose(np.nonzero(ev.shadow)) * 2.
    if len(pixels) < 3:
        return None
    if method == "width":
        width = 4 * np.sqrt(max(0., np.linalg.eigvalsh(np.cov(pixels.T, bias=True))[0]))
    elif method == "equivalent":
        width = 2 * np.sqrt(4 * len(pixels) / np.pi)
    else:
        width = DEFAULT_CELLPOSE_DIAMETER_PX
    diameter = int(np.clip(4 * np.rint(width / 4), 12, 64))
    half = max(56, diameter + 16)
    low = np.maximum(0, 2 * ((np.rint(ev.center).astype(int) - half) // 2))
    high = np.minimum(frame.image.shape, low + 2 * half)
    return None if np.any(high - low < 2 * diameter) else (tuple(low), tuple(high), diameter)


def _recovered_outlines(frame, ev, key, labels):
    (y, x), (yy, xx), diameter = key
    raw, safe = labels[1::2, 1::2], frame.safe[y:yy, x:xx][1::2, 1::2]
    cells = []
    for label in np.unique(raw):
        if not label:
            continue
        whole = raw == label
        clipped = whole & safe
        if 2 * np.count_nonzero(clipped) < np.count_nonzero(whole):
            continue
        components, count = ndi.label(clipped)
        for index in range(1, count + 1):
            region = components == index
            center = (np.asarray(ndi.center_of_mass(region)) + .5) * 2 - .5 + [y, x]
            if np.linalg.norm(center - ev.center) > diameter:
                continue
            mask = np.zeros(frame.grid.shape, bool)
            h, w = region.shape
            mask[y // 2:y // 2 + h, x // 2:x // 2 + w] = region
            cells.append(Outline((key, int(label), index), mask, center, 4 * np.count_nonzero(region), True))
    return cells


def _trim(frame, cell, others):
    mask = cell.mask
    touched = []
    for choice in others:
        owner = choice.outline
        if not choice.supported or owner is None:
            continue
        occupied = _occupied(frame, owner)
        shared = np.count_nonzero(mask & occupied)
        if not shared:
            continue
        pixel = np.floor(cell.center / 2).astype(int)
        if (shared > .10 * min(cell.count, np.count_nonzero(occupied))
                or cell.contains(choice.aim) or occupied[tuple(pixel)]):
            return None
        mask = mask & ~occupied
        touched.append(owner.label)
    if not touched:
        return cell
    if ndi.label(mask)[1] != 1:
        return None
    center = (np.asarray(ndi.center_of_mass(mask)) + .5) * 2 - .5
    return Outline((cell.label, tuple(touched)), mask, center, 4 * np.count_nonzero(mask), True)


def _corrected_choices(frame, state, link, config):
    """Land only on the linked native mask or hold the physical aim."""
    held = Choice(None, state.aim, False, reason="neighbor_destination_unavailable",
                  native_owner=frame.source_at(state.aim))
    cell = frame.cells.get(link.destination)
    if cell is None or state.area is None:
        return [held]
    low = max(config.minimum_cell_area_px, config.minimum_retained_area(state.area))
    high = min(config.maximum_cell_area_px, config.maximum_area_ratio * state.area)
    if not low <= cell.area <= high:
        return [held]
    aim = _landing(frame, cell, state.aim, cell.center, True, config.aim_step_limit_px)
    if aim is None or frame.exact_at(aim) != cell.label:
        return [held]
    centered = np.linalg.norm(aim - cell.center) <= .01
    reason = "coherent_texture_edge" if link.strong and not centered else link.reason
    # The landing itself is legal. The joint assignment can now reject it only
    # to preserve another Raman mark's ownership.
    held.reason = "neighbor_destination_reserved"
    return [Choice(cell, aim, link.strong and centered, link.score, link.iou, reason, cell.label), held]


def assign(frame, states, evidence, models, config, segment, *, corrections=None):
    others = [[e for j, e in enumerate(evidence) if j != i] for i in range(len(evidence))]
    corrections = corrections or {}
    owners = Counter(s.native_label for s in states)
    plans = []
    for state, ev, model, neighbors in zip(states, evidence, models, others):
        link = corrections.get(state.native_label)
        if link is None:
            plans.append(candidates(frame, state, ev, model, neighbors, config))
        elif owners[state.native_label] == 1:
            plans.append(_corrected_choices(frame, state, link, config))
        else:
            plans.append([Choice(None, state.aim, False, reason="duplicate_seed_ownership",
                                 native_owner=frame.source_at(state.aim))])
    selected = _choose(frame, plans)
    if segment is None:
        return selected
    extras = [{} for _ in states]
    cache = {}
    for method in ("width", "equivalent", "standard"):
        if all(c.supported or s.native_label in corrections for c, s in zip(selected, states)):
            break
        added = False
        for i, choice in enumerate(selected):
            if choice.supported or states[i].native_label in corrections:
                continue
            key = _recovery_crop(frame, evidence[i], method)
            if key is None:
                continue
            if key not in cache:
                (y, x), (yy, xx), diameter = key
                crop = frame.image[y:yy, x:xx]
                try:
                    raw = np.asarray(segment(crop, diameter))
                    if raw.shape != crop.shape or not np.issubdtype(raw.dtype, np.integer):
                        raise ValueError("local Cellpose returned an invalid label image")
                except Exception as error:
                    warnings.warn(f"Local Cellpose recovery unavailable for this frame: {error}", RuntimeWarning)
                    return selected
                cache[key] = raw
            peers = [c for j, c in enumerate(selected) if j != i]
            for raw in _recovered_outlines(frame, evidence[i], key, cache[key]):
                cell = _trim(frame, raw, peers)
                if cell is not None and cell.label not in extras[i]:
                    extras[i][cell.label] = cell
                    added = True
            if extras[i]:
                plans[i] = candidates(frame, states[i], evidence[i], models[i], others[i], config, extras[i].values())
        if added:
            selected = _choose(frame, plans)
    return selected
