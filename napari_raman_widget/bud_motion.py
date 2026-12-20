"""Causal motion evidence for tracking cells in a wall-registered bud strip."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi


def _gray(image, low, high):
    return np.rint(np.clip((image.astype(np.float32) - low) * (255 / max(high - low, 1)), 0, 255)).astype(np.uint8)


def seed_landmarks(image, mask):
    """Measure corners inside the eroded cell footprint, in camera-crop XY."""
    y, x = np.nonzero(mask)
    if not len(y):
        return np.empty((0, 2))
    y0, x0 = np.maximum(0, 2 * np.array([y.min(), x.min()]) - 5)
    y1, x1 = np.minimum(image.shape, 2 * np.array([y.max() + 1, x.max() + 1]) + 5)
    patch = image[y0:y1, x0:x1]
    interior = np.repeat(np.repeat(mask, 2, axis=0), 2, axis=1)[y0:y1, x0:x1]
    corners = cv2.goodFeaturesToTrack(
        _gray(patch, *np.percentile(patch, [.7, 99.3])),
        maxCorners=80, qualityLevel=.007, minDistance=4, blockSize=5,
        mask=cv2.erode(interior.astype(np.uint8), np.ones((5, 5), np.uint8)),
    )
    return np.empty((0, 2)) if corners is None else corners[:, 0] + [x0, y0]


def track_landmarks(before, after, points, translation_yx=None):
    """Return previous and current XY of forward/backward-consistent corners."""
    empty = np.empty((0, 2))
    if not len(points):
        return empty, empty
    guided = translation_yx is not None
    expected = points + translation_yx[::-1] if guided else points
    pad = 48 if guided else 58
    low = np.maximum(0, np.floor(np.minimum(points.min(0), expected.min(0))).astype(int) - pad)
    high = np.minimum(before.shape[::-1], np.ceil(np.maximum(points.max(0), expected.max(0))).astype(int) + pad + 1)
    if np.any(high - low < 5):
        return empty, empty
    x, y = low
    xx, yy = high
    a, b = before[y:yy, x:xx], after[y:yy, x:xx]
    limits = np.percentile(np.stack((a, b)), [.7, 99.3])
    a, b = _gray(a, *limits), _gray(b, *limits)
    old = (points - low).astype(np.float32).reshape(-1, 1, 2)
    initial = (expected - low).astype(np.float32).reshape(-1, 1, 2) if guided else None
    options = dict(winSize=(19, 19), maxLevel=2 if guided else 3,
                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW if guided else 0)
    new, success, _ = cv2.calcOpticalFlowPyrLK(a, b, old, initial.copy() if guided else None, **options)
    if new is None:
        return empty, empty
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(b, a, new, old.copy() if guided else None, **options)
    if back is None:
        return empty, empty
    keep = (success[:, 0] > 0) & (reverse[:, 0] > 0) & (np.linalg.norm(back[:, 0] - old[:, 0], axis=1) < 1)
    if guided:
        keep &= np.linalg.norm(new[:, 0] - initial[:, 0], axis=1) <= 7
    return points[keep], new[keep, 0] + low


@dataclass(frozen=True)
class _StripCell:
    label: int
    x: np.ndarray
    y: np.ndarray
    center_x: float
    center_y: float


def describe_strip(image, labels):
    """Extract texture and pixel support in stationary tip-to-opening axes."""
    image = np.asarray(image, dtype=np.float32)
    cells = []
    for label, box in enumerate(ndi.find_objects(labels), 1):
        if box is None:
            continue
        y, x = np.where(labels[box] == label)
        if len(x) < 300:
            continue
        y += box[0].start
        x += box[1].start
        cells.append(_StripCell(label, x, y, float(x.mean()), float(y.mean())))
    return sorted(cells, key=lambda cell: cell.center_x), image - cv2.GaussianBlur(image, (0, 0), 4)


@dataclass(frozen=True)
class _AxialMatch:
    source: int
    target: int
    x: float
    du: float
    dv: float
    correlation: float
    score: float


def _match_texture(a, b, before, after):
    du, dv = b.center_x - a.center_x, b.center_y - a.center_y
    ratio = len(b.x) / len(a.x)
    if abs(du) > 70 or abs(dv) > 18 or not .5 <= ratio <= 2.5:
        return None
    stride = 3 if len(a.x) > 450 else 1
    x, y = a.x[::stride], a.y[::stride]
    best = -1.0
    for u in (-2, 0, 2):
        for v in (-2, 0, 2):
            xx, yy = x + round(du) + u, y + round(dv) + v
            good = (yy >= 0) & (xx >= 0) & (yy < after.shape[0]) & (xx < after.shape[1])
            if good.mean() < .85:
                continue
            old, new = before[y[good], x[good]], after[yy[good], xx[good]]
            old, new = old - old.mean(), new - new.mean()
            correlation = float(old @ new / max(1.e-8, np.linalg.norm(old) * np.linalg.norm(new)))
            best = max(best, correlation)
    score = best - .16 * abs(np.log(ratio)) - .006 * abs(dv) - .00065 * abs(du) + .025 * np.tanh(du / 15)
    return _AxialMatch(a.label, b.label, a.center_x, du, dv, best, score)


def neighbor_motion(old, current):
    """Large axial moves require reciprocal matches and two independent local neighbors."""
    old_cells, before = old
    new_cells, after = current
    pairs = [match for a in old_cells for b in new_cells if (match := _match_texture(a, b, before, after))]
    anchors = []
    strong = set()
    for match in pairs:
        if match.correlation < .30 or abs(match.du) < 16:
            continue
        forward = max((m.score for m in pairs if m.source == match.source and m.target != match.target), default=-1)
        reverse = max((m.score for m in pairs if m.target == match.target and m.source != match.source), default=-1)
        if match.score - forward >= .04 and match.score - reverse >= .035:
            anchors.append(match)
            if match.correlation >= .42 and match.score - forward >= .12 and match.score - reverse >= .07:
                strong.add(match.source)
    motion = {}
    for match in anchors:
        near = [m for m in anchors if m.source != match.source and 0 < abs(m.x - match.x) <= 115
                and (match.x - m.x) * (match.x + match.du - m.x - m.du) > 0 and abs(match.du - m.du) <= 9]
        if len(near) >= 2 and sum(m.source in strong for m in (match, *near)) >= 2:
            motion[match.source] = (match.target, float(np.median([m.du for m in near])), match.dv)
    return motion


@dataclass(frozen=True)
class Observation:
    time: int
    label: int
    reference_yx: np.ndarray


def btrack_links(observations, now, shape, config_path: Path, radius):
    """Map seeds to current labels using only detections acquired through this frame."""
    if len({o.time for o in observations}) < 2 or not any(o.time == now for o in observations):
        return {}
    import btrack

    start = observations[0].time
    y, x = np.stack([o.reference_yx for o in observations]).T / 2

    def bounds(values, length):
        return min(0., float(values.min()) - 1), max(length / 2, float(values.max()) + 1)

    with btrack.BayesianTracker(verbose=False) as tracker:
        tracker.configure(config_path)
        tracker.max_search_radius = radius / 2
        tracker.volume = (bounds(x, shape[1]), bounds(y, shape[0]), (-100_000, 100_000))
        tracker.append(dict(t=np.array([o.time - start for o in observations]), x=x, y=y, z=np.zeros(len(x))))
        tracker.track(step_size=100, tracking_updates=["MOTION"])
        # btrack 0.7 can stop one step early on a three-frame prefix.
        if not any(i >= 0 and observations[i].time == now for track in tracker.refs for i in track):
            tracker.step(1)
        tracker.optimise(options={**tracker.configuration.optimizer_options, "msg_lev": "GLP_MSG_OFF"})
        tracks = tracker.refs
    links = {}
    for track in tracks:
        real = [observations[i] for i in track if i >= 0]
        latest = next((o.label for o in real if o.time == now), None)
        if latest is not None:
            links.update({(o.time, o.label): latest for o in real})
    return links
