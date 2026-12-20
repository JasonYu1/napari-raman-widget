"""Associate native Bud masks between two consecutive wall-registered brightfield strips.

These links describe cell identities. The separate Raman target assignment enforces
aim reachability and native mask ownership at the camera coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import bud_motion
from .bud_association import TargetState
from .cell_identity import DISTANCE_PENALTY_PER_PX2


_MAX_STEP = 35.


@dataclass(frozen=True)
class CellLink:
    destination: int
    reason: str
    strong: bool
    iou: float
    score: float = 0.
    landmarks: int = 0
    agreement: float = 0.


def _base_proposals(old, new, model, transport, axial):
    """Score every viable mask, including cells without a Raman target."""
    proposals = {}
    for source, cell in old.cells.items():
        points = bud_motion.seed_landmarks(old.image, cell.mask)
        seed = (old.time, source)
        state = TargetState(cell.center, cell.area, cell.center, cell.mask, points, seed)
        ev = transport(old, new, state, _MAX_STEP, axial)
        if ev.shadow is None or not ev.shadow.any():
            continue
        prior_area = np.count_nonzero(ev.shadow)
        yx = np.floor(ev.points[:, ::-1] / 2).astype(int)
        yx = yx[np.all((yx >= 0) & (yx < new.grid.shape), axis=1)]
        for dest, candidate in new.cells.items():
            ratio = candidate.area / cell.area
            distance = np.linalg.norm(candidate.center - cell.center)
            if not .50 <= ratio <= 2.50 or (distance > _MAX_STEP and ev.axial_target != dest):
                continue
            if ev.axial_target is not None and ev.axial_target != dest:
                continue

            hit = np.count_nonzero(ev.shadow & candidate.mask)
            iou = hit / (prior_area + candidate.count - hit)
            coverage = min(hit / prior_area, hit / candidate.count)
            n = len(yx)
            votes = np.count_nonzero(candidate.mask[yx[:, 0], yx[:, 1]])
            agreement = votes / max(1, n)
            error = np.linalg.norm(candidate.center - ev.center)
            model_agrees = model.get(seed) == dest
            supported = (
                coverage >= .50 and iou >= .30 and (n < 4 or agreement >= .55)
                and ((n >= 3 and agreement >= .55) or ev.method == "brightfield" or model_agrees or iou >= .60)
            )
            if ev.axial_target is not None and (iou < .40 or n < 4 or agreement < .70):
                continue
            tentative = model_agrees and iou >= .25 and coverage >= .32 and error <= 10 and (n < 3 or agreement >= .45)
            if not (supported or tentative):
                continue
            score = (2 * iou + .65 * agreement + .20 * model_agrees
                     - DISTANCE_PENALTY_PER_PX2 * distance**2 - .002 * error**2 - .22 * abs(np.log(ratio)))
            reason = "btrack_image" if model_agrees else "image"
            if ev.axial_target == dest:
                score += .20
                reason = "neighbor_push"
            proposals[source, dest] = CellLink(dest, reason, bool(supported), float(iou), float(score), n, agreement)
    return proposals


def _contradicts_order(old, new, first, second):
    a, b = old.cells[first[0]].center, new.cells[first[1]].center
    c, d = old.cells[second[0]].center, new.cells[second[1]].center
    return (max(abs(a[0] - c[0]), abs(b[0] - d[0])) <= 9
            and min(abs(a[1] - c[1]), abs(b[1] - d[1])) >= 10
            and (a[1] - c[1]) * (b[1] - d[1]) < 0)


def _exclusive_links(old, new, proposals):
    if not proposals:
        return {}
    sources, destinations = list(old.cells), list(new.cells)
    rows = {s: i for i, s in enumerate(sources)}
    cols = {d: i for i, d in enumerate(destinations)}
    # Each source can also take an unassigned slot at zero weight.
    weights = np.full((len(sources), len(destinations) + len(sources)), -np.inf)
    weights[:, len(destinations):] = 0
    for (s, d), link in proposals.items():
        weights[rows[s], cols[d]] = max(.001, (4 if link.strong else .4) + link.score)

    def supported_crossing(pair):
        edge = proposals[pair]
        return edge.strong and edge.landmarks >= 4 and edge.agreement >= .80 and edge.iou >= .60

    while True:
        assigned_rows, assigned_cols = linear_sum_assignment(-weights)
        pairs = [(sources[i], destinations[j]) for i, j in zip(assigned_rows, assigned_cols)
                 if j < len(destinations) and weights[i, j] > 0]
        blocked = set()
        for earlier, later in combinations(pairs, 2):
            if (_contradicts_order(old, new, earlier, later)
                    and not (supported_crossing(earlier) and supported_crossing(later))):
                # Prefer the earlier row when weights tie, as in the saved replay.
                blocked.add(min((later, earlier), key=lambda pair: weights[rows[pair[0]], cols[pair[1]]]))
        if not blocked:
            return {s: proposals[s, d] for s, d in pairs}
        for s, d in blocked:
            weights[rows[s], cols[d]] = -np.inf


def _descriptors(frame):
    # The existing axial-push rule uses >=300-pixel cells; the two new rules
    # also inspect smaller segmented buds down to 50 native pixels.
    cells, texture = frame.texture
    descriptors = {cell.label: cell for cell in cells if cell.label in frame.cells}
    for label, cell in frame.cells.items():
        if label not in descriptors and cell.area >= 50:
            y, x = np.nonzero(frame.exact == label)
            descriptors[label] = bud_motion._StripCell(label, x, y, x.mean(), y.mean())
    return descriptors, texture


def _aligned_iou(a, b):
    x = a.x + int(round(b.center_x - a.center_x))
    y = a.y + int(round(b.center_y - a.center_y))
    # Restrict translated pixels to the destination bounds before flattening;
    # a negative x coordinate must never wrap into the preceding row.
    in_box = (x >= b.x.min()) & (x <= b.x.max()) & (y >= b.y.min()) & (y <= b.y.max())
    stride = int(b.x.max()) + 1
    hit = np.intersect1d(y[in_box] * stride + x[in_box], b.y * stride + b.x, assume_unique=True).size
    return hit / (len(a.x) + len(b.x) - hit)


class _TextureEvidence:
    def __init__(self, old, new):
        self.prior, self.before = _descriptors(old)
        self.current, self.after = _descriptors(new)
        self._scores = {}
        self._overlaps = {}

    def score(self, source, dest):
        key = (source, dest)
        if key not in self._scores:
            a, b = self.prior[source], self.current[dest]
            forward = bud_motion._match_texture(a, b, self.before, self.after)
            reverse = bud_motion._match_texture(b, a, self.after, self.before)
            self._scores[key] = (None if forward is None or reverse is None
                                 else min(forward.correlation, reverse.correlation))
        return self._scores[key]

    def overlap(self, source, dest):
        key = (source, dest)
        if key not in self._overlaps:
            self._overlaps[key] = _aligned_iou(self.prior[source], self.current[dest])
        return self._overlaps[key]


@dataclass(frozen=True)
class _Anchor:
    source: int
    destination: int
    x: float
    new_x: float
    dx: float
    dy: float
    score: float
    iou: float


def _anchors(evidence):
    scores = {}
    for s, a in evidence.prior.items():
        for d, b in evidence.current.items():
            if abs(b.center_x - a.center_x) <= 48 and abs(b.center_y - a.center_y) <= 18:
                score = evidence.score(s, d)
                if score is not None:
                    scores[s, d] = score
    anchors = []
    for (s, d), score in scores.items():
        a, b = evidence.prior[s], evidence.current[d]
        dx, dy = b.center_x - a.center_x, b.center_y - a.center_y
        if score < .40 or abs(dx) < 8 or np.hypot(dx, dy) > _MAX_STEP or not .70 <= len(b.x) / len(a.x) <= 1.43:
            continue
        alternative = max((q for (ss, dd), q in scores.items() if (ss == s) != (dd == d)), default=-1.)
        if score - alternative < .12:
            continue
        iou = evidence.overlap(s, d)
        if iou >= .72:
            anchors.append(_Anchor(s, d, a.center_x, b.center_x, dx, dy, score, iou))
    return anchors, scores


def _coherent_links(evidence, links):
    """Correct an incumbent only with uniquely reciprocal texture and two independent neighbors."""
    anchors, scores = _anchors(evidence)
    if len(anchors) < 3:
        return links
    owners = {edge.destination: s for s, edge in links.items()}
    corrections = {}
    for a in anchors:
        existing = links.get(a.source)
        incumbent = owners.get(a.destination)
        if incumbent == a.source:
            continue
        alternative = max(scores.get((a.source, existing.destination), -1.) if existing else -1.,
                          scores.get((incumbent, a.destination), -1.))
        if a.score - alternative < .20:
            continue
        neighbors = [b for b in anchors if b.source != a.source and b.destination != a.destination
                     and 0 < abs(a.x - b.x) <= 115 and (a.x - b.x) * (a.new_x - b.new_x) > 0
                     and abs(a.dx - b.dx) <= 7 and abs(a.dy - b.dy) <= 7]
        if len(neighbors) >= 2 and sum(b.score >= .55 for b in [a, *neighbors]) >= 2:
            corrections[a.source] = CellLink(a.destination, "coherent_texture", True, a.iou, a.score)
    if not corrections:
        return links
    taken = {c.destination for c in corrections.values()}
    remaining = {s: link for s, link in links.items() if s not in corrections and link.destination not in taken}
    return {**remaining, **corrections}


def _stable_flank(source, link, evidence):
    dest = link.destination
    if not link.strong or source not in evidence.prior or dest not in evidence.current:
        return False
    ratio = len(evidence.current[dest].x) / len(evidence.prior[source].x)
    if not .65 <= ratio <= 1.55:
        return False
    score = evidence.score(source, dest)
    return score is not None and score >= .42 and evidence.overlap(source, dest) >= .68


def _single_between(cells, left, right):
    within = [label for label, cell in cells.items() if left < cell.center[1] < right]
    return within[0] if len(within) == 1 else None


def _flanking_links(old, new, evidence, links):
    occupied = {link.destination for link in links.values()}
    if len(links) == len(old.cells) or len(occupied) == len(new.cells):
        return links
    stable = [s for s, link in links.items() if _stable_flank(s, link, evidence)]
    stable.sort(key=lambda s: old.cells[s].center[1])
    ordered = sorted(stable, key=lambda s: new.cells[links[s].destination].center[1])
    ranks = {s: i for i, s in enumerate(ordered)}
    result = dict(links)
    for left, right in zip(stable, stable[1:]):
        if ranks[right] != ranks[left] + 1:
            continue
        lo, hi = old.cells[left].center[1], old.cells[right].center[1]
        new_lo, new_hi = (new.cells[links[s].destination].center[1] for s in (left, right))
        width, new_width = hi - lo, new_hi - new_lo
        if not 26 <= width <= 125 or not .75 <= new_width / width <= 1.30:
            continue
        s = _single_between(old.cells, lo, hi)
        d = _single_between(new.cells, new_lo, new_hi)
        if s in result or d in occupied or s not in evidence.prior or d not in evidence.current:
            continue
        a, b = old.cells[s], new.cells[d]
        if not .55 <= b.area / a.area <= 1.80:
            continue
        prior_rank = (a.center[1] - lo) / width
        new_rank = (b.center[1] - new_lo) / new_width
        shift = abs(new_rank - prior_rank)
        if min(prior_rank, 1 - prior_rank, new_rank, 1 - new_rank) < .12 or shift > .12 or shift * new_width > 8:
            continue
        dy, dx = b.center - a.center
        if np.hypot(dx, dy) > _MAX_STEP or abs(dy) > min(16., 2. + np.sqrt(min(a.area, b.area) / np.pi)):
            continue
        iou = evidence.overlap(s, d)
        if iou >= .52:
            result[s] = CellLink(d, "flanking_neighbors", False, iou, iou)
            occupied.add(d)
    return result


def frame_links(old, new, model, transport, *, axial=None):
    """Return one-to-one native strip links keyed by the preceding frame's label.

    Both frames must be expressed on the registered strip pixel grid, with no
    camera rotation/translation remaining. `model` contains btrack's causal
    source-to-current proposals, and `transport` is the Raman landmark/outline
    transport routine. Supply all segmented cells, including unmarked neighbors.
    """
    if new.time != old.time + 1 or not old.cells or not new.cells:
        return {}
    if axial is None:
        axial = bud_motion.neighbor_motion(old.texture, new.texture)
    links = _exclusive_links(old, new, _base_proposals(old, new, model, transport, axial))
    if min(len(old.cells), len(new.cells)) < 3:
        return links
    evidence = _TextureEvidence(old, new)
    if min(len(evidence.prior), len(evidence.current)) >= 3:
        links = _coherent_links(evidence, links)
    return _flanking_links(old, new, evidence, links)
