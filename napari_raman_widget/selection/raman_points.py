"""Napari display for verified and uncertain Raman cell targets."""

from __future__ import annotations

from collections import Counter
from itertools import count

import numpy as np
from napari_broadcastable_points import BroadcastablePoints


class RamanCellPoints(BroadcastablePoints):
    """Show uncertain aims in yellow without changing the underlying point style."""

    def __init__(self, *args, **kwargs):
        self._trench_verified: dict[int, set[int]] = {}
        self._trench_position_index = 1
        self._next_revision = count()
        self._point_revisions: tuple[int, ...] = ()
        self._revision_rows: np.ndarray | None = None
        self._removing: tuple[int, ...] = ()
        super().__init__(*args, **kwargs)
        self.events.data.connect(self._point_data_changed)

    def _point_data_changed(self, event):
        if self._revision_rows is None:
            return
        action = getattr(event, "action", None)
        if action == "removing":
            self._removing = tuple(event.data_indices)
        elif action == "removed":
            self.trench_point_revisions()
            self._removing = ()
        elif action in (None, "added", "changed"):
            self.trench_point_revisions()

    def trench_point_revisions(self) -> tuple[int, ...]:
        """Snapshot revisions for live rows. New, edited or replaced points get a new revision."""
        rows = self.data
        if self._revision_rows is None:
            self._revision_rows = rows.copy()
            self._point_revisions = tuple(next(self._next_revision) for _ in rows)
            return self._point_revisions
        # Napari may redraw before its REMOVED event. Use the indices from
        # REMOVING so identical rows retain the right revision after deletion.
        if self._removing and len(self._revision_rows) - len(self._removing) == len(rows):
            removed = set(self._removing)
            keep = [i for i in range(len(self._revision_rows)) if i not in removed]
            self._revision_rows = self._revision_rows[keep]
            self._point_revisions = tuple(self._point_revisions[i] for i in keep)
            self._removing = ()
        old = self._revision_rows
        if np.array_equal(rows, old, equal_nan=True):
            return self._point_revisions
        old_keys = [tuple(row) for row in old]
        keys = [tuple(row) for row in rows]
        # Preserve reordering and bulk deletion by matching unique full rows.
        # For same-length assignments napari retains row properties by index;
        # a changed coordinate must not borrow the former occupant's revision.
        reorder = len(keys) != len(old_keys) or Counter(keys) == Counter(old_keys)
        movable = {}
        if reorder:
            counts = Counter(old_keys)
            movable = {key: revision for key, revision in zip(old_keys, self._point_revisions)
                       if counts[key] == 1}
        new_counts = Counter(keys) if reorder else {}
        revisions = []
        for i, key in enumerate(keys):
            if i < len(old_keys) and key == old_keys[i]:
                revisions.append(self._point_revisions[i])
            elif key in movable and new_counts[key] == 1:
                revisions.append(movable[key])
            else:
                revisions.append(next(self._next_revision))
        self._revision_rows = rows.copy()
        self._point_revisions = tuple(revisions)
        return self._point_revisions

    @property
    def _type_string(self):
        # Preserve the layer type exposed by the point source before this overlay.
        return BroadcastablePoints.__name__.lower()

    def set_trench_verification(self, position_index, position, verified_yx):
        self._trench_position_index = position_index
        revisions = self.trench_point_revisions()
        allowed = getattr(verified_yx, "revisions", None)
        self._trench_verified[position] = {
            revision for row, revision in zip(self.data, revisions, strict=True)
            if row[position_index] == position and tuple(row[-2:]) in verified_yx
            and (allowed is None or revision in allowed)
        }
        self.events.face_color()

    def clear_trench_verification(self):
        self._trench_verified.clear()
        self._revision_rows = None
        self._point_revisions = ()
        self._removing = ()
        self.events.face_color()

    @property
    def _view_face_color(self) -> np.ndarray:
        colors = super()._view_face_color
        if not self._trench_verified or not len(colors):
            return colors

        # Work in live data coordinates. A drag or insertion becomes uncertain
        # immediately, and reordering or deleting rows preserves other colors.
        rows = self.data
        aims = [(row[self._trench_position_index], tuple(row[-2:])) for row in rows]
        counts = Counter(aims)
        revisions = self.trench_point_revisions()
        for index, data_index in enumerate(self._indices_view):
            position, yx = aims[data_index]
            verified = self._trench_verified.get(position)
            if verified is not None and (
                revisions[data_index] not in verified or counts[(position, yx)] != 1
            ):
                # Napari's visible color array is an advanced-indexing copy.
                colors[index] = (1, 1, 0, 1)
        return colors
