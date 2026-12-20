"""Napari point-layer creation tools."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from raman_mda_engine.aiming import PointsLayerSource
else:
    PointsLayerSource = Any

__all__ = ["create_point_sources", "register_trench_retarget_logger", "TrenchPointColors"]


class TrenchPointColors:
    """Manage the temporary uncertainty overlay on cell layers for one sequence."""

    def __init__(self):
        self._layers = {}

    def update(self, layer, position_index, position, verified_yx):
        set_status = getattr(layer, "set_trench_verification", None)
        if callable(set_status):
            self._layers[id(layer)] = layer
            set_status(position_index, position, verified_yx)

    def restore(self):
        for layer in self._layers.values():
            layer.clear_trench_verification()
        self._layers.clear()


def register_trench_retarget_logger(
    layer: Any,
    position_index: int,
    callback: Callable[[int, np.ndarray, np.ndarray], None],
) -> Callable[[], None]:
    """Report XY corrections made by dragging points in napari select mode."""
    callbacks = getattr(layer, "mouse_drag_callbacks", None)
    if callbacks is None:
        return lambda: None

    def observe_drag(points, event):
        if (
            points.mode != "select" or event.button != 1
            or {"Shift", "Control"}.intersection(event.modifiers)
        ):
            return
        hit = points.get_value(
            position=event.position, view_direction=event.view_direction,
            dims_displayed=event.dims_displayed, world=True,
        )
        if hit is None:
            return
        indices = sorted(points.selected_data) if hit in points.selected_data else [hit]
        before = np.asarray(points.data)[indices].copy()
        start = np.asarray(points.world_to_data(event.position))[-2:].copy()
        last = start
        yield
        while event.type == "mouse_move":
            last = np.asarray(points.world_to_data(event.position))[-2:].copy()
            yield

        # A click can span an automatic layer update. Napari translates a
        # dragged selection by the cursor displacement at the last mouse move.
        delta = last - start
        if (
            event.type != "mouse_release" or not np.any(delta)
            or observe_drag not in callbacks
        ):
            return
        data = np.asarray(points.data)
        for index, original in zip(indices, before, strict=True):
            if index >= len(data):
                continue
            current = data[index]
            if (
                np.array_equal(current[:-2], original[:-2])
                and np.allclose(current[-2:] - original[-2:], delta, rtol=0, atol=1e-3)
            ):
                callback(
                    int(original[position_index]), original[-2:].copy(),
                    current[-2:].copy(),
                )

    callbacks.append(observe_drag)

    def disconnect():
        if observe_drag in callbacks:
            callbacks.remove(observe_drag)

    return disconnect


def create_point_sources(
    viewer: Any,
    point_transformer: Callable,
    broadcast_dims: tuple[int, ...] = (0, 2, 3),
    ndim: int = 6,
    size: float = 35,
    names: Sequence[str] | None = None,
    colors: Sequence[str] | None = None,
) -> list[PointsLayerSource]:
    """Create napari point layers used by Raman acquisition.

    Parameters
    ----------
    viewer
        Napari viewer receiving the point layers.
    point_transformer
        Coordinate transformer used by the Raman MDA engine.
    broadcast_dims
        Dimensions across which selected points are broadcast.
    ndim
        Number of dimensions used by each point layer.
    size
        Display size of points in napari.
    names
        Names assigned to the point layers.
    colors
        Face colors assigned to the point layers.

    Returns
    -------
    list of PointsLayerSource
        Raman MDA point sources connected to their napari layers.
    """
    from napari_broadcastable_points import BroadcastablePoints
    from raman_mda_engine.aiming import PointsLayerSource
    from .raman_points import RamanCellPoints

    if names is None:
        names = (
            "cells",
            "autofocus",
        )

    if colors is None:
        colors = (
            "#aa0000ff",
            "springgreen",
        )

    names = tuple(names)
    colors = tuple(colors)

    if len(names) != len(colors):
        raise ValueError(
            "names and colors must contain the same number of entries."
        )

    if ndim < 2:
        raise ValueError(
            "ndim must be at least two."
        )

    if size <= 0:
        raise ValueError(
            "size must be greater than zero."
        )

    invalid_dimensions = [
        dimension
        for dimension in broadcast_dims
        if dimension < 0 or dimension >= ndim
    ]

    if invalid_dimensions:
        raise ValueError(
            "Every broadcast dimension must be within "
            f"the range 0 to {ndim - 1}."
        )

    sources: list[PointsLayerSource] = []

    for name, color in zip(
        names,
        colors,
        strict=True,
    ):
        point_layer_type = RamanCellPoints if "cell" in name.lower() else BroadcastablePoints
        points_layer = point_layer_type(
            None,
            broadcast_dims=broadcast_dims,
            ndim=ndim,
            name=name,
            size=size,
            face_color=color,
            border_color="#5500ffff",
        )

        viewer.add_layer(points_layer)

        source = PointsLayerSource(
            points_layer,
            name=name,
            transformer=point_transformer,
        )
        sources.append(source)

    return sources
