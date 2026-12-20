"""Verify correction provenance with the napari Points model, without a viewer."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from napari.layers import Points
from napari.utils._proxies import ReadOnlyWrapper
from napari.utils.interactions import (
    mouse_move_callbacks,
    mouse_press_callbacks,
    mouse_release_callbacks,
)

from napari_raman_widget.selection.layers import register_trench_retarget_logger


def _event(kind, position):
    return ReadOnlyWrapper(SimpleNamespace(
        type=kind, position=position, button=1, modifiers=[],
        dims_displayed=[1, 2], view_direction=None,
        is_dragging=kind == "mouse_move",
    ))


class RetargetLoggerTests(TestCase):
    def test_manual_group_drag_reports_each_selected_cell(self):
        layer = Points([[0, 1, 3], [0, 10, 12]], size=2)
        layer.mode = "select"
        layer.selected_data = {0, 1}
        calls = []
        disconnect = register_trench_retarget_logger(
            layer, 0, lambda p, a, b: calls.append((p, a.tolist(), b.tolist())),
        )
        mouse_press_callbacks(layer, _event("mouse_press", (0, 1, 3)))
        mouse_move_callbacks(layer, _event("mouse_move", (0, 6, 7)))
        mouse_release_callbacks(layer, _event("mouse_release", (0, 6, 7)))
        self.assertEqual(calls, [(0, [1, 3], [6, 7]), (0, [10, 12], [15, 16])])
        disconnect()
        disconnect()


    def test_click_spanning_automatic_update_is_not_logged_as_a_drag(self):
        layer = Points([[0, 1, 3]], size=2)
        layer.mode = "select"
        callback = Mock()
        disconnect = register_trench_retarget_logger(layer, 0, callback)
        mouse_press_callbacks(layer, _event("mouse_press", (0, 1, 3)))
        layer.data = np.array([[0, 8, 9]])
        mouse_release_callbacks(layer, _event("mouse_release", (0, 1, 3)))
        callback.assert_not_called()
        disconnect()
