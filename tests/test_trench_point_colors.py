"""Check the colors read by napari's points visual without opening a viewer."""

from unittest import TestCase
from unittest.mock import Mock, PropertyMock, patch
from types import SimpleNamespace

import numpy as np

from napari_raman_widget.selection.layers import TrenchPointColors
from napari_raman_widget.selection.raman_points import RamanCellPoints


class TrenchPointColorTests(TestCase):
    def setUp(self):
        self.layer = RamanCellPoints(
            [[0, 10, 20], [0, 30, 40], [1, 10, 20]],
            face_color=["red", "green", "blue"],
        )
        self.colors = TrenchPointColors()
        self.original = self.layer.face_color.copy()

    def view_colors(self, indices=None):
        if indices is None:
            indices = np.arange(len(self.layer.data))
        # Use the requested slice only while reading the colors.
        with patch.object(
            RamanCellPoints, "_indices_view",
            new=PropertyMock(return_value=np.asarray(indices)), create=True,
        ):
            return self.layer._view_face_color

    def test_only_uncertain_cell_is_yellow_and_recovery_preserves_native_style(self):
        redraw = Mock()
        self.layer.events.face_color.connect(redraw)
        self.colors.update(self.layer, 0, 0, {(10, 20)})
        expected = self.original.copy()
        expected[1] = [1, 1, 0, 1]
        np.testing.assert_array_equal(self.view_colors(), expected)
        np.testing.assert_array_equal(self.layer.face_color, self.original)
        self.assertTrue(redraw.called)

        self.colors.update(self.layer, 0, 0, {(10, 20), (30, 40)})
        np.testing.assert_array_equal(self.view_colors(), self.original)
        self.colors.update(self.layer, 0, 1, set())
        self.assertEqual(self.view_colors()[2].tolist(), [1, 1, 0, 1])
        self.colors.restore()
        np.testing.assert_array_equal(self.view_colors(), self.original)

    def test_manual_move_duplicates_and_deletion(self):
        self.colors.update(self.layer, 0, 0, {(10, 20), (30, 40)})
        self.layer.data[0, -2:] = [35, 42]
        self.assertEqual(self.view_colors()[0].tolist(), [1, 1, 0, 1])
        self.layer.data[0, -2:] = [30, 40]
        expected = np.repeat([[1, 1, 0, 1]], 2, axis=0)
        np.testing.assert_array_equal(self.view_colors()[:2], expected)
        self.layer.selected_data = {0}
        self.layer.remove_selected()
        np.testing.assert_array_equal(self.view_colors(), self.original[1:])

    def test_mapped_colors_remain_live_during_warning(self):
        layer = RamanCellPoints(
            [[0, 10, 20], [0, 30, 40]], features={"group": ["A", "B"]},
            face_color="group", face_color_cycle=["red", "cyan"],
        )
        native = layer.face_color.copy()
        self.colors.update(layer, 0, 0, set())
        np.testing.assert_array_equal(layer._view_face_color, [[1, 1, 0, 1]] * 2)
        self.colors.restore()
        self.assertEqual(layer.face_color_mode, "cycle")
        np.testing.assert_array_equal(layer.face_color, native)

    def test_replacing_a_point_at_the_same_position_requires_fresh_verification(self):
        self.colors.update(self.layer, 0, 0, {(10, 20), (30, 40)})
        self.colors.update(self.layer, 0, 1, {(10, 20)})
        self.layer.selected_data = {0}
        self.layer.remove_selected()
        self.layer.add([0, 10, 20])
        colors = self.view_colors([2, 0])
        self.assertEqual(colors[0].tolist(), [1, 1, 0, 1])
        np.testing.assert_array_equal(colors[1], self.layer.face_color[0])
        np.testing.assert_array_equal(self.view_colors([1])[0], self.layer.face_color[1])
        self.colors.update(self.layer, 0, 0, {(10, 20), (30, 40)})
        np.testing.assert_array_equal(self.view_colors([2])[0], self.layer.face_color[2])

    def test_inflight_replacement_and_postmerge_edit_preserve_the_live_row(self):
        from napari_raman_widget.live_cell_tracking import (
            _PointDataProxy, _PointUpdateSession, _merge_and_report_tracking, _split_cell_sources,
        )

        source = SimpleNamespace(
            _points=self.layer, _pos_idx=0, _img_shape=(100, 100), name="cells",
            get_mda_points=lambda event: [], transformer=SimpleNamespace(transform=lambda p:p),
        )
        before = self.layer.data.copy()
        session = _PointUpdateSession(source, self.layer, before, _PointDataProxy(self.layer, before),
                                      revisions=self.layer.trench_point_revisions())
        # The original first row was retired during tracking. Its replacement
        # is at exactly the same camera coordinate, but is a new manual input.
        self.layer.selected_data = {0}
        self.layer.remove_selected()
        self.layer.add([0, 10, 20])
        session.proxy.data[0, -2:] += 2
        session.proxy.data[1, -2:] += 1
        messages, verified = _merge_and_report_tracking([session], [(session, 0), (session, 1)], 0, 3)
        self.assertEqual(len(messages), 1)
        self.assertIn("point 2 updated", messages[0])
        np.testing.assert_array_equal(self.layer.data, [[0, 31, 41], [1, 10, 20], [0, 10, 20]])
        # A second edit between merge, status redraw and collection also wins.
        self.layer.selected_data = {0}
        self.layer.remove_selected()
        self.layer.add([0, 31, 41])
        self.colors.update(self.layer, 0, 0, verified[id(source)])
        np.testing.assert_array_equal(self.view_colors([1, 2]), [[1, 1, 0, 1]]*2)
        planned = _split_cell_sources([source], SimpleNamespace(index={"p":0}), verified_points=verified)
        self.assertEqual([anchor.tracking_status for anchor in planned], ["pending", "pending"])
