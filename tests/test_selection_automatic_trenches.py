"""Learned-trench safeguards for initial automated cell selection."""

from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from napari_raman_widget.selection import automatic


class _Core:
    def __init__(self, image: np.ndarray):
        self.image = image

    def setXYPosition(self, x, y):
        del x, y

    def waitForSystem(self):
        return None

    def snapImage(self):
        return None

    def getImage(self):
        return self.image


class _PillarFilter:
    def __init__(self, filtered_labels: np.ndarray, removed_mask: np.ndarray):
        self.filtered_labels = filtered_labels
        self.removed_mask = removed_mask
        self.config = SimpleNamespace(
            pillar_length=78.0,
            pillar_width=56.0,
            minimum_rectangle_fit=0.75,
        )

    def filter(self, labels, *, image_shape):
        self.labels = labels
        self.image_shape = image_shape
        return SimpleNamespace(
            filtered_labels=self.filtered_labels,
            removed_mask=self.removed_mask,
            measurements=(),
        )


class AutomaticSelectionTrenchTests(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(36, dtype=np.uint16).reshape(6, 6)
        self.sequence = SimpleNamespace(
            stage_positions=[SimpleNamespace(x=1.0, y=2.0)]
        )
        self.raw_labels = np.zeros((6, 6), dtype=np.uint16)
        self.raw_labels[0:2, 0:2] = 1
        self.raw_labels[2:5, 2:5] = 2
        self.viewer = MagicMock()
        self.trench_input_safe = np.zeros(self.image.shape, dtype=bool)
        self.trench_input_safe[1:5, 1:5] = True
        self.pose = object()
        self.geometry = SimpleNamespace(
            geometry_valid=True,
            geometry_score=0.91,
            safe_union=self.trench_input_safe,
            trench_masks=(self.trench_input_safe.copy(),),
            safe_masks=(self.trench_input_safe.copy(),),
            pose=self.pose,
        )

    def test_filter_runs_after_pillars_and_before_selection_and_display(self):
        config = replace(automatic.DEFAULT_TRENCH_CONFIG, pitch_px=93.0)
        after_pillars = self.raw_labels.copy()
        after_pillars[after_pillars == 1] = 0
        pillar_pixels = self.raw_labels == 1
        pillar_filter = _PillarFilter(after_pillars, pillar_pixels)
        safe_labels = np.zeros_like(self.raw_labels, dtype=np.uint32)
        safe_labels[3:5, 3:5] = 7
        trench_filter = MagicMock(
            return_value=SimpleNamespace(
                filtered_labels=safe_labels,
                safe_interior_mask=safe_labels != 0,
                geometry_valid=True,
                geometry_score=0.91,
            )
        )
        selector = MagicMock(return_value=np.asarray([[3.5, 3.5]]))
        finish = MagicMock(return_value=("sources", "autofocus", "sequence"))
        wall_boundary = np.full(self.image.shape[0], .5)
        wall_detector = MagicMock(return_value=wall_boundary)
        background_picker = MagicMock(return_value=np.asarray([3., 0.]))

        segmenter = MagicMock(return_value=self.raw_labels)
        with (
            patch.object(automatic, "outer_wall_boundary_x", new=wall_detector),
            patch.object(automatic, "_background_point_left_of_trenches", new=background_picker),
            patch.object(
                automatic,
                "get_seq_from_napari",
                return_value=self.sequence,
            ),
            patch.object(
                automatic,
                "make_pillar_shape_filter",
                return_value=pillar_filter,
            ),
            patch.object(
                automatic,
                "segment_bud_selection",
                new=segmenter,
            ),
            patch.object(
                automatic,
                "registered_trench_geometry",
                return_value=self.geometry,
            ) as register,
            patch.object(
                automatic,
                "filter_labels_to_trenches",
                new=trench_filter,
            ),
            patch.object(
                automatic,
                "most_centered_native_aims",
                new=selector,
            ),
            patch.object(
                automatic,
                "_finish_original_position_selection",
                new=finish,
            ),
            patch.object(
                automatic,
                "tqdm",
                side_effect=lambda values, **_: values,
            ),
        ):
            result = automatic.automated_point_selections(
                _Core(self.image),
                viewer=self.viewer,
                main_window=SimpleNamespace(),
                point_transformer=SimpleNamespace(),
                N=2,
                center=(3.0, 3.0),
                radius=3.0,
                autofocus_object="glass",
                bkd_thres=0,
                stage_settle_time=0,
                image_settle_time=0,
                suppress_pillars=True,
                constrain_trenches=True,
                cellpose_upsample=2,
                minimum_tip_distance_px=0,
                minimum_circularity=0,
                trench_tracking_config=config,
                show_masks=True,
                cell_point_refiner=lambda points: np.zeros_like(points),
            )

        self.assertEqual(result, ("sources", "autofocus", "sequence"))
        register.assert_called_once_with(self.image, config=config)
        wall_detector.assert_called_once()
        self.assertIs(wall_detector.call_args.args[0], self.image)
        self.assertIs(wall_detector.call_args.args[1], self.geometry)
        self.assertIs(wall_detector.call_args.kwargs["config"], config)
        self.assertIs(background_picker.call_args.kwargs["outer_wall_x"], wall_boundary)
        np.testing.assert_array_equal(background_picker.call_args.args[0], safe_labels)
        np.testing.assert_array_equal(segmenter.call_args.args[0], self.image)
        self.assertIs(segmenter.call_args.args[1], self.geometry)
        self.assertIs(segmenter.call_args.kwargs["config"], config)
        self.assertTrue(segmenter.call_args.kwargs["region"][3, 3])
        self.assertEqual(segmenter.call_args.kwargs["trench_indices"], (0,))
        self.assertIs(trench_filter.call_args.args[0], self.image)
        self.assertIs(trench_filter.call_args.kwargs["config"], config)
        np.testing.assert_array_equal(
            trench_filter.call_args.args[1],
            after_pillars,
        )
        self.assertIs(
            trench_filter.call_args.kwargs["pose_override"],
            self.pose,
        )
        np.testing.assert_array_equal(selector.call_args.args[0], safe_labels)
        self.assertEqual(selector.call_args.kwargs["N"], 1)
        np.testing.assert_array_equal(
            selector.call_args.kwargs["exclusion_mask"],
            pillar_pixels | ~(safe_labels != 0),
        )
        self.viewer.add_labels.assert_called_once()
        np.testing.assert_array_equal(
            self.viewer.add_labels.call_args.args[0],
            safe_labels,
        )
        self.assertEqual(
            self.viewer.add_labels.call_args.kwargs["name"],
            "Cellpose mask p0",
        )
        # The first point is background inside the circle and outside the raw
        # trench; the refined cell remains at its original wall-safe center.
        selected = finish.call_args.kwargs["selected_by_position"][0]
        background_pixel = tuple(selected[0].astype(int))
        selection_circle = automatic._circle_selection_mask(
            self.image.shape,
            (3.0, 3.0),
            3.0,
        )
        self.assertTrue(selection_circle[background_pixel])
        self.assertFalse(self.trench_input_safe[background_pixel])
        self.assertLess(background_pixel[1], np.argwhere(self.trench_input_safe)[:, 1].min())
        np.testing.assert_allclose(
            selected[1:],
            [[3.5, 3.5]],
        )

    def test_outer_wall_failure_keeps_cells_with_fixed_exterior_background(self):
        image = np.zeros((120, 800), dtype=np.uint16)
        yy, xx = np.indices(image.shape)
        labels = np.zeros_like(image)
        labels[(yy - 60) ** 2 + (xx - 500) ** 2 <= 12 ** 2] = 1
        raw = (yy >= 30) & (yy <= 90) & (xx >= 440) & (xx <= 780)
        geometry = SimpleNamespace(
            geometry_valid=True, geometry_score=.9, pose=None,
            trench_masks=(raw,), safe_masks=(raw,), safe_union=raw,
        )
        filtered = SimpleNamespace(
            filtered_labels=labels, safe_interior_mask=raw,
            geometry_valid=True, geometry_score=.9,
        )
        original = labels.copy()
        with (
            patch.object(automatic, "get_seq_from_napari", return_value=self.sequence),
            patch.object(automatic, "registered_trench_geometry", return_value=geometry),
            patch.object(automatic, "segment_bud_selection", return_value=labels),
            patch.object(automatic, "filter_labels_to_trenches", return_value=filtered),
            patch.object(automatic, "most_centered_native_aims", return_value=np.asarray([[60., 500.]])),
            patch.object(automatic, "outer_wall_boundary_x", side_effect=ValueError(
                "Outer-wall edge is not consistent across the registered device")),
            patch.object(automatic, "_finish_original_position_selection") as finish,
            patch("builtins.print") as log,
        ):
            automatic.automated_point_selections(
                _Core(image), viewer=self.viewer, main_window=SimpleNamespace(),
                point_transformer=SimpleNamespace(), N=2, center=(60., 500.), radius=100,
                autofocus_object="glass", bkd_thres=0, stage_settle_time=0,
                image_settle_time=0, constrain_trenches=True, cellpose_upsample=1,
                minimum_tip_distance_px=0, minimum_circularity=0,
            )
        selected = finish.call_args.kwargs["selected_by_position"][0]
        np.testing.assert_array_equal(selected, [[60., 250.], [60., 500.]])
        np.testing.assert_array_equal(labels, original)
        self.assertTrue(any("background fallback" in str(call) and "keeping field" in str(call)
                            for call in log.call_args_list))

    def test_low_confidence_geometry_skips_field_without_targets(self):
        selector = MagicMock()
        finish = MagicMock()
        failed_geometry = SimpleNamespace(
            geometry_valid=False,
            geometry_score=0.2,
            safe_union=np.zeros_like(self.raw_labels, dtype=bool),
            pose=None,
        )
        segmenter = MagicMock()
        trench_filter = MagicMock()

        with (
            patch.object(
                automatic,
                "get_seq_from_napari",
                return_value=self.sequence,
            ),
            patch.object(
                automatic,
                "make_pillar_shape_filter",
                return_value=None,
            ),
            patch.object(
                automatic,
                "segment_bud_selection",
                new=segmenter,
            ),
            patch.object(
                automatic,
                "filter_labels_to_trenches",
                new=trench_filter,
            ),
            patch.object(
                automatic,
                "registered_trench_geometry",
                return_value=failed_geometry,
            ),
            patch.object(
                automatic,
                "get_n_most_centered_coms",
                new=selector,
            ),
            patch.object(
                automatic,
                "_finish_original_position_selection",
                new=finish,
            ),
            patch.object(
                automatic,
                "tqdm",
                side_effect=lambda values, **_: values,
            ),
        ):
            result = automatic.automated_point_selections(
                _Core(self.image),
                viewer=self.viewer,
                main_window=SimpleNamespace(),
                point_transformer=SimpleNamespace(),
                N=1,
                stage_settle_time=0,
                image_settle_time=0,
                constrain_trenches=True,
                show_masks=True,
            )

        self.assertEqual(result, finish.return_value)
        segmenter.assert_not_called()
        trench_filter.assert_not_called()
        selector.assert_not_called()
        finish.assert_called_once()
        selected = finish.call_args.kwargs["selected_by_position"]
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].shape, (0, 2))
        self.viewer.add_labels.assert_called_once()
        np.testing.assert_array_equal(
            self.viewer.add_labels.call_args.args[0],
            np.zeros_like(self.raw_labels),
        )

    def test_quality_filters_remove_tip_and_elongated_masks_before_cell_selection(self):
        shape = (120, 200)
        yy, xx = np.indices(shape)
        image = np.zeros(shape, dtype=np.uint16)
        labels = np.zeros(shape, dtype=np.uint16)
        labels[(yy - 60) ** 2 + (xx - 25) ** 2 <= 10 ** 2] = 1
        labels[(yy - 60) ** 2 + (xx - 75) ** 2 <= 10 ** 2] = 2
        labels[((yy - 60) / 5) ** 2 + ((xx - 140) / 25) ** 2 <= 1] = 3
        raw = (yy >= 30) & (yy <= 90) & (xx >= 10) & (xx <= 190)
        geometry = SimpleNamespace(
            geometry_valid=True, geometry_score=.9, pose=None,
            trench_masks=(raw,), safe_masks=(raw,), safe_union=raw,
        )
        for tip, circularity, expected_count in ((30, .65, 1), (0, 0, 3)):
            with self.subTest(tip=tip, circularity=circularity):
                finish = MagicMock()
                received = []

                def geometry_filter(_image, mask, **_kwargs):
                    received.append(mask.copy())
                    return SimpleNamespace(
                        filtered_labels=mask.copy(), safe_interior_mask=raw,
                        geometry_valid=True, geometry_score=.9,
                    )

                with (
                    patch.object(automatic, "get_seq_from_napari", return_value=self.sequence),
                    patch.object(automatic, "make_pillar_shape_filter", return_value=None),
                    patch.object(automatic, "registered_trench_geometry", return_value=geometry),
                    patch.object(automatic, "segment_bud_selection", return_value=labels),
                    patch.object(automatic, "filter_labels_to_trenches", side_effect=geometry_filter),
                    patch.object(automatic, "_finish_original_position_selection", new=finish),
                    patch.object(automatic, "tqdm", side_effect=lambda values, **_: values),
                ):
                    automatic.automated_point_selections(
                        _Core(image), self.viewer, SimpleNamespace(), SimpleNamespace(),
                        N=5, center=(60, 100), radius=200, autofocus_object=None,
                        stage_settle_time=0, image_settle_time=0,
                        constrain_trenches=True, minimum_tip_distance_px=tip,
                        minimum_circularity=circularity,
                    )
                selected = finish.call_args.kwargs["selected_by_position"][0]
                self.assertEqual(len(selected), expected_count)
                if tip:
                    np.testing.assert_allclose(selected, [[60, 75]])
                    np.testing.assert_array_equal(received[0] == 2, labels == 2)
                    self.assertFalse(np.any(np.isin(received[0], (1, 3))))

    def test_refinement_must_remain_in_the_same_safe_label(self):
        labels = np.zeros((8, 8), dtype=np.uint16)
        labels[1:4, 1:4] = 2
        labels[5:8, 5:8] = 3
        original = np.asarray([[2.0, 2.0], [6.0, 6.0], [2.0, 2.0]])
        proposed = np.asarray([[3.0, 3.0], [2.0, 2.0], [-1.0, 4.0]])

        retained = automatic._retain_same_label_refinements(
            original,
            proposed,
            labels,
        )

        np.testing.assert_allclose(
            retained,
            [[3.0, 3.0], [6.0, 6.0], [2.0, 2.0]],
        )

    def test_automatic_uses_only_the_trench_live_tracking_will_acquire(self):
        image = np.zeros((100, 180), dtype=np.uint16)
        first, second = np.zeros_like(image, dtype=bool), np.zeros_like(image, dtype=bool)
        first[15:40, 20:130] = True
        second[63:90, 20:130] = True
        geometry = SimpleNamespace(geometry_valid=True, geometry_score=1., pose=None,
                                   trench_masks=(first, second), safe_masks=(first, second), safe_union=first | second)

        def segment(_image, _geometry, *, region, trench_indices, config):
            self.assertIs(config, automatic.DEFAULT_TRENCH_CONFIG)
            self.assertTrue(region[23, 40] and region[70, 40])
            self.assertEqual(trench_indices, (1,))
            raw = np.zeros_like(image)
            raw[65:85, 30:50] = 1
            return raw

        def geometry_filter(_image, raw, **_kw):
            return SimpleNamespace(filtered_labels=raw, safe_interior_mask=first | second, geometry_valid=True,
                                   geometry_score=1.)

        with (patch.object(automatic, "get_seq_from_napari", return_value=self.sequence),
              patch.object(automatic, "registered_trench_geometry", return_value=geometry),
              patch.object(automatic, "segment_bud_selection", side_effect=segment),
              patch.object(automatic, "filter_labels_to_trenches", side_effect=geometry_filter),
              patch.object(automatic, "_finish_original_position_selection") as finish):
            automatic.automated_point_selections(
                _Core(image), self.viewer, SimpleNamespace(), SimpleNamespace(), N=4, center=(77., 70.),
                radius=100, autofocus_object=None, constrain_trenches=True, minimum_circularity=0.,
                minimum_tip_distance_px=0., stage_settle_time=0, image_settle_time=0)
        np.testing.assert_allclose(finish.call_args.kwargs["selected_by_position"][0], [[74.5, 39.5]])

    def test_recentered_bud_gets_one_raman_point(self):
        sources = [MagicMock()]
        with (patch.object(automatic, "_create_sources", return_value=sources),
              patch.object(automatic, "_run_selection_mda"),
              patch.object(automatic, "_add_point") as add):
            automatic._finish_centered_selection(
                _Core(self.image), self.viewer, SimpleNamespace(multiplier=1), MagicMock(), [self.image],
                [np.array([[2., 2.]])], [MagicMock()], True, (4., 4.), constrain_trenches=True)
        self.assertEqual(add.call_count, 1)

    def test_survey_retains_hollow_cell_with_a_distinct_interior_aim(self):
        from napari_raman_widget.selection import trench_fov
        from napari_raman_widget.selection.bud_masks import native_owner

        y, x = np.ogrid[:80, :120]
        distance = (y-40)**2 + (x-55)**2
        mask = ((distance <= 21**2) & (distance > 1)).astype(np.uint16)
        raw = np.ones(mask.shape, bool)
        geometry = SimpleNamespace(geometry_valid=True, pose=None, safe_masks=(raw,), trench_masks=(raw,))
        settings = SimpleNamespace(minimum_tip_distance_px=0., minimum_circularity=0.)
        result = trench_fov._cells(mask, geometry, 0, lambda image, allowed: mask, settings)
        self.assertEqual(len(result.candidates), 1)
        cell = result.leftmost
        np.testing.assert_allclose(cell.center_yx, [40., 55.])
        self.assertEqual(native_owner(mask, result.aims[cell.label]), 1)

    def test_cellpose_receives_only_tight_circle_trench_crop(self):
        image = np.arange(30 * 40, dtype=np.uint16).reshape(30, 40)
        safe = np.zeros(image.shape, dtype=bool)
        safe[8:18, 15:30] = True
        circle = automatic._circle_selection_mask(
            image.shape,
            center=(12.0, 21.0),
            radius=5.0,
        )
        allowed = safe & circle
        received = {}

        def segmenter(segment_image, **kwargs):
            received["image"] = np.array(segment_image, copy=True)
            received["kwargs"] = dict(kwargs)
            return np.ones(segment_image.shape, dtype=np.uint16)

        with patch.object(
            automatic, "_reusable_cellpose_segmenter", return_value=segmenter
        ):
            labels = automatic._segment_trench_cellpose_input(
                image,
                allowed,
                upsample=2,
                cellpose_model="cyto2",
            )

        pixels = np.argwhere(allowed)
        lower = np.maximum(pixels.min(axis=0) - 4, 0)
        upper = np.minimum(pixels.max(axis=0) + 5, image.shape)
        crop_shape = tuple((upper - lower) * 2)
        self.assertEqual(received["image"].shape, crop_shape)
        self.assertLess(received["image"].size, image.size * 4)
        self.assertFalse(received["kwargs"]["crop"])
        self.assertEqual(received["kwargs"]["diameter_px"], 80.0)
        self.assertEqual(received["kwargs"]["cellprob_threshold"], 0.0)
        np.testing.assert_array_equal(labels != 0, allowed)

    def test_background_is_inside_circle_and_outside_raw_trenches(self):
        labels = np.zeros((30, 30), dtype=np.uint16)
        labels[12:15, 12:15] = 1
        circle = automatic._circle_selection_mask(
            labels.shape,
            center=(15.0, 15.0),
            radius=10.0,
        )
        raw_trenches = np.zeros(labels.shape, dtype=bool)
        raw_trenches[10:21, 8:23] = True
        allowed_background = circle & ~raw_trenches

        point = automatic._background_point_in_region(
            labels,
            allowed_background,
            threshold=0,
            center=(15.0, 15.0),
        )

        pixel = tuple(point.astype(int))
        self.assertTrue(circle[pixel])
        self.assertFalse(raw_trenches[pixel])

    def test_background_falls_back_when_clearance_is_impossible(self):
        labels = np.zeros((20, 20), dtype=np.uint16)
        labels[9:12, 9:12] = 1
        allowed = np.zeros(labels.shape, dtype=bool)
        allowed[2:18, 2:18] = True

        point = automatic._background_point_in_region(
            labels,
            allowed,
            threshold=10_000,
            center=(10.0, 10.0),
        )

        pixel = tuple(point.astype(int))
        self.assertTrue(allowed[pixel])
        self.assertEqual(labels[pixel], 0)

    def test_background_gap_between_neighboring_trench_labels_is_filled(self):
        labels = np.zeros((24, 60), dtype=np.uint16)
        safe = np.zeros(labels.shape, dtype=bool)
        safe[5:19, 5:55] = True
        labels[8:16, 10:18] = 1
        labels[8:16, 38:46] = 2

        filled = automatic._fill_interlabel_trench_gaps(
            labels,
            (safe,),
        )

        self.assertFalse(np.any(filled[5:19, 18:38] == 0))
        self.assertTrue(np.any(filled[5:19, 18:38] == 1))
        self.assertTrue(np.any(filled[5:19, 18:38] == 2))
        self.assertTrue(np.all(filled[5:19, 5:10] == 0))
        self.assertTrue(np.all(filled[5:19, 46:55] == 0))

    def test_labels_in_different_trenches_do_not_fill_between_trenches(self):
        labels = np.zeros((30, 60), dtype=np.uint16)
        upper = np.zeros(labels.shape, dtype=bool)
        lower = np.zeros(labels.shape, dtype=bool)
        upper[3:11, 5:55] = True
        lower[19:27, 5:55] = True
        labels[5:9, 20:28] = 1
        labels[21:25, 32:40] = 2

        filled = automatic._fill_interlabel_trench_gaps(
            labels,
            (upper, lower),
        )

        np.testing.assert_array_equal(filled, labels)


if __name__ == "__main__":
    unittest.main()
