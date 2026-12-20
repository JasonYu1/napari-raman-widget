"""Exercise trench surveying with a stage-dependent camera, never real hardware."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import tifffile

from napari_raman_widget.selection.trench_fov import (
    TrenchSurveySettings,
    run_trench_survey,
)
from napari_raman_widget.trench_tracking import DEFAULT_TRENCH_CONFIG, RegisteredTrenchGeometry


class SurveyScene:
    """A physical horizontal trench translated by calibrated stage motion."""

    shape = (256, 320)
    origin = np.asarray([1000.0, 2000.0, 12.5])

    def __init__(self, *, matrix=None, cells=None):
        self.matrix = np.eye(2) if matrix is None else np.asarray(matrix, float)
        self.cells = list(cells or [(128, 100, 12), (128, 180, 12), (128, 230, 12)])
        self.after_move_cells = None
        self.invalid_geometry_after_move = False
        self.allowed_inputs = []
        self.wall_inputs = []
        self.frames = {}
        self.core = FakeSurveyCore(self)

    def calibration(self, offset_xy):
        return -np.linalg.solve(self.matrix, np.asarray(offset_xy))

    def snapshot(self, tag):
        shift_xy = -self.matrix @ (self.core.xyz[:2] - self.origin[:2])
        shift_yx = shift_xy[::-1]
        yy, xx = np.indices(self.shape)
        moved = not np.allclose(self.core.xyz[:2], self.origin[:2])
        cells = self.after_move_cells if moved and self.after_move_cells is not None else self.cells
        labels = np.zeros(self.shape, np.uint16)
        for label, (y, x, radius) in enumerate(cells, 1):
            y, x = np.asarray([y, x]) + shift_yx
            labels[(yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2] = label
        trench_y = self.cells[0][0]
        raw = ((np.abs(yy - (trench_y + shift_yx[0])) <= 26)
               & (xx >= 50 + shift_yx[1]) & (xx <= 250 + shift_yx[1]))
        safe = ((np.abs(yy - (trench_y + shift_yx[0])) <= 22)
                & (xx >= 54 + shift_yx[1]) & (xx <= 246 + shift_yx[1]))
        image = (1000 + yy + 2 * xx + 200 * (labels > 0)).astype(np.uint16)
        image[0, 0] = tag
        geometry = RegisteredTrenchGeometry(
            (raw,), (safe,), not (moved and self.invalid_geometry_after_move),
            .9, None,
        )
        self.frames[tag] = (image.copy(), labels, geometry, self.core.xyz.copy())
        return image

    def geometry(self, image):
        return self.frames[int(image[0, 0])][2]

    def segment(self, image, allowed_mask):
        self.allowed_inputs.append(np.asarray(allowed_mask).copy())
        labels = self.frames[int(image[0, 0])][1]
        return np.where(allowed_mask, labels, 0)

    def outer_wall(self, image, geometry, *, config):
        recorded, _labels, _geometry, stage = self.frames[int(image[0, 0])]
        np.testing.assert_array_equal(image, recorded)
        assert config.match_roi_yx == (0, image.shape[0], 0, image.shape[1])
        self.wall_inputs.append((image.copy(), geometry))
        shift_x = (-self.matrix @ (stage[:2] - self.origin[:2]))[0]
        return np.full(image.shape[0], 30. + shift_x)


class FakeSurveyCore:
    def __init__(self, scene):
        self.scene = scene
        self.xyz = scene.origin.copy()
        self.moves = []
        self.calls = []
        self.snaps = 0
        self.buffer = None
        self.mda = SimpleNamespace(is_running=lambda: False)
        self.live = False
        self.fail_snap = None

    def getXYPosition(self):
        self.calls.append("getXYPosition")
        return tuple(self.xyz[:2])

    def getPosition(self):
        self.calls.append("getPosition")
        return float(self.xyz[2])

    def setXYPosition(self, x, y):
        self.calls.append("setXYPosition")
        self.xyz[:2] = x, y
        self.moves.append(self.xyz[:2].copy())

    def waitForSystem(self):
        self.calls.append("waitForSystem")

    def isSequenceRunning(self):
        return self.live

    def snapImage(self):
        self.calls.append("snapImage")
        self.snaps += 1
        if self.snaps == self.fail_snap:
            raise RuntimeError("simulated camera failure")
        image = self.scene.snapshot(self.snaps)
        if self.buffer is None:
            self.buffer = image
        else:
            self.buffer[...] = image

    def getImage(self):
        self.calls.append("getImage")
        return self.buffer


class TwoTrenchScene(SurveyScene):
    def snapshot(self, tag):
        super().snapshot(tag)
        image, labels, geometry, stage = self.frames[tag]
        shift_yx = (-self.matrix @ (self.core.xyz[:2] - self.origin[:2]))[::-1]
        yy, xx = np.indices(self.shape)
        for label, x in enumerate((80, 180), 4):
            mask = ((yy - (188 + shift_yx[0])) ** 2
                    + (xx - (x + shift_yx[1])) ** 2 <= 12 ** 2)
            labels[mask] = label
            image[mask] += 200
        raw = ((np.abs(yy - (188 + shift_yx[0])) <= 26)
               & (xx >= 50 + shift_yx[1]) & (xx <= 220 + shift_yx[1]))
        safe = ((np.abs(yy - (188 + shift_yx[0])) <= 22)
                & (xx >= 54 + shift_yx[1]) & (xx <= 216 + shift_yx[1]))
        geometry = RegisteredTrenchGeometry(
            geometry.trench_masks + (raw,), geometry.safe_masks + (safe,),
            True, .9, None,
        )
        self.frames[tag] = image.copy(), labels, geometry, stage
        return image


class TrenchFovSurveyTests(unittest.TestCase):
    def settings(self, **kwargs):
        settings = TrenchSurveySettings(
            center_yx=(128, 160), radius_px=75,
            x_range_um=0, y_range_um=0, x_step_um=50, y_step_um=50,
            max_fovs=1, min_cells=2, max_cells_per_fov=2,
            stage_settle_time=0, image_settle_time=0,
        )
        return replace(settings, **kwargs)

    def run_scene(self, scene, settings=None, **kwargs):
        # This scene has synthetic geometry without a registered pose. Keep
        # the wall detector injected while exercising the real point picker.
        with patch("napari_raman_widget.selection.automatic.outer_wall_boundary_x",
                   side_effect=scene.outer_wall):
            return run_trench_survey(
                scene.core, settings or self.settings(),
                pixel_to_stage=kwargs.pop("pixel_to_stage", scene.calibration),
                segmenter=kwargs.pop("segmenter", scene.segment),
                geometry_detector=kwargs.pop("geometry_detector", scene.geometry),
                **kwargs,
            )

    def test_centers_leftmost_cell_and_uses_fresh_bf_mask(self):
        scene = SurveyScene()
        result = self.run_scene(scene)
        self.assertEqual(len(result.fovs), 1)
        fov = result.fovs[0]
        np.testing.assert_allclose(fov.stage_xyz, [940, 2000, 12.5])
        np.testing.assert_allclose(fov.anchor_yx, [128, 160])
        self.assertGreaterEqual(scene.core.snaps, 2)
        self.assertEqual(fov.image[0, 0], 2)
        self.assertLessEqual(fov.centering_error_px, 5)
        np.testing.assert_allclose(fov.cell_points_yx[0], fov.anchor_yx)
        # Camera buffers are reused by MMCore; the saved FOV must own its image.
        snapshot = fov.image.copy()
        scene.core.buffer.fill(0)
        np.testing.assert_array_equal(fov.image, snapshot)
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_configured_pitch_reaches_initial_and_centered_registration(self):
        scene = SurveyScene()
        config = replace(DEFAULT_TRENCH_CONFIG, pitch_px=94.5)
        with patch(
            "napari_raman_widget.selection.trench_fov.registered_trench_geometry",
            side_effect=lambda frame, _config: scene.geometry(frame),
        ) as register:
            result = self.run_scene(scene, geometry_detector=None, trench_tracking_config=config)

        self.assertEqual(len(result.fovs), 1)
        self.assertGreaterEqual(register.call_count, 2)
        for call in register.call_args_list:
            survey_config = call.args[1]
            self.assertEqual(survey_config.pitch_px, 94.5)
            self.assertEqual(survey_config.maximum_global_shift_yx, (49.25, 160.))

    def test_calibrated_xy_sign_and_axis_order(self):
        matrix = np.asarray([[0, 2], [-3, 0]], dtype=float)
        scene = SurveyScene(matrix=matrix, cells=[(148, 100, 12), (148, 180, 12)])
        result = self.run_scene(scene)
        self.assertEqual(len(result.fovs), 1)
        correction = np.linalg.solve(matrix, [-60, 20])
        np.testing.assert_allclose(result.fovs[0].stage_xyz[:2], scene.origin[:2] + correction)
        np.testing.assert_allclose(result.fovs[0].anchor_yx, [128, 160], atol=.15)

    def test_two_cells_required_even_if_cell_limit_is_one(self):
        scene = SurveyScene(cells=[(128, 100, 12), (128, 220, 12)])
        result = self.run_scene(scene, self.settings(max_cells_per_fov=1))
        self.assertEqual(len(result.fovs), 1)
        self.assertEqual(len(result.fovs[0].cell_points_yx), 1)
        single = SurveyScene(cells=[(128, 220, 12)])
        self.assertEqual(len(self.run_scene(single).fovs), 0)

    def test_small_debris_and_outside_trench_masks_do_not_count(self):
        scene = SurveyScene(cells=[(128, 160, 12), (128, 220, 5), (80, 250, 12)])
        result = self.run_scene(scene)
        self.assertEqual(len(result.fovs), 0)

    def test_minimum_one_allows_single_cell_trench(self):
        scene = SurveyScene(cells=[(128, 100, 12)])
        result = self.run_scene(scene, self.settings(min_cells=1))
        self.assertEqual(len(result.fovs), 1)
        self.assertEqual(len(result.fovs[0].cell_points_yx), 1)
        np.testing.assert_allclose(result.fovs[0].anchor_yx, [128, 160])

    def test_minimum_three_filters_initial_trench_occupancy(self):
        accepted = self.run_scene(SurveyScene(), self.settings(min_cells=3))
        self.assertEqual(len(accepted.fovs), 1)
        scene = SurveyScene(cells=[(128, 100, 12), (128, 180, 12)])
        rejected = self.run_scene(scene, self.settings(min_cells=3))
        self.assertEqual(len(rejected.fovs), 0)
        self.assertEqual(scene.core.snaps, 1)

    def test_configured_minimum_is_rechecked_after_centering(self):
        scene = SurveyScene()
        scene.after_move_cells = scene.cells[:2]
        result = self.run_scene(scene, self.settings(min_cells=3))
        self.assertEqual(len(result.fovs), 0)
        self.assertEqual(scene.core.snaps, 2)
        self.assertTrue(any("3" in message and "after centering" in message
                            for message in result.messages))

    def test_maximum_counts_all_eligible_cells_before_centering(self):
        self.assertIsNone(self.settings().max_cells)
        # Three valid masks, plus a small object that fails the area filter.
        objects = [(128, 100, 12), (128, 180, 12), (128, 230, 12), (128, 135, 4)]
        for maximum, expected_fovs in ((2, 0), (3, 1), (None, 1)):
            with self.subTest(maximum=maximum):
                scene = SurveyScene(cells=objects)
                result = self.run_scene(scene, self.settings(max_cells=maximum, max_cells_per_fov=1))
                self.assertEqual(len(result.fovs), expected_fovs)
                if expected_fovs:
                    self.assertEqual(len(result.fovs[0].cell_points_yx), 1)
                else:
                    self.assertEqual(scene.core.snaps, 1)
                    for move in scene.core.moves:
                        np.testing.assert_allclose(move, scene.origin[:2])

    def test_maximum_is_rechecked_and_logged_after_centering(self):
        scene = SurveyScene(cells=[(128, 100, 12), (128, 180, 12)])
        scene.after_move_cells = [*scene.cells, (128, 230, 12)]
        with TemporaryDirectory() as folder:
            result = self.run_scene(scene, self.settings(min_cells=2, max_cells=2),
                                    skipped_image_dir=Path(folder))
            self.assertFalse(result.fovs)
            self.assertEqual(scene.core.snaps, 2)
            record, = Path(folder).rglob("measurements.json")
            reason = json.loads(record.read_text(encoding="utf-8"))["reason"]
            self.assertIn(reason, result.messages)
            self.assertIn("3", reason)
            self.assertIn("2", reason)
            self.assertIn("max", reason.lower())

    def test_centering_requires_half_of_the_previous_cell_area(self):
        for prior_radius, accepted in ((12, True), (15, False)):
            with self.subTest(prior_radius=prior_radius):
                scene = SurveyScene(cells=[(128, 100, prior_radius), (128, 180, 12), (128, 230, 12)])
                # The new 317 px² mask exceeds the absolute floor in both cases.
                scene.after_move_cells = [(128, 100, 10), *scene.cells[1:]]
                result = self.run_scene(scene)
                self.assertEqual(bool(result.fovs), accepted)
                if not accepted:
                    self.assertTrue(any("cell_area_below_minimum" in message for message in result.messages))

    def test_disconnected_fragments_of_one_cellpose_label_do_not_count_as_two_cells(self):
        scene = SurveyScene()

        def one_source_label(image, allowed):
            return (scene.segment(image, allowed) > 0).astype(np.uint16)

        result = self.run_scene(scene, segmenter=one_source_label)
        self.assertEqual(len(result.fovs), 0)
        self.assertEqual(scene.core.snaps, 1)

    def test_detection_uses_trench_outside_circle(self):
        scene = SurveyScene()
        result = self.run_scene(scene, self.settings(radius_px=60))
        self.assertEqual(len(result.fovs), 1)
        yy, xx = np.indices(scene.shape)
        circle = (yy - 128) ** 2 + (xx - 160) ** 2 <= 60 ** 2
        self.assertTrue(np.any(scene.allowed_inputs[0] & ~circle))
        self.assertEqual(len(result.fovs[0].cell_points_yx), 1)

    def test_background_is_inside_circle_near_left_of_outer_device_wall(self):
        scene = SurveyScene()
        # Very high clearance deliberately exercises the existing fallback.
        result = self.run_scene(scene, self.settings(radius_px=100, background_clearance_px=10000))
        fov = result.fovs[0]
        point = np.asarray(fov.background_yx)
        self.assertLessEqual(np.linalg.norm(point - [128, 160]), 100)
        raw = np.logical_or.reduce(scene.geometry(fov.image).trench_masks)
        self.assertFalse(raw[tuple(np.rint(point).astype(int))])
        left_edge = np.argwhere(raw)[:, 1].min()
        wall_x = left_edge - 20
        self.assertGreaterEqual(wall_x - point[1], 15)
        self.assertLessEqual(wall_x - point[1], 50)
        np.testing.assert_array_equal(scene.wall_inputs[-1][0], fov.image)
        self.assertIs(scene.wall_inputs[-1][1], scene.geometry(fov.image))
        self.assertEqual(fov.labels[tuple(np.rint(point).astype(int))], 0)

    def test_small_circle_uses_near_left_background_outside_circle(self):
        scene = SurveyScene()
        result = self.run_scene(scene, self.settings(radius_px=30))
        self.assertEqual(len(result.fovs), 1)
        fov = result.fovs[0]
        point = np.asarray(fov.background_yx)
        self.assertGreater(np.linalg.norm(point - [128, 160]), 30)
        raw = np.logical_or.reduce(scene.geometry(fov.image).trench_masks)
        left_edge = np.argwhere(raw)[:, 1].min()
        wall_x = left_edge - 20
        self.assertGreaterEqual(wall_x - point[1], 15)
        self.assertLessEqual(wall_x - point[1], 50)
        self.assertEqual(fov.labels[tuple(np.rint(point).astype(int))], 0)
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_no_background_mode_still_centers_cell(self):
        scene = SurveyScene()
        result = self.run_scene(scene, self.settings(include_background=False))
        self.assertEqual(len(result.fovs), 1)
        self.assertIsNone(result.fovs[0].background_yx)
        self.assertEqual(scene.wall_inputs, [])

    def test_missing_exterior_space_skips_fov_and_restores_stage(self):
        scene = SurveyScene(cells=[(128, 180, 12), (128, 230, 12)])
        result = self.run_scene(scene)
        self.assertEqual(len(result.fovs), 0)
        self.assertTrue(any("outer device wall" in message for message in result.messages))
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_unrecognized_outer_wall_and_off_camera_fallback_skip_fov(self):
        scene = SurveyScene()
        scene.outer_wall = Mock(
            side_effect=ValueError("Outer wall could not be verified")
        )
        result = self.run_scene(scene)
        self.assertEqual(len(result.fovs), 0)
        self.assertTrue(any("250 px-left background fallback unavailable" in message
                            for message in result.messages))
        self.assertTrue(any("Outer wall could not be verified" in message
                            for message in result.messages))
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_fresh_masks_preserve_cellpose_foreground_without_gap_filling(self):
        scene = SurveyScene()
        fov = self.run_scene(scene).fovs[0]
        raw = scene.frames[int(fov.image[0, 0])][1]
        safe = scene.geometry(fov.image).safe_masks[0]
        self.assertTrue(np.all((fov.labels > 0) <= ((raw > 0) & safe)))
        for point in fov.cell_points_yx:
            label = fov.labels[tuple(np.rint(point).astype(int))]
            self.assertGreater(label, 0)
            expected = np.argwhere(fov.labels == label).mean(axis=0)
            np.testing.assert_allclose(point, expected)

    def test_tip_exclusion_chooses_leftmost_eligible_cell_and_removes_whole_mask(self):
        scene = SurveyScene(cells=[(128, 70, 12), (128, 130, 12), (128, 210, 12)])
        result = self.run_scene(scene, self.settings(
            center_yx=(128, 130), radius_px=160, max_cells_per_fov=3,
        ))
        self.assertEqual(len(result.fovs), 1)
        fov = result.fovs[0]
        np.testing.assert_allclose(fov.stage_xyz, scene.origin)
        np.testing.assert_allclose(fov.anchor_yx, [128, 130])
        self.assertEqual(len(fov.cell_points_yx), 2)
        raw = scene.frames[int(fov.image[0, 0])][1]
        self.assertTrue(np.all(fov.labels[raw == 1] == 0))
        self.assertTrue(np.all(fov.labels[raw == 2] > 0))

    def test_tip_excluded_cell_does_not_satisfy_minimum_occupancy(self):
        scene = SurveyScene(cells=[(128, 70, 12), (128, 130, 12), (128, 210, 12)])
        result = self.run_scene(scene, self.settings(min_cells=3))
        self.assertEqual(len(result.fovs), 0)
        self.assertEqual(scene.core.snaps, 1)

    def test_zero_tip_threshold_restores_near_tip_candidate(self):
        scene = SurveyScene(cells=[(128, 70, 12), (128, 130, 12), (128, 210, 12)])
        result = self.run_scene(scene, self.settings(
            center_yx=(128, 130), minimum_tip_distance_px=0, min_cells=3,
        ))
        self.assertEqual(len(result.fovs), 1)
        np.testing.assert_allclose(result.fovs[0].stage_xyz, [940, 2000, 12.5])

    def test_tip_threshold_is_rechecked_after_centering_without_switching_cell(self):
        scene = SurveyScene(cells=[(128, 85, 12), (128, 150, 12), (128, 220, 12)])
        scene.after_move_cells = [(128, 77, 12), *scene.cells[1:]]
        settings = self.settings(center_yx=(128, 130))
        result = self.run_scene(scene, settings)
        self.assertEqual(len(result.fovs), 0)
        self.assertEqual(scene.core.snaps, 2)
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

        disabled = SurveyScene(cells=scene.cells)
        disabled.after_move_cells = scene.after_move_cells
        accepted = self.run_scene(disabled, replace(settings, minimum_tip_distance_px=0))
        self.assertEqual(len(accepted.fovs), 1)

    @staticmethod
    def elongated_segmenter(scene, source_label=1, *, only_after_move=False):
        def segment(image, allowed):
            labels = scene.segment(image, allowed)
            tag = int(image[0, 0])
            if not only_after_move or tag > 1:
                stage = scene.frames[tag][3]
                shift = (-scene.matrix @ (stage[:2] - scene.origin[:2]))[::-1]
                y, x = np.asarray(scene.cells[source_label - 1][:2]) + shift
                yy, xx = np.indices(scene.shape)
                labels[labels == source_label] = 0
                ellipse = ((yy - y) / 6) ** 2 + ((xx - x) / 28) ** 2 <= 1
                labels[ellipse & allowed] = source_label
            return labels
        return segment

    def test_unrecognized_outer_wall_keeps_good_fov_with_250px_fallback(self):
        scene = SurveyScene()
        scene.shape = (256, 1024)
        scene.outer_wall = Mock(side_effect=ValueError(
            "Outer-wall edge is not consistent across the registered device"))
        result = self.run_scene(scene, self.settings(
            center_yx=(128, 500), max_centering_move_um=500))
        self.assertEqual(len(result.fovs), 1)
        fov = result.fovs[0]
        np.testing.assert_array_equal(fov.background_yx, [128., 250.])
        np.testing.assert_allclose(fov.anchor_yx, [128., 500.])
        self.assertEqual(fov.labels[128, 250], 0)
        # The translated physical outer wall is at X=430 in this scene.
        self.assertLess(fov.background_yx[1], 430)
        self.assertTrue(any("Background fallback" in message and "keeping trench" in message
                            for message in result.messages))
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_background_picker_failure_also_keeps_good_fov(self):
        scene = SurveyScene();scene.shape = (256, 1024)
        with patch("napari_raman_widget.selection.automatic._background_point_left_of_trenches",
                   side_effect=ValueError("No nearby background pixel")):
            result = self.run_scene(scene, self.settings(
                center_yx=(128, 500), max_centering_move_um=500))
        self.assertEqual(len(result.fovs), 1)
        np.testing.assert_array_equal(result.fovs[0].background_yx, [128., 250.])
        self.assertTrue(any("No nearby background pixel" in message for message in result.messages))
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_low_circularity_cell_cannot_anchor_or_count_toward_occupancy(self):
        scene = SurveyScene()
        # The later eligible cell leaves the outer wall close to the image edge;
        # this test isolates cell eligibility from the separate exterior rule.
        result = self.run_scene(scene, self.settings(include_background=False),
                                segmenter=self.elongated_segmenter(scene))
        self.assertEqual(len(result.fovs), 1)
        np.testing.assert_allclose(result.fovs[0].stage_xyz, [1020, 2000, 12.5])
        self.assertEqual(len(result.fovs[0].cell_points_yx), 2)

        three_required = SurveyScene()
        rejected = self.run_scene(
            three_required, self.settings(min_cells=3),
            segmenter=self.elongated_segmenter(three_required),
        )
        self.assertEqual(len(rejected.fovs), 0)
        self.assertEqual(three_required.core.snaps, 1)

    def test_low_circularity_cell_is_not_selected_as_an_additional_target(self):
        scene = SurveyScene()
        result = self.run_scene(
            scene, self.settings(radius_px=160, max_cells_per_fov=3),
            segmenter=self.elongated_segmenter(scene, source_label=2),
        )
        self.assertEqual(len(result.fovs), 1)
        np.testing.assert_allclose(result.fovs[0].cell_points_yx, [[128, 160], [128, 290]])

    def test_circularity_is_rechecked_after_centering_without_switching_cell(self):
        scene = SurveyScene()
        result = self.run_scene(
            scene, segmenter=self.elongated_segmenter(scene, only_after_move=True),
        )
        self.assertEqual(len(result.fovs), 0)
        self.assertEqual(scene.core.snaps, 2)
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

        disabled = SurveyScene()
        accepted = self.run_scene(
            disabled, self.settings(minimum_circularity=0),
            segmenter=self.elongated_segmenter(disabled, only_after_move=True),
        )
        self.assertEqual(len(accepted.fovs), 1)
        np.testing.assert_allclose(accepted.fovs[0].stage_xyz, [940, 2000, 12.5])

    def test_zero_circularity_threshold_allows_irregular_mask(self):
        scene = SurveyScene()
        result = self.run_scene(
            scene, self.settings(minimum_circularity=0, min_cells=3),
            segmenter=self.elongated_segmenter(scene),
        )
        self.assertEqual(len(result.fovs), 1)
        np.testing.assert_allclose(result.fovs[0].stage_xyz, [940, 2000, 12.5])

    def test_new_leftmost_cell_cannot_silently_replace_original_anchor(self):
        scene = SurveyScene()
        scene.after_move_cells = scene.cells + [(128, 70, 12)]
        result = self.run_scene(scene, self.settings(minimum_tip_distance_px=0))
        self.assertEqual(len(result.fovs), 0)
        # Reject the changed occupancy instead of chasing the new leftmost mask.
        self.assertFalse(any(np.allclose(move, [910, 2000]) for move in scene.core.moves))

    def test_missing_anchor_cannot_be_replaced_by_another_cell(self):
        scene = SurveyScene()
        scene.after_move_cells = scene.cells[1:]
        result = self.run_scene(scene)
        self.assertEqual(len(result.fovs), 0)
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_anchor_merged_with_neighbor_is_rejected(self):
        scene = SurveyScene(cells=[(128, 100, 12), (128, 140, 12), (128, 230, 12)])

        def merged_segmenter(image, allowed):
            labels = scene.segment(image, allowed)
            if int(image[0, 0]) > 1:
                labels[labels == 2] = 1
                labels[124:133, 160:201] = 1
            return labels

        result = self.run_scene(scene, self.settings(minimum_circularity=0), segmenter=merged_segmenter)
        self.assertEqual(len(result.fovs), 0)
        self.assertTrue(any("merged" in message for message in result.messages))
        self.assertEqual(scene.core.snaps, 2)

    def test_verification_rejects_trench_with_only_one_remaining_cell(self):
        scene = SurveyScene()
        scene.after_move_cells = [scene.cells[0]]
        self.assertEqual(len(self.run_scene(scene).fovs), 0)

    def test_lost_geometry_during_centering_does_not_save_fov(self):
        scene = SurveyScene()
        scene.invalid_geometry_after_move = True
        self.assertEqual(len(self.run_scene(scene).fovs), 0)
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_calibration_residual_gets_bounded_corrections(self):
        scene = SurveyScene()
        result = self.run_scene(
            scene, self.settings(centering_tolerance_px=20),
            pixel_to_stage=lambda xy: -.6 * np.asarray(xy),
        )
        self.assertEqual(len(result.fovs), 1)
        self.assertGreater(scene.core.snaps, 2)
        self.assertLessEqual(scene.core.snaps, 4)
        self.assertLessEqual(result.fovs[0].centering_error_px, 20)

    def test_tip_motion_tolerance_checks_2d_error_after_the_centering_move(self):
        defaults = self.settings(include_background=False)
        self.assertEqual(defaults.tip_motion_tolerance_px, 80)
        wide_circle = replace(defaults, centering_tolerance_px=90, radius_px=90)
        for settings, error_yx, accepted in (
            (defaults, (18, -24), True),  # 30 px
            (replace(defaults, tip_motion_tolerance_px=25), (18, -24), False),
            (defaults, (22, -29), True),  # 36.4 px, within the 40 px centering tolerance
            (wide_circle, (0, -80), True),
            (wide_circle, (0, -81), False),
        ):
            with self.subTest(tolerance=settings.tip_motion_tolerance_px, error_yx=error_yx):
                # The survey requests a 60 px shift in X. The synthetic stage
                # moves the entire scene by that amount plus the known error.
                dy, dx = error_yx
                scene = SurveyScene(matrix=[[(60 + dx) / 60, 0], [dy / 60, 1]])
                result = self.run_scene(scene, settings, pixel_to_stage=lambda xy: -np.asarray(xy))
                self.assertEqual(scene.core.snaps, 2)
                self.assertEqual(bool(result.fovs), accepted)
                if accepted:
                    self.assertAlmostEqual(result.fovs[0].centering_error_px, np.hypot(dy, dx))
                else:
                    warning, = [msg for msg in result.messages if "observed movement disagrees" in msg]
                    self.assertIn(f"tip error={np.hypot(dy, dx):.2f} px", warning)
                    self.assertIn(f"limit={settings.tip_motion_tolerance_px:g} px", warning)
                    self.assertIn("predicted YX=(0.0, 60.0)", warning)
                    self.assertIn(f"observed YX=({dy:.1f}, {60 + dx:.1f})", warning)

    def test_failed_centering_stops_after_correction_limit(self):
        scene = SurveyScene()
        result = self.run_scene(
            scene, self.settings(max_corrections=1, centering_tolerance_px=5),
            pixel_to_stage=lambda xy: -.6 * np.asarray(xy),
        )
        self.assertEqual(len(result.fovs), 0)
        self.assertLessEqual(scene.core.snaps, 3)
        self.assertTrue(any("correction limit" in message for message in result.messages))
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_skipped_motion_evidence_records_trench_coordinates_and_raw_camera_frames(self):
        # The targeted cell starts at (128,100), while the synthetic trench
        # anchor starts at (128,150). The requested and actual shifts differ.
        scene = SurveyScene(matrix=[[0.6, 0], [0.3, 1]])
        with TemporaryDirectory() as folder:
            result = self.run_scene(
                scene, self.settings(tip_motion_tolerance_px=25, include_background=False),
                pixel_to_stage=lambda xy: -np.asarray(xy), skipped_image_dir=Path(folder),
            )
            self.assertFalse(result.fovs)
            metadata_path, = Path(folder).rglob("measurements.json")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertIn("observed movement disagrees", metadata["reason"])
            self.assertEqual(metadata["field_number"], 1)
            self.assertEqual(metadata["trench_index"], 0)
            self.assertEqual(metadata["attempt"], 1)
            np.testing.assert_allclose(metadata["start_tip_yx"], [128, 150])
            np.testing.assert_allclose(metadata["requested_shift_yx"], [0, 60])
            np.testing.assert_allclose(metadata["predicted_tip_yx"], [128, 210])
            np.testing.assert_allclose(metadata["detected_tip_yx"], [146, 186])
            self.assertAlmostEqual(metadata["tip_error_px"], 30)
            self.assertEqual(metadata["tip_tolerance_px"], 25)
            for tag, filename in ((1, "before.tif"), (2, "after.tif")):
                saved = tifffile.imread(metadata_path.with_name(filename))
                self.assertEqual(saved.dtype, scene.frames[tag][0].dtype)
                np.testing.assert_array_equal(saved, scene.frames[tag][0])
            self.assertTrue(metadata_path.with_name("comparison.png").is_file())
            self.assertTrue(any(str(metadata_path.parent) in line for line in result.messages))
            self.assertEqual(scene.core.snaps, 2)
            np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_skipped_evidence_marks_missing_detection_or_exposure(self):
        for skip_before_move in (False, True):
            with self.subTest(before_move=skip_before_move), TemporaryDirectory() as folder:
                scene = SurveyScene()
                scene.invalid_geometry_after_move = True
                settings = self.settings(max_centering_move_um=20 if skip_before_move else 100)
                result = self.run_scene(scene, settings, skipped_image_dir=Path(folder))
                self.assertFalse(result.fovs)
                metadata_path, = Path(folder).rglob("measurements.json")
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                np.testing.assert_allclose(metadata["predicted_tip_yx"], [128, 210])
                self.assertIsNone(metadata["detected_tip_yx"])
                self.assertIsNone(metadata["tip_error_px"])
                self.assertTrue(metadata_path.with_name("before.tif").is_file())
                self.assertEqual(metadata_path.with_name("after.tif").exists(), not skip_before_move)
                self.assertEqual(scene.core.snaps, 1 if skip_before_move else 2)

    def test_skipped_evidence_uses_last_correction_pair(self):
        scene = SurveyScene()
        with TemporaryDirectory() as folder:
            result = self.run_scene(
                scene, self.settings(max_corrections=1, centering_tolerance_px=5),
                pixel_to_stage=lambda xy: -0.6 * np.asarray(xy), skipped_image_dir=Path(folder),
            )
            self.assertFalse(result.fovs)
            metadata_path, = Path(folder).rglob("measurements.json")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["attempt"], 2)
            np.testing.assert_array_equal(tifffile.imread(metadata_path.with_name("before.tif")),
                                          scene.frames[2][0])
            np.testing.assert_array_equal(tifffile.imread(metadata_path.with_name("after.tif")),
                                          scene.frames[3][0])
            np.testing.assert_allclose(metadata["start_tip_yx"], [128, 186])
            np.testing.assert_allclose(metadata["predicted_tip_yx"], [128, 210], atol=.1)

    def test_successful_centering_creates_no_skip_evidence(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "skipped"
            result = self.run_scene(SurveyScene(), skipped_image_dir=output)
            self.assertEqual(len(result.fovs), 1)
            self.assertFalse(output.exists())

    def test_evidence_write_failure_preserves_skip_and_survey_completion(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "occupied"
            output.write_text("sentinel", encoding="utf-8")
            scene = SurveyScene()
            scene.invalid_geometry_after_move = True
            result = self.run_scene(scene, skipped_image_dir=output)
            self.assertFalse(result.fovs)
            self.assertFalse(result.stopped)
            self.assertTrue(any("geometry was not recognized after centering" in message
                                for message in result.messages))
            self.assertTrue(any("Could not save skipped trench images" in message
                                and str(output) in message for message in result.messages))
            self.assertEqual(output.read_text(encoding="utf-8"), "sentinel")
            np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_centering_tolerance_cannot_place_target_outside_small_circle(self):
        scene = SurveyScene()
        result = self.run_scene(
            scene, self.settings(radius_px=1, include_background=False),
            pixel_to_stage=lambda xy: -.6 * np.asarray(xy),
        )
        self.assertEqual(len(result.fovs), 0)

    def test_initial_centering_move_cannot_exceed_margin(self):
        scene = SurveyScene()
        result = self.run_scene(scene, self.settings(max_centering_move_um=20))
        self.assertEqual(len(result.fovs), 0)
        self.assertTrue(all(np.linalg.norm(move - scene.origin[:2]) <= 20
                            for move in scene.core.moves))

    def test_cumulative_corrections_stay_within_tile_margin(self):
        scene = SurveyScene()

        def imperfect_calibration(xy):
            xy = np.asarray(xy)
            return -xy * (.7 if np.linalg.norm(xy) >= 30 else 1.4)

        result = self.run_scene(
            scene, self.settings(max_centering_move_um=55, centering_tolerance_px=5),
            pixel_to_stage=imperfect_calibration,
        )
        self.assertEqual(len(result.fovs), 0)
        self.assertTrue(all(np.linalg.norm(move - scene.origin[:2]) <= 55
                            for move in scene.core.moves))

    def test_overlapping_tiles_do_not_duplicate_same_physical_trench(self):
        scene = SurveyScene()
        result = self.run_scene(scene, self.settings(
            x_range_um=20, y_range_um=0, x_step_um=20,
            max_fovs=8,
        ))
        self.assertEqual(len(result.fovs), 1)
        self.assertGreater(result.surveyed_fields, 1)
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_two_trenches_in_one_survey_frame_create_distinct_centered_fovs(self):
        scene = TwoTrenchScene()
        result = self.run_scene(scene, self.settings(max_fovs=2))
        self.assertEqual(len(result.fovs), 2)
        self.assertEqual(result.surveyed_fields, 1)
        np.testing.assert_allclose(result.fovs[0].stage_xyz, [940, 2000, 12.5])
        np.testing.assert_allclose(result.fovs[1].stage_xyz, [920, 2060, 12.5])
        for fov in result.fovs:
            np.testing.assert_allclose(fov.anchor_yx, [128, 160])
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_cancel_preserves_only_already_verified_fovs(self):
        scene = TwoTrenchScene()
        stop = False

        def progress(_completed, _total, message):
            nonlocal stop
            if "Saved FOV 1" in message:
                stop = True

        result = self.run_scene(
            scene, self.settings(max_fovs=2), progress=progress,
            cancel_check=lambda: stop,
        )
        self.assertTrue(result.stopped)
        self.assertEqual(len(result.fovs), 1)
        np.testing.assert_allclose(result.fovs[0].stage_xyz, [940, 2000, 12.5])
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_cancel_during_verification_does_not_save_unverified_fov(self):
        scene = SurveyScene()
        result = self.run_scene(scene, cancel_check=lambda: scene.core.snaps >= 2)
        self.assertTrue(result.stopped)
        self.assertEqual(len(result.fovs), 0)
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_cancel_before_start_makes_no_stage_move(self):
        scene = SurveyScene()
        result = self.run_scene(scene, cancel_check=lambda: True)
        self.assertTrue(result.stopped)
        self.assertEqual(scene.core.moves, [])
        self.assertEqual(scene.core.snaps, 0)

    def test_camera_exception_restores_origin(self):
        scene = SurveyScene()
        scene.core.fail_snap = 2
        with self.assertRaisesRegex(RuntimeError, "simulated camera failure"):
            self.run_scene(scene)
        np.testing.assert_allclose(scene.core.xyz, scene.origin)

    def test_running_mda_refused_before_hardware_access(self):
        scene = SurveyScene()
        scene.core.mda.is_running = lambda: True
        with self.assertRaises((ValueError, RuntimeError)):
            self.run_scene(scene)
        self.assertEqual(scene.core.calls, [])

    def test_live_camera_refused_without_stopping_it(self):
        scene = SurveyScene()
        scene.core.live = True
        with self.assertRaises((ValueError, RuntimeError)):
            self.run_scene(scene)
        self.assertEqual(scene.core.calls, [])
        self.assertTrue(scene.core.live)

    def test_new_mda_start_during_analysis_blocks_next_move_and_restore(self):
        scene = SurveyScene()

        def geometry_with_external_mda_start(image):
            geometry = scene.geometry(image)
            scene.core.mda.is_running = lambda: True
            return geometry

        with self.assertRaisesRegex(RuntimeError, "MDA"):
            self.run_scene(scene, geometry_detector=geometry_with_external_mda_start)
        self.assertEqual(scene.core.snaps, 1)
        self.assertEqual(len(scene.core.moves), 1)
        np.testing.assert_allclose(scene.core.moves[0], scene.origin[:2])
        self.assertTrue(scene.core.mda.is_running())

    def test_degenerate_calibration_fails_without_stage_movement(self):
        for calibration in (
            lambda xy: np.asarray([np.nan, 1]),
            lambda xy: np.asarray([0., 0.]),
            lambda xy: np.asarray([xy[0], 0.]),
        ):
            with self.subTest(calibration=calibration):
                scene = SurveyScene()
                with self.assertRaises(ValueError):
                    self.run_scene(scene, pixel_to_stage=calibration)
                self.assertEqual(scene.core.moves, [])

    def test_trench_clipped_at_image_boundary_is_not_used_for_leftmost_cell(self):
        scene = SurveyScene()

        def clipped_geometry(image):
            geometry = scene.geometry(image)
            raw = geometry.trench_masks[0].copy()
            raw[128, -1] = True
            return replace(geometry, trench_masks=(raw,))

        result = self.run_scene(scene, geometry_detector=clipped_geometry)
        self.assertEqual(len(result.fovs), 0)
        self.assertEqual(scene.allowed_inputs, [])

    def test_invalid_settings_fail_before_moving_stage(self):
        for kwargs in (
            {"min_cells": 0}, {"min_cells": 1.5}, {"max_fovs": 0}, {"x_step_um": 0},
            {"max_cells": 0}, {"max_cells": 1}, {"max_cells": 2.5}, {"max_cells": float("nan")},
            {"radius_px": -1}, {"center_yx": (float("nan"), 160)},
            {"x_range_um": -1}, {"max_centering_move_um": 0},
            {"tip_motion_tolerance_px": -1}, {"tip_motion_tolerance_px": float("nan")},
            {"minimum_tip_distance_px": -1}, {"minimum_tip_distance_px": float("nan")},
            {"minimum_circularity": -0.1}, {"minimum_circularity": 1.1},
            {"minimum_circularity": float("nan")},
        ):
            with self.subTest(kwargs=kwargs):
                scene = SurveyScene()
                with self.assertRaises(ValueError):
                    self.run_scene(scene, self.settings(**kwargs))
                self.assertEqual(scene.core.moves, [])


if __name__ == "__main__":
    unittest.main()
