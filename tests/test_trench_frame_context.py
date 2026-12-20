"""Persistent per-position trench geometry shared across one frame's consumers."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi
from skimage.draw import disk

from napari_raman_widget import trench_tracking as tt


SHAPE = tt.DEFAULT_TRENCH_CONFIG.reference_image_shape_yx
POINT = np.asarray((468.0, 900.0))


def cell_mask(point):
    mask = np.zeros(SHAPE, dtype=bool)
    mask[disk(point, 12, shape=SHAPE)] = True
    return mask


class TrenchFrameContextTests(unittest.TestCase):
    def test_shared_context_does_not_register_or_build_masks_twice(self):
        tracker = tt.TrenchConstraintTracker()
        image = np.zeros(SHAPE, dtype=np.float32)
        context = tracker.prepare_frame(
            2, 3, image, trench_center_yx=POINT,
            pose_override=tt.TrenchPose(shift_yx=(-40, 0)),
        )
        with patch.object(tracker, "_pose", side_effect=AssertionError("second alignment")), patch.object(
            tt, "_pose_trench_masks", side_effect=AssertionError("second masks"),
        ):
            update = tracker.update(2, 3, image, [], frame_context=context)
        assert update.pose is context.geometry.pose
        assert update.geometry_valid


    def test_selected_trench_stays_with_device_after_circle_is_nearer_neighbor(self):
        tracker = tt.TrenchConstraintTracker(
            replace(tt.DEFAULT_TRENCH_CONFIG, track_cell_appearance=False),
        )
        image = np.zeros(SHAPE, dtype=np.float32)
        previous = POINT.copy()
        selected = None
        for t, drift in enumerate((0, -20, -40, -60)):
            pose = tt.TrenchPose(shift_yx=(drift, 0))
            expected = POINT + (drift, 0)
            context = tracker.prepare_frame(
                0, t, image, trench_center_yx=POINT, pose_override=pose,
            )
            if t == 0:
                selected = context.selected_trench_index
            assert context.selected_trench_index == selected
            with patch.object(tt, "_cell_watershed", return_value=cell_mask(expected)), patch.object(
                tt, "_template_candidate", return_value=(expected, 1.0, True),
            ):
                update = tracker.update(
                    0, t, image, [tt.TrenchTarget("cell", previous, expected)],
                    frame_context=context, trench_center_yx=POINT,
                )
            assert update.accepted[0], update.reasons
            np.testing.assert_allclose(update.points_yx[0], expected)
            assert np.linalg.norm(update.points_yx[0] - previous) <= 25
            previous = update.points_yx[0]
        assert tt.nearest_trench_index(context.geometry.trench_masks, POINT) != selected


    def test_real_incremental_alignment_accumulates_beyond_global_bound(self):
        tracker = tt.TrenchConstraintTracker()
        reference = tt._reference_response(tracker.config)
        with patch.object(tt, "_global_pose", return_value=tt.TrenchPose()) as initial:
            for t, drift in enumerate((0, -20, -40, -60)):
                response = ndi.shift(reference, (drift, 0), order=1, mode="constant")
                with patch.object(tt, "_wall_response", return_value=response):
                    context = tracker.prepare_frame(0, t, response, trench_center_yx=POINT)
                assert context.geometry.geometry_valid
                assert abs(context.geometry.pose.shift_yx[0] - drift) <= 0.5
                assert context.selected_trench_index == 4
            assert initial.call_count == 1
        assert abs(context.geometry.pose.shift_yx[0]) > tracker.config.maximum_global_shift_yx[0]


    def test_incremental_alignment_can_follow_slight_rotation(self):
        config = tt.DEFAULT_TRENCH_CONFIG
        previous = tt._reference_response(config)
        expected = tt.TrenchPose(angle_deg=0.25, shift_yx=(-3, 2))
        current = ndi.shift(ndi.rotate(previous, .25, reshape=False, order=1), (-3, 2), order=1)
        result = tt._incremental_pose(current, previous, tt.TrenchPose(), config)
        assert result is not None
        assert result.angle_deg == expected.angle_deg
        np.testing.assert_allclose(result.shift_yx, expected.shift_yx, atol=.5)


    def test_failed_frame_has_no_stale_masks_and_recovers_from_last_good_frame(self):
        tracker = tt.TrenchConstraintTracker()
        image = np.zeros(SHAPE, dtype=np.float32)
        good = tracker.prepare_frame(0, 0, image, trench_center_yx=POINT, pose_override=tt.TrenchPose())
        old_response = tracker._positions[0].response
        failed = tracker.prepare_frame(
            0, 1, image, trench_center_yx=POINT,
            pose_override=tt.TrenchPose(shift_yx=(100, 0), score=.1),
        )
        assert not failed.geometry.geometry_valid
        assert not failed.geometry.trench_masks
        assert not failed.geometry.safe_masks
        assert failed.selected_trench_index == good.selected_trench_index
        assert tracker._positions[0].pose is good.geometry.pose
        assert tracker._positions[0].response is old_response
        recovered_pose = tt.TrenchPose(shift_yx=(-3, 0))
        with patch.object(tt, "_incremental_pose", return_value=recovered_pose) as recovery:
            recovered = tracker.prepare_frame(0, 2, image, trench_center_yx=POINT)
        assert recovery.call_args.args[2] is good.geometry.pose
        assert recovered.geometry.pose is recovered_pose
        assert recovered.selected_trench_index == good.selected_trench_index


    def test_template_recovery_preserves_lattice_numbering_after_large_total_drift(self):
        tracker = tt.TrenchConstraintTracker()
        reference = tt._reference_response(tracker.config)
        prior = tt.TrenchPose(shift_yx=(-55, 0))
        first = ndi.shift(reference, prior.shift_yx, order=1)
        tracker.prepare_frame(0, 0, first, trench_center_yx=POINT, pose_override=prior)
        current = ndi.shift(reference, (-58, 0), order=1)
        with patch.object(tt, "_wall_response", return_value=current), patch.object(
            tt, "_incremental_pose", return_value=None,
        ), patch.object(tt, "_global_pose", side_effect=AssertionError("renumbered lattice")):
            context = tracker.prepare_frame(0, 1, current, trench_center_yx=POINT)
        assert context.geometry.geometry_valid
        np.testing.assert_allclose(context.geometry.pose.shift_yx, (-58, 0), atol=.5)


    def test_positions_have_independent_selection_and_reset_reselects(self):
        tracker = tt.TrenchConstraintTracker()
        image = np.zeros(SHAPE, dtype=np.float32)
        first = tracker.prepare_frame(0, 0, image, trench_center_yx=POINT, pose_override=tt.TrenchPose())
        shifted_pose = tt.TrenchPose(shift_yx=(-60, 0))
        other = tracker.prepare_frame(1, 0, image, trench_center_yx=POINT, pose_override=shifted_pose)
        assert other.selected_trench_index != first.selected_trench_index
        tracker.reset()
        reset = tracker.prepare_frame(0, 0, image, trench_center_yx=POINT, pose_override=shifted_pose)
        assert reset.selected_trench_index == other.selected_trench_index


    def test_context_rejects_mismatched_frame_or_configuration(self):
        tracker = tt.TrenchConstraintTracker()
        image = np.zeros(SHAPE, dtype=np.float32)
        context = tracker.prepare_frame(0, 0, image, pose_override=tt.TrenchPose())
        for change in ("position", "time", "shape", "config"):
            with self.subTest(change=change):
                candidate_image = image
                candidate_tracker = tracker
                position, time_index = 0, 0
                if change == "position":
                    position = 1
                elif change == "time":
                    time_index = 1
                elif change == "shape":
                    candidate_image = image[:-1]
                else:
                    candidate_tracker = tt.TrenchConstraintTracker(replace(tracker.config, wall_clearance_px=5))
                with self.assertRaisesRegex(ValueError, "frame_context"):
                    candidate_tracker.update(position, time_index, candidate_image, [], frame_context=context)
