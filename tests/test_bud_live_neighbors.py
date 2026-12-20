"""Raman target behavior when surrounding Bud outlines supply the identity evidence."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from napari_raman_widget.bud_association import Evidence
from napari_raman_widget.bud_neighbors import CellLink
from napari_raman_widget.bud_tracking import BudTrenchTracker
from napari_raman_widget.trench_tracking import (
    DEFAULT_TRENCH_CONFIG, RegisteredTrenchGeometry, TrenchFrameContext, TrenchPose, TrenchTarget,
)


STRIP = (78, 200)
CAMERA = (116, 260)
ORIGIN = np.array([16, 24])
LEFT = (30, 44)
MIDDLE = (30, 83)
RIGHT = (30, 122)
TEXTURE = np.random.default_rng(184).integers(400, 3800, (3, 20, 20), dtype=np.uint16)


def camera_center(cell, origin=ORIGIN):
    return np.asarray(cell, dtype=float) + origin + 9.5


def observe(tracker, time, objects, targets, *, origin=ORIGIN):
    """Place the registered Bud strip at a native camera offset."""
    labels = np.zeros(STRIP, np.uint16)
    image = np.full(STRIP, 1000, np.uint16)
    for native_id, (y, x), texture in objects:
        region = np.s_[y:y+20, x:x+20]
        labels[region] = native_id
        if texture is not None:
            image[region] = TEXTURE[texture]
    full_image = np.zeros(CAMERA, np.uint16)
    full_labels = np.zeros(CAMERA, np.uint16)
    y, x = origin
    camera_slice = np.s_[y:y+STRIP[0], x:x+STRIP[1]]
    full_labels[camera_slice] = labels
    full_image[camera_slice] = image
    safe = np.zeros(CAMERA, bool)
    safe[camera_slice] = True
    pose = TrenchPose(0., tuple(origin - ORIGIN))
    geometry = RegisteredTrenchGeometry((safe,), (safe,), True, 1., pose, True)
    config = replace(DEFAULT_TRENCH_CONFIG, reference_image_shape_yx=CAMERA)
    context = TrenchFrameContext(0, time, geometry, 0, CAMERA, config)
    affine = np.array([[1., 0., x], [0., 1., y]])
    return tracker.update(
        context, full_image, full_labels, [TrenchTarget(token, aim) for token, aim in targets],
        strip_image=image, strip_labels=labels, strip_to_camera_xy=affine,
    )


def stationary_footprint(old, current, state, radius, axial):
    """Simulate a failed ordinary image match without changing native texture."""
    return Evidence(state.center, state.shadow, np.empty((0, 2)), "walls")


def correction(destination, reason):
    return CellLink(destination, reason, reason == "coherent_texture", .83, .83)


class TestBudLiveNeighbors(TestCase):
    def setUp(self):
        self.tracker = BudTrenchTracker()
        self.addCleanup(patch.stopall)
        patch("napari_raman_widget.bud_motion.btrack_links", return_value={}).start()

    def assert_on(self, update, index, label):
        self.assertTrue(update.accepted[index], update.reasons)
        pixel = np.floor(update.points_yx[index]).astype(int)
        self.assertEqual(update.labels[tuple(pixel)], label)

    def test_unmarked_flanks_recover_the_middle_mask_twice_from_real_strip_pixels(self):
        # The middle region has no brightfield texture. Its flanks remain
        # independently recognizable even though only the middle cell has a Raman point.
        patch("napari_raman_widget.bud_tracking._transport", side_effect=stationary_footprint).start()
        update = observe(self.tracker, 0, [(1, LEFT, 0), (2, MIDDLE, None), (3, RIGHT, 2)],
                         [("target", camera_center(MIDDLE))])
        for t, (new_y, native_id) in enumerate([(42, 8), (54, 1)], start=1):
            update = observe(self.tracker, t, [(5, LEFT, 0), (native_id, (new_y, 83), None), (7, RIGHT, 2)],
                             [("target", update.points_yx[0])])
            self.assert_on(update, 0, native_id)
            self.assertEqual(update.reasons, ("flanking_neighbors",))
            self.assertIsNone(update.results[0].channel_motion_yx)
            self.assertNotIn("target", self.tracker._positions[0].verified)
        current = [(5, LEFT, 0), (9, (54, 83), None), (7, RIGHT, 2)]
        again = observe(self.tracker, 3, current, [("target", update.points_yx[0])])
        self.assert_on(again, 0, 9)
        self.assertEqual(again.reasons, ("image_supported_outline",))
        self.assertIn("target", self.tracker._positions[0].verified)
        self.assertIsNone(again.results[0].channel_motion_yx)
        next_frame = observe(self.tracker, 4, current, [("target", again.points_yx[0])])
        np.testing.assert_allclose(next_frame.results[0].channel_motion_yx, [0., 0.])

    def test_three_cells_moving_together_correct_a_failed_ordinary_match(self):
        patch("napari_raman_widget.bud_tracking._transport", side_effect=stationary_footprint).start()
        old = [(1, LEFT, 0), (2, MIDDLE, 1), (3, RIGHT, 2)]
        update = observe(self.tracker, 0, old, [("target", camera_center(MIDDLE))])
        new = [(label+3, (y, x+14), texture) for label, (y, x), texture in old]
        result = observe(self.tracker, 1, new, [("target", update.points_yx[0])])
        self.assert_on(result, 0, 5)
        self.assertEqual(result.reasons, ("coherent_texture",))
        self.assertIn("target", self.tracker._positions[0].verified)
        np.testing.assert_allclose(result.results[0].channel_motion_yx, [0, 14])

    def test_manual_retarget_uses_the_edited_source_instead_of_the_old_tracks_correction(self):
        source = [(1, LEFT, 0), (2, MIDDLE, 1), (3, RIGHT, 2)]
        observe(self.tracker, 0, source, [("target", camera_center(MIDDLE))])
        with patch("napari_raman_widget.bud_neighbors.frame_links",
                   return_value={2: correction(6, "flanking_neighbors")}):
            result = observe(self.tracker, 1, [(4, LEFT, 0), (6, MIDDLE, 1), (7, RIGHT, 2)],
                             [("target", camera_center(RIGHT))])
        self.assert_on(result, 0, 7)
        self.assertEqual(result.results[0].identity_reason, "manual_reseed")
        self.assertIsNone(result.results[0].channel_motion_yx)

    def test_ordinary_tentative_native_landing_can_take_a_correction_next_frame(self):
        left, right = (30, 20), (30, 160)
        observe(self.tracker, 0, [(1, left, 0), (2, MIDDLE, 1), (3, right, 2)],
                [("target", camera_center(MIDDLE))])
        original_center = self.tracker._positions[0].targets["target"].center.copy()
        middle = (42, 83)
        with patch("napari_raman_widget.bud_tracking._transport", side_effect=stationary_footprint), patch(
            "napari_raman_widget.bud_neighbors.frame_links",
            side_effect=[{}, {5: correction(7, "coherent_texture")}, {}],
        ):
            fallback = observe(self.tracker, 1, [(4, left, 0), (5, middle, 1), (6, right, 2)],
                               [("target", camera_center(MIDDLE))])
            self.assert_on(fallback, 0, 5)
            self.assertEqual(fallback.reasons, ("on_cell_fallback",))
            state = self.tracker._positions[0].targets["target"]
            self.assertEqual(state.native_label, 5)
            self.assertEqual(state.seed, (0, 2))
            np.testing.assert_array_equal(state.center, original_center)
            self.assertNotIn("target", self.tracker._positions[0].verified)

            current = [(4, left, 0), (7, middle, 1), (6, right, 2)]
            verified = observe(self.tracker, 2, current, [("target", fallback.points_yx[0])])
            self.assert_on(verified, 0, 7)
            self.assertEqual(verified.reasons, ("coherent_texture",))
            self.assertIn("target", self.tracker._positions[0].verified)
            self.assertIsNone(verified.results[0].channel_motion_yx)
            following = observe(self.tracker, 3, current, [("target", verified.points_yx[0])])
            np.testing.assert_allclose(following.results[0].channel_motion_yx, [0., 0.])

    def test_unreachable_native_destination_holds_even_when_a_different_mask_is_nearby(self):
        source = [(1, LEFT, 0), (2, MIDDLE, 1), (3, RIGHT, 2)]
        aim = camera_center(MIDDLE)
        observe(self.tracker, 0, source, [("target", aim)])
        # In registered space the middle cell moves only 30 pixels. Added
        # stage translation puts even its closest native pixel beyond the 35-pixel aim limit.
        new = [(4, (30, 60), 0), (5, (30, 113), 1), (6, (30, 150), 2)]
        with patch("napari_raman_widget.bud_neighbors.frame_links",
                   return_value={2: correction(5, "coherent_texture")}):
            result = observe(self.tracker, 1, new, [("target", aim)], origin=ORIGIN+[0, 20])
        self.assertFalse(result.accepted[0], result.reasons)
        np.testing.assert_array_equal(result.points_yx[0], aim)

    def test_coherent_link_can_reach_only_the_edge_of_the_correct_cell(self):
        source = [(1, LEFT, 0), (2, MIDDLE, 1), (3, RIGHT, 2)]
        aim = camera_center(MIDDLE)
        observe(self.tracker, 0, source, [("target", aim)])
        new = [(4, (30, 60), 0), (5, (30, 105), 1), (6, (30, 150), 2)]
        with patch("napari_raman_widget.bud_neighbors.frame_links",
                   return_value={2: correction(5, "coherent_texture")}):
            result = observe(self.tracker, 1, new, [("target", aim)], origin=ORIGIN+[0, 18])
        self.assert_on(result, 0, 5)
        self.assertEqual(result.reasons, ("coherent_texture_edge",))
        self.assertLessEqual(result.results[0].step_px, 35)
        self.assertIsNone(result.results[0].channel_motion_yx)
        self.assertNotIn("target", self.tracker._positions[0].verified)

    def test_corrected_destination_cannot_take_a_mask_reserved_by_a_held_target(self):
        # The unassigned mark is in background at t0 and lies inside the new
        # destination at t1. The two targets cannot acquire the same mask.
        left, right = (30, 20), (30, 160)
        source = [(1, left, 0), (2, MIDDLE, 1), (3, right, 2)]
        aim = camera_center(MIDDLE)
        reserved = ORIGIN + [57., 92.]
        targets = [("moving", aim), ("held", reserved)]
        observe(self.tracker, 0, source, targets)
        with patch("napari_raman_widget.bud_neighbors.frame_links",
                   return_value={2: correction(5, "flanking_neighbors")}):
            result = observe(self.tracker, 1, [(4, left, 0), (5, (42, 83), 1), (6, right, 2)], targets)
        self.assertFalse(result.accepted[0], result.reasons)
        np.testing.assert_array_equal(result.points_yx[0], aim)

    def test_tentative_flank_cannot_displace_a_verified_owner_to_a_reachable_fallback(self):
        objects = [(1, LEFT, 0), (2, MIDDLE, 1), (3, RIGHT, 2)]
        targets = [("flank", camera_center(MIDDLE)), ("verified", camera_center(RIGHT))]
        observe(self.tracker, 0, objects, targets)
        # Native 5 has strong image evidence from source 3. Native 6 is a
        # reachable on-cell fallback for source 3 if its true mask is stolen.
        current = [(4, LEFT, 0), (5, (30, 112), 2), (6, (30, 147), 1)]

        def evidence(old, frame, state, radius, axial):
            if state.native_label == 3:
                cell = frame.cells[5]
                return Evidence(cell.center, cell.mask, np.empty((0, 2)), "brightfield")
            return stationary_footprint(old, frame, state, radius, axial)

        with patch("napari_raman_widget.bud_tracking._transport", side_effect=evidence), patch(
            "napari_raman_widget.bud_neighbors.frame_links", return_value={2: correction(5, "flanking_neighbors")}
        ):
            result = observe(self.tracker, 1, current, targets)
        self.assertFalse(result.accepted[0], result.reasons)
        self.assertEqual(result.reasons[0], "neighbor_destination_reserved")
        np.testing.assert_array_equal(result.points_yx[0], targets[0][1])
        self.assert_on(result, 1, 5)
        self.assertIn("verified", self.tracker._positions[0].verified)
