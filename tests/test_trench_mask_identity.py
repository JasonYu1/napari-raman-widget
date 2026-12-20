"""Persistent mask ownership through the public, hardware-free trench tracker."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

from napari_raman_widget import trench_tracking as tt
from napari_raman_widget.cell_identity import CellMatch
from napari_raman_widget.mask_identity import (
    assign_cell_landings, cell_mask_candidates, reachable_cell_landings, select_cell_mask, warp_cell_mask,
)


SHAPE = (256, 320)
NATIVE = (128, 160)
IMAGE = np.random.default_rng(4).normal(size=SHAPE).astype(np.float32)
CONFIG = replace(
    tt.DEFAULT_TRENCH_CONFIG,
    reference_image_shape_yx=SHAPE,
    maximum_step_px=25.0,
)


def rectangle(y=60, x=70, h=10, w=10, shape=NATIVE):
    mask = np.zeros(shape, bool)
    mask[y - h // 2:y + (h + 1) // 2, x - w // 2:x + (w + 1) // 2] = True
    return mask


def centroid(mask):
    return (np.asarray(ndi.center_of_mass(mask)) + .5) * np.asarray(SHAPE) / mask.shape - .5


def context(time, pose=None, valid=True, allowed=None, position=0, wall_aligned=False):
    region = np.ones(SHAPE, bool) if allowed is None else allowed
    geometry = tt.RegisteredTrenchGeometry(
        (region,) if valid else (),
        (region,) if valid else (),
        valid,
        1.0 if valid else .1,
        tt.TrenchPose() if pose is None else pose,
        wall_aligned,
    )
    return tt.TrenchFrameContext(position, time, geometry, 0, SHAPE, CONFIG)


def match_at(point, accepted=True):
    return CellMatch(np.asarray(point, float), accepted, .95, 0., .25)


def update(tracker, time, labels, previous, tokens=("cell",), image=IMAGE,
           recovery_label_ids=frozenset(), **context_options):
    frame_context = context(time, **context_options)
    targets = [tt.TrenchTarget(token, point, point) for token, point in zip(tokens, previous)]
    return tracker.update(
        frame_context.position,
        time,
        image,
        targets,
        labels,
        2.0,
        frame_context=frame_context,
        recovery_label_ids=recovery_label_ids,
    )


def initialize(mask=None, point=None, pose=None):
    mask = rectangle() if mask is None else mask
    point = centroid(mask) if point is None else np.asarray(point, float)
    tracker = tt.TrenchConstraintTracker(CONFIG)
    first = update(tracker, 0, mask.astype(np.uint16), [point], pose=pose)
    assert first.accepted[0], first.reasons
    return tracker, first


def emitted_mask(result, slot=0):
    pixel = np.floor(result.points_yx[slot] * np.asarray(result.labels.shape) / SHAPE).astype(int)
    value = result.labels[tuple(pixel)]
    assert value != 0
    return result.labels == value


class TrenchMaskIdentityTests(unittest.TestCase):
    def test_reported_cell_motion_excludes_stage_motion_edits_and_uncertain_frames(self):
        tracker = tt.TrenchConstraintTracker(CONFIG)
        mask = rectangle()
        aim = [centroid(mask)]
        # Each entry gives the camera-space displacement of the walls and the
        # cell's additional displacement in the channel, relative to frame 0.
        cases = [
            (0, (0, 0), (0, 0), "A", True, False, None),
            (1, (4, 6), (0, 0), "A", True, False, (0, 0)),
            (2, (2, 4), (0, 4), "A", True, False, (0, 4)),
            (3, (2, 4), (0, 4), "new click", True, False, None),
            (4, (2, 4), (0, 4), "new click", True, True, None),
            (5, (2, 4), (0, 4), "new click", True, False, None),
            (6, (2, 4), (0, 4), "new click", False, False, None),
            (7, (2, 4), (0, 4), "new click", True, False, None),
            (9, (2, 4), (0, 4), "new click", True, False, None),
        ]
        for t, stage, relative, token, aligned, tentative, expected in cases:
            shift = (np.asarray(stage) + relative) // 2
            current = np.roll(mask, shift, axis=(0, 1))
            with patch.object(tt, "match_cell", return_value=match_at(centroid(current))):
                result = update(tracker, t, current.astype(np.uint16), aim, tokens=(token,),
                                pose=tt.TrenchPose(shift_yx=stage), wall_aligned=aligned,
                                recovery_label_ids=frozenset({1}) if tentative else frozenset())
            assert result.accepted[0], (t, result.reasons)
            measured = result.results[0].channel_motion_yx
            if expected is None:
                assert measured is None, t
            else:
                np.testing.assert_allclose(measured, expected, atol=1e-12)
            aim = result.points_yx

    def test_verified_cell_can_use_an_old_mark_only_when_that_mark_vacates(self):
        a = rectangle(y=119, x=133, h=21, w=19, shape=SHAPE)
        b = rectangle(y=127, x=153, h=21, w=19, shape=SHAPE)
        old = a.astype(np.uint16) + 2 * b.astype(np.uint16)
        left = rectangle(y=120, x=142, h=21, w=25, shape=SHAPE)
        right = rectangle(y=126, x=174, h=21, w=19, shape=SHAPE)
        anchors = {"a": centroid(a), "b": centroid(b)}
        def appearance(ref, image, predicted, limit):
            if np.array_equal(ref.point_yx, anchors["a"]):
                return match_at(centroid(left))
            return match_at(predicted, accepted=False)
        for tokens in (("a", "b"), ("b", "a")):
            for vacant in (True, False):
                with self.subTest(tokens=tokens, vacant=vacant):
                    tracker = tt.TrenchConstraintTracker(CONFIG)
                    previous = np.array([anchors[key] for key in tokens])
                    first = update(tracker, 0, old, previous, tokens)
                    self.assertEqual(first.reasons, ("accepted", "accepted"))
                    labels = left.astype(np.uint16)
                    if vacant:
                        labels[right] = 2
                    with patch.object(tt, "match_cell", side_effect=appearance):
                        result = update(tracker, 1, labels, first.points_yx, tokens)
                    if vacant:
                        self.assertEqual(result.reasons[tokens.index("a")], "accepted")
                        self.assertEqual(result.reasons[tokens.index("b")], "on_cell_fallback")
                        np.testing.assert_array_equal(result.points_yx[tokens.index("a")], centroid(left))
                        np.testing.assert_array_equal(result.points_yx[tokens.index("b")], centroid(right))
                    else:
                        self.assertFalse(result.accepted.any())
                        np.testing.assert_array_equal(result.points_yx, previous)

    def test_uncertain_landing_balances_raw_pattern_and_actual_camera_move(self):
        labels = np.zeros(SHAPE, np.uint16)
        labels[112:129, 124:141] = 1
        labels[112:129, 158:175] = 2
        safe = np.ones(SHAPE, bool)
        masks, cells = cell_mask_candidates(labels, safe, SHAPE)
        origin = np.array([120., 132.])
        for scores, winner in (({1: .74, 2: .79}, 1), ({1: .31, 2: .99}, 2)):
            with self.subTest(scores=scores):
                options = reachable_cell_landings(
                    masks, cells, origin, safe, masks == 1, set(), (0, 4000), 35,
                    pattern_scores=scores,
                )
                by_cell = {o.cell.label: o for o in options}
                self.assertAlmostEqual(by_cell[1].cost, -scores[1])
                self.assertAlmostEqual(by_cell[2].cost, -scores[2] + .0005 * 34**2)
                self.assertEqual(assign_cell_landings([options])[0].cell.label, winner)

    def test_recovery_outline_can_center_one_frame_without_replacing_the_trusted_mask(self):
        cell = rectangle(w=20)
        tracker, first = initialize(cell)
        left = cell.copy()
        left[:, 75:] = False
        right = cell.copy()
        right[:, :65] = False
        with patch.object(tt, "match_cell", return_value=match_at(first.points_yx[0])):
            weak = update(tracker, 1, left.astype(np.uint16) * 3, first.points_yx,
                          recovery_label_ids=frozenset({3}))
            recovered = update(tracker, 2, right.astype(np.uint16), weak.points_yx)
        self.assertTrue(weak.accepted[0])
        self.assertEqual(weak.reasons, ("recovery_mask",))
        np.testing.assert_allclose(weak.points_yx[0], centroid(left))
        self.assertEqual(recovered.reasons, ("accepted",))
        np.testing.assert_allclose(recovered.points_yx[0], centroid(right))

    def test_last_assigned_area_survives_misses_and_tentative_masks(self):
        cell = rectangle(w=20)
        tracker, first = initialize(cell)
        larger = rectangle(w=24).astype(np.uint16)
        exact = rectangle(w=12)
        smaller = exact.copy()
        smaller[tuple(np.argwhere(smaller)[0])] = False
        with patch.object(tt, "match_cell", return_value=match_at(first.points_yx[0])):
            tentative = update(tracker, 1, larger, first.points_yx, recovery_label_ids={1})
            missing = update(tracker, 2, np.zeros_like(larger), tentative.points_yx)
            held = update(tracker, 3, smaller.astype(np.uint16), missing.points_yx)
            accepted = update(tracker, 4, exact.astype(np.uint16), held.points_yx)
        self.assertEqual(tentative.reasons, ("recovery_mask",))
        self.assertEqual(held.reasons, ("cell_area_below_minimum",))
        np.testing.assert_array_equal(held.points_yx, tentative.points_yx)
        self.assertEqual(accepted.reasons, ("accepted",))
        self.assertEqual(accepted.results[0].area_px, .50 * tentative.results[0].area_px)

    def test_small_or_reserved_runner_up_cannot_block_an_eligible_cell(self):
        prior = rectangle(w=20)
        labels = np.zeros(NATIVE, np.uint16)
        labels[55:65, 55:70] = 1
        labels[55:65, 70:84] = 2
        _, cells = cell_mask_candidates(labels, np.ones(NATIVE, bool), SHAPE)
        self.assertEqual(select_cell_mask(prior, cells)[1], "mask_identity_ambiguous")
        for restrictions in (dict(minimum_area_px=600), dict(reserved_labels=frozenset({2}))):
            with self.subTest(restrictions=restrictions):
                selected, reason = select_cell_mask(prior, cells, **restrictions)
                self.assertEqual(reason, "accepted")
                self.assertEqual(selected.label, 1)

    def test_primary_and_recovery_masks_containing_another_mark_hold_the_previous_aim(self):
        cell = rectangle(w=20)
        for recovery_ids in (frozenset(), frozenset({9})):
            with self.subTest(recovery_ids=recovery_ids):
                tracker, first = initialize(cell)
                points = [first.points_yx[0], first.points_yx[0] + [0, 4]]
                with patch.object(tt, "match_cell", return_value=match_at(points[0])):
                    result = update(tracker, 1, cell.astype(np.uint16) * 9, points,
                                    tokens=("cell", "other"), recovery_label_ids=recovery_ids)
                self.assertIn("raman_marked_cell", result.reasons[0])
                self.assertFalse(result.accepted.any())
                np.testing.assert_array_equal(result.points_yx, points)

    def test_first_missing_mask_recovers_original_brightfield_target(self):
        initial_mask = rectangle()
        original = centroid(initial_mask)
        tracker = tt.TrenchConstraintTracker(CONFIG)
        first = update(tracker, 0, np.zeros(NATIVE, np.uint16), [original])
        self.assertFalse(first.accepted[0])

        # A different cell occupies the held aim in a frame with no usable
        # brightfield match. Its mask must not initialize the target.
        distractor = initial_mask.astype(np.uint16)
        held = update(tracker, 1, distractor, first.points_yx, image=np.zeros_like(IMAGE))
        self.assertEqual(held.reasons, ("on_cell_fallback",))
        self.assertEqual(held.results[0].identity_reason, "cell_appearance")
        np.testing.assert_array_equal(held.points_yx, first.points_yx)

        # A tentative placement on a blank frame must preserve the original
        # reference for a later, independently verified 24 px camera move.
        shift = 24
        actual = np.roll(initial_mask, shift // 2, axis=1)
        result = update(
            tracker, 2, distractor + 2 * actual.astype(np.uint16), held.points_yx,
            image=np.roll(IMAGE, shift, axis=1), pose=tt.TrenchPose(shift_yx=(0, 12)),
        )
        self.assertTrue(result.accepted[0], result.reasons)
        self.assertEqual(result.reasons, ("accepted",))
        np.testing.assert_allclose(result.points_yx[0], centroid(actual))

    def test_absent_initial_reference_allows_only_tentative_placement(self):
        mask = rectangle().astype(np.uint16)
        point = centroid(mask)
        tracker = tt.TrenchConstraintTracker(CONFIG)
        invalid = np.full_like(IMAGE, np.nan)
        held = update(tracker, 0, np.zeros_like(mask), [point], image=invalid)
        self.assertFalse(held.accepted[0])
        held = update(tracker, 1, mask, held.points_yx)
        self.assertEqual(held.reasons, ("on_cell_fallback",))
        self.assertEqual(held.results[0].identity_reason, "missing_initial_reference")
        self.assertFalse(tracker._positions[0].appearance_targets)
        # Removing the selection discards its pending observation.
        update(tracker, 2, mask, [], tokens=(), valid=False)
        fresh = update(tracker, 3, mask, [point])
        self.assertTrue(fresh.accepted[0], fresh.reasons)

    def test_identity_warp_and_geometry_plus_feature_translation(self):
        mask = rectangle()
        np.testing.assert_array_equal(
            warp_cell_mask(mask, tt.TrenchPose(), tt.TrenchPose(), [0, 0], SHAPE), mask,
        )
        actual = warp_cell_mask(
            mask,
            tt.TrenchPose(shift_yx=(2, 4)),
            tt.TrenchPose(shift_yx=(8, 14)),
            [2, -2],
            SHAPE,
        )
        expected = ndi.shift(mask.astype(np.uint8), (4, 4), order=0).astype(bool)
        np.testing.assert_array_equal(actual, expected)

    def test_rotated_warp_matches_pixel_center_oracle_at_different_scales(self):
        old_shape = (127, 157)
        mask = rectangle(y=52, x=65, h=17, w=13, shape=old_shape)
        old = tt.TrenchPose(angle_deg=3.2, shift_yx=(4.1, -2.6))
        new = tt.TrenchPose(angle_deg=-2.4, shift_yx=(-1.8, 7.3))
        residual = np.asarray((2.3, -3.4))
        for output_shape in (old_shape, (160, 200)):
            with self.subTest(output_shape=output_shape):
                native = np.moveaxis(np.indices(output_shape), 0, -1).reshape(-1, 2)
                full = (native + .5) * np.asarray(SHAPE) / output_shape - .5
                old_full = old.apply(new.inverse(full - residual, SHAPE), SHAPE)
                old_native = (old_full + .5) * np.asarray(old_shape) / SHAPE - .5
                index = np.floor(old_native + .5).astype(int)
                valid = np.all((old_native >= 0) & (old_native <= np.asarray(old_shape) - 1), axis=1)
                expected = np.zeros(len(native), bool)
                expected[valid] = mask[tuple(index[valid].T)]
                actual = warp_cell_mask(mask, old, new, residual, SHAPE, output_shape)
                np.testing.assert_array_equal(actual, expected.reshape(output_shape))

    def test_mask_owner_survives_seed_crossing_into_neighbor(self):
        old = rectangle(w=14)
        feature = np.asarray([119.5, 151.5])
        tracker, first = initialize(old, point=feature)
        correct = old.copy()
        correct[:, 74:] = False
        neighbor = rectangle(x=79, w=10)
        labels = correct.astype(np.uint16) * 7 + neighbor.astype(np.uint16) * 9
        with patch.object(tt, "match_cell", return_value=match_at(feature)):
            result = update(tracker, 1, labels, first.points_yx)
        self.assertTrue(result.accepted[0], result.reasons)
        self.assertTrue(neighbor[tuple(np.floor(feature / 2).astype(int))])
        np.testing.assert_array_equal(emitted_mask(result), correct)
        np.testing.assert_allclose(result.points_yx[0], centroid(correct))

    def test_equal_overlap_uses_the_unclaimed_mask_under_the_mark_as_tentative(self):
        prior = rectangle(w=20)
        tracker, first = initialize(prior)
        labels = np.zeros(NATIVE, np.uint16)
        labels[55:65, 55:70] = 1
        labels[55:65, 70:85] = 2
        with patch.object(tt, "match_cell", return_value=match_at(first.points_yx[0])):
            result = update(tracker, 1, labels, first.points_yx)
        self.assertEqual(result.reasons, ("on_cell_fallback",))
        self.assertIn("ambiguous", result.results[0].identity_reason)
        np.testing.assert_allclose(result.points_yx, first.points_yx)
        np.testing.assert_array_equal(emitted_mask(result), labels == 1)
        self.assertEqual(tracker._positions[0].appearance_targets["cell"].previous_time_index, 0)

    def test_missed_mask_retains_reference_and_recovers_across_pose_changes(self):
        prior = rectangle()
        tracker, first = initialize(prior)
        feature = first.points_yx[0]
        pose1 = tt.TrenchPose(angle_deg=1.1, shift_yx=(2, 4))
        with patch.object(tt, "match_cell", return_value=match_at(pose1.apply(feature, SHAPE) + [0, 2])) as matcher:
            held = update(tracker, 1, np.zeros(NATIVE, np.uint16), first.points_yx, pose=pose1)
            trusted_reference = matcher.call_args.args[0]
        self.assertFalse(held.accepted[0])
        np.testing.assert_array_equal(held.points_yx, first.points_yx)
        pose2 = tt.TrenchPose(angle_deg=2.2, shift_yx=(4, 8))
        residual = np.asarray([0, 4])
        current = warp_cell_mask(prior, tt.TrenchPose(), pose2, residual, SHAPE)
        expected_prediction = pose2.apply(feature, SHAPE)
        with patch.object(tt, "match_cell", return_value=match_at(expected_prediction + residual)) as matcher:
            recovered = update(tracker, 2, current.astype(np.uint16), held.points_yx, pose=pose2)
            self.assertIs(matcher.call_args.args[0], trusted_reference)
            np.testing.assert_allclose(matcher.call_args.args[2], expected_prediction)
        self.assertTrue(recovered.accepted[0], recovered.reasons)
        np.testing.assert_array_equal(emitted_mask(recovered), current)
        np.testing.assert_allclose(recovered.points_yx[0], centroid(current))

    def test_invalid_geometry_holds_exact_aim_instead_of_feature_anchor(self):
        feature = np.asarray([119.5, 147.5])
        tracker, first = initialize(point=feature)
        self.assertGreater(np.linalg.norm(first.points_yx[0] - feature), 5)
        with patch.object(tt, "match_cell") as matcher:
            held = update(tracker, 1, rectangle().astype(np.uint16), first.points_yx, valid=False)
            matcher.assert_not_called()
        self.assertFalse(held.accepted[0])
        self.assertIn("geometry", held.reasons[0])
        np.testing.assert_array_equal(held.points_yx, first.points_yx)
        with patch.object(tt, "match_cell", return_value=match_at(feature)) as matcher:
            recovered = update(tracker, 2, rectangle().astype(np.uint16), held.points_yx)
            np.testing.assert_array_equal(matcher.call_args.args[0].point_yx, feature)
        self.assertTrue(recovered.accepted[0], recovered.reasons)

    def test_camera_disk_includes_25_and_only_allows_a_reachable_part_of_a_farther_cell(self):
        # Full-resolution masks make the exact 25px boundary independent of rounding.
        prior = rectangle(y=120, x=140, h=20, w=24, shape=SHAPE)
        for distance, reason in ((25, "accepted"), (26, "on_cell_fallback"), (45, "held")):
            with self.subTest(distance=distance):
                tracker, first = initialize(prior)
                current = ndi.shift(prior.astype(np.uint8), (0, distance), order=0).astype(bool)
                with patch.object(tt, "match_cell", return_value=match_at(first.points_yx[0] + [0, distance])):
                    result = update(tracker, 1, current.astype(np.uint16), first.points_yx)
                if reason == "accepted":
                    self.assertEqual(result.reasons, (reason,))
                    self.assertAlmostEqual(result.results[0].step_px, 25)
                    np.testing.assert_allclose(result.points_yx[0], centroid(current))
                elif reason == "on_cell_fallback":
                    self.assertEqual(result.reasons, (reason,))
                    self.assertLessEqual(np.linalg.norm(result.points_yx[0] - first.points_yx[0]), 25)
                    np.testing.assert_array_equal(emitted_mask(result), current)
                else:
                    self.assertFalse(result.accepted[0])
                    self.assertIn("maximum_step", result.reasons[0])
                    np.testing.assert_array_equal(result.points_yx, first.points_yx)

    def test_fallback_lands_on_the_reachable_part_of_the_size_eligible_cell(self):
        prior = rectangle(w=18)
        tracker, first = initialize(prior)
        correct = ndi.shift(prior.astype(np.uint8), (0, 14), order=0).astype(bool)
        # The nearer mask exceeds the absolute area floor but is smaller than half the prior cell.
        neighbor = rectangle(x=65, w=8)
        labels = correct.astype(np.uint16) * 7 + neighbor.astype(np.uint16) * 9
        with patch.object(tt, "match_cell", return_value=match_at(first.points_yx[0] + [0, 20])):
            result = update(tracker, 1, labels, first.points_yx)
        self.assertEqual(result.reasons, ("on_cell_fallback",))
        self.assertIn("maximum_step", result.results[0].identity_reason)
        np.testing.assert_array_equal(emitted_mask(result), correct)
        self.assertLessEqual(np.linalg.norm(result.points_yx[0] - first.points_yx[0]), 25)

    def test_two_uncertain_targets_share_free_cells_by_reachability_in_either_row_order(self):
        left = rectangle(y=120, x=120, h=20, w=18, shape=SHAPE)
        right = rectangle(y=120, x=169, h=20, w=18, shape=SHAPE)
        labels = left.astype(np.uint16) + 2 * right.astype(np.uint16)
        anchors = {"flexible": (120., 138.), "left-only": (120., 90.)}
        for tokens in (tuple(anchors), tuple(reversed(anchors))):
            tracker = tt.TrenchConstraintTracker(CONFIG)
            points = np.array([anchors[key] for key in tokens])
            out = update(tracker, 0, labels, points, tokens=tokens)
            self.assertEqual(out.reasons, ("on_cell_fallback", "on_cell_fallback"))
            for i, key in enumerate(tokens):
                np.testing.assert_array_equal(emitted_mask(out, i), right if key == "flexible" else left)
                self.assertLessEqual(np.linalg.norm(out.points_yx[i] - points[i]), 25)
            self.assertFalse(tracker._positions[0].appearance_targets)

    def test_forced_aim_skips_a_nearer_cell_reserved_by_another_mark(self):
        first = rectangle(y=120, x=120, h=20, w=18, shape=SHAPE)
        second = rectangle(y=120, x=165, h=20, w=18, shape=SHAPE)
        labels = first.astype(np.uint16) + 2 * second.astype(np.uint16)
        tracker = tt.TrenchConstraintTracker(CONFIG)
        out = update(tracker, 0, labels, [centroid(first), [120, 138]], tokens=("owner", "new"))
        self.assertEqual(out.reasons, ("accepted", "on_cell_fallback"))
        np.testing.assert_array_equal(emitted_mask(out, 1), second)

    def test_registration_and_a_wider_search_cannot_move_the_camera_aim_over_35(self):
        cfg = replace(CONFIG, maximum_step_px=70)
        tracker = tt.TrenchConstraintTracker(cfg)
        initial = rectangle()
        point = centroid(initial)
        first = tracker.update(0, 0, IMAGE, [tt.TrenchTarget("cell", point, point)],
                               initial.astype(np.uint16), 2, frame_context=replace(context(0), config=cfg))
        moved = np.roll(initial, 30, axis=1)
        new_context = replace(context(1, pose=tt.TrenchPose(shift_yx=(0, 60))), config=cfg)
        with patch.object(tt, "match_cell", return_value=match_at(point + [0, 60])):
            out = tracker.update(0, 1, IMAGE, [tt.TrenchTarget("cell", point, point)],
                                 moved.astype(np.uint16), 2, frame_context=new_context)
        self.assertFalse(out.accepted[0])
        self.assertIn("camera_step", out.reasons[0])
        np.testing.assert_array_equal(out.points_yx, first.points_yx)

    def test_fractional_disk_can_reach_a_pixel_edge_but_never_cross_25(self):
        labels = np.zeros(SHAPE, np.uint16)
        labels[110:131, 105:125] = 1
        for x, reachable in ((149.8, True), (150.01, False)):
            tracker = tt.TrenchConstraintTracker(CONFIG)
            previous = np.array([120., x])
            out = update(tracker, 0, labels, [previous])
            self.assertEqual(bool(out.accepted[0]), reachable)
            if reachable:
                pt = out.points_yx[0]
                self.assertLessEqual(np.linalg.norm(pt - previous), 25)
                round_trip = pt / SHAPE[::-1] * SHAPE[::-1]
                self.assertEqual(labels[tuple(np.floor(round_trip).astype(int))], 1)
            else:
                np.testing.assert_array_equal(out.points_yx[0], previous)

    def test_exact_emitted_mask_centroid_after_trench_clipping(self):
        prior = rectangle()
        tracker, first = initialize(prior)
        current = ndi.shift(prior.astype(np.uint8), (0, 10), order=0).astype(bool)
        allowed = np.ones(SHAPE, bool)
        allowed[:, 168:] = False
        with patch.object(tt, "match_cell", return_value=match_at(first.points_yx[0] + [0, 20])):
            result = update(tracker, 1, current.astype(np.uint16), first.points_yx, allowed=allowed)
        self.assertTrue(result.accepted[0], result.reasons)
        selected = emitted_mask(result)
        self.assertFalse(np.any(selected & ~tt._sample_mask(allowed, NATIVE)))
        self.assertLess(selected.sum(), current.sum())
        self.assertLessEqual(result.results[0].step_px, 25)
        np.testing.assert_allclose(result.points_yx[0], centroid(selected), atol=1e-12)

    def test_minority_fragment_holds_then_whole_cell_recovers(self):
        prior = rectangle(w=26)
        tracker, first = initialize(prior)
        fragment = rectangle(x=78, h=10, w=11)
        intersection = np.count_nonzero(prior & fragment)
        self.assertGreater(intersection / fragment.sum(), .90)
        self.assertGreater(intersection / np.count_nonzero(prior | fragment), .25)
        self.assertGreater(fragment.sum() / prior.sum(), .4)
        self.assertLess(intersection / prior.sum(), .5)
        with patch.object(tt, "match_cell", return_value=match_at(first.points_yx[0])) as matcher:
            held = update(tracker, 1, fragment.astype(np.uint16), first.points_yx)
            trusted_reference = matcher.call_args.args[0]
        self.assertFalse(held.accepted[0])
        self.assertIn("overlap", held.reasons[0])
        np.testing.assert_array_equal(held.points_yx, first.points_yx)
        whole = ndi.shift(prior.astype(np.uint8), (0, 1), order=0).astype(bool)
        with patch.object(tt, "match_cell", return_value=match_at(first.points_yx[0] + [0, 2])) as matcher:
            recovered = update(tracker, 2, whole.astype(np.uint16), held.points_yx)
            self.assertIs(matcher.call_args.args[0], trusted_reference)
        self.assertTrue(recovered.accepted[0], recovered.reasons)
        np.testing.assert_array_equal(emitted_mask(recovered), whole)

    def test_half_prior_coverage_and_sufficient_cell_area_remain_eligible(self):
        prior = rectangle(w=26)
        tracker, first = initialize(prior)
        current = rectangle(x=60, w=20)
        self.assertEqual(np.count_nonzero(prior & current) / prior.sum(), .5)
        with patch.object(tt, "match_cell", return_value=match_at(first.points_yx[0])):
            result = update(tracker, 1, current.astype(np.uint16), first.points_yx)
        self.assertTrue(result.accepted[0], result.reasons)
        np.testing.assert_array_equal(emitted_mask(result), current)

    def test_merged_and_duplicate_ownership_hold_both_targets_in_either_order(self):
        left, right = rectangle(x=65), rectangle(x=80)
        labels = left.astype(np.uint16) + right.astype(np.uint16) * 2
        anchors = {"left": centroid(left), "right": centroid(right)}
        merged = rectangle(x=72, h=10, w=26)
        for tokens in (("left", "right"), ("right", "left")):
            for right_match_ok in (True, False):
                with self.subTest(tokens=tokens, right_match_ok=right_match_ok):
                    tracker = tt.TrenchConstraintTracker(CONFIG)
                    points = np.asarray([anchors[token] for token in tokens])
                    first = update(tracker, 0, labels, points, tokens)
                    self.assertTrue(first.accepted.all(), first.reasons)

                    def match(reference, image, predicted, maximum_step):
                        is_right = np.linalg.norm(reference.point_yx - anchors["right"]) < 1
                        return match_at(predicted, accepted=right_match_ok or not is_right)

                    with patch.object(tt, "match_cell", side_effect=match):
                        held = update(tracker, 1, merged.astype(np.uint16), first.points_yx, tokens)
                    self.assertFalse(held.accepted.any(), held.reasons)
                    self.assertTrue(all("ownership" in reason for reason in held.reasons), held.reasons)
                    np.testing.assert_array_equal(held.points_yx, first.points_yx)
                    with patch.object(tt, "match_cell", side_effect=lambda ref, im, predicted, cap: match_at(predicted)):
                        recovered = update(tracker, 2, labels, held.points_yx, tokens)
                    self.assertTrue(recovered.accepted.all(), recovered.reasons)
                    np.testing.assert_allclose(recovered.points_yx, points)

    def test_tokens_keep_independent_history_when_target_order_changes(self):
        left, right = rectangle(x=65), rectangle(x=85)
        labels = left.astype(np.uint16) + right.astype(np.uint16) * 2
        anchors = np.asarray([centroid(left), centroid(right)])
        tracker = tt.TrenchConstraintTracker(CONFIG)
        first = update(tracker, 0, labels, anchors, ("left", "right"))
        self.assertTrue(first.accepted.all(), first.reasons)
        moved_left = ndi.shift(left.astype(np.uint8), (0, 1), order=0).astype(bool)
        moved_right = ndi.shift(right.astype(np.uint8), (0, -1), order=0).astype(bool)
        current = moved_left.astype(np.uint16) * 8 + moved_right.astype(np.uint16) * 5

        def match(reference, image, predicted, maximum_step):
            residual = [0, 2 if reference.point_yx[1] < 150 else -2]
            return match_at(predicted + residual)

        with patch.object(tt, "match_cell", side_effect=match):
            result = update(tracker, 1, current, first.points_yx[::-1], ("right", "left"))
        self.assertTrue(result.accepted.all(), result.reasons)
        np.testing.assert_allclose(result.points_yx, [centroid(moved_right), centroid(moved_left)])

    def test_new_tokens_positions_and_reset_reselect_without_old_identity(self):
        original = rectangle(x=65)
        new_cell = rectangle(x=90)
        tracker, first = initialize(original)
        with patch.object(tt, "match_cell") as matcher:
            other_position = update(tracker, 0, new_cell.astype(np.uint16), [centroid(new_cell)], position=1)
            self.assertTrue(other_position.accepted[0], other_position.reasons)
            new_token = update(tracker, 1, new_cell.astype(np.uint16), [centroid(new_cell)], ("reselected",))
            self.assertTrue(new_token.accepted[0], new_token.reasons)
            matcher.assert_not_called()
        tracker.reset()
        with patch.object(tt, "match_cell") as matcher:
            reset = update(tracker, 0, new_cell.astype(np.uint16), [centroid(new_cell)])
            matcher.assert_not_called()
        self.assertTrue(reset.accepted[0], reset.reasons)
        np.testing.assert_allclose(reset.points_yx[0], centroid(new_cell))


if __name__ == "__main__":
    unittest.main()
