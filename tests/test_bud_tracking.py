"""Exercise native Bud Raman association without Qt or acquisition hardware."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from napari_raman_widget.bud_motion import describe_strip, neighbor_motion
from napari_raman_widget.bud_tracking import BudTrenchTracker
from napari_raman_widget.trench_tracking import (
    DEFAULT_TRENCH_CONFIG, RegisteredTrenchGeometry, TrenchFrameContext, TrenchPose, TrenchTarget,
)


SHAPE = (96, 200)
IMAGE = np.random.default_rng(11).integers(0, 4000, SHAPE, dtype=np.uint16)
AFFINE = np.eye(2, 3)


def step(tracker, t, cells, aims, *, position=0, radius=35, image=IMAGE, valid=True, pose=None):
    labels = np.zeros(SHAPE, np.uint16)
    for i, (x0, x1) in enumerate(cells, 1):
        labels[30:54, x0:x1] = i
    safe = np.ones(SHAPE, bool)
    geometry = RegisteredTrenchGeometry((safe,), (safe,), valid, float(valid), pose or TrenchPose(), True)
    cfg = replace(DEFAULT_TRENCH_CONFIG, reference_image_shape_yx=SHAPE, maximum_step_px=radius)
    context = TrenchFrameContext(position, t, geometry, 0, SHAPE, cfg)
    targets = [TrenchTarget(key, yx) for key, yx in aims]
    return tracker.update(context, image, labels, targets, strip_image=image if valid else None,
                          strip_labels=labels if valid else None, strip_to_camera_xy=AFFINE if valid else None)


class TestBudTracking(TestCase):
    def setUp(self):
        self.tracker = BudTrenchTracker()
        self.mock_links = patch("napari_raman_widget.bud_motion.btrack_links", return_value={}).start()
        self.addCleanup(patch.stopall)

    def test_fifty_percent_and_physical_step_limit(self):
        aims = [(0, [41.5, 59.5])]
        step(self.tracker, 0, [(40, 80)], aims)
        half = step(self.tracker, 1, [(50, 70)], aims)
        self.assertTrue(half.accepted[0])
        self.assertEqual(half.results[0].area_px, 480)
        self.tracker.reset()
        step(self.tracker, 0, [(40, 80)], aims)
        small = step(self.tracker, 1, [(52, 70)], aims)
        self.assertFalse(small.accepted[0])
        np.testing.assert_array_equal(small.points_yx[0], aims[0][1])
        self.tracker.reset()
        step(self.tracker, 0, [(40, 80)], aims)
        far = step(self.tracker, 1, [(90, 130)], aims, radius=20)
        self.assertFalse(far.accepted[0])

    def test_temporal_gap_holds_then_reacquires(self):
        aims = [(0, [41.5, 59.5])]
        step(self.tracker, 0, [(40, 80)], aims)
        bad = step(self.tracker, 1, [], aims, valid=False)
        self.assertFalse(bad.accepted[0])
        self.assertFalse(bad.labels.any())
        result = step(self.tracker, 2, [(40, 80)], aims)
        self.assertEqual(result.reasons, ("missing_intermediate_frame",))
        self.assertIsNone(result.results[0].channel_motion_yx)
        current = step(self.tracker, 3, [(40, 80)], aims)
        self.assertTrue(current.accepted[0])
        self.assertIsNone(current.results[0].channel_motion_yx)

    def test_manual_reseed_and_position_isolation(self):
        cells = [(40, 65), (88, 113)]
        step(self.tracker, 0, cells, [(1, [42, 53])])
        step(self.tracker, 0, cells, [(1, [42, 99])], position=2)
        out = step(self.tracker, 1, cells, [(1, [42, 100])])
        self.assertEqual(out.results[0].reason, "image_supported_outline")
        self.assertIsNone(out.results[0].channel_motion_yx)
        self.assertGreater(out.points_yx[0, 1], 88)
        other = step(self.tracker, 1, cells, [(1, [42, 99])], position=2)
        self.assertIsNotNone(other.results[0].channel_motion_yx)

    def test_two_raman_points_cannot_claim_one_native_bud(self):
        aims = [(0, [42, 58]), (1, [42, 74])]
        first = step(self.tracker, 0, [(40, 80)], aims)
        self.assertEqual(first.reasons, ("duplicate_seed_ownership", "duplicate_seed_ownership"))
        # The held second aim also reserves its native cell. Moving the first
        # onto it is forbidden even if its image match would be stronger.
        merged = step(self.tracker, 1, [(40, 80)], aims)
        self.assertFalse(merged.accepted.any())
        np.testing.assert_array_equal(merged.points_yx, [a for _, a in aims])

    def test_motion_is_relative_to_walls(self):
        aims = [(0, [41.5, 59.5])]
        step(self.tracker, 0, [(40, 80)], aims)
        new = step(self.tracker, 1, [(45, 85)], aims, image=np.roll(IMAGE, 5, axis=1),
                   pose=TrenchPose(0., (0., 5.)))
        self.assertTrue(new.accepted[0])
        self.assertEqual(new.results[0].step_px, 5.)
        np.testing.assert_allclose(new.results[0].channel_motion_yx, (0., 0.), atol=1e-8)

    def test_emerging_bud_is_visible_but_ineligible_for_a_raman_seed(self):
        aims = [(0, [42, 54])]
        small = step(self.tracker, 0, [(50, 60)], aims)
        self.assertGreater(small.labels[42, 54], 0)
        self.assertFalse(small.accepted[0])
        self.assertEqual(small.reasons, ("unassigned_seed",))
        self.assertIsNone(self.tracker._positions[0].targets[0].seed)

    def test_repeat_frame_preserves_confidence_and_respects_new_selections(self):
        cells = [(40, 65), (88, 113)]
        initial = [(1, [42, 52]), (2, [42, 100])]
        step(self.tracker, 0, cells, initial)
        first = step(self.tracker, 1, cells, initial)
        again = step(self.tracker, 1, cells, initial)
        self.assertEqual(first.reasons, again.reasons)
        np.testing.assert_array_equal(first.points_yx, again.points_yx)
        self.assertEqual(self.mock_links.call_count, 1)
        moved = step(self.tracker, 1, cells, [(1, [42, 98]), (2, first.points_yx[1])])
        self.assertFalse(moved.accepted.any())
        np.testing.assert_array_equal(moved.points_yx[0], [42, 98])
        self.assertEqual(self.mock_links.call_count, 1)

    def test_saved_selection_reanchors_only_displaced_owners(self):
        cells = [(20, 40), (60, 80), (100, 120), (140, 160)]
        step(self.tracker, 0, cells, [(1, [42, 30]), (2, [42, 70]), (3, [42, 110]), (4, [42, 150])])
        # Editing row 3 to cell 2 displaces row 2 onto recorded cell 1,
        # which in turn displaces row 1. Row 4 keeps its established identity.
        new = step(self.tracker, 1, cells, [(1, [42, 110]), (2, [42, 30]), (5, [42, 70]), (4, [42, 150])])
        self.assertEqual([r.identity_reason for r in new.results[:3]],
                         ["ownership_reanchor", "ownership_reanchor", "manual_reseed"])
        self.assertEqual(new.results[3].identity_reason, "image_supported_outline")
        self.assertTrue(new.accepted.all())
        self.assertTrue(all(r.channel_motion_yx is None for r in new.results[:3]))

    def test_crop_realigns_footprint_without_claiming_the_cell_at_the_old_aim(self):
        shape = (96, 560)
        config = replace(DEFAULT_TRENCH_CONFIG, reference_image_shape_yx=shape)
        for t, dx in ((0, 0), (1, 200)):
            safe = np.zeros(shape, bool)
            safe[24:70, 35+dx:118+dx] = True
            labels = np.zeros(shape, np.uint16)
            labels[35:59, 42+dx:70+dx] = 1
            geometry = RegisteredTrenchGeometry((safe,), (safe,), True, 1., TrenchPose(0., (0., dx)), True)
            context = TrenchFrameContext(0, t, geometry, 0, shape, config)
            image = labels * 300
            update = self.tracker.update(context, image, labels, [TrenchTarget(1, [47., 55.])],
                                         strip_image=image, strip_labels=labels, strip_to_camera_xy=AFFINE)
        self.assertEqual(update.reasons, ("registration_crop_changed",))
        self.assertFalse(update.accepted[0])
        np.testing.assert_array_equal(update.points_yx, [[47., 55.]])
        stored = self.tracker._positions[0]
        state = stored.targets[1]
        np.testing.assert_allclose(state.center + stored.frame.offset, [46.5, 255.5])
        np.testing.assert_array_equal(state.shadow, stored.frame.cells[1].mask)

    def test_large_axial_proposal_requires_other_cells(self):
        labels = np.zeros(SHAPE, np.uint16)
        for i, x in enumerate([18, 60, 100], 1):
            labels[30:53, x:x+20] = i
        shifted_labels = np.roll(labels, 22, axis=1)
        shifted_image = np.roll(IMAGE, 22, axis=1)
        old = describe_strip(IMAGE, labels)
        current = describe_strip(shifted_image, shifted_labels)
        proposals = neighbor_motion(old, current)
        self.assertEqual(proposals[2], (2, 22., 0.))
        labels[labels != 2] = 0
        shifted_labels[shifted_labels != 2] = 0
        self.assertEqual(neighbor_motion(describe_strip(IMAGE, labels),
                                         describe_strip(shifted_image, shifted_labels)), {})

    def test_admitted_cell_owns_its_measured_tail_outside_the_gate(self):
        gate = np.zeros(SHAPE, bool)
        gate[:, :77] = True
        geometry = RegisteredTrenchGeometry((gate,), (gate,), True, 1., TrenchPose())
        context = TrenchFrameContext(0, 0, geometry, 0, SHAPE, DEFAULT_TRENCH_CONFIG)
        labels = np.zeros(SHAPE, np.uint16)
        labels[30:54, 61:103] = 1
        labels[30:54, 121:140] = 2
        admitted = gate | (labels == 1)
        update = self.tracker.update(
            context, IMAGE, labels, [TrenchTarget(1, [42., 92.]), TrenchTarget(2, [42., 129.])],
            strip_image=IMAGE, strip_labels=labels, strip_to_camera_xy=AFFINE, outline_safe_mask=admitted,
        )
        np.testing.assert_array_equal(update.accepted, [True, False])
        np.testing.assert_array_equal(update.labels != 0, labels == 1)
