"""Background belongs outside the outer device wall, beyond the trench tips."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from napari_raman_widget.selection.automatic import (
    _background_point_left_of_trenches,
    _circle_selection_mask,
    _background_point_left_of_circle,
    _trench_background_point,
)


class TrenchBackgroundTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.zeros((120, 260), dtype=np.uint16)
        self.trenches = np.zeros_like(self.labels, dtype=bool)
        self.trenches[45:75, 150:245] = True
        self.wall = np.full(self.labels.shape[0], 90.)
        self.center = (60., 170.)
        self.allowed = _circle_selection_mask(self.labels.shape, self.center, 135)

    def point(self, **kwargs):
        return _background_point_left_of_trenches(
            kwargs.pop("labels", self.labels),
            kwargs.pop("trenches", self.trenches),
            kwargs.pop("allowed", self.allowed),
            threshold=kwargs.pop("threshold", 0), center=kwargs.pop("center", self.center),
            outer_wall_x=kwargs.pop("outer_wall_x", self.wall),
            **kwargs,
        )

    def assert_exterior(self, point, wall=None):
        wall = self.wall if wall is None else wall
        gap = wall[int(point[0])] - point[1]
        self.assertGreaterEqual(gap, 15)
        self.assertLessEqual(gap, 50)

    def test_prefers_forty_five_pixel_gap_outside_outer_wall(self):
        point = self.point()
        np.testing.assert_array_equal(point, [60., 45.])
        self.assertTrue(self.allowed[tuple(point.astype(int))])
        self.assert_exterior(point)
        # The old tip-based rule would put the point on the device platform.
        self.assertGreater(150 - point[1], 50)

    def test_tilted_wall_uses_boundary_at_selected_row(self):
        wall = 90. + .25 * (np.arange(120) - 60)
        point = self.point(outer_wall_x=wall)
        np.testing.assert_array_equal(point, [60., 45.])
        self.assert_exterior(point, wall)
        self.assertNotEqual(point[1], wall.min() - 45)

    def test_trench_tip_variation_does_not_replace_outer_wall(self):
        trenches = self.trenches.copy()
        trenches[10:25, 130:240] = True
        point = self.point(trenches=trenches)
        np.testing.assert_array_equal(point, [60., 45.])
        self.assert_exterior(point)

    def test_nearby_between_trench_gap_is_never_selected(self):
        trenches = np.zeros_like(self.trenches)
        trenches[25:45, 150:245] = True
        trenches[75:95, 150:245] = True
        point = self.point(trenches=trenches)
        np.testing.assert_array_equal(point, [60., 45.])
        self.assert_exterior(point)

    def test_clearance_fallback_stays_outside_outer_wall(self):
        labels = self.labels.copy()
        labels[52:69, 154:170] = 1
        point = self.point(labels=labels, threshold=10000)
        np.testing.assert_array_equal(point, [60., 45.])
        self.assertEqual(labels[tuple(point.astype(int))], 0)
        self.assert_exterior(point)

    def test_closer_gap_used_when_circle_cannot_reach_preferred_gap(self):
        allowed = _circle_selection_mask(self.labels.shape, self.center, 100)
        self.assertFalse(allowed[60, 45])
        point = self.point(allowed=allowed)
        self.assertTrue(allowed[tuple(point.astype(int))])
        self.assert_exterior(point)

    def test_no_foreground_pixel_is_used(self):
        labels = self.labels.copy()
        labels[58:63, 43:48] = 7
        point = self.point(labels=labels)
        self.assertEqual(labels[tuple(point.astype(int))], 0)
        self.assert_exterior(point)

    def test_strict_circle_mode_rejects_only_distant_left_background(self):
        allowed = np.zeros_like(self.allowed)
        allowed[50:70, :20] = True
        with self.assertRaises(ValueError):
            self.point(allowed=allowed, allow_outside_circle=False)

    def test_circle_with_no_exterior_background_uses_nearby_outside_circle(self):
        allowed = _circle_selection_mask(self.labels.shape, self.center, 70)
        point = self.point(allowed=allowed)
        np.testing.assert_array_equal(point, [60., 45.])
        self.assertFalse(allowed[tuple(point.astype(int))])
        self.assert_exterior(point)

    def test_strict_circle_mode_refuses_outside_fallback(self):
        allowed = _circle_selection_mask(self.labels.shape, self.center, 70)
        with self.assertRaises(ValueError):
            self.point(allowed=allowed, allow_outside_circle=False)

    def test_outside_circle_fallback_never_uses_foreground(self):
        allowed = _circle_selection_mask(self.labels.shape, self.center, 70)
        labels = self.labels.copy()
        labels[58:63, 43:48] = 7
        point = self.point(allowed=allowed, labels=labels)
        self.assertEqual(labels[tuple(point.astype(int))], 0)
        self.assert_exterior(point)

    def test_explicit_exclusions_apply_inside_and_outside_circle(self):
        exclusion = np.zeros_like(self.allowed)
        exclusion[58:63, 43:48] = True
        for radius in (135, 70):
            with self.subTest(radius=radius):
                allowed = _circle_selection_mask(self.labels.shape, self.center, radius)
                point = self.point(allowed=allowed, exclusion_mask=exclusion)
                self.assertFalse(exclusion[tuple(point.astype(int))])
                self.assert_exterior(point)

    def test_excluded_exterior_strip_cannot_be_used_by_outside_fallback(self):
        exclusion = np.zeros_like(self.allowed)
        exclusion[:, 40:76] = True
        with self.assertRaises(ValueError):
            self.point(exclusion_mask=exclusion)

    def test_outer_wall_at_left_image_boundary_has_no_valid_background(self):
        with self.assertRaises(ValueError):
            self.point(outer_wall_x=np.zeros_like(self.wall))

    def test_wall_clearance_cannot_relax_into_wall_halo(self):
        allowed = np.zeros_like(self.allowed)
        allowed[50:70, 80:89] = True
        with self.assertRaises(ValueError):
            self.point(allowed=allowed, allow_outside_circle=False, threshold=10000)

    def test_empty_structure_is_rejected(self):
        with self.assertRaises(ValueError):
            self.point(trenches=np.zeros_like(self.trenches))

    def test_shape_and_distance_validation(self):
        for kwargs in (
            {"labels": np.zeros((10, 10), dtype=np.uint16)},
            {"trenches": np.zeros((10, 10), dtype=bool)},
            {"allowed": np.zeros((10, 10), dtype=bool)},
            {"exclusion_mask": np.zeros((10, 10), dtype=bool)},
            {"outer_wall_x": np.full(10, 90.)},
            {"outer_wall_x": np.full(120, np.nan)},
            {"outer_wall_x": np.full(120, np.inf)},
            {"outer_wall_x": 90.},
            {"threshold": -1}, {"preferred_gap_px": 0}, {"maximum_gap_px": 0},
            {"minimum_gap_px": -1}, {"minimum_gap_px": 46},
            {"center": (np.nan, 170)},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.point(**kwargs)


class TrenchFixedBackgroundFallbackTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.zeros((120, 800), dtype=np.uint16)
        self.trenches = np.zeros_like(self.labels, dtype=bool)
        self.trenches[40:80, 440:760] = True
        self.labels[50:70, 490:510] = 1
        self.center = (60., 500.)
        self.circle = _circle_selection_mask(self.labels.shape, self.center, 60)
        self.geometry = SimpleNamespace(geometry_valid=True)

    def point(self, **kwargs):
        return _background_point_left_of_circle(
            kwargs.pop("labels", self.labels), kwargs.pop("trenches", self.trenches),
            center=kwargs.pop("center", self.center), **kwargs,
        )

    def pick(self):
        return _trench_background_point(
            np.zeros_like(self.labels), self.geometry, self.labels, self.trenches,
            self.circle, threshold=10000, center=self.center,
        )

    def test_exact_fixed_offset_outside_entire_device_and_circle(self):
        point = self.point()
        np.testing.assert_array_equal(point, [60., 250.])
        self.assertFalse(self.circle[tuple(point.astype(int))])
        # This modeled device has a platform between X=320 and trench tips at 440.
        self.assertLess(point[1], 320)
        np.testing.assert_array_equal(self.point(center=(60.5, 500.25)), [60.5, 250.25])

    def test_wall_failure_uses_fixed_point_without_modifying_masks(self):
        original = self.labels.copy()
        message = "Outer-wall edge is not consistent across the registered device"
        with patch("napari_raman_widget.selection.automatic.outer_wall_boundary_x",
                   side_effect=ValueError(message)):
            point, reason = self.pick()
        np.testing.assert_array_equal(point, [60., 250.])
        self.assertEqual(reason, message)
        np.testing.assert_array_equal(self.labels, original)

    def test_picker_failure_uses_fixed_point_beyond_known_wall(self):
        with (
            patch("napari_raman_widget.selection.automatic.outer_wall_boundary_x",
                  return_value=np.full(120, 320.)),
            patch("napari_raman_widget.selection.automatic._background_point_left_of_trenches",
                  side_effect=ValueError("No nearby background pixel")),
        ):
            point, reason = self.pick()
        np.testing.assert_array_equal(point, [60., 250.])
        self.assertEqual(reason, "No nearby background pixel")

    def test_normal_wall_placement_still_wins(self):
        with (
            patch("napari_raman_widget.selection.automatic.outer_wall_boundary_x",
                  return_value=np.full(120, 320.)),
            patch("napari_raman_widget.selection.automatic._background_point_left_of_circle") as fallback,
        ):
            point, reason = self.pick()
        np.testing.assert_array_equal(point, [60., 275.])
        self.assertIsNone(reason)
        fallback.assert_not_called()

    def test_off_camera_point_is_never_clamped_or_wrapped(self):
        for center in ((60, 200), (-1, 500), (120, 500), (60, 1200)):
            with self.subTest(center=center), self.assertRaisesRegex(ValueError, "outside the camera"):
                self.point(center=center)

    def test_foreground_and_explicit_exclusions_are_respected(self):
        labels = self.labels.copy();labels[60, 250] = 7
        with self.assertRaisesRegex(ValueError, "overlaps a cell"):
            self.point(labels=labels)
        excluded = np.zeros_like(self.trenches);excluded[60, 250] = True
        with self.assertRaisesRegex(ValueError, "excluded region"):
            self.point(exclusion_mask=excluded)

    def test_platform_and_between_trench_gaps_are_not_exterior(self):
        # The point is clear of masks but still on the expected device platform.
        near = np.zeros_like(self.trenches);near[40:80, 350:760] = True
        with self.assertRaisesRegex(ValueError, "device exterior"):
            self.point(trenches=near)
        between = np.zeros_like(self.trenches)
        between[20:40, 100:760] = True;between[80:100, 100:760] = True
        with self.assertRaisesRegex(ValueError, "entire registered trench"):
            self.point(trenches=between)
        with self.assertRaisesRegex(ValueError, "detected outer device wall"):
            self.point(outer_wall_x=np.full(120, 255.))


if __name__ == "__main__":
    unittest.main()
