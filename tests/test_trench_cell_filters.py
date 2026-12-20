"""Geometry-aware whole-mask selection tests without microscope access."""

from dataclasses import replace
import unittest

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import perimeter_crofton

from napari_raman_widget.selection.trench_cell_filters import (
    DEFAULT_MIN_CIRCULARITY,
    DEFAULT_MIN_TIP_DISTANCE_PX,
    filter_trench_selection_labels,
    measure_trench_cell,
    validate_trench_cell_filters,
)
from napari_raman_widget.trench_tracking import (
    DEFAULT_TRENCH_CONFIG,
    RegisteredTrenchGeometry,
    TrenchPose,
    reference_lattice_vertices,
    registered_trench_geometry,
)


def disk(shape, center, radius):
    yy, xx = np.indices(shape)
    return (yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= radius**2


def rectangle_geometry(shape=(120, 200)):
    raw = np.zeros(shape, dtype=bool)
    raw[20:101, 10:181] = True
    return RegisteredTrenchGeometry((raw,), (raw.copy(),), True, .9, None)


class TrenchCellFilterTests(unittest.TestCase):
    def setUp(self):
        self.shape = (120, 200)
        self.geometry = rectangle_geometry(self.shape)

    def test_defaults_and_boundary_are_in_full_resolution_pixels(self):
        self.assertEqual(DEFAULT_MIN_TIP_DISTANCE_PX, 30)
        self.assertEqual(DEFAULT_MIN_CIRCULARITY, .65)
        labels = np.zeros(self.shape, np.uint16)
        labels[disk(self.shape, (45, 39), 6)] = 7  # centroid depth29
        labels[disk(self.shape, (75, 40), 6)] = 12  # centroid depth30
        filtered = filter_trench_selection_labels(labels, self.geometry, self.shape)
        self.assertFalse(np.any(filtered == 7))
        np.testing.assert_array_equal(filtered == 12, labels == 12)
        self.assertEqual(filtered.dtype, labels.dtype)

    def test_near_tip_object_is_rejected_as_a_whole_without_cutting_mask(self):
        labels = np.zeros(self.shape, np.uint16)
        labels[disk(self.shape, (60, 30), 16)] = 5
        labels[disk(self.shape, (60, 85), 12)] = 19
        before = labels.copy()
        filtered = filter_trench_selection_labels(labels, self.geometry, self.shape)
        np.testing.assert_array_equal(labels, before)
        np.testing.assert_array_equal(filtered == 19, labels == 19)
        self.assertFalse(np.any(filtered == 5))

    def test_low_circularity_elongated_mask_is_removed_before_selection(self):
        labels = np.zeros(self.shape, np.uint16)
        labels[40:49, 45:116] = 3
        labels[disk(self.shape, (80, 140), 12)] = 8
        elongated = measure_trench_cell(labels == 3, self.geometry, 0, self.shape)
        round_cell = measure_trench_cell(labels == 8, self.geometry, 0, self.shape)
        self.assertLess(elongated.circularity, .65)
        self.assertGreater(round_cell.circularity, .9)
        filtered = filter_trench_selection_labels(labels, self.geometry, self.shape)
        self.assertFalse(np.any(filtered == 3))
        np.testing.assert_array_equal(filtered == 8, labels == 8)

    def test_disconnected_merged_label_uses_entire_source_outline(self):
        labels = np.zeros(self.shape, np.uint16)
        labels[disk(self.shape, (60, 75), 12) | disk(self.shape, (60, 115), 12)] = 4
        metrics = measure_trench_cell(labels == 4, self.geometry, 0, self.shape)
        self.assertLess(metrics.circularity, .65)
        self.assertFalse(np.any(filter_trench_selection_labels(labels, self.geometry, self.shape)))

    def test_zero_disables_each_gate_independently(self):
        labels = np.zeros(self.shape, np.uint16)
        labels[disk(self.shape, (60, 25), 6)] = 1
        labels[40:49, 60:130] = 2
        only_circularity = filter_trench_selection_labels(
            labels, self.geometry, self.shape, minimum_tip_distance_px=0)
        self.assertTrue(np.any(only_circularity == 1))
        self.assertFalse(np.any(only_circularity == 2))
        only_tip = filter_trench_selection_labels(
            labels, self.geometry, self.shape, minimum_circularity=0)
        self.assertFalse(np.any(only_tip == 1))
        self.assertTrue(np.any(only_tip == 2))
        np.testing.assert_array_equal(
            filter_trench_selection_labels(labels, self.geometry, self.shape,
                                          minimum_tip_distance_px=0, minimum_circularity=0),
            labels,
        )

    def test_custom_circularity_threshold_uses_measured_value(self):
        labels = np.zeros(self.shape, np.uint16)
        labels[45:65, 60:115] = 6
        circularity = measure_trench_cell(labels == 6, self.geometry, 0, self.shape).circularity
        kept = filter_trench_selection_labels(labels, self.geometry, self.shape,
                                              minimum_circularity=circularity)
        rejected = filter_trench_selection_labels(labels, self.geometry, self.shape,
                                                  minimum_circularity=circularity + .01)
        np.testing.assert_array_equal(kept, labels)
        self.assertFalse(np.any(rejected))

    def test_native_pixel_center_mapping_is_scale_aware(self):
        native = disk((60, 100), (25, 30), 12)
        metrics = measure_trench_cell(native, self.geometry, 0, self.shape)
        np.testing.assert_allclose(metrics.center_yx, (50.5, 60.5))
        self.assertAlmostEqual(metrics.tip_distance_px, 50.5)
        full = disk(self.shape, (50.5, 60.5), 24)
        full_metrics = measure_trench_cell(full, self.geometry, 0, self.shape)
        self.assertAlmostEqual(metrics.circularity, full_metrics.circularity, delta=.08)
        source = native.astype(np.uint16) * 13
        np.testing.assert_array_equal(filter_trench_selection_labels(source, self.geometry, self.shape), source)

    def test_rotated_and_translated_learned_tip_uses_inward_axis(self):
        shape = DEFAULT_TRENCH_CONFIG.reference_image_shape_yx
        for angle, shift in ((0., (0., 0.)), (3.5, (19., -40.)), (-5., (-11., 53.))):
            with self.subTest(angle=angle):
                pose = TrenchPose(angle_deg=angle, shift_yx=shift)
                geometry = registered_trench_geometry(np.zeros(shape), pose_override=pose)
                vertices = pose.apply(reference_lattice_vertices()[4], shape)
                tip = (vertices[0] + vertices[5]) / 2
                direction = (vertices[1] + vertices[4]) / 2 - tip
                direction /= np.linalg.norm(direction)
                mask = disk(shape, tip + 48 * direction, 6)
                metrics = measure_trench_cell(mask, geometry, 4, shape)
                self.assertAlmostEqual(metrics.tip_distance_px, 48, delta=.2)
                self.assertGreater(metrics.circularity, .9)
                labels = mask.astype(np.uint16) * 11
                np.testing.assert_array_equal(
                    filter_trench_selection_labels(labels, geometry, shape), labels)

    def test_integer_translation_keeps_tip_distance_and_circularity(self):
        mask = disk(self.shape, (60, 60), 10)
        baseline = measure_trench_cell(mask, self.geometry, 0, self.shape)
        shift = (8, -6)
        translated_raw = ndi.shift(self.geometry.trench_masks[0], shift, order=0)
        geometry = replace(self.geometry, trench_masks=(translated_raw,), safe_masks=(translated_raw,))
        moved = measure_trench_cell(ndi.shift(mask, shift, order=0), geometry, 0, self.shape)
        self.assertAlmostEqual(moved.tip_distance_px, baseline.tip_distance_px)
        self.assertAlmostEqual(moved.circularity, baseline.circularity)

    def test_cropped_perimeter_matches_full_outline_including_holes(self):
        mask = disk(self.shape, (60, 90), 20)
        mask[disk(self.shape, (60, 90), 7)] = False
        mask[58:63, 108:135] = True
        metrics = measure_trench_cell(mask, self.geometry, 0, self.shape)
        full_perimeter = perimeter_crofton(mask, directions=4)
        expected = np.clip(4 * np.pi * np.count_nonzero(mask) / full_perimeter**2, 0, 1)
        self.assertAlmostEqual(metrics.circularity, expected, places=12)

    def test_label_outside_trench_is_not_made_eligible_by_disabling_filters(self):
        labels = np.zeros(self.shape, np.uint16)
        labels[disk(self.shape, (8, 100), 5)] = 9
        filtered = filter_trench_selection_labels(labels, self.geometry, self.shape,
                                                  minimum_tip_distance_px=0, minimum_circularity=0)
        self.assertFalse(np.any(filtered))

    def test_largest_overlap_trench_is_used_and_centroid_must_be_inside(self):
        top = np.zeros(self.shape, bool)
        bottom = np.zeros(self.shape, bool)
        top[20:45, 10:180] = True
        bottom[65:100, 50:180] = True
        geometry = RegisteredTrenchGeometry((top, bottom), (top, bottom), True, .9, None)
        labels = np.zeros(self.shape, np.uint16)
        labels[disk(self.shape, (80, 70), 6)] = 2  # bottom trench tip50 ->20px
        self.assertFalse(np.any(filter_trench_selection_labels(labels, geometry, self.shape)))
        labels[:] = 0
        labels[36:75, 90:110] = 7  # centroid is in the inter-trench gap
        self.assertFalse(np.any(filter_trench_selection_labels(labels, geometry, self.shape,
                                                              minimum_tip_distance_px=0, minimum_circularity=0)))

    def test_empty_labels_and_failed_geometry_produce_empty_labels(self):
        labels = np.zeros(self.shape, np.uint16)
        np.testing.assert_array_equal(filter_trench_selection_labels(labels, self.geometry, self.shape), labels)
        labels[disk(self.shape, (60, 70), 10)] = 3
        result = filter_trench_selection_labels(labels, replace(self.geometry, geometry_valid=False), self.shape)
        self.assertFalse(np.any(result))

    def test_invalid_thresholds_are_rejected(self):
        for tip, circularity in ((-1, .65), (np.nan, .65), (np.inf, .65),
                                 (30, -.1), (30, 1.01), (30, np.nan), (30, np.inf)):
            with self.subTest(tip=tip, circularity=circularity):
                with self.assertRaises(ValueError):
                    validate_trench_cell_filters(tip, circularity)

    def test_invalid_shapes_labels_and_empty_measurement_are_rejected(self):
        for labels, shape in ((np.zeros((3, 4, 5), np.uint16), self.shape),
                              (np.zeros(self.shape), self.shape),
                              (-np.ones(self.shape, np.int16), self.shape),
                              (np.zeros(self.shape, np.uint16), (120, -1))):
            with self.subTest(shape=shape, ndim=labels.ndim):
                with self.assertRaises(ValueError):
                    filter_trench_selection_labels(labels, self.geometry, shape)
        with self.assertRaises(ValueError):
            measure_trench_cell(np.zeros(self.shape, bool), self.geometry, 0, self.shape)


if __name__ == "__main__":
    unittest.main()
