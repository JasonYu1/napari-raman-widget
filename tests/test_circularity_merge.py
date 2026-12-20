"""Pairwise Cellpose-mask repair tests with no model or microscope access."""

import unittest

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import perimeter_crofton

from napari_raman_widget.circularity_merge import (
    DEFAULT_MIN_RELATIVE_CIRCULARITY_IMPROVEMENT,
    merge_cellpose_labels,
)


def disk(shape=(96, 96), center=(48, 48), radius=22):
    yy, xx = np.indices(shape)
    return (yy-center[0])**2 + (xx-center[1])**2 <= radius**2


def circularity(mask):
    perimeter = perimeter_crofton(mask, directions=4)
    return min(1., 4*np.pi*np.count_nonzero(mask)/perimeter**2)


def split_disk(*, gap=False, dtype=np.uint16, ids=(7, 19)):
    cell = disk()
    labels = np.zeros(cell.shape, dtype=dtype)
    columns = np.indices(cell.shape)[1]
    labels[cell & (columns < 48)] = ids[0]
    labels[cell & (columns >= (49 if gap else 48))] = ids[1]
    return labels


class CircularityMergeTests(unittest.TestCase):
    def test_default_repairs_one_cell_split_into_two_labels(self):
        self.assertEqual(DEFAULT_MIN_RELATIVE_CIRCULARITY_IMPROVEMENT, .10)
        labels = split_disk()
        before = labels.copy()
        merged = merge_cellpose_labels(labels)
        np.testing.assert_array_equal(labels, before)
        np.testing.assert_array_equal(merged != 0, before != 0)
        np.testing.assert_array_equal(merged[before != 0], 7)
        self.assertEqual(merged.dtype, before.dtype)

    def test_relative_gain_uses_larger_original_not_mean(self):
        labels = np.zeros((96, 96), np.uint16)
        labels[disk(radius=20)] = 2
        labels[69, 44:53] = 11
        # Connect a thin rim to an already circular mask. The low-scoring rim
        # makes improvement over the arithmetic mean misleadingly large.
        labels[68, 48] = 2
        masks = [labels == value for value in (2, 11)]
        before = [circularity(mask) for mask in masks]
        after = circularity(masks[0] | masks[1])
        self.assertGreater((after-np.mean(before))/np.mean(before), .10)
        self.assertLess((after-max(before))/max(before), .10)
        np.testing.assert_array_equal(merge_cellpose_labels(labels), labels)

    def test_two_touching_round_cells_remain_separate(self):
        labels = np.zeros((96, 96), np.uint16)
        labels[disk(center=(48, 26), radius=21)] = 3
        labels[disk(center=(48, 68), radius=21)] = 8
        np.testing.assert_array_equal(merge_cellpose_labels(labels), labels)

    def test_relative_threshold_is_inclusive_and_can_reject_same_pair(self):
        labels = split_disk()
        before = max(circularity(labels == 7), circularity(labels == 19))
        gain = (circularity(labels != 0)-before)/before
        accepted = merge_cellpose_labels(labels, minimum_relative_improvement=gain)
        rejected = merge_cellpose_labels(
            labels, minimum_relative_improvement=np.nextafter(gain, np.inf))
        self.assertNotIn(19, np.unique(accepted))
        np.testing.assert_array_equal(rejected, labels)

    def test_single_pixel_separator_can_be_repaired_without_expanding_outline(self):
        labels = split_disk(gap=True)
        merged = merge_cellpose_labels(labels, allowed_mask=np.ones(labels.shape, bool))
        added = (merged > 0) & (labels == 0)
        self.assertTrue(np.any(added))
        self.assertLessEqual(np.count_nonzero(added), .05*np.count_nonzero(labels))
        self.assertFalse(np.any(added & ~disk()))
        self.assertTrue(np.all(np.nonzero(added)[1] == 48))
        self.assertEqual(ndi.label(merged != 0)[1], 1)
        self.assertNotIn(19, np.unique(merged))

    def test_separate_allowed_trenches_cannot_be_joined_across_gap(self):
        labels = split_disk(gap=True)
        allowed = np.ones(labels.shape, bool)
        allowed[:, 48] = False
        np.testing.assert_array_equal(
            merge_cellpose_labels(labels, allowed_mask=allowed), labels)

    def test_partial_label_outside_allowed_region_is_not_merged(self):
        labels = split_disk()
        allowed = np.ones(labels.shape, bool)
        allowed[48, 26] = False
        np.testing.assert_array_equal(
            merge_cellpose_labels(labels, allowed_mask=allowed), labels)

    def test_bridge_never_overwrites_third_label(self):
        labels = split_disk(gap=True)
        labels[48, 48] = 31
        merged = merge_cellpose_labels(labels)
        self.assertEqual(merged[48, 48], 31)
        self.assertTrue(np.all(merged[labels != 0] != 0))

    def test_disjoint_pair_selection_is_deterministic_and_never_chains(self):
        labels = np.zeros((60, 70), np.uint16)
        labels[12:48, 20:30] = 10
        labels[12:48, 30:40] = 20
        labels[12:48, 40:50] = 30
        # The two adjacent pair choices have equal gain. Their full three-part
        # union would also improve the resulting two-part mask at this setting.
        two = (labels == 10) | (labels == 20)
        self.assertGreater(circularity(labels != 0)/circularity(two)-1, .05)
        merged = merge_cellpose_labels(labels, minimum_relative_improvement=.05)
        self.assertEqual(set(np.unique(merged)), {0, 10, 30})
        np.testing.assert_array_equal(merged[labels == 20], 10)
        np.testing.assert_array_equal(merged[labels == 30], 30)
        np.testing.assert_array_equal(
            merge_cellpose_labels(labels, minimum_relative_improvement=.05), merged)

    def test_translation_and_surrounding_background_do_not_change_result(self):
        labels = split_disk()
        padded = np.pad(labels, ((17, 9), (11, 31)))
        expected = np.pad(merge_cellpose_labels(labels), ((17, 9), (11, 31)))
        np.testing.assert_array_equal(merge_cellpose_labels(padded), expected)

    def test_sparse_uint64_ids_are_preserved_without_max_id_allocation(self):
        first, second = 2**63+7, 2**63+19
        labels = split_disk(dtype=np.uint64, ids=(first, second))
        merged = merge_cellpose_labels(labels)
        self.assertEqual(merged.dtype, np.uint64)
        self.assertEqual(set(map(int, np.unique(merged))), {0, first})

    def test_invalid_inputs_are_rejected_and_empty_masks_are_copied(self):
        for labels in (np.zeros((4, 5, 6), np.uint16), np.zeros((5, 6), float),
                       np.full((5, 6), -1, np.int16), np.ones((5, 6), bool)):
            with self.subTest(dtype=labels.dtype, shape=labels.shape):
                with self.assertRaises(ValueError):
                    merge_cellpose_labels(labels)
        for threshold in (-.01, np.nan, np.inf):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    merge_cellpose_labels(np.zeros((5, 6), np.uint16),
                                          minimum_relative_improvement=threshold)
        with self.assertRaises(ValueError):
            merge_cellpose_labels(np.zeros((5, 6), np.uint16), allowed_mask=np.ones((6, 5)))
        labels = np.zeros((5, 6), np.uint32)
        out = merge_cellpose_labels(labels)
        self.assertFalse(np.shares_memory(labels, out))
        np.testing.assert_array_equal(out, labels)
        self.assertEqual(merge_cellpose_labels(np.zeros((0, 5), np.int16)).shape, (0, 5))


if __name__ == "__main__":
    unittest.main()
