"""Circularity merging reaches selection and tracking without hardware calls."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

from napari_raman_widget import trench_tracking as tt
from napari_raman_widget.cell_identity import CellMatch
from napari_raman_widget.selection import automatic, refine, trench_fov
from napari_raman_widget.trench_segmentation import TrenchCellposeSegmenter


def split_disk(shape, center=None, radius=12):
    center = np.asarray(shape) // 2 if center is None else np.asarray(center)
    yy, xx = np.indices(shape)
    disk = (yy-center[0])**2 + (xx-center[1])**2 <= radius**2
    labels = np.zeros(shape, np.uint16)
    labels[disk & (xx < center[1])] = 7
    labels[disk & (xx >= center[1])] = 19
    return labels


def geometry_for(allowed):
    return tt.RegisteredTrenchGeometry(
        (allowed.copy(),), (allowed.copy(),), True, 1.0, tt.TrenchPose(),
    )


def frame_context(shape, config, time=0, allowed=None):
    if allowed is None:
        allowed = np.ones(shape, bool)
    return tt.TrenchFrameContext(0, time, geometry_for(allowed), 0, shape, config)


class _DiskDelegate:
    def __init__(self, labels=None):
        self.labels = labels
        self.calls = []

    def segment(self, image, **kwargs):
        self.calls.append((np.asarray(image).copy(), kwargs.copy()))
        if self.labels is not None:
            return self.labels.copy()
        shape = tuple(np.round(np.asarray(image.shape)/kwargs["scale"]).astype(int))
        labels = split_disk(shape)
        labels[0, 0] = 99  # Must be clipped outside the registered trench.
        return labels


class _FakeCore:
    def __init__(self, image):
        self.image = image
        self.snaps = 0

    def snapImage(self):
        self.snaps += 1

    def waitForSystem(self):
        pass

    def getImage(self):
        return self.image.copy()


class TrenchMergeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.shape = (96, 128)
        self.image = np.arange(np.prod(self.shape), dtype=np.uint16).reshape(self.shape)
        self.allowed = np.zeros(self.shape, bool)
        self.allowed[12:84, 16:112] = True

    def test_mda_adapter_merges_once_after_trench_clip_at_native_scales(self):
        config = replace(tt.DEFAULT_TRENCH_CONFIG, reference_image_shape_yx=self.shape)
        context = frame_context(self.shape, config, allowed=self.allowed)
        for scale in (1, 2):
            with self.subTest(scale=scale):
                delegate = _DiskDelegate()
                segmenter = TrenchCellposeSegmenter(delegate, config)
                with patch(
                    "napari_raman_widget.trench_segmentation.registered_trench_geometry",
                    side_effect=AssertionError("shared geometry must be reused"),
                ):
                    labels = segmenter.segment(
                        self.image, scale=scale, circle_center=(48, 64),
                        circle_radius=1, frame_context=context,
                    )
                self.assertEqual(labels.shape, tuple(np.asarray(self.shape)//scale))
                self.assertEqual(set(np.unique(labels)), {0, 1})
                self.assertEqual(len(delegate.calls), 1)
                prepared, kwargs = delegate.calls[0]
                self.assertEqual(prepared.shape, (80, 104))
                self.assertFalse(kwargs["crop"])
                self.assertTrue(np.isinf(kwargs["circle_radius"]))
                # The physical crop is aligned at (8,12), preserving full-frame placement.
                expected = np.zeros_like(labels, bool)
                disk = split_disk(tuple(np.asarray(prepared.shape)//scale)) > 0
                expected[8//scale:88//scale, 12//scale:116//scale] = disk
                np.testing.assert_array_equal(labels > 0, expected)
                center = (np.asarray(ndi.center_of_mass(labels > 0))+.5)*scale-.5
                np.testing.assert_allclose(center, [48+(scale-1)/2, 64+(scale-1)/2])

    def test_automatic_selection_and_fov_occupancy_receive_one_merged_cell(self):
        calls = []

        def fake_cellpose(image, **kwargs):
            calls.append((image.copy(), kwargs.copy()))
            native = split_disk(tuple(np.asarray(image.shape)//2))
            native[0, 0] = 99
            return np.repeat(np.repeat(native, 2, axis=0), 2, axis=1)

        def selection_segmenter(image, allowed):
            return automatic._segment_trench_cellpose_input(
                image, allowed, upsample=2, cellpose_model="cyto2",
            )

        with patch.object(automatic, "_reusable_cellpose_segmenter", return_value=fake_cellpose):
            labels = selection_segmenter(self.image, self.allowed)
            cells = trench_fov._cells(
                self.image, geometry_for(self.allowed), 0, selection_segmenter,
                trench_fov.TrenchSurveySettings(
                    center_yx=(48, 64), radius_px=30, minimum_tip_distance_px=0,
                    minimum_circularity=0, min_cells=2,
                ),
            )
        self.assertEqual(labels.shape, self.shape)
        self.assertEqual(set(np.unique(labels)), {0, 7})
        self.assertFalse(np.any(labels[~self.allowed]))
        np.testing.assert_allclose(ndi.center_of_mass(labels > 0), [48, 64])
        self.assertEqual(len(cells.candidates), 1)
        np.testing.assert_allclose(cells.candidates[0].center_yx, [48, 64])
        # A false split must not satisfy the survey's two-cell occupancy requirement.
        self.assertLess(len(cells.candidates), 2)
        self.assertEqual(calls[0][0].shape, (160, 208))
        self.assertEqual(calls[0][1]["diameter_px"], 80)

    def test_trench_refinement_merges_before_filter_and_uses_combined_centroid(self):
        core = _FakeCore(self.image)
        raw = split_disk(self.shape)
        raw[0, 0] = 99
        received = []

        def fake_segmenter(image, **kwargs):
            self.assertEqual(image.shape, (192, 256))
            return np.repeat(np.repeat(raw, 2, axis=0), 2, axis=1)

        def capture_filter(image, labels, **kwargs):
            received.append(labels.copy())
            return SimpleNamespace(filtered_labels=labels.copy(), geometry_valid=True)

        with patch.object(refine, "registered_trench_geometry", return_value=geometry_for(self.allowed)), patch.object(
            refine, "filter_labels_to_trenches", side_effect=capture_filter,
        ):
            labels = refine._acquire_mask(
                core, center_yx=(48, 64), radius=1, cellpose_model="cyto2",
                segmentation_scale=1, cellpose_upsample=2,
                segmenter=fake_segmenter, constrain_trenches=True,
            )
        self.assertEqual(core.snaps, 1)
        self.assertEqual(set(np.unique(labels)), {0, 7})
        np.testing.assert_array_equal(received[0], labels)
        self.assertFalse(np.any(labels[~self.allowed]))
        centers, matched = refine.refine_points_to_label_centers([[48, 58]], labels)
        self.assertTrue(matched[0])
        np.testing.assert_allclose(centers[0], [48, 64])

    def test_nontrench_refinement_keeps_the_original_separate_labels(self):
        raw = split_disk(self.shape)
        core = _FakeCore(self.image)
        labels = refine._acquire_mask(
            core, center_yx=(48, 64), radius=100, cellpose_model="cyto2",
            segmentation_scale=1, cellpose_upsample=1,
            segmenter=lambda image, **kwargs: raw.copy(), constrain_trenches=False,
        )
        np.testing.assert_array_equal(labels, raw)
        self.assertEqual(set(np.unique(labels)), {0, 7, 19})

    def test_merged_mda_masks_keep_identity_and_exact_thirty_five_pixel_limit(self):
        shape = (256, 320)
        image = np.random.default_rng(19).normal(size=shape).astype(np.float32)
        config = replace(tt.DEFAULT_TRENCH_CONFIG, reference_image_shape_yx=shape)
        self.assertEqual(config.maximum_step_px, 35.0)
        original_center = np.asarray([128., 140.])
        for distance in (35, 36, 60):
            with self.subTest(distance=distance):
                delegate = _DiskDelegate(split_disk(shape, original_center, radius=18))
                segmenter = TrenchCellposeSegmenter(delegate, config)
                tracker = tt.TrenchConstraintTracker(config)
                first_context = frame_context(shape, config)
                first_labels = segmenter.segment(image, scale=1, frame_context=first_context)
                first = tracker.update(
                    0, 0, image, [tt.TrenchTarget("cell", original_center, original_center)],
                    first_labels, 1, frame_context=first_context,
                )
                self.assertTrue(first.accepted[0], first.reasons)
                new_center = original_center + [0, distance]
                delegate.labels = split_disk(shape, new_center, radius=18)
                next_context = frame_context(shape, config, time=1)
                new_labels = segmenter.segment(image, scale=1, frame_context=next_context)
                self.assertEqual(set(np.unique(new_labels)), {0, 1})
                match = CellMatch(new_center, True, .95, 0., .25)
                with patch.object(tt, "match_cell", return_value=match):
                    updated = tracker.update(
                        0, 1, image,
                        [tt.TrenchTarget("cell", first.points_yx[0], first.points_yx[0])],
                        new_labels, 1, frame_context=next_context,
                    )
                if distance == 35:
                    self.assertEqual(updated.reasons, ("accepted",))
                    self.assertAlmostEqual(updated.results[0].step_px, 35.)
                    np.testing.assert_allclose(updated.points_yx[0], new_center)
                    np.testing.assert_array_equal(updated.labels > 0, new_labels > 0)
                elif distance == 36:
                    self.assertEqual(updated.reasons, ("on_cell_fallback",))
                    self.assertLessEqual(np.linalg.norm(updated.points_yx[0] - first.points_yx[0]), 35)
                    self.assertTrue(new_labels[tuple(np.floor(updated.points_yx[0]).astype(int))])
                else:
                    self.assertFalse(updated.accepted[0])
                    self.assertIn("maximum_step", updated.reasons[0])
                    np.testing.assert_array_equal(updated.points_yx, first.points_yx)


if __name__ == "__main__":
    unittest.main()
