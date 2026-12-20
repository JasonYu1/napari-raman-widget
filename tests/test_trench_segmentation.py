import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from napari_raman_widget.trench_segmentation import (
    TrenchCellposeSegmenter,
    _add_recovery_labels,
)
from napari_raman_widget.trench_tracking import TrenchFrameContext


class _Delegate:
    def __init__(self):
        self.calls = []

    def segment(self, image, **kwargs):
        self.calls.append((np.asarray(image).copy(), dict(kwargs)))
        scale = int(kwargs["scale"])
        shape = tuple(np.round(np.asarray(image.shape) / scale).astype(int))
        return np.ones(shape, dtype=np.uint16)


def _geometry(valid=True):
    raw_a = np.zeros((20, 40), dtype=bool)
    raw_a[2:13, 2:18] = True
    raw_b = np.zeros_like(raw_a)
    raw_b[2:13, 22:38] = True
    safe_a = np.zeros_like(raw_a)
    safe_a[4:11, 7:16] = True
    safe_b = np.zeros_like(raw_a)
    safe_b[4:11, 25:35] = True
    return SimpleNamespace(
        geometry_valid=valid,
        trench_masks=(raw_a, raw_b) if valid else (),
        safe_masks=(safe_a, safe_b) if valid else (),
    )


class TrenchCellposeSegmenterTests(unittest.TestCase):
    def test_context_pass_uses_raw_surroundings_and_requires_half_inside(self):
        image = np.zeros((32, 60), dtype=np.uint16)
        safe = np.zeros_like(image, dtype=bool)
        safe[8:24, 8:52] = True
        image[~safe] = 200
        image[11:18, 10:17] = 130
        extra = np.zeros_like(image)
        extra[11:18, 10:17] = 3   # Already owned by the first pass.
        extra[3:11, 20:26] = 8    # Only 3 of 8 rows inside.
        extra[4:12, 33:39] = 12   # Exactly half inside.

        def with_context(raw, *, scale):
            np.testing.assert_array_equal(raw, image)
            return extra

        geometry = SimpleNamespace(geometry_valid=True, trench_masks=(safe,), safe_masks=(safe,))
        delegate = SimpleNamespace(
            segment=lambda region, **kwargs: (region == 130).astype(np.uint16),
            segment_context_recovery=with_context,
        )
        ids = set()
        output = TrenchCellposeSegmenter(delegate).segment(
            image, scale=1, frame_context=TrenchFrameContext(0, 0, geometry, 0),
            recovery_label_ids=ids,
        )
        self.assertEqual(ids, {2})
        np.testing.assert_array_equal(output == 1, image == 130)
        np.testing.assert_array_equal(output == 2, (extra == 12) & safe)
        np.testing.assert_array_equal(image[~safe], 200)

    def test_recovery_keeps_primary_outlines_and_adds_a_distinct_cell_once(self):
        primary = np.zeros((25, 35), dtype=np.uint16)
        primary[5:15, 2:12] = 1
        primary[5:15, 14:24] = 2
        recovery = np.zeros_like(primary)
        recovery[5:15, 1:12] = 1   # A looser outline of the same cell.
        recovery[5:15, 23:33] = 2  # One shared edge, otherwise a distinct cell.
        combined = _add_recovery_labels(primary, recovery)
        np.testing.assert_array_equal(combined == 1, primary == 1)
        np.testing.assert_array_equal(combined == 2, primary == 2)
        np.testing.assert_array_equal(combined == 3, (recovery == 2) & (primary == 0))
        self.assertFalse(np.any(primary[:, 24:]))

    def test_recovery_rejects_engulfed_primary_or_disconnected_fragments(self):
        primary = np.zeros((20, 40), dtype=np.uint16)
        primary[5:7, 4:6] = 1
        recovery = np.zeros_like(primary)
        recovery[2:12, 2:12] = 1
        recovery[3:6, 25:30] = recovery[8:12, 25:30] = 2
        np.testing.assert_array_equal(_add_recovery_labels(primary, recovery), primary)

    def test_recovery_failure_preserves_primary_trench_segmentation(self):
        class FailingRecovery(_Delegate):
            def segment_recovery(self, image, *, scale):
                raise RuntimeError("recovery inference failed")

        geometry = _geometry()
        context = TrenchFrameContext(0, 0, geometry, 0)
        with self.assertWarnsRegex(RuntimeWarning, "Using primary masks"):
            labels = TrenchCellposeSegmenter(FailingRecovery()).segment(
                np.ones((20, 40)), scale=1, frame_context=context,
            )
        np.testing.assert_array_equal(labels != 0, geometry.safe_masks[0])

    def test_recovery_ids_follow_relabeling_and_are_frame_local(self):
        primary = np.zeros((30, 50), dtype=np.uint16)
        primary[6:12, 5:11] = 4
        primary[6:12, 18:24] = 22
        secondary = primary.copy()
        secondary[6:12, 34:40] = 7
        delegate = SimpleNamespace(segment=lambda *args, **kwargs: primary,
                                   segment_recovery=lambda *args, **kwargs: secondary)
        safe = np.ones(primary.shape, dtype=bool)
        geometry = SimpleNamespace(geometry_valid=True, trench_masks=(safe,), safe_masks=(safe,))
        ids = {99}
        segmenter = TrenchCellposeSegmenter(delegate)
        result = segmenter.segment(primary, scale=1, frame_context=TrenchFrameContext(0,0,geometry,0),
                                   recovery_label_ids=ids)
        self.assertEqual(ids, {3})
        np.testing.assert_array_equal(result == 3, secondary == 7)
        segmenter.segment(primary, scale=1, frame_context=TrenchFrameContext(0,1,_geometry(False),None),
                          recovery_label_ids=ids)
        self.assertFalse(ids)

    def test_shared_alignment_uses_locked_trench_after_circle_drifts_to_neighbor(self):
        delegate = _Delegate()
        segmenter = TrenchCellposeSegmenter(delegate)
        context = TrenchFrameContext(3, 20, _geometry(), 0)
        with patch(
            "napari_raman_widget.trench_segmentation.registered_trench_geometry",
            side_effect=AssertionError("must not register a second time"),
        ):
            labels = segmenter.segment(
                np.ones((20, 40)), scale=1, circle_center=(6, 28),
                frame_context=context,
            )
        np.testing.assert_array_equal(labels != 0, _geometry().safe_masks[0])
        self.assertEqual(len(delegate.calls), 1)

    def test_failed_shared_alignment_does_not_retry_independent_registration(self):
        delegate = _Delegate()
        segmenter = TrenchCellposeSegmenter(delegate)
        context = TrenchFrameContext(3, 20, _geometry(valid=False), 0)
        with patch(
            "napari_raman_widget.trench_segmentation.registered_trench_geometry",
            side_effect=AssertionError("must share the failed frame decision"),
        ):
            labels = segmenter.segment(np.ones((20, 40)), frame_context=context)
        self.assertFalse(np.any(labels))
        self.assertFalse(delegate.calls)

    def test_scoped_alignment_restores_after_upstream_error(self):
        segmenter = TrenchCellposeSegmenter(_Delegate())
        context = TrenchFrameContext(3, 20, _geometry(), 0)
        with self.assertRaisesRegex(RuntimeError, "upstream"):
            with segmenter.using_frame_context(context):
                labels = segmenter.segment(np.ones((20, 40)), scale=1, circle_center=(6, 28))
                np.testing.assert_array_equal(labels != 0, _geometry().safe_masks[0])
                raise RuntimeError("upstream")
        self.assertIsNone(segmenter._frame_context)

    def test_segments_only_central_trench_without_circular_clipping(self):
        delegate = _Delegate()
        segmenter = TrenchCellposeSegmenter(delegate)
        image = np.arange(800, dtype=np.uint16).reshape(20, 40)

        with patch(
            "napari_raman_widget.trench_segmentation."
            "registered_trench_geometry",
            return_value=_geometry(),
        ):
            labels = segmenter.segment(
                image,
                scale=2,
                crop=True,
                circle_center=(6, 28),
                circle_radius=1,
            )

        self.assertEqual(labels.shape, (10, 20))
        self.assertEqual(len(delegate.calls), 1)
        self.assertEqual(set(np.unique(labels)), {0, 1})
        np.testing.assert_array_equal(
            labels != 0, _geometry().safe_masks[1][1::2, 1::2]
        )
        for prepared, kwargs in delegate.calls:
            self.assertEqual(prepared.ndim, 2)
            self.assertIs(kwargs["crop"], False)
            self.assertIsNone(kwargs["circle_center"])
            self.assertTrue(np.isinf(kwargs["circle_radius"]))

    def test_labels_are_clipped_to_cap_aware_safe_mask(self):
        delegate = _Delegate()
        segmenter = TrenchCellposeSegmenter(delegate)

        with patch(
            "napari_raman_widget.trench_segmentation."
            "registered_trench_geometry",
            return_value=_geometry(),
        ):
            # The circle center is in the excluded cap of the first trench.
            labels = segmenter.segment(
                np.ones((20, 40)), scale=1, circle_center=(3, 3)
            )

        expected = _geometry().safe_masks[0]
        np.testing.assert_array_equal(labels != 0, expected)

    def test_center_between_trenches_uses_only_nearest_trench(self):
        delegate = _Delegate()
        segmenter = TrenchCellposeSegmenter(delegate)
        with patch(
            "napari_raman_widget.trench_segmentation."
            "registered_trench_geometry",
            return_value=_geometry(),
        ):
            labels = segmenter.segment(
                np.ones((20, 40)),
                scale=1,
                circle_center=(6, 20.8),
                circle_radius=1000,
            )

        self.assertEqual(len(delegate.calls), 1)
        np.testing.assert_array_equal(labels != 0, _geometry().safe_masks[1])

    def test_input_neutralizes_everything_outside_selected_safe_interior(self):
        delegate = _Delegate()
        segmenter = TrenchCellposeSegmenter(delegate)
        image = np.arange(800, dtype=np.uint16).reshape(20, 40)
        with patch(
            "napari_raman_widget.trench_segmentation."
            "registered_trench_geometry",
            return_value=_geometry(),
        ):
            segmenter.segment(
                image,
                scale=1,
                circle_center=(6, 10),
                circle_radius=1,
                crop_padding=30,
            )

        prepared, _ = delegate.calls[0]
        safe = _geometry().safe_masks[0]
        np.testing.assert_array_equal(prepared[safe], image[safe])
        np.testing.assert_array_equal(
            prepared[~safe], np.full(np.count_nonzero(~safe), np.median(image[safe]))
        )

    def test_missing_circle_center_defaults_to_image_center(self):
        delegate = _Delegate()
        segmenter = TrenchCellposeSegmenter(delegate)
        with patch(
            "napari_raman_widget.trench_segmentation."
            "registered_trench_geometry",
            return_value=_geometry(),
        ):
            labels = segmenter.segment(np.ones((20, 40)), scale=1)

        self.assertEqual(len(delegate.calls), 1)
        np.testing.assert_array_equal(labels != 0, _geometry().safe_masks[0])

    def test_invalid_or_empty_selected_geometry_fails_closed(self):
        empty_safe = _geometry()
        empty_safe.safe_masks[0][:] = False
        empty_raw = _geometry()
        for mask in empty_raw.trench_masks:
            mask[:] = False
        for geometry in (_geometry(valid=False), empty_safe, empty_raw):
            with self.subTest(geometry=geometry):
                delegate = _Delegate()
                segmenter = TrenchCellposeSegmenter(delegate)
                with patch(
                    "napari_raman_widget.trench_segmentation."
                    "registered_trench_geometry",
                    return_value=geometry,
                ):
                    labels = segmenter.segment(
                        np.ones((20, 40)), scale=2, circle_center=(6, 10)
                    )

                self.assertEqual(labels.shape, (10, 20))
                self.assertFalse(np.any(labels))
                self.assertEqual(delegate.calls, [])

    def test_invalid_circle_center_is_rejected(self):
        segmenter = TrenchCellposeSegmenter(_Delegate())
        with patch(
            "napari_raman_widget.trench_segmentation."
            "registered_trench_geometry",
            return_value=_geometry(),
        ):
            for center in ((np.nan, 10), (1, 2, 3)):
                with self.subTest(center=center), self.assertRaises(ValueError):
                    segmenter.segment(np.ones((20, 40)), circle_center=center)


if __name__ == "__main__":
    unittest.main()
