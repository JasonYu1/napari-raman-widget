"""Cellpose parameter routing without loading a model or accessing hardware."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from skimage.transform import rescale

from napari_raman_widget.cellpose_segmentation import (
    CellposeRegionSegmenter,
    segment_cellpose_region,
)
from napari_raman_widget.selection.refine import _ReusableCellposeSegmenter


def recording_model():
    evaluate = Mock(side_effect=lambda image, **_: (np.ones(image.shape, dtype=np.uint16), None, None))
    return SimpleNamespace(cp=SimpleNamespace(eval=evaluate))


class CellposeSegmentationTests(unittest.TestCase):
    def test_diameter_stays_40_camera_pixels_at_each_downscale(self):
        image = np.arange(32 * 48, dtype=np.uint16).reshape(32, 48)
        before = image.copy()
        for scale in (1, 2, 4):
            with self.subTest(scale=scale):
                model = recording_model()
                result = segment_cellpose_region(image, model, scale=scale)
                args, kwargs = model.cp.eval.call_args
                expected = rescale(image, 1 / scale, anti_aliasing=True)
                expected = (expected - expected.min()) / (expected.max() - expected.min())
                np.testing.assert_array_equal(args[0], expected)
                self.assertEqual(result.shape, expected.shape)
                self.assertEqual(kwargs["diameter"], 40 / scale)
                self.assertEqual(kwargs["cellprob_threshold"], 0)
                self.assertEqual(kwargs["flow_threshold"], .6)
                self.assertFalse(kwargs["normalize"])
        np.testing.assert_array_equal(image, before)

    def test_constant_input_is_finite_zero_not_nan(self):
        model = recording_model()
        segment_cellpose_region(np.full((16, 24), 100, dtype=np.uint16), model, scale=2)
        prepared = model.cp.eval.call_args.args[0]
        self.assertTrue(np.isfinite(prepared).all())
        self.assertFalse(np.any(prepared))

    def test_live_adapter_accesses_lazy_model_only_when_segmenting(self):
        model = recording_model()

        class Delegate:
            accesses = 0

            @property
            def model(self):
                self.accesses += 1
                return model

        delegate = Delegate()
        segmenter = CellposeRegionSegmenter(delegate)
        self.assertEqual(delegate.accesses, 0)
        with self.assertRaisesRegex(ValueError, "already cropped"):
            segmenter.segment(np.ones((12, 12)), crop=True)
        self.assertEqual(delegate.accesses, 0)
        segmenter.segment(np.arange(144).reshape(12, 12), scale=2, crop=False)
        self.assertEqual(delegate.accesses, 1)
        self.assertEqual(model.cp.eval.call_args.kwargs["diameter"], 20)
        self.assertEqual(model.cp.eval.call_args.kwargs["cellprob_threshold"], 0)

    def test_selection_model_is_lazy_cached_and_preserves_nontrench_defaults(self):
        model = recording_model()
        factory = Mock(return_value=model)
        models_module = ModuleType("cellpose.models")
        models_module.Cellpose = factory
        with patch.dict(sys.modules, {"cellpose.models": models_module}):
            segmenter = _ReusableCellposeSegmenter("cyto2")
            factory.assert_not_called()
            image = np.arange(16*24).reshape(16, 24)
            segmenter(image, crop=False, scale=2)
            self.assertEqual(model.cp.eval.call_args.kwargs["diameter"], 25)
            self.assertEqual(model.cp.eval.call_args.kwargs["cellprob_threshold"], -2)
            segmenter(image, crop=False, scale=2, diameter_px=80, cellprob_threshold=0)
            self.assertEqual(model.cp.eval.call_args.kwargs["diameter"], 40)
            self.assertEqual(model.cp.eval.call_args.kwargs["cellprob_threshold"], 0)
            factory.assert_called_once_with(model_type="cyto2", gpu=False)


if __name__ == "__main__":
    unittest.main()
