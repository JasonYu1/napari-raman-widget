import hashlib
import unittest
from dataclasses import replace
from importlib import resources
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np

from napari_raman_widget.bud_segmentation import (
    BudTrenchFrame, BudTrenchSegmenter, compose_bud_outlet_labels,
)
from napari_raman_widget.trench_tracking import (
    DEFAULT_TRENCH_CONFIG, RegisteredTrenchGeometry, TrenchPose, geometry_with_bud_outlines,
    registered_trench_geometry,
)


class BudSegmentationTests(unittest.TestCase):
    def test_native_model_grid_polarity_and_cleaning(self):
        frame_shape = (1024, 1344)
        safe = np.ones(frame_shape, bool)
        pose = TrenchPose(3.48259785, (-9.6578679, 6.89346917))
        geometry = RegisteredTrenchGeometry((safe,)*6, (safe,)*6, True, 1, pose, True)
        # Native camera intensity increases from left to right.
        image = np.broadcast_to(np.arange(frame_shape[1], dtype=np.uint16), frame_shape)
        labels = np.zeros((68, 492), np.uint16)
        labels[20:30, 105:115] = 3
        labels[30, 210:270] = 5
        labels[30:36, 250:256] = 6
        labels[4:63, 349:430] = 7
        model = Mock()
        model.eval.return_value = ([labels], None, None)
        frame = BudTrenchSegmenter(model).segment_trench(
            image, geometry, 5, config=replace(DEFAULT_TRENCH_CONFIG, opening_extension_px=0))
        args, kwargs = model.eval.call_args
        self.assertEqual(kwargs, dict(channels=[0, 0], diameter=30, normalize=True,
                                      invert=False, flow_threshold=.4, cellprob_threshold=0))
        self.assertEqual(args[0][0].dtype, np.float32)
        np.testing.assert_array_equal(args[0][0], frame.strip_image)
        self.assertEqual(frame.strip_image.shape, (68, 492))
        self.assertGreater(int(frame.strip_image[30, 450]) - int(frame.strip_image[30, 10]), 430)
        expected = np.zeros_like(labels)
        expected[20:30, 105:115] = 1
        np.testing.assert_array_equal(frame.strip_labels, expected)
        cam = frame.strip_to_camera_xy @ np.array([108, 25, 1])
        self.assertEqual(frame.camera_labels[tuple(np.rint(cam[::-1]).astype(int))], 1)
        self.assertIs(frame.camera_labels, frame.labels_at_scale(1))

    def test_real_outlet_pixels_keep_round_straddling_outline_and_exclude_external_cell(self):
        image = np.broadcast_to(np.arange(1344, dtype=np.uint16), (1024, 1344))
        geom = registered_trench_geometry(image, pose_override=TrenchPose(score=1.))
        yy, xx = np.mgrid[:68, :556]
        core = np.zeros((68,492), np.uint16)
        right = np.zeros((68,556), np.uint16)
        cell = ((xx-484)/29.)**2 + ((yy-34)/11.)**2 <= 1
        core[cell[:, :492]] = 1
        right[cell] = 6
        right[(xx-533)**2+(yy-34)**2 < 9**2] = 8
        model = Mock()
        model.eval.return_value = ([core, right[:, -224:]], None, None)
        frame = BudTrenchSegmenter(model).segment_trench(image, geom, 4)
        arrays = model.eval.call_args.args[0]
        self.assertEqual([a.shape for a in arrays], [(68,492), (68,224)])
        np.testing.assert_array_equal(arrays[0], frame.strip_image[:, :492])
        np.testing.assert_array_equal(arrays[1], frame.strip_image[:, -224:])
        np.testing.assert_array_equal(frame.strip_labels != 0, cell)
        self.assertGreater(np.flatnonzero(frame.strip_labels[34]).max(), 509)
        loc = np.rint((frame.strip_to_camera_xy @ [510., 34., 1.])[::-1]).astype(int)
        self.assertFalse(geom.safe_masks[4][tuple(loc)])
        self.assertTrue(frame.safe_mask[tuple(loc)])
        self.assertEqual(frame.camera_labels[tuple(loc)], 1)
        expanded = geometry_with_bud_outlines(geom, frame.camera_labels, (4,))
        self.assertTrue(expanded.safe_masks[4][tuple(loc)])

    def test_merged_outlet_proposal_cannot_join_neighboring_core_labels(self):
        core = np.zeros((12,18), np.uint16)
        core[2:5,5:15] = 3
        core[6:9,5:15] = 8
        outlet = np.zeros((12,18), np.uint16)
        outlet[2:9,0:14] = 6
        old = np.zeros((12,24),bool)
        old[:,:12] = True
        gate = np.zeros_like(old)
        gate[:,:18] = True
        merged = compose_bud_outlet_labels(core, outlet, old, gate, np.ones_like(old))
        np.testing.assert_array_equal(merged[:,:12], core[:,:12])
        self.assertFalse(merged[:,12:].any())

    def test_coarse_points_use_subpixel_strip_coordinates_and_safe_mask(self):
        # At camera x=0.5, strip x=0.2 belongs to the first label; camera x=1
        # rounds to the next one. Downsampling the full integer label image is wrong.
        strip = np.tile(np.arange(1, 7, dtype=np.uint16), (4, 1))
        safe = np.ones((4, 6), bool)
        safe[1, 3] = False
        frame = BudTrenchFrame(strip, strip, np.array([[1, 0, .3], [0, 1, 0]]), safe)
        np.testing.assert_array_equal(frame.labels_at_scale(2), [[1, 0, 5], [1, 3, 5]])
        self.assertEqual(frame.camera_labels[1, 3], 0)

    def test_invalid_geometry_does_not_load_model(self):
        model = Mock()
        geometry = RegisteredTrenchGeometry((), (), False, 0, None)
        self.assertIsNone(BudTrenchSegmenter(model).segment_trench(np.ones((3, 4)), geometry, None))
        model.eval.assert_not_called()

    def test_recovery_loads_cyto2_once_and_inverts_percentile_normalized_pixels(self):
        image = np.arange(100, dtype=np.uint16).reshape(10, 10)
        factory = Mock()
        model = factory.return_value
        model.eval.return_value = (np.ones_like(image), None, None)
        module = ModuleType("cellpose")
        module.models = Mock(CellposeModel=factory)
        with patch.dict("sys.modules", {"cellpose": module}):
            segmenter = BudTrenchSegmenter()
            segmenter.recover_cell(image, 20)
            segmenter.recover_cell(image, 24)
        factory.assert_called_once_with(gpu=False, model_type="cyto2")
        args, kwargs = model.eval.call_args
        self.assertEqual(kwargs, dict(channels=[0, 0], diameter=24, flow_threshold=.6,
                                      cellprob_threshold=-2, normalize=False))
        np.testing.assert_allclose(args[0], np.clip((98.01-image.astype(float))/97.02, 0, 1),
                                   rtol=1e-6, atol=1e-7)

    def test_packaged_bud_weights_match_validated_checkpoint(self):
        path = resources.files("napari_raman_widget").joinpath("resources/cellpose_buds_ft")
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         "1414426f4febe91387122dc1b175d4c8d3040fbea304ab0a3733b1b0a00a542d")
