"""Offline checks for the marked before/after evidence sent to the operator."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import tifffile

from napari_raman_widget.selection.trench_skip_images import save_skipped_trench_images


class TrenchSkipImageTests(unittest.TestCase):
    def writer_args(self):
        return dict(
            field_number=2, trench_index=6, attempt=1, reason="test rejection",
            before=np.full((96, 160), 1024, np.uint16),
            after=np.full((96, 160), 1024, np.uint16),
            start_tip_yx=(18, 110), predicted_tip_yx=(71, 35), detected_tip_yx=(71, 35),
            requested_shift_yx=(53, -75), tip_tolerance_px=35,
        )

    def test_coincident_predicted_and_detected_tips_are_both_visible_at_correct_pixel(self):
        args = self.writer_args()
        with TemporaryDirectory() as folder:
            saved = save_skipped_trench_images(folder, **args)
            with Image.open(saved / "comparison.png") as comparison:
                rgb = np.asarray(comparison.convert("RGB"))
        # Locate each uniform gray BF panel independently from the header,
        # labels, margins, and panel scale chosen by the renderer.
        gray_pixels = np.all(rgb == 127, axis=2)
        ys, = np.where(gray_pixels.sum(axis=1) > rgb.shape[1] / 2)
        top, height = ys.min(), int(np.ptp(ys)) + 1
        for side, point, expected_colors in (
            (0, args["start_tip_yx"], 1), (1, args["predicted_tip_yx"], 2),
        ):
            left = side * (rgb.shape[1] // 2)
            right = (side + 1) * (rgb.shape[1] // 2)
            xs, = np.where(gray_pixels[top + 2, left:right])
            width = int(np.ptp(xs)) + 1
            x = left + xs.min() + round((point[1] + .5) * width / args["before"].shape[1] - .5)
            y = top + round((point[0] + .5) * height / args["before"].shape[0] - .5)
            marker = rgb[y - 22:y + 23, x - 22:x + 23].reshape(-1, 3)
            colors = np.unique(marker[np.ptp(marker, axis=1) > 50], axis=0)
            self.assertGreaterEqual(len(colors), expected_colors)

    def test_repeated_identifiers_keep_both_measurements(self):
        args = self.writer_args()
        with TemporaryDirectory() as folder:
            original = save_skipped_trench_images(folder, **args)
            args["before"] = args["before"] + 12
            second = save_skipped_trench_images(folder, **args)
            self.assertNotEqual(original, second)
            np.testing.assert_array_equal(tifffile.imread(original / "before.tif"), args["after"])
            np.testing.assert_array_equal(tifffile.imread(second / "before.tif"), args["before"])

    def test_failure_after_raw_write_leaves_no_partial_evidence(self):
        with TemporaryDirectory() as folder, patch.object(
            Image.Image, "save", side_effect=OSError("simulated full disk")
        ):
            with self.assertRaises(OSError):
                save_skipped_trench_images(folder, **self.writer_args())
            self.assertEqual(list(Path(folder).iterdir()), [])
