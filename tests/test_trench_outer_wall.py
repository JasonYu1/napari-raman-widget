"""The physical outer wall, not trench tips, bounds background placement."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from napari_raman_widget.selection.trench_outer_wall import outer_wall_boundary_x
from napari_raman_widget.trench_tracking import (
    DEFAULT_TRENCH_CONFIG, TrenchPose, reference_lattice_vertices,
)


class TrenchOuterWallTests(unittest.TestCase):
    def setUp(self):
        self.shape = (400, 620)
        self.config = replace(
            DEFAULT_TRENCH_CONFIG, reference_image_shape_yx=self.shape,
            reference_anchor_yx=(200.0, 100.0), lattice_indices=(-2, -1, 0, 1, 2),
        )

    def example(self, *, angle=0.0, shift=(0.0, 0.0), wall_distance=85.0, noise=0.0):
        pose = TrenchPose(angle_deg=angle, shift_yx=shift)
        geometry = SimpleNamespace(geometry_valid=True, pose=pose)
        vertices = pose.apply(reference_lattice_vertices(self.config), self.shape)
        tips = (vertices[:, 0] + vertices[:, 5]) / 2
        shoulders = (vertices[:, 1] + vertices[:, 4]) / 2
        direction = np.mean(shoulders - tips, axis=0)
        direction /= np.linalg.norm(direction)
        origin = np.mean(tips, axis=0)
        yy, xx = np.indices(self.shape)
        depth = direction[0] * (yy - origin[0]) + direction[1] * (xx - origin[1])
        wall = depth + wall_distance
        # Smooth dark ridge, plus an unrelated inner-tip feature.
        image = 600 - 240 * np.exp(-0.5 * (wall / 3.0) ** 2)
        image += 45 * np.exp(-0.5 * (depth / 9.0) ** 2)
        image += .02 * yy
        if noise:
            image += np.random.default_rng(7).normal(0, noise, self.shape)
        # Gaussian falling edge is one sigma outward of its dark center.
        expected = origin[1] + (-wall_distance - 3 - direction[0] * (np.arange(self.shape[0]) - origin[0])) / direction[1]
        return image, geometry, expected

    def test_uses_outer_wall_not_tip_on_noisy_image(self):
        image, geometry, expected = self.example(noise=7)
        boundary = outer_wall_boundary_x(image, geometry, config=self.config)
        self.assertEqual(boundary.shape, (self.shape[0],))
        np.testing.assert_allclose(boundary, expected, atol=2)

    def test_translation_and_rotation_follow_the_same_registered_wall(self):
        for angle, shift in ((-8., (17., 31.)), (6., (-12., -23.))):
            with self.subTest(angle=angle):
                image, geometry, expected = self.example(angle=angle, shift=shift, noise=4)
                boundary = outer_wall_boundary_x(image, geometry, config=self.config)
                np.testing.assert_allclose(boundary, expected, atol=2)

    def test_moderate_wall_offset_variation_is_measured(self):
        for distance in (62., 108.):
            with self.subTest(distance=distance):
                image, geometry, expected = self.example(wall_distance=distance)
                boundary = outer_wall_boundary_x(image, geometry, config=self.config)
                np.testing.assert_allclose(boundary, expected, atol=2)

    def test_flat_or_noise_only_images_do_not_invent_a_wall(self):
        _, geometry, _ = self.example()
        for image in (
            np.full(self.shape, 600.),
            np.random.default_rng(42).normal(600., 8., self.shape),
        ):
            with self.assertRaises(ValueError):
                outer_wall_boundary_x(image, geometry, config=self.config)

    def test_missing_or_invalid_geometry_is_rejected(self):
        image, geometry, _ = self.example()
        for bad in (
            SimpleNamespace(geometry_valid=False, pose=geometry.pose),
            SimpleNamespace(geometry_valid=True, pose=None),
        ):
            with self.assertRaises(ValueError):
                outer_wall_boundary_x(image, bad, config=self.config)

    def test_row_local_object_does_not_count_as_continuous_outer_wall(self):
        image, geometry, _ = self.example()
        image[:150] = 600
        image[250:] = 600
        with self.assertRaises(ValueError):
            outer_wall_boundary_x(image, geometry, config=self.config)

    def test_disagreeing_wall_positions_in_row_bands_are_rejected(self):
        image, geometry, _ = self.example()
        for group, distance in enumerate((65., 78., 99., 111.)):
            other, _, _ = self.example(wall_distance=distance)
            image[group * 100:(group + 1) * 100] = other[group * 100:(group + 1) * 100]
        with self.assertRaises(ValueError):
            outer_wall_boundary_x(image, geometry, config=self.config)

    def test_clipped_wall_is_rejected(self):
        image, geometry, _ = self.example(shift=(0., -235.))
        with self.assertRaises(ValueError):
            outer_wall_boundary_x(image, geometry, config=self.config)

    def test_invalid_image_is_rejected(self):
        image, geometry, _ = self.example()
        for bad in (image[None], image[:20], image * np.nan):
            with self.assertRaises(ValueError):
                outer_wall_boundary_x(bad, geometry, config=self.config)


if __name__ == "__main__":
    unittest.main()
