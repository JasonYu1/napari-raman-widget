"""Hardware-free checks of wall registration and full-resolution coordinates."""

import unittest

import numpy as np
from scipy import ndimage as ndi

from napari_raman_widget.channel_registration import ChannelWallReference, TrenchPose


def _synthetic_wall_pair():
    rng = np.random.default_rng(62)
    shape = (480, 360)
    corners = np.array([[-8, 100], [-17, 147], [-17, 290], [17, 290],
                        [17, 147], [8, 100], [-8, 100]])
    vertices = np.stack([corners + (y, 0) for y in range(65, 426, 60)])
    image = ndi.gaussian_filter(rng.normal(size=shape), 1.5).astype(np.float32)
    reference = ChannelWallReference.capture(image, vertices, TrenchPose())
    assert reference is not None
    with_cells = image.copy()
    with_cells[:, 103:] = 50 * rng.normal(size=with_cells[:, 103:].shape)
    # Obscure one channel end entirely, independent of the intracellular motion.
    with_cells[220:260, :103] = 0
    actual = TrenchPose(.7, (-4.2, 7.3))
    origin = actual.inverse([0, 0], shape)
    matrix = (actual.inverse(np.eye(2), shape) - origin).T
    current = ndi.affine_transform(with_cells, matrix, origin, order=1)
    # A coarse fit can slide along the nearly parallel channel walls.
    return reference, current, actual, vertices


class ChannelRegistrationTests(unittest.TestCase):
    def test_wall_templates_recover_stage_motion_despite_changing_cells(self):
        reference, current, actual, vertices = _synthetic_wall_pair()
        shape = current.shape
        result = reference.register(current, TrenchPose(.45, (-3., 27.)))
        self.assertIsNotNone(result)
        probes = vertices[[0, -1], 4]
        np.testing.assert_allclose(result.apply(probes, shape), actual.apply(probes, shape), atol=.18)
        self.assertIsNone(reference.register(np.zeros_like(current), actual))
        self.assertIsNone(ChannelWallReference.capture(np.zeros_like(current), vertices, actual))
        parallel_walls = np.broadcast_to(np.sin(np.arange(shape[0])[:, None]), shape)
        self.assertIsNone(ChannelWallReference.capture(parallel_walls, vertices, TrenchPose()))

    def test_camera_to_channel_round_trip_preserves_yx_shapes_and_rotation(self):
        shape = (121, 248)
        previous = TrenchPose(-2.5, (8, 6))
        current = TrenchPose(1.5, (-4, 9))
        cells = np.array([[[21., 97.], [102., 53.]], [[58., 201.], [68., 134.]]])
        movement = np.array([2., -3.])
        a, b = previous.apply(cells, shape), current.apply(cells + movement, shape)
        np.testing.assert_allclose(current.inverse(b, shape) - previous.inverse(a, shape),
                                   np.broadcast_to(movement, cells.shape), atol=1e-12)
        self.assertGreater(np.ptp(np.linalg.norm(b - a, axis=-1)), 2)
