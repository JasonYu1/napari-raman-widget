"""Neighbor-assisted native mask links are independent of the Raman targets present."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from napari_raman_widget import bud_motion
from napari_raman_widget.bud_association import Evidence, Outline
from napari_raman_widget.bud_neighbors import frame_links


def frame(t, centers):
    yy, xx = np.mgrid[:68, :162]
    labels = np.zeros(yy.shape, dtype=np.uint16)
    image = np.full(yy.shape, 1400., dtype=np.float32)
    for label, (cy, cx) in centers.items():
        inside = (yy - cy)**2 + (xx - cx)**2 <= 100
        labels[inside] = label
        grain = np.random.default_rng(label).uniform(-250, 250, np.count_nonzero(inside))
        image[inside] += grain
    grid = labels[1::2, 1::2]
    cells = {}
    for label in centers:
        y, x = np.where(labels == label)
        cells[label] = Outline(label, grid == label, np.array([y.mean(), x.mean()]), len(y))
    return SimpleNamespace(time=t, exact=labels, grid=grid, cells=cells, image=image,
                           texture=bud_motion.describe_strip(image, labels))


def transported_to(links):
    """Supply exact footprint evidence for the base links being tested."""
    def transport(old, new, state, radius, axial):
        candidate = new.cells.get(links.get(state.seed[1]))
        points = np.empty((0, 2))
        if candidate is None:
            return Evidence(state.center, None, points, "walls")
        return Evidence(candidate.center, candidate.mask, points, "brightfield")
    return transport


class TestBudNeighborLinks(TestCase):
    def test_flanks_allow_only_a_single_unclaimed_candidate(self):
        old = frame(6, {1: (34, 35), 2: (29, 75), 3: (34, 114)})
        positions = {1: (34, 39), 2: (39, 82), 3: (34, 121)}
        transport = transported_to({1: 1, 3: 3})
        links = frame_links(old, frame(7, positions), {}, transport, axial={})
        self.assertEqual((links[2].destination, links[2].reason, links[2].strong), (2, "flanking_neighbors", False))
        crowded = frame(7, {**positions, 4: (16, 99)})
        self.assertNotIn(2, frame_links(old, crowded, {}, transport, axial={}))
        disappeared = frame(7, {k: v for k, v in positions.items() if k != 2})
        self.assertNotIn(2, frame_links(old, disappeared, {}, transport, axial={}))
        self.assertFalse(frame_links(old, frame(8, positions), {}, transport, axial={}))

    def test_weak_pair_cannot_replace_an_existing_link(self):
        old = frame(6, {1: (34, 35), 2: (29, 75), 3: (34, 114)})
        new = frame(7, {1: (34, 39), 2: (39, 82), 3: (34, 121)})
        links = frame_links(old, new, {}, transported_to({1: 1, 2: 2, 3: 3}), axial={})
        self.assertTrue(links[2].strong)
        self.assertEqual(links[2].reason, "image")

    def test_coherent_texture_can_overturn_a_wrong_base_destination(self):
        old = frame(8, {1: (34, 36), 2: (34, 66), 3: (34, 96)})
        new = frame(9, {1: (34, 48), 2: (34, 78), 3: (34, 108)})
        # Fake footprints deliberately give mask 1 to source 2.
        links = frame_links(old, new, {}, transported_to({2: 1, 3: 3}), axial={})
        self.assertEqual({s: edge.destination for s, edge in links.items()}, {1: 1, 2: 2, 3: 3})
        self.assertTrue(links[2].strong)
        self.assertEqual(links[2].reason, "coherent_texture")
        self.assertEqual(links[3].reason, "image")
