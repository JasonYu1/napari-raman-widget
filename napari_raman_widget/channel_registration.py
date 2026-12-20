"""Rigid registration against the fixed, exterior faces of microfluidic channel ends."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import match_template


@dataclass(frozen=True)
class TrenchPose:
    """Transform full-resolution YX coordinates from the channel to the camera."""

    angle_deg: float = 0.0
    shift_yx: tuple[float, float] = (0.0, 0.0)
    score: float = 1.0

    def _rotation(self) -> np.ndarray:
        angle = np.deg2rad(self.angle_deg)
        c, s = np.cos(angle), np.sin(angle)
        return np.array(((c, -s), (s, c)))

    def apply(self, points_yx, image_shape_yx=(1024, 1344)) -> np.ndarray:
        points = np.asarray(points_yx, dtype=float)
        pivot = (np.asarray(image_shape_yx) - 1) / 2
        camera = (points.reshape(-1, 2) - pivot) @ self._rotation().T + pivot + self.shift_yx
        return camera.reshape(points.shape)

    def inverse(self, points_yx, image_shape_yx=(1024, 1344)) -> np.ndarray:
        points = np.asarray(points_yx, dtype=float)
        pivot = (np.asarray(image_shape_yx) - 1) / 2
        channel = (points.reshape(-1, 2) - self.shift_yx - pivot) @ self._rotation() + pivot
        return channel.reshape(points.shape)


def _rigid_pose(source, observed, shape, score):
    """Fit a rotation about the image center and a translation, without scale."""
    a, b = source - source.mean(axis=0), observed - observed.mean(axis=0)
    cross = np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    angle = float(np.rad2deg(np.arctan2(cross, np.sum(a * b))))
    rotated = TrenchPose(angle).apply(source.mean(axis=0), shape)
    return TrenchPose(angle, tuple(observed.mean(axis=0) - rotated), score)


def _wall_patches(image, pose, centers, axes, padding):
    # Each template samples the solid side 2..44 px beyond the closed end.
    # Extra pixels in the search image allow for error in the coarse lattice fit.
    across_pad, along_pad = padding
    across, along = np.mgrid[-26-across_pad:27+across_pad, -21-along_pad:22+along_pad]
    offsets = np.stack((across, along), axis=-1)
    points = centers[:, None, None, :] + np.einsum("abi,nij->nabj", offsets, axes)
    camera = pose.apply(points, image.shape)
    return ndi.map_coordinates(
        image, np.moveaxis(camera, -1, 0), order=1, output=np.float32,
        prefilter=False, mode="constant", cval=np.nan,
    )


def _match_offset(template, search, radius):
    if not np.isfinite(search).all():
        return None
    # Remove the camera offset before calculating single-precision variances.
    response = match_template(search - search.mean(), template)
    y, x = np.unravel_index(np.argmax(response), response.shape)
    peak = response[y, x]
    if peak < .80 or min(y, x, response.shape[0]-1-y, response.shape[1]-1-x) == 0:
        return None
    left = np.array((response[y - 1, x], response[y, x - 1]))
    right = np.array((response[y + 1, x], response[y, x + 1]))
    curvature = 2 * peak - left - right
    if np.any(curvature <= 0):
        return None
    return np.array((y, x)) - radius + (right - left) / (2 * curvature)


@dataclass(frozen=True)
class ChannelWallReference:
    """Wall templates from one trusted image of a single stage position."""

    centers: np.ndarray
    axes: np.ndarray
    templates: np.ndarray
    shape: tuple[int, int]

    @classmethod
    def capture(cls, image, vertices, pose) -> ChannelWallReference | None:
        tips = (vertices[:, 0] + vertices[:, 5]) / 2
        inward = (vertices[:, 1] + vertices[:, 4]) / 2 - tips
        lengths = np.linalg.norm(inward, axis=1, keepdims=True)
        if np.any(lengths <= 0):
            return None
        inward = inward / lengths
        normal = np.column_stack((inward[:, 1], -inward[:, 0]))
        axes = np.stack((normal, inward), axis=1)
        centers = tips - 23 * inward
        patches = _wall_patches(image, pose, centers, axes, padding=(0, 0))
        usable = np.all(np.isfinite(patches), axis=(1, 2))
        patches[~usable] = 0
        patches -= patches.mean(axis=(1, 2), keepdims=True)
        # A straight wall can locate the device across the channel while
        # leaving the displacement along it entirely undetermined.
        gradients = np.stack(np.gradient(patches, axis=(1, 2)), axis=1)
        gradients = gradients.reshape(len(centers), 2, -1)
        energy = np.linalg.eigvalsh(gradients @ gradients.swapaxes(1, 2))
        usable &= energy[:, 0] > .01 * energy[:, 1]
        if np.count_nonzero(usable) < 3:
            return None
        return cls(centers[usable], axes[usable], patches[usable], image.shape)

    def observations(self, image, coarse):
        """Return template indices and their observed full-resolution camera YX."""
        if image.shape != self.shape:
            return np.empty(0, dtype=int), np.empty((0, 2))
        # The coarse fit can slide along nearly parallel walls. Keep the
        # transverse search narrower than half the separation of channel ends.
        radius = (12, 35)
        windows = _wall_patches(image, coarse, self.centers, self.axes, radius)
        indices, points = [], []
        for i, (template, window) in enumerate(zip(self.templates, windows, strict=True)):
            offset = _match_offset(template, window, radius)
            if offset is not None:
                indices.append(i)
                points.append(self.centers[i] + offset @ self.axes[i])
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        return np.asarray(indices, dtype=int), coarse.apply(points, self.shape)

    def register(self, image, coarse) -> TrenchPose | None:
        """Refine the lattice pose only when widely spaced channel ends agree."""
        indices, observed = self.observations(image, coarse)
        source = self.centers[indices]
        minimum = max(3, (len(self.centers) + 1) // 2)
        if len(source) < minimum:
            return None
        span = np.linalg.norm(np.ptp(self.centers, axis=0))
        if span < 1:
            return None
        best_key, inliers = (0, -np.inf), None
        for i, j in combinations(range(len(source)), 2):
            if np.linalg.norm(source[i] - source[j]) < .45 * span:
                continue
            pair = [i, j]
            fit = _rigid_pose(source[pair], observed[pair], self.shape, coarse.score)
            error = np.linalg.norm(fit.apply(source, self.shape) - observed, axis=1)
            good = error <= 1.0
            key = (int(good.sum()), -float(np.minimum(error, 1.0).sum()))
            if key > best_key:
                best_key, inliers = key, good
        if best_key[0] < minimum:
            return None
        return _rigid_pose(source[inliers], observed[inliers], self.shape, coarse.score)
