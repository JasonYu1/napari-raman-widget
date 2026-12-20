"""Locate the device's exterior wall independently of its trench interiors."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

from ..trench_tracking import DEFAULT_TRENCH_CONFIG, reference_lattice_vertices


def outer_wall_boundary_x(image, geometry, *, config=DEFAULT_TRENCH_CONFIG):
    """Return the left outer-wall X coordinate for every image row.

    The wall shares the registered lattice's orientation. Its location is
    confirmed in brightfield 50--120 pixels outward from the flat trench
    tips, where this device's continuous outer wall lies (about 85 pixels).
    Several row bands must agree on the background-to-dark-wall edge. A
    missing wall or insufficient visible exterior raises ``ValueError``;
    trench tips are never substituted for the device boundary.

    This is a background-placement measurement only. It does not change the
    registered pose, cell masks, or tracking state.
    """
    frame = np.asarray(image)
    if frame.ndim != 2 or min(frame.shape) < 32 or not np.all(np.isfinite(frame)):
        raise ValueError("Outer-wall detection requires a finite 2-D brightfield image")
    if not geometry.geometry_valid or geometry.pose is None:
        raise ValueError("Outer-wall detection requires valid registered trench geometry")
    if tuple(config.reference_image_shape_yx) != frame.shape:
        config = replace(config, reference_image_shape_yx=frame.shape)
    vertices = geometry.pose.apply(reference_lattice_vertices(config), frame.shape)
    tips = (vertices[:, 0] + vertices[:, 5]) / 2.0
    shoulders = (vertices[:, 1] + vertices[:, 4]) / 2.0
    inward = np.mean(shoulders - tips, axis=0)
    length = float(np.linalg.norm(inward))
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Registered trench direction is invalid")
    inward /= length
    if inward[1] < 0.25:
        raise ValueError("Registered trench device does not have a left-facing outer wall")
    origin = np.mean(tips, axis=0)

    height, width = frame.shape
    rows = np.arange(2, height - 2, max(1, height // 256), dtype=float)
    tip_x = origin[1] - inward[0] * (rows - origin[0]) / inward[1]
    # Extra context verifies the falling edge; candidate offsets remain
    # restricted to the 50--120 pixel device-wall interval.
    depths = np.arange(-145.0, -34.0)
    sample_x = tip_x[:, None] + depths[None, :] / inward[1]
    sample_y = np.broadcast_to(rows[:, None], sample_x.shape)
    visible = (sample_x >= 1) & (sample_x <= width - 2)
    samples = map_coordinates(
        frame.astype(float, copy=False), (sample_y, sample_x),
        order=1, mode="nearest",
    )
    samples[~visible] = np.nan
    supported = np.count_nonzero(visible, axis=0) >= 32
    if np.count_nonzero(supported) < 30:
        raise ValueError("Outer device wall or its exterior is clipped from the image")
    available = np.flatnonzero(supported)
    # Visible columns form a contiguous interval for this straight wall.
    start, end = int(available[0]), int(available[-1]) + 1
    profile = np.nanmedian(samples[:, start:end], axis=0)
    local_depths = depths[start:end]
    smooth = gaussian_filter1d(profile, 1.0)
    gradient = np.gradient(smooth)
    search = np.flatnonzero((local_depths >= -120) & (local_depths <= -50))
    # Need actual background and dark-wall samples on opposite sides.
    search = search[(search >= 15) & (search < len(profile) - 8)]
    if not len(search):
        raise ValueError("No visible exterior beside the outer device wall")
    edge = int(search[np.argmin(gradient[search])])
    strength = float(-gradient[edge])
    away = np.abs(np.arange(len(profile)) - edge) > 8
    noise = _robust_spread(gradient[away])
    dynamic_range = float(np.percentile(profile, 95) - np.percentile(profile, 5))
    floor = max(np.finfo(float).eps * max(1.0, float(np.max(np.abs(profile)))) * 100, 0.0)
    exterior = profile[edge - 15:edge - 7]
    dark = profile[edge:edge + 8]
    contrast = float(np.median(exterior) - np.min(dark))
    if (
        strength <= max(4.0 * noise, 0.02 * dynamic_range, floor)
        or contrast <= max(4.0 * _robust_spread(exterior), 0.10 * dynamic_range, floor)
    ):
        raise ValueError("No confident outer device wall was found in brightfield")

    full_edge = start + edge
    band_start, band_end = full_edge - 15, full_edge + 9
    usable_rows = np.all(visible[:, band_start:band_end], axis=1)
    row_indices = np.flatnonzero(usable_rows)
    if len(row_indices) < 32:
        raise ValueError("Insufficient visible outer-wall height to confirm its boundary")
    band_edges = []
    for indices in np.array_split(row_indices, 4):
        band = np.median(samples[indices, band_start:band_end], axis=0)
        band_gradient = np.gradient(gaussian_filter1d(band, 1.0))
        candidates = np.arange(9, 22)  # six pixels either side of the proposed edge
        at = int(candidates[np.argmin(band_gradient[candidates])])
        if -band_gradient[at] >= 0.25 * strength:
            band_edges.append(band_start + at)
    agreeing = [at for at in band_edges if abs(at - full_edge) <= 4]
    if len(agreeing) < 3:
        raise ValueError("Outer-wall edge is not consistent across the registered device")
    wall_depth = float(depths[int(round(float(np.median(agreeing))))])
    all_rows = np.arange(height, dtype=float)
    boundary = origin[1] + (wall_depth - inward[0] * (all_rows - origin[0])) / inward[1]
    if np.count_nonzero((boundary > 15) & (boundary < width - 2)) < 32:
        raise ValueError("The outer device wall has no usable background to its left")
    return boundary


def _robust_spread(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return 0.0
    return float(1.4826 * np.median(np.abs(values - np.median(values))))
