"""Native-resolution Bud Cellpose inference in a registered microfluidic trench."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from importlib import resources
from threading import Lock

import numpy as np
from scipy import ndimage as ndi

from .trench_tracking import (
    DEFAULT_TRENCH_CONFIG,
    RegisteredTrenchGeometry,
    TrenchTrackingConfig,
    reference_lattice_vertices,
    safe_trench_interior,
)


TRAINED_STRIP_WIDTH = 492
OUTLET_TILE_WIDTH = 224
# Keep real BF beyond the admission gate for predicting the end of a cell.
OUTLET_INFERENCE_MARGIN_PX = 36
OUTLET_CONTOUR_MARGIN_PX = 72


def _straighten(image, vertices, opening_context_px=0):
    tip = (vertices[0] + vertices[5]) / 2
    axial = (vertices[1] + vertices[4]) / 2 - tip
    axial /= np.linalg.norm(axial)
    normal = np.array((axial[1], -axial[0]))
    # This is the native grid used in training. The closed end is on the left.
    u = np.arange(-40, 452 + opening_context_px)[None, :]
    v = np.arange(-34, 34)[:, None]
    if normal[0] < 0:
        v = v[::-1]
    y = tip[0] + u * axial[0] + v * normal[0]
    x = tip[1] + u * axial[1] + v * normal[1]
    strip = ndi.map_coordinates(image.astype(np.float32, copy=False), [y, x],
                                order=1, mode="nearest")
    affine = np.array([[x[0, 1] - x[0, 0], x[1, 0] - x[0, 0], x[0, 0]],
                       [y[0, 1] - y[0, 0], y[1, 0] - y[0, 0], y[0, 0]]])
    return np.clip(strip, 0, 65535).astype(np.uint16), affine


def _clean_labels(labels):
    """Reproduce the area and thickness filters used to train and score Bud."""
    labels = np.asarray(labels)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
        raise ValueError("Bud returned invalid Cellpose labels")
    result = np.zeros(labels.shape, np.uint16)
    count = 0
    for label, box in enumerate(ndi.find_objects(labels), 1):
        if box is None:
            continue
        mask = labels[box] == label
        if not 50 <= np.count_nonzero(mask) <= 4000:
            continue
        if ndi.distance_transform_edt(np.pad(mask, 1)).max() < 3:
            continue
        count += 1
        result[box][mask] = count
    return result


def compose_bud_outlet_labels(core_labels, outlet_labels, core_safe, admission_safe, support_safe):
    """Join two native model predictions across the original distal clipping line.

    Core pixels keep their original label. A straddling outline must be identified
    from both sides of the same core object before it may inherit its label.
    Every added contour is measured by Cellpose in real brightfield data.
    """
    height, width = support_safe.shape
    core_width = core_labels.shape[1]
    tile = slice(width - outlet_labels.shape[1], width)
    if (core_labels.shape[0] != height or outlet_labels.shape[0] != height
            or not core_width <= width or tile.start < 0
            or core_safe.shape != support_safe.shape or admission_safe.shape != support_safe.shape):
        raise ValueError("Core, outlet and safety grids must share the registered native strip")
    result = np.zeros((height, width), np.uint16)
    result[:, :core_width] = np.where(core_safe[:, :core_width], core_labels, 0)
    existing = result[:, tile].copy()
    core = core_safe[:, tile]
    admitted = admission_safe[:, tile]
    support = support_safe[:, tile]
    newly_open = ~core & admitted & support
    if not newly_open.any():
        return result
    next_id = int(core_labels.max(initial=0))
    destination = result[:, tile]
    cross = np.ones((3, 3), dtype=bool)
    old_size = np.bincount(existing.ravel())
    # A source mask has at most one continuation on the other side of the gate.
    for value in np.unique(outlet_labels[newly_open]):
        if value == 0:
            continue
        pieces, count = ndi.label((outlet_labels == value) & support, structure=cross)
        for piece in range(1, count + 1):
            mask = pieces == piece
            if not (mask & newly_open).any():
                continue
            on_core = mask & core
            overlap = np.bincount(existing[on_core], minlength=len(old_size))
            overlap[0] = 0
            owner = int(overlap.argmax())
            if owner:
                shared = overlap[owner]
                # A merged or split prediction cannot extend two identities.
                if shared * 2 <= old_size[owner] or shared * 2 <= np.count_nonzero(on_core):
                    continue
                extension = mask & ~core
                attached, _ = ndi.label(extension, structure=cross)
                connected = np.unique(attached[ndi.binary_dilation(existing == owner, structure=cross)])
                connected = connected[connected != 0]
                if len(connected):
                    destination[np.isin(attached, connected)] = owner
            else:
                # The gate decides admission. Keep the complete supported contour,
                # even when its right edge lies farther down the open channel.
                next_id += 1
                destination[mask] = next_id
    return result


def _strip_mask(camera_mask, affine, strip_shape):
    y, x = np.indices(strip_shape)
    cx = np.floor(affine[0, 0]*x + affine[0, 1]*y + affine[0, 2] + .5).astype(int)
    cy = np.floor(affine[1, 0]*x + affine[1, 1]*y + affine[1, 2] + .5).astype(int)
    inside = (cx >= 0) & (cx < camera_mask.shape[1]) & (cy >= 0) & (cy < camera_mask.shape[0])
    result = np.zeros(strip_shape, dtype=bool)
    result[inside] = camera_mask[cy[inside], cx[inside]]
    return result


@dataclass
class BudTrenchFrame:
    strip_image: np.ndarray
    strip_labels: np.ndarray
    strip_to_camera_xy: np.ndarray
    safe_mask: np.ndarray
    strip_support: np.ndarray | None = None

    @cached_property
    def camera_labels(self) -> np.ndarray:
        """Return native camera labels clipped to the cap-aware trench interior."""
        return self._project(self.safe_mask.shape)

    def labels_at_scale(self, scale: int) -> np.ndarray:
        """Sample the trained strip directly at each output pixel center."""
        if int(scale) != scale or scale < 1:
            raise ValueError("scale must be a positive integer")
        if scale == 1:
            return self.camera_labels
        shape = tuple(max(1, round(n / scale)) for n in self.safe_mask.shape)
        return self._project(shape)

    def _project(self, shape):
        # For scale=2, output center j covers camera pixels 2j and 2j+1
        # and lies at 2j+0.5. Sample the safe mask at the nearest camera pixel.
        def centers(n, original):
            return (np.arange(n) + 0.5) * original / n - 0.5

        yc = centers(shape[0], self.safe_mask.shape[0])
        xc = centers(shape[1], self.safe_mask.shape[1])
        safe = self.safe_mask[np.ix_(np.floor(yc + 0.5).astype(int),
                                    np.floor(xc + 0.5).astype(int))]
        rows, cols = np.nonzero(safe)
        affine = self.strip_to_camera_xy
        dx, dy = xc[cols] - affine[0, 2], yc[rows] - affine[1, 2]
        u = np.floor(affine[0, 0]*dx + affine[1, 0]*dy + 0.5).astype(int)
        v = np.floor(affine[0, 1]*dx + affine[1, 1]*dy + 0.5).astype(int)
        inside = ((u >= 0) & (u < self.strip_labels.shape[1])
                  & (v >= 0) & (v < self.strip_labels.shape[0]))
        out = np.zeros(shape, self.strip_labels.dtype)
        out[rows[inside], cols[inside]] = self.strip_labels[v[inside], u[inside]]
        return out


class BudTrenchSegmenter:
    """Run the packaged run-53/54 fine-tuned checkpoint on one straightened trench."""

    def __init__(self, model=None):
        self._model = model
        self._recovery_model = None
        self._lock = Lock()

    def _load_model(self):
        from cellpose import models

        asset = resources.files("napari_raman_widget").joinpath("resources/cellpose_buds_ft")
        if not asset.is_file():
            raise FileNotFoundError("The packaged Bud Cellpose checkpoint is missing")
        with resources.as_file(asset) as path:
            return models.CellposeModel(gpu=False, pretrained_model=str(path))

    def recover_cell(self, image_crop, diameter_px):
        """Recover an unsupported target locally with the validated CPU cyto2 model."""
        with self._lock:
            if self._recovery_model is None:
                from cellpose import models

                self._recovery_model = models.CellposeModel(gpu=False, model_type="cyto2")
            return segment_bud_recovery(image_crop, diameter_px, self._recovery_model)

    def segment_trench(
        self,
        image: np.ndarray,
        geometry: RegisteredTrenchGeometry,
        trench_index: int | None,
        *,
        config: TrenchTrackingConfig = DEFAULT_TRENCH_CONFIG,
    ) -> BudTrenchFrame | None:
        """Segment a registered trench. Unavailable geometry yields no frame."""
        image = np.asarray(image)
        if image.ndim != 2 or not image.size:
            raise ValueError("Bud requires a two-dimensional brightfield camera image")
        if trench_index is None or not geometry.geometry_valid or geometry.pose is None:
            return None
        polygons = reference_lattice_vertices(config)
        if not 0 <= trench_index < min(len(polygons), len(geometry.safe_masks)):
            raise ValueError("trench index is outside the registered lattice")
        safe = np.asarray(geometry.safe_masks[trench_index], dtype=bool)
        if image.shape != safe.shape:
            raise ValueError("registered trench mask does not match the camera image")
        if not safe.any():
            return None
        vertices = geometry.pose.apply(polygons[trench_index], image.shape)
        extension = config.opening_extension_px
        extra = int(np.ceil(extension)) + OUTLET_INFERENCE_MARGIN_PX if extension else 0
        strip, affine = _straighten(image, vertices, opening_context_px=extra)
        core = strip[:, :TRAINED_STRIP_WIDTH]
        inputs = [core.astype(np.float32)]
        if extension:
            old_safe = safe_trench_interior(image.shape, vertices, config, 0.)
            core_strip = _strip_mask(old_safe, affine, strip.shape)
            admission_strip = _strip_mask(safe, affine, strip.shape)
            new_area = admission_strip & ~core_strip
            if new_area.any():
                inputs.append(strip[:, -OUTLET_TILE_WIDTH:].astype(np.float32))
        with self._lock:
            if self._model is None:
                self._model = self._load_model()
            masks = self._model.eval(
                inputs, channels=[0, 0], diameter=30.0,
                normalize=True, invert=False, flow_threshold=0.4, cellprob_threshold=0.0,
            )[0]
        if len(masks) != len(inputs) or any(np.shape(m) != im.shape for m, im in zip(masks, inputs)):
            raise ValueError("Bud returned an incorrectly sized label image")
        core_labels = _clean_labels(masks[0])
        if len(inputs) == 1:
            if extra:
                core_labels = np.pad(core_labels, ((0, 0), (0, extra)))
            return BudTrenchFrame(strip, core_labels, affine, safe, _strip_mask(safe, affine, strip.shape))
        support = safe_trench_interior(image.shape, vertices, config, extension + OUTLET_CONTOUR_MARGIN_PX)
        support_strip = _strip_mask(support, affine, strip.shape)
        combined = compose_bud_outlet_labels(core_labels, _clean_labels(masks[1]),
                                             core_strip, admission_strip, support_strip)
        # The camera-space sidewall and closed-cap checks take place on their
        # native grid. Keep the original model texture/labels before the seam.
        seam = min(core.shape[1], int(np.nonzero(new_area)[1].min()))
        combined[:, :seam] = core_labels[:, :seam]
        frame = BudTrenchFrame(strip, combined, affine, support, support_strip)
        # Only actual admitted label pixels extend beyond the gate, so local
        # recovery and target selection cannot pick unrelated channel pixels.
        frame.safe_mask = safe | (frame.camera_labels != 0)
        return frame


def segment_bud_recovery(image_crop, diameter_px, model):
    """Run the local cyto2 recovery pass in full camera pixels."""
    image = -np.asarray(image_crop, dtype=np.float32)
    if image.ndim != 2 or not image.size:
        raise ValueError("local recovery requires a nonempty camera crop")
    if not np.isfinite(diameter_px) or diameter_px <= 0:
        raise ValueError("recovery diameter must be finite and positive")
    low, high = np.percentile(image, [1, 99])
    if high <= low:
        return np.zeros(image.shape, dtype=np.uint16)
    image = np.clip((image - low) / (high - low), 0, 1)
    masks = np.asarray(model.eval(image, channels=[0, 0], diameter=diameter_px,
                                  flow_threshold=0.6, cellprob_threshold=-2,
                                  normalize=False)[0])
    if masks.shape != image.shape:
        raise ValueError("local recovery returned an incorrectly sized label image")
    return masks
