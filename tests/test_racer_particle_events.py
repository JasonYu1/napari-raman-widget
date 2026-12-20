"""RACER-1D particle events measured in image-mode dark frames.

The published RACER-1D calibration draws particle charges from events found in
image-mode closed-shutter frames. These tests cover how the widget finds those
frames, checks them against the FVB calibration, remembers them, and hands the
events to RACER.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import zarr
from qtpy.QtWidgets import QApplication

from napari_raman_widget import racer_preferences, racer_ui
from napari_raman_widget.cosmic_ray_removal import (
    RacerCalibration,
    load_racer_calibration,
)
from napari_raman_widget.racer_settings import calibration_parameter_specs
from napari_raman_widget.spectra import (
    racer_detector_signature,
    save_collection_record,
    save_dark_noise_artifacts,
)
from test_cosmic_ray_removal import _fake_racer as _fake_racer_without_events
from test_racer_ui import _Calibration, _Owner


COLUMNS = [0, 1, 2, 3, 4]
ROWS = 3


def _signature(read_mode, **changes):
    """A detector signature shaped like the ones the widget writes."""

    values = {
        "schema_version": 2,
        "collector_type": "tests.Collector",
        "camera_serial": "TEST-1",
        "read_mode": read_mode,
        "detector_shape": (
            [len(COLUMNS)] if read_mode == "fvb" else [ROWS, len(COLUMNS)]
        ),
        "detector_x_start": 0,
        "detector_x_stop_exclusive": len(COLUMNS),
        "detector_x_bin": 1,
        "detector_y_start": 0,
        "detector_y_stop_exclusive": ROWS,
        "detector_y_bin": "full" if read_mode == "fvb" else 1,
        "ad_channel_index": 0,
        "bit_depth": 16,
        "preamp_gain_index": 0,
        "preamp_gain": 1.0,
        "horizontal_shift_speed_index": 2,
        "horizontal_shift_speed": 0.05,
        "output_amplifier_index": 0,
        "em_gain_mode": 0,
        "requested_exposure_ms": 1000.0,
        "actual_exposure_ms": 1000.0,
        "gain_source": "configured_for_test",
    }
    values.update(changes)
    return values


def _metadata(role, read_mode, **signature_changes):
    return {
        "racer_role": role,
        "units": "ADU",
        "gain_e_per_adu": 0.7,
        "saturation_adu": 65535.0,
        "read_mode": read_mode,
        "exposure_ms": 1000.0,
        "racer_detector_signature": _signature(read_mode, **signature_changes),
    }


def _fake_racer(stores):
    """The widget's fake RACER, plus the image-mode particle-event API."""

    module = _fake_racer_without_events(stores)
    module.project_calls = []

    class ProjectedEvents:
        def __init__(self, column_charges_adu, event_widths):
            charges = np.asarray(column_charges_adu, dtype=float)
            widths = np.asarray(event_widths)
            if charges.ndim != 1 or charges.size == 0 or np.any(charges <= 0):
                raise ValueError("charges must be positive")
            if widths.ndim != 1 or int(widths.sum()) != charges.size:
                raise ValueError("widths must account for every charge")
            self.column_charges_adu = charges
            self.event_widths = widths

        @property
        def n_events(self):
            return int(self.event_widths.size)

    def project_image_events(*stacks, saturation_adu=65535.0):
        module.project_calls.append((stacks, saturation_adu))
        frames = sum(int(stack.shape[0]) for stack in stacks)
        if frames < 2:
            raise ValueError("no usable particle events")
        # One two-column event for every frame, so counts follow the input.
        return ProjectedEvents(
            np.arange(1.0, 2 * frames + 1.0), np.full(frames, 2)
        )

    module.ProjectedEvents = ProjectedEvents
    module.project_image_events = project_image_events
    return module


def _mark_ran():
    _RunsOnLoad.ran = True
    return 1.0


class _RunsOnLoad:
    """Pickles to a call, so loading it with pickling allowed would run it."""

    ran = False

    def __reduce__(self):
        return (_mark_ran, ())


class _Stores(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.stores = {}

    def fvb_store(self, name, role, *, saturation_adu=65535.0, **signature_changes):
        path = self.root / f"{name}.zarr"
        root = zarr.open_group(str(path), mode="w")
        metadata = _metadata(role, "fvb", **signature_changes)
        metadata["saturation_adu"] = saturation_adu
        root.attrs.update(metadata)
        self.stores[path.resolve()] = {
            "read_mode": "fvb", "exposure_ms": 1000.0, "columns": COLUMNS,
        }
        return path

    def fvb_pair(self):
        return (
            self.fvb_store("dark", "closed_shutter"),
            self.fvb_store("reference", "open_reference"),
        )

    def image_stack(
        self,
        name,
        *,
        frames=4,
        shape=(ROWS, len(COLUMNS)),
        metadata=None,
        dimensions=("repeat", "detector_y", "detector_x"),
        detector_x=None,
        dtype=np.int32,
        **signature_changes,
    ):
        path = self.root / f"{name}.zarr"
        root = zarr.open_group(str(path), mode="w")
        signal = root.create_dataset(
            "signal", data=np.zeros((frames, *shape), dtype=dtype)
        )
        if dimensions:
            signal.attrs["_ARRAY_DIMENSIONS"] = list(dimensions)
        if detector_x is not None:
            root.create_dataset("detector_x", data=np.asarray(detector_x))
        root.attrs.update(
            _metadata("closed_shutter", "image", **signature_changes)
            if metadata is None else metadata
        )
        return path

    def event_file(self, name="events", charges=(5.0, 7.0, 9.0), widths=(2, 1)):
        path = self.root / f"{name}.npz"
        np.savez(
            path,
            column_charges_adu=np.asarray(charges),
            event_widths=np.asarray(widths),
        )
        return path

    def load(self, fake, *arguments, **keywords):
        with patch.dict(sys.modules, {"racer_raman": fake}):
            return load_racer_calibration(*arguments, **keywords)


class ParticleEventLoadingTests(_Stores):
    def test_fvb_fit_draws_on_events_pooled_from_image_stacks(self):
        dark, reference = self.fvb_pair()
        first = self.image_stack("image_dark_10s", frames=4)
        second = self.image_stack(
            "image_dark_20s",
            frames=6,
            requested_exposure_ms=20000.0,
            actual_exposure_ms=20000.0,
        )
        fake = _fake_racer(self.stores)

        calibration = self.load(
            fake, dark, reference, particle_event_paths=[first, second]
        )

        self.assertEqual(len(fake.project_calls), 1)
        stacks, saturation = fake.project_calls[0]
        self.assertEqual([stack.shape[0] for stack in stacks], [4, 6])
        # The frames are handed over on disk, never read into memory here.
        self.assertTrue(all(isinstance(stack, zarr.Array) for stack in stacks))
        self.assertEqual(saturation, 65535.0)
        fit_arguments = fake.SpectrumCalibrator.fit_calls[-1][2]
        events = fit_arguments["particle_events"]
        self.assertIsInstance(events, fake.ProjectedEvents)
        self.assertEqual(events.n_events, 10)
        self.assertEqual(
            calibration.particle_event_paths,
            (first.resolve(), second.resolve()),
        )
        self.assertEqual(calibration.particle_event_count, 10)
        self.assertEqual(calibration.particle_charge_count, 20)
        self.assertEqual(calibration.source_paths, (dark.resolve(), reference.resolve()))
        # Matching signatures verify the stacks, and nothing is left to warn about.
        self.assertEqual(calibration.metadata_warnings, ())

    def test_listing_order_does_not_change_the_pooled_events(self):
        dark, reference = self.fvb_pair()
        short = self.image_stack("a_short", frames=2)
        long = self.image_stack("b_long", frames=7)
        saved_first = self.event_file("a_events", charges=(5.0,), widths=(1,))
        saved_second = self.event_file("b_events", charges=(7.0, 9.0), widths=(2,))
        pooled = []
        for sources in (
            [short, long, saved_first, saved_second],
            [saved_second, long, saved_first, short],
        ):
            fake = _fake_racer(self.stores)
            calibration = self.load(
                fake, dark, reference, particle_event_paths=sources
            )
            stacks, _saturation = fake.project_calls[0]
            self.assertEqual([stack.shape[0] for stack in stacks], [2, 7])
            events = fake.SpectrumCalibrator.fit_calls[-1][2]["particle_events"]
            pooled.append(
                (events.column_charges_adu.tolist(), events.event_widths.tolist())
            )
            # The record keeps the order the operator listed them in.
            self.assertEqual(
                calibration.particle_event_paths,
                tuple(source.resolve() for source in sources),
            )
        self.assertEqual(pooled[0], pooled[1])
        self.assertEqual(pooled[0][0][:3], [5.0, 7.0, 9.0])

    def test_one_path_may_be_given_on_its_own(self):
        dark, reference = self.fvb_pair()
        stack = self.image_stack("image_dark")
        calibration = self.load(
            _fake_racer(self.stores), dark, reference,
            particle_event_paths=str(stack),
        )
        self.assertEqual(calibration.particle_event_paths, (stack.resolve(),))
        self.assertEqual(calibration.particle_event_count, 4)

    def test_saved_event_file_is_used_and_reported_as_unverified(self):
        dark, reference = self.fvb_pair()
        saved = self.event_file()
        fake = _fake_racer(self.stores)

        calibration = self.load(
            fake, dark, reference, particle_event_paths=[saved]
        )

        self.assertEqual(fake.project_calls, [])
        events = fake.SpectrumCalibrator.fit_calls[-1][2]["particle_events"]
        np.testing.assert_array_equal(events.column_charges_adu, [5.0, 7.0, 9.0])
        np.testing.assert_array_equal(events.event_widths, [2, 1])
        self.assertEqual(calibration.particle_event_count, 2)
        self.assertEqual(calibration.particle_charge_count, 3)
        self.assertEqual(len(calibration.metadata_warnings), 1)
        self.assertIn("events.npz cannot be verified", calibration.metadata_warnings[0])

    def test_stacks_and_saved_files_are_pooled_into_one_list(self):
        dark, reference = self.fvb_pair()
        saved = self.event_file()
        stack = self.image_stack("image_dark", frames=2)
        fake = _fake_racer(self.stores)

        calibration = self.load(
            fake, dark, reference, particle_event_paths=[stack, saved]
        )

        events = fake.SpectrumCalibrator.fit_calls[-1][2]["particle_events"]
        self.assertEqual(
            sorted(events.column_charges_adu.tolist()),
            [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 9.0],
        )
        self.assertEqual(sorted(events.event_widths.tolist()), [1, 2, 2, 2])
        self.assertEqual(calibration.particle_event_count, 4)
        self.assertEqual(calibration.particle_charge_count, 7)
        # Only the saved file is unverifiable; the signed stack is not named.
        self.assertIn("events.npz", calibration.metadata_warnings[0])
        self.assertNotIn("image_dark", calibration.metadata_warnings[0])

    def test_without_sources_the_fit_is_unchanged_and_says_so(self):
        dark, reference = self.fvb_pair()
        fake = _fake_racer(self.stores)

        calibration = self.load(fake, dark, reference)

        self.assertNotIn("particle_events", fake.SpectrumCalibrator.fit_calls[-1][2])
        self.assertEqual(fake.project_calls, [])
        self.assertEqual(calibration.particle_event_paths, ())
        self.assertIsNone(calibration.particle_event_count)
        self.assertIsNone(calibration.particle_charge_count)
        self.assertEqual(len(calibration.metadata_warnings), 1)
        self.assertIn(
            "come only from the FVB closed-shutter stack;",
            calibration.metadata_warnings[0],
        )
        self.assertIn("Particle events", calibration.metadata_warnings[0])

    def test_an_older_racer_keeps_its_behavior_without_a_new_warning(self):
        dark, reference = self.fvb_pair()
        calibration = self.load(
            _fake_racer_without_events(self.stores), dark, reference
        )
        self.assertEqual(calibration.metadata_warnings, ())

    def test_sources_need_a_racer_that_can_use_them(self):
        dark, reference = self.fvb_pair()
        stack = self.image_stack("image_dark")
        with self.assertRaisesRegex(ImportError, "update racer-raman"):
            self.load(
                _fake_racer_without_events(self.stores), dark, reference,
                particle_event_paths=[stack],
            )

    def test_image_calibration_ignores_particle_sources(self):
        closed = self.root / "image_closed.zarr"
        opened = self.root / "image_open.zarr"
        for path, role in ((closed, "closed_shutter"), (opened, "open_reference")):
            zarr.open_group(str(path), mode="w").attrs.update(
                _metadata(role, "image")
            )
            self.stores[path.resolve()] = {
                "read_mode": "image", "exposure_ms": 1000.0,
                "columns": COLUMNS, "rows": list(range(ROWS)),
            }
        fake = _fake_racer(self.stores)

        calibration = self.load(
            fake, closed, opened,
            particle_event_paths=[self.root / "not-there.zarr"],
        )

        self.assertEqual(calibration.read_mode, "image")
        self.assertEqual(calibration.particle_event_paths, ())
        self.assertIsNone(calibration.particle_event_count)
        self.assertEqual(fake.project_calls, [])
        self.assertEqual(fake.ImageCalibrator.fit_calls[-1][2].keys(), {
            "gain_e_per_adu", "saturation_adu",
        })

    def test_legacy_stack_without_metadata_loads_with_a_warning(self):
        dark, reference = self.fvb_pair()
        stack = self.image_stack(
            "legacy_dark", metadata={"exposure_ms": 20000.0, "read_mode": "image"},
        )
        calibration = self.load(
            _fake_racer(self.stores), dark, reference,
            particle_event_paths=[stack],
        )
        self.assertEqual(calibration.particle_event_count, 4)
        self.assertEqual(len(calibration.metadata_warnings), 1)
        self.assertIn(
            "legacy_dark.zarr cannot be verified", calibration.metadata_warnings[0]
        )

    def test_stack_without_a_stated_role_is_unverified(self):
        dark, reference = self.fvb_pair()
        metadata = _metadata("closed_shutter", "image")
        del metadata["racer_role"]
        stack = self.image_stack("unlabelled", metadata=metadata)
        calibration = self.load(
            _fake_racer(self.stores), dark, reference,
            particle_event_paths=[stack],
        )
        self.assertIn("unlabelled.zarr", calibration.metadata_warnings[0])

    def test_stack_saturation_is_used_and_must_agree_between_stacks(self):
        dark, reference = self.fvb_pair()
        low = _metadata("closed_shutter", "image")
        low["saturation_adu"] = 4095.0
        first = self.image_stack("first", metadata=low)
        fake = _fake_racer(self.stores)
        self.load(fake, dark, reference, particle_event_paths=[first])
        self.assertEqual(fake.project_calls[0][1], 4095.0)

        second = self.image_stack("second")
        with self.assertRaisesRegex(ValueError, "share one saturation_adu"):
            self.load(
                _fake_racer(self.stores), dark, reference,
                particle_event_paths=[first, second],
            )

    def test_stack_without_saturation_uses_the_fvb_value(self):
        dark = self.fvb_store("dark", "closed_shutter", saturation_adu=4095.0)
        reference = self.fvb_store(
            "reference", "open_reference", saturation_adu=4095.0
        )
        metadata = _metadata("closed_shutter", "image")
        del metadata["saturation_adu"]
        stack = self.image_stack("no_saturation", metadata=metadata)
        fake = _fake_racer(self.stores)
        self.load(fake, dark, reference, particle_event_paths=[stack])
        self.assertEqual(fake.project_calls[0][1], 4095.0)

    def test_signature_stored_as_text_is_compared_like_any_other(self):
        dark, reference = self.fvb_pair()
        matching = _metadata("closed_shutter", "image")
        matching["racer_detector_signature"] = json.dumps(_signature("image"))
        calibration = self.load(
            _fake_racer(self.stores), dark, reference,
            particle_event_paths=[self.image_stack("as_text", metadata=matching)],
        )
        self.assertEqual(calibration.metadata_warnings, ())

        differing = _metadata("closed_shutter", "image")
        differing["racer_detector_signature"] = json.dumps(
            _signature("image", preamp_gain=4.0)
        )
        with self.assertRaisesRegex(ValueError, "preamp_gain$"):
            self.load(
                _fake_racer(self.stores), dark, reference,
                particle_event_paths=[
                    self.image_stack("as_other_text", metadata=differing)
                ],
            )

    def test_unsuitable_stacks_are_rejected(self):
        dark, reference = self.fvb_pair()
        wrong_role = _metadata("open_reference", "image")
        wrong_units = _metadata("closed_shutter", "image")
        wrong_units["units"] = "electrons"
        wrong_gain = _metadata("closed_shutter", "image")
        wrong_gain["gain_e_per_adu"] = 1.4
        bad_gain = _metadata("closed_shutter", "image")
        bad_gain["gain_e_per_adu"] = "high"
        bad_signature = _metadata("closed_shutter", "image")
        bad_signature["racer_detector_signature"] = "{not json"
        fvb_mode = _metadata("closed_shutter", "image")
        fvb_mode["read_mode"] = "fvb"
        plain = self.root / "plain_folder"
        plain.mkdir()
        negative_saturation = _metadata("closed_shutter", "image")
        negative_saturation["saturation_adu"] = -1.0
        infinite_gain = _metadata("closed_shutter", "image")
        infinite_gain["gain_e_per_adu"] = float("inf")
        listed_signature = _metadata("closed_shutter", "image")
        listed_signature["racer_detector_signature"] = [1, 2]
        renamed = _metadata("closed_shutter", "image")
        renamed["data_variable"] = "frames"
        spectra = self.root / "spectra.zarr"
        zarr.open_group(str(spectra), mode="w").create_dataset(
            "signal", data=np.zeros((4, len(COLUMNS)), dtype=np.int32)
        )
        cases = {
            "fvb-shaped": (
                self.fvb_store("another_fvb_dark", "closed_shutter"),
                "not an image-mode detector stack",
            ),
            "wrong dimensions": (
                self.image_stack(
                    "wrong_dimensions",
                    dimensions=("repeat", "detector_x", "detector_y"),
                ),
                "not an image-mode detector stack",
            ),
            "fvb read mode": (
                self.image_stack("fvb_mode", metadata=fvb_mode),
                "not an image-mode detector stack",
            ),
            "column count": (
                self.image_stack("wide", shape=(ROWS, len(COLUMNS) + 1)),
                "same detector columns",
            ),
            "shifted columns": (
                self.image_stack("shifted", detector_x=np.arange(5) + 10),
                "same detector columns",
            ),
            "role": (
                self.image_stack("lit", metadata=wrong_role),
                "need closed_shutter frames",
            ),
            "units": (
                self.image_stack("electrons", metadata=wrong_units),
                "units must be 'ADU'",
            ),
            "gain": (
                self.image_stack("other_gain", metadata=wrong_gain),
                "different gain_e_per_adu",
            ),
            "unreadable gain": (
                self.image_stack("bad_gain", metadata=bad_gain),
                "'gain_e_per_adu' must be numeric",
            ),
            "unreadable signature": (
                self.image_stack("bad_signature", metadata=bad_signature),
                "not valid JSON",
            ),
            "preamp gain": (
                self.image_stack("preamp", preamp_gain=4.0),
                "different detector settings.*preamp_gain$",
            ),
            "camera": (
                self.image_stack("camera", camera_serial="OTHER-2"),
                "different detector settings.*camera_serial$",
            ),
            "readout rate": (
                self.image_stack(
                    "readout",
                    horizontal_shift_speed_index=0,
                    horizontal_shift_speed=3.0,
                ),
                "horizontal_shift_speed_index, horizontal_shift_speed$",
            ),
            "binned rows": (
                self.image_stack("cropped", detector_y_stop_exclusive=ROWS - 1),
                "different detector settings.*detector_y_stop_exclusive$",
            ),
            "not a store": (plain, "could not read image-mode dark frames"),
            "two-dimensional data": (spectra, "not an image-mode detector stack"),
            "no data variable": (
                self.image_stack("renamed", metadata=renamed),
                "not an image-mode detector stack",
            ),
            "negative saturation": (
                self.image_stack("negative", metadata=negative_saturation),
                "'saturation_adu' must be finite and positive",
            ),
            "infinite gain": (
                self.image_stack("infinite", metadata=infinite_gain),
                "'gain_e_per_adu' must be finite and positive",
            ),
            "signature is a list": (
                self.image_stack("listed", metadata=listed_signature),
                "must be an object",
            ),
            "not numbers": (
                self.image_stack("flags", dtype=bool),
                "not an image-mode detector stack",
            ),
        }
        for label, (path, message) in cases.items():
            with self.subTest(label):
                fake = _fake_racer(self.stores)
                with self.assertRaisesRegex(ValueError, message):
                    self.load(
                        fake, dark, reference, particle_event_paths=[path]
                    )
                self.assertEqual(fake.SpectrumCalibrator.fit_calls, [])

    def test_every_setting_that_fixes_the_charge_scale_is_compared(self):
        dark, reference = self.fvb_pair()
        compared = {
            "collector_type": "tests.OtherCollector",
            "camera_serial": "OTHER-2",
            "detector_x_start": 1,
            "detector_x_stop_exclusive": len(COLUMNS) + 1,
            "detector_x_bin": 2,
            "detector_y_start": 1,
            "detector_y_stop_exclusive": ROWS + 1,
            "ad_channel_index": 1,
            "bit_depth": 14,
            "preamp_gain_index": 1,
            "preamp_gain": 2.0,
            "horizontal_shift_speed_index": 1,
            "horizontal_shift_speed": 1.0,
            "output_amplifier_index": 1,
            "em_gain_mode": 1,
        }
        for index, (key, value) in enumerate(compared.items()):
            with self.subTest(key):
                stack = self.image_stack(f"differs_{index}", **{key: value})
                fake = _fake_racer(self.stores)
                with self.assertRaisesRegex(
                    ValueError, f"different detector settings.*: {key}$"
                ):
                    self.load(
                        fake, dark, reference, particle_event_paths=[stack]
                    )
                self.assertEqual(fake.project_calls, [])
        # read_mode and detector_shape already differ between FVB and image.
        free = {
            "schema_version": 3,
            "detector_y_bin": 1,
            "requested_exposure_ms": 20000.0,
            "actual_exposure_ms": 20000.0,
            "gain_source": "measured",
            "vertical_shift_speed": 9.0,
            "number_accumulations": 2,
            "baseline_clamp": 1,
        }
        for index, (key, value) in enumerate(free.items()):
            with self.subTest(key):
                stack = self.image_stack(f"free_{index}", **{key: value})
                calibration = self.load(
                    _fake_racer(self.stores), dark, reference,
                    particle_event_paths=[stack],
                )
                self.assertEqual(calibration.metadata_warnings, ())

    def test_a_stack_is_verified_only_with_a_role_and_two_signatures(self):
        dark, reference = self.fvb_pair()
        unsigned = _metadata("closed_shutter", "image")
        del unsigned["racer_detector_signature"]
        stack = self.image_stack("unsigned", metadata=unsigned)
        calibration = self.load(
            _fake_racer(self.stores), dark, reference,
            particle_event_paths=[stack],
        )
        self.assertIn("unsigned.zarr cannot be verified", calibration.metadata_warnings[0])

        # A signed stack cannot be verified against an unsigned FVB pair.
        signed = self.image_stack("signed")
        legacy = {}
        for name, role in (("old_dark", "closed_shutter"), ("old_reference", "open_reference")):
            path = self.fvb_store(name, role)
            attributes = zarr.open_group(str(path), mode="a").attrs
            del attributes["racer_detector_signature"]
            legacy[role] = path
        calibration = self.load(
            _fake_racer(self.stores), legacy["closed_shutter"],
            legacy["open_reference"], particle_event_paths=[signed],
        )
        self.assertTrue(
            any("signed.zarr cannot be verified" in text
                for text in calibration.metadata_warnings)
        )

    def test_exposure_and_unknown_settings_do_not_reject_a_stack(self):
        dark = self.fvb_store(
            "dark", "closed_shutter", detector_y_stop_exclusive=None,
        )
        reference = self.fvb_store(
            "reference", "open_reference", detector_y_stop_exclusive=None,
        )
        stack = self.image_stack(
            "long_exposure",
            requested_exposure_ms=20000.0,
            actual_exposure_ms=20000.0,
            detector_y_stop_exclusive=ROWS + 5,
            bit_depth=None,
        )
        calibration = self.load(
            _fake_racer(self.stores), dark, reference,
            particle_event_paths=[stack],
        )
        self.assertEqual(calibration.particle_event_count, 4)
        self.assertEqual(calibration.metadata_warnings, ())

    def test_unusable_sources_are_rejected(self):
        dark, reference = self.fvb_pair()
        stack = self.image_stack("image_dark")
        not_events = self.root / "array.npz"
        np.savez(not_events, something_else=np.arange(3))
        plain_array = self.root / "array.npy"
        np.save(plain_array, np.arange(3))
        garbage = self.root / "garbage.npz"
        garbage.write_bytes(b"PK\x03\x04 not a real archive")
        negative = self.event_file("negative", charges=(5.0, -1.0), widths=(2,))
        short = self.event_file("short", charges=(5.0, 1.0), widths=(3,))
        cases = (
            ([self.root / "missing.zarr"], FileNotFoundError, "particle events must be"),
            ([stack, stack], ValueError, "must not list a source twice"),
            ([not_events], ValueError, "lacks column_charges_adu and event_widths"),
            ([plain_array], ValueError, "not an .npz archive"),
            ([garbage], ValueError, "could not read saved particle events"),
            ([negative], ValueError, "charges must be positive"),
            ([short], ValueError, "widths must account for every charge"),
            ([3], TypeError, "must contain paths"),
            (4, TypeError, "a path or a sequence of paths"),
            ([""], TypeError, "must contain paths"),
        )
        for sources, error, message in cases:
            with self.subTest(sources=sources):
                fake = _fake_racer(self.stores)
                with self.assertRaisesRegex(error, message):
                    self.load(
                        fake, dark, reference, particle_event_paths=sources
                    )
                self.assertEqual(fake.SpectrumCalibrator.fit_calls, [])

    def test_a_saved_file_cannot_run_code_when_it_is_read(self):
        dark, reference = self.fvb_pair()
        hostile = self.root / "hostile.npz"
        np.savez(
            hostile,
            column_charges_adu=np.array([_RunsOnLoad()], dtype=object),
            event_widths=np.array([1]),
        )
        _RunsOnLoad.ran = False
        with self.assertRaisesRegex(ValueError, "could not read saved particle events"):
            self.load(
                _fake_racer(self.stores), dark, reference,
                particle_event_paths=[hostile],
            )
        self.assertFalse(_RunsOnLoad.ran)

    def test_stack_with_no_events_fails_the_load(self):
        dark, reference = self.fvb_pair()
        stack = self.image_stack("one_frame", frames=1)
        with self.assertRaisesRegex(
            ValueError, "did not yield particle events: no usable particle events"
        ):
            self.load(
                _fake_racer(self.stores), dark, reference,
                particle_event_paths=[stack],
            )

    def test_advanced_settings_route_also_receives_the_events(self):
        dark, reference = self.fvb_pair()
        stack = self.image_stack("image_dark")
        fake = _fake_racer(self.stores)
        dark_calls = []

        def calibrate_spectrum_dark(
            frames, *, exposure_ms, saturation_adu=65535.0,
            temporal_iterations=2, particle_events=None, event_rate=None,
        ):
            dark_calls.append({
                "exposure_ms": exposure_ms,
                "temporal_iterations": temporal_iterations,
                "particle_events": particle_events,
            })
            return "dark"

        def calibrate_spectrum_reference(
            frames, dark_calibration, *, saturation_adu=65535.0,
            minimum_sigma_adu=0.5,
        ):
            return "reference"

        def calibrate_image(
            dark_frames, reference_frames, *, gain_e_per_adu=0.7,
            trace_half_width_rows=5,
        ):
            raise AssertionError("an FVB calibration must not fit an image")

        class LowLevelCalibrator:
            def __init__(self, *arguments):
                self.arguments = arguments

        fake.calibrate_spectrum_dark = calibrate_spectrum_dark
        fake.calibrate_spectrum_reference = calibrate_spectrum_reference
        fake.calibrate_image = calibrate_image
        fake.HybridSpectrumConfig = lambda: "config"
        fake.SpectrumCalibrator = LowLevelCalibrator

        calibration = self.load(
            fake, dark, reference,
            particle_event_paths=[stack],
            calibration_options={"spectrum_dark": {"temporal_iterations": 3}},
        )

        self.assertEqual(len(dark_calls), 1)
        self.assertEqual(dark_calls[0]["temporal_iterations"], 3)
        self.assertIsInstance(dark_calls[0]["particle_events"], fake.ProjectedEvents)
        self.assertEqual(dark_calls[0]["particle_events"].n_events, 4)
        self.assertEqual(calibration.particle_event_count, 4)
        self.assertEqual(
            calibration.calibration_options,
            {"spectrum_dark": {"temporal_iterations": 3}},
        )
        # The optional event inputs are not numbers, so they are not settings.
        names = {spec.name for spec in calibration_parameter_specs(fake)["spectrum_dark"]}
        self.assertEqual(names, {"temporal_iterations"})


class RacerCalibrationRecordTests(unittest.TestCase):
    def record(self, **changes):
        values = dict(
            read_mode="fvb",
            exposure_ms=1000.0,
            detector_shape=(3,),
            detector_columns=(0, 1, 2),
            detector_rows=None,
            gain_e_per_adu=0.7,
            saturation_adu=65535.0,
            detector_signature=None,
            metadata_warnings=(),
            closed_shutter_path=Path("dark.zarr"),
            open_reference_path=Path("reference.zarr"),
            _calibrator=object(),
        )
        values.update(changes)
        return RacerCalibration(**values)

    def test_sources_and_counts_are_kept_together(self):
        record = self.record(
            particle_event_paths=[Path("image_dark.zarr")],
            particle_event_count=12,
            particle_charge_count=40,
        )
        self.assertEqual(
            record.particle_event_paths, (Path("image_dark.zarr").resolve(),)
        )
        self.assertEqual(self.record().particle_event_paths, ())

    def test_incoherent_particle_records_are_rejected(self):
        source = [Path("image_dark.zarr")]
        cases = (
            dict(particle_event_paths=source),
            dict(particle_event_paths=source, particle_event_count=12),
            dict(
                particle_event_paths=source,
                particle_event_count=0,
                particle_charge_count=0,
            ),
            dict(
                particle_event_paths=source,
                particle_event_count=12,
                particle_charge_count=11,
            ),
            dict(
                particle_event_paths=source,
                particle_event_count=True,
                particle_charge_count=40,
            ),
            dict(particle_event_count=12, particle_charge_count=40),
            dict(
                read_mode="image",
                detector_shape=(2, 3),
                detector_rows=(0, 1),
                particle_event_paths=source,
                particle_event_count=12,
                particle_charge_count=40,
            ),
        )
        for changes in cases:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    self.record(**changes)


class ParticleEventPreferenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "racer-calibration-files.json"

    def test_sources_roundtrip_in_order_as_absolute_paths(self):
        dark = self.root / "dark.zarr"
        sources = [self.root / "image dark 20s.zarr", Path("relative_events.npz")]
        racer_preferences.save_calibration_paths(
            dark, None, self.path, particle_events=sources
        )
        self.assertEqual(racer_preferences.load_calibration_paths(self.path), {
            "closed_shutter": str(dark.resolve()),
            "open_reference": None,
            "particle_events": [str(source.resolve()) for source in sources],
        })

    def test_no_sources_writes_the_document_as_it_was_before(self):
        dark = self.root / "dark.zarr"
        racer_preferences.save_calibration_paths(dark, None, self.path)
        before = self.path.read_bytes()
        for sources in (None, [], ()):
            with self.subTest(sources=sources):
                racer_preferences.save_calibration_paths(
                    dark, None, self.path, particle_events=sources
                )
                self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(
            set(json.loads(before)), {"closed_shutter", "open_reference"}
        )

    def test_saving_without_sources_forgets_remembered_ones(self):
        dark = self.root / "dark.zarr"
        racer_preferences.save_calibration_paths(
            dark, None, self.path, particle_events=[self.root / "image.zarr"]
        )
        racer_preferences.save_calibration_paths(dark, None, self.path)
        self.assertNotIn(
            "particle_events", racer_preferences.load_calibration_paths(self.path)
        )

    def test_documents_from_before_the_option_still_load(self):
        dark = str((self.root / "dark.zarr").resolve())
        for contents, expected in (
            ({"closed_shutter": dark, "open_reference": None},
             {"closed_shutter": dark, "open_reference": None}),
            ({"closed_shutter": dark, "open_reference": None,
              "particle_events": None},
             {"closed_shutter": dark, "open_reference": None}),
        ):
            with self.subTest(contents=contents):
                self.path.write_text(json.dumps(contents), encoding="utf-8")
                self.assertEqual(
                    racer_preferences.load_calibration_paths(self.path), expected
                )

    def test_malformed_sources_are_rejected_without_rewriting_the_document(self):
        absolute = json.dumps(str((self.root / "image.zarr").resolve()))
        for sources in (
            "[]", '"image.zarr"', absolute, '["relative.zarr"]', "[3]", "[null]",
            '[""]', "{}", "true", f"[{absolute}, {absolute}]",
        ):
            contents = (
                '{"closed_shutter": null, "open_reference": null, '
                f'"particle_events": {sources}}}'
            )
            with self.subTest(sources=sources):
                self.path.write_text(contents, encoding="utf-8")
                with self.assertRaises(ValueError):
                    racer_preferences.load_calibration_paths(self.path)
                self.assertEqual(self.path.read_text(encoding="utf-8"), contents)

    def test_invalid_sources_do_not_replace_the_previous_selection(self):
        dark = self.root / "dark.zarr"
        racer_preferences.save_calibration_paths(
            dark, None, self.path, particle_events=[self.root / "image.zarr"]
        )
        original = self.path.read_bytes()
        repeated = self.root / "again.zarr"
        for sources in (
            "image.zarr", "dark", Path("image.zarr"), 3, [3], [""], ["bad\0path"],
            [None], {"a": 1}, [repeated, repeated],
        ):
            with self.subTest(sources=sources):
                with self.assertRaises(ValueError):
                    racer_preferences.save_calibration_paths(
                        dark, None, self.path, particle_events=sources
                    )
                self.assertEqual(self.path.read_bytes(), original)

    def test_remembering_sources_never_opens_them(self):
        source = self.root / "offline.zarr"
        self.path = self.root / "preferences" / "files.json"
        with patch.object(
            Path, "is_dir", side_effect=AssertionError("must not check a source")
        ), patch.object(
            Path, "is_file", side_effect=AssertionError("must not check a source")
        ), patch(
            "napari_raman_widget.cosmic_ray_removal._import_racer",
            side_effect=AssertionError("must not import RACER"),
        ):
            racer_preferences.save_calibration_paths(
                None, None, self.path, particle_events=[source]
            )
            restored = racer_preferences.load_calibration_paths(self.path)
        self.assertEqual(restored["particle_events"], [str(source.resolve())])


class ParticleEventUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        for attribute, return_value in (
            ("load_calibration_options", {}),
            ("save_calibration_options", None),
            ("load_calibration_paths", {}),
            ("save_calibration_paths", None),
        ):
            patcher = patch.object(racer_ui, attribute, return_value=return_value)
            setattr(self, attribute, patcher.start())
            self.addCleanup(patcher.stop)
        self.closed = str(Path("remembered-dark.zarr").resolve())
        self.opened = str(Path("remembered-reference.zarr").resolve())
        self.first = str(Path("image-dark-10s.zarr").resolve())
        self.second = str(Path("long/image-dark-20s.zarr").resolve())

    def owner(self, *, sources=None):
        remembered = {"closed_shutter": self.closed, "open_reference": self.opened}
        if sources is not None:
            remembered["particle_events"] = list(sources)
        self.load_calibration_paths.return_value = remembered
        owner = _Owner()
        self.addCleanup(owner.close)
        return owner

    def test_field_starts_empty_and_explains_itself(self):
        owner = self.owner()
        self.assertEqual(owner.racer_particle_events_path.text(), "")
        self.assertIn("optional", owner.racer_particle_events_path.placeholderText())
        self.assertIn("FVB / RACER-1D only", owner.racer_particle_events_path.toolTip())
        self.assertIn("Particle events: None", owner.load_racer_calibration_btn.toolTip())
        self.assertIn(
            "published method", owner.load_racer_calibration_btn.toolTip()
        )
        self.assertEqual(
            [action.text() for action in owner.add_particle_events_racer_btn.menu().actions()],
            [
                "Add image-mode dark stack (Zarr)\N{HORIZONTAL ELLIPSIS}",
                "Add saved particle events (.npz)\N{HORIZONTAL ELLIPSIS}",
            ],
        )

    def test_startup_restores_sources_without_fitting_or_saving(self):
        with patch.object(racer_ui, "load_racer_calibration") as fit, patch.object(
            racer_ui.QFileDialog, "getExistingDirectory"
        ) as choose:
            owner = self.owner(sources=[self.first, self.second])
        self.assertEqual(
            owner.racer_particle_events_path.text(), f"{self.first}; {self.second}"
        )
        self.assertIsNone(owner.racer_calibration)
        self.assertIn(self.second, owner.load_racer_calibration_btn.toolTip())
        fit.assert_not_called()
        choose.assert_not_called()
        self.save_calibration_paths.assert_not_called()

    def test_manual_load_passes_the_sources_in_order(self):
        owner = self.owner(sources=[self.first, self.second])
        calibration = _Calibration()
        with patch.object(
            racer_ui, "load_racer_calibration", return_value=calibration
        ) as fit, patch.object(racer_ui.QFileDialog, "getExistingDirectory") as choose:
            owner.load_racer_calibration_btn.click()
        fit.assert_called_once_with(
            Path(self.closed), Path(self.opened),
            particle_event_paths=(Path(self.first), Path(self.second)),
        )
        choose.assert_not_called()
        self.save_calibration_paths.assert_called_with(
            self.closed, self.opened, particle_events=[self.first, self.second]
        )
        self.assertIs(owner.racer_calibration, calibration)

    def test_status_announces_the_slow_read_before_it_starts(self):
        seen = []

        def load(owner):
            def fit(*arguments, **keywords):
                seen.append(owner.status.text())
                return _Calibration()

            with patch.object(racer_ui, "load_racer_calibration", side_effect=fit):
                owner.load_racer_calibration_btn.click()

        owner = self.owner(sources=[self.first])
        load(owner)
        self.assertEqual(len(seen), 1)
        self.assertIn("particle events are read first", seen[0])
        self.assertIn("RACER calibration loaded", owner.status.text())

        # Without sources the load is quick and nothing is announced first.
        seen.clear()
        load(self.owner())
        self.assertEqual(seen, ["Status: unchanged"])

    def test_sources_combine_with_advanced_settings(self):
        owner = self.owner(sources=[self.first])
        owner.racer_calibration_options = {"spectrum_dark": {"temporal_iterations": 3}}
        with patch.object(
            racer_ui, "load_racer_calibration", return_value=_Calibration()
        ) as fit:
            owner.load_racer_calibration_btn.click()
        fit.assert_called_once_with(
            Path(self.closed), Path(self.opened),
            calibration_options={"spectrum_dark": {"temporal_iterations": 3}},
            particle_event_paths=(Path(self.first),),
        )

    def test_adding_stacks_and_files_appends_and_remembers_without_fitting(self):
        owner = self.owner()
        active = _Calibration()
        owner.racer_calibration = active
        saved = str(Path("saved-events.npz").resolve())
        with patch.object(racer_ui, "load_racer_calibration") as fit, patch.object(
            racer_ui.QFileDialog, "getExistingDirectory",
            side_effect=[self.first, self.second, self.first],
        ) as choose_stack, patch.object(
            racer_ui.QFileDialog, "getOpenFileName",
            return_value=(saved, "Particle events (*.npz)"),
        ) as choose_file:
            owner.add_particle_stack_racer_action.trigger()
            self.save_calibration_paths.assert_called_with(
                self.closed, self.opened, particle_events=[self.first]
            )
            owner.add_particle_stack_racer_action.trigger()
            owner.add_particle_file_racer_action.trigger()
            # Choosing a stack that is already listed does not list it twice.
            owner.add_particle_stack_racer_action.trigger()
        self.assertEqual(choose_stack.call_count, 3)
        choose_file.assert_called_once()
        self.assertEqual(choose_file.call_args.args[3], "Particle events (*.npz)")
        # Later choosers open beside the source added last.
        self.assertEqual(
            choose_stack.call_args_list[0].args[2], self.closed
        )
        self.assertEqual(
            choose_stack.call_args_list[1].args[2], str(Path(self.first).parent)
        )
        self.assertEqual(
            choose_file.call_args.args[2], str(Path(self.second).parent)
        )
        self.assertEqual(
            owner.racer_particle_events_path.text(),
            f"{self.first}; {self.second}; {saved}",
        )
        self.save_calibration_paths.assert_called_with(
            self.closed, self.opened,
            particle_events=[self.first, self.second, saved],
        )
        self.assertIs(owner.racer_calibration, active)
        fit.assert_not_called()

    def test_cancelling_a_chooser_changes_nothing(self):
        owner = self.owner(sources=[self.first])
        with patch.object(
            racer_ui.QFileDialog, "getExistingDirectory", return_value=""
        ), patch.object(
            racer_ui.QFileDialog, "getOpenFileName", return_value=("", "")
        ):
            owner.add_particle_stack_racer_action.trigger()
            owner.add_particle_file_racer_action.trigger()
        self.assertEqual(owner.racer_particle_events_path.text(), self.first)
        self.save_calibration_paths.assert_not_called()

    def test_typed_lists_are_tidied_and_clearing_forgets_them(self):
        owner = self.owner()
        owner.racer_particle_events_path.setText(
            f"  {self.first} ;; {self.second};{self.first} ; "
        )
        owner.racer_particle_events_path.editingFinished.emit()
        self.save_calibration_paths.assert_called_with(
            self.closed, self.opened, particle_events=[self.first, self.second]
        )
        owner.racer_particle_events_path.clear()
        owner.racer_particle_events_path.editingFinished.emit()
        self.save_calibration_paths.assert_called_with(self.closed, self.opened)
        with patch.object(
            racer_ui, "load_racer_calibration", return_value=_Calibration()
        ) as fit:
            owner.load_racer_calibration_btn.click()
        fit.assert_called_once_with(Path(self.closed), Path(self.opened))

    def test_loaded_calibration_reports_where_its_charges_came_from(self):
        owner = self.owner(sources=[self.first])
        calibration = _Calibration()
        calibration.particle_event_paths = (Path(self.first),)
        calibration.particle_event_count = 268
        calibration.particle_charge_count = 941
        with patch.object(
            racer_ui, "load_racer_calibration", return_value=calibration
        ):
            owner.load_racer_calibration_btn.click()
        self.assertIn(
            "(fvb, 100 ms, particle charges from 268 image-mode events)",
            owner.status.text(),
        )
        tooltip = owner.load_racer_calibration_btn.toolTip()
        self.assertIn(
            "Particle charges: 941 column charges from 268 image-mode events "
            f"in {Path(self.first)}\n",
            tooltip,
        )

        without = _Calibration()
        tooltip = racer_ui._loaded_tooltip(without)
        self.assertIn(
            "Particle charges: from the events in the FVB closed-shutter stack only.",
            tooltip,
        )
        self.assertNotIn(
            "Particle charges", racer_ui._loaded_tooltip(_Calibration(read_mode="image"))
        )

    def test_failed_load_with_sources_keeps_the_previous_calibration(self):
        owner = self.owner(sources=[self.first])
        previous = _Calibration()
        owner.racer_calibration = previous
        with patch.object(
            racer_ui, "load_racer_calibration",
            side_effect=ValueError("image-dark-10s.zarr does not use the same detector columns"),
        ):
            owner.load_racer_calibration_btn.click()
        self.assertIs(owner.racer_calibration, previous)
        self.assertIn("same detector columns", owner.status.text())
        self.assertEqual(owner.racer_particle_events_path.text(), self.first)

    def test_sources_survive_reopening_the_widget(self):
        with tempfile.TemporaryDirectory() as directory:
            files_path = Path(directory) / "files.json"
            self.load_calibration_paths.side_effect = (
                lambda: racer_preferences.load_calibration_paths(files_path)
            )
            self.save_calibration_paths.side_effect = (
                lambda closed, opened, **keywords: (
                    racer_preferences.save_calibration_paths(
                        closed, opened, files_path, **keywords
                    )
                )
            )
            owner = _Owner()
            self.addCleanup(owner.close)
            owner.racer_closed_shutter_path.setText(self.closed)
            with patch.object(
                racer_ui.QFileDialog, "getExistingDirectory", return_value=self.first
            ):
                owner.add_particle_stack_racer_action.trigger()
            self.assertIn("remembered", owner.status.text())
            reopened = _Owner()
            self.addCleanup(reopened.close)
            self.assertEqual(reopened.racer_particle_events_path.text(), self.first)
            self.assertEqual(reopened.racer_closed_shutter_path.text(), self.closed)
            self.assertIsNone(reopened.racer_calibration)


RACER_HAS_PARTICLE_EVENTS = False
if importlib.util.find_spec("racer_raman") is not None:
    import racer_raman

    RACER_HAS_PARTICLE_EVENTS = hasattr(racer_raman, "project_image_events")


class _Collector:
    detector_rows = 16


@unittest.skipUnless(
    RACER_HAS_PARTICLE_EVENTS,
    "the installed racer-raman does not measure image-mode particle events",
)
class ParticleEventUpstreamTests(unittest.TestCase):
    """The same path against RACER's real reader, projector and calibrator."""

    FRAMES = 60
    COLUMNS = 48
    ROWS = 16
    EVENTS = 12

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(20261220)
        cls.fvb_dark = rng.normal(100.0, 2.0, (cls.FRAMES, cls.COLUMNS))
        for frame, column in zip(
            range(0, cls.FRAMES, 4), range(2, 2 + cls.FRAMES // 4), strict=True
        ):
            cls.fvb_dark[frame, column : column + 2] += 120.0
        x = np.linspace(-1.0, 1.0, cls.COLUMNS)
        cls.reference = (
            100.0
            + 500.0 * np.exp(-0.5 * (x / 0.25) ** 2)[None, :]
            + rng.normal(0.0, 2.0, (cls.FRAMES, cls.COLUMNS))
        )
        cls.image_dark = rng.normal(
            100.0, 2.0, (cls.FRAMES, cls.ROWS, cls.COLUMNS)
        )
        for event in range(cls.EVENTS):
            frame = 3 + 4 * event
            row = 2 + event % 10
            column = 3 + 3 * event
            cls.image_dark[frame, row : row + 2, column : column + 2] += (
                300.0 + 40.0 * event
            )
        cls.raw = np.array(cls.reference[0], copy=True)
        cls.raw[20:22] += 300.0

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        collector = _Collector()
        _bias, self.dark_store = save_dark_noise_artifacts(
            self.root / "dark.npy", self.fvb_dark,
            collector=collector, read_mode="fvb", exposure_ms=1000.0,
        )
        self.reference_store = save_collection_record(
            self.root / "reference.zarr",
            self.reference,
            {
                "read_mode": "fvb",
                "exposure_ms": 1000.0,
                "racer_role": "open_reference",
                "units": "ADU",
                "gain_e_per_adu": 0.7,
                "saturation_adu": 65535.0,
                "gain_source": "racer_default_assumption",
                "racer_detector_signature": racer_detector_signature(
                    collector, self.fvb_dark, "fvb", 1000.0
                ),
            },
        )
        _bias, self.image_store = save_dark_noise_artifacts(
            self.root / "image_dark.npy", self.image_dark,
            collector=collector, read_mode="image", exposure_ms=20000.0,
        )

    def load(self, **keywords):
        """Load quietly: nothing from RACER may reach the console."""

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            calibration = load_racer_calibration(
                self.dark_store, self.reference_store, **keywords
            )
        self.assertEqual([str(item.message) for item in caught], [])
        return calibration

    def direct(self, events):
        return racer_raman.SpectrumCalibrator.fit(
            self.fvb_dark, self.reference,
            exposure_ms=1000.0, saturation_adu=65535.0, particle_events=events,
        )

    def test_widget_stack_gives_the_calibration_racer_gives_directly(self):
        calibration = self.load(particle_event_paths=[self.image_store])

        events = racer_raman.project_image_events(self.image_dark)
        self.assertEqual(events.n_events, self.EVENTS)
        self.assertEqual(calibration.particle_event_count, self.EVENTS)
        self.assertEqual(calibration.particle_charge_count, 2 * self.EVENTS)
        self.assertFalse(
            any("cannot be verified" in text or "Particle events" in text
                for text in calibration.metadata_warnings)
        )
        fitted = calibration._calibrator._dark.particle_calibration
        np.testing.assert_array_equal(
            np.sort(fitted.charge_samples_adu), np.sort(events.column_charges_adu)
        )
        expected = self.direct(events)
        np.testing.assert_array_equal(
            calibration.correct(self.raw), expected.correct(self.raw)
        )
        stack = np.stack([self.raw, self.reference[1]])
        np.testing.assert_array_equal(
            calibration.correct(stack), expected.correct_many(stack)
        )

    def test_saved_events_give_the_same_calibration_as_the_stack(self):
        events = racer_raman.project_image_events(self.image_dark)
        saved = self.root / "events.npz"
        np.savez(
            saved,
            column_charges_adu=events.column_charges_adu,
            event_widths=events.event_widths,
        )
        from_file = self.load(particle_event_paths=[saved])
        from_stack = self.load(particle_event_paths=[self.image_store])

        self.assertEqual(from_file.particle_event_count, self.EVENTS)
        self.assertTrue(
            any("events.npz cannot be verified" in text
                for text in from_file.metadata_warnings)
        )
        np.testing.assert_array_equal(
            from_file.correct(self.raw), from_stack.correct(self.raw)
        )

    def test_without_sources_the_widget_reports_the_short_charge_list(self):
        calibration = self.load()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = racer_raman.SpectrumCalibrator.fit(
                self.fvb_dark, self.reference,
                exposure_ms=1000.0, saturation_adu=65535.0,
            )
        fitted = expected._dark.particle_calibration
        note = [
            text for text in calibration.metadata_warnings
            if "Particle events" in text
        ]
        self.assertEqual(len(note), 1)
        self.assertIn(
            f"({fitted.charge_samples_adu.size} charges from "
            f"{fitted.n_source_events} events)",
            note[0],
        )
        np.testing.assert_array_equal(
            calibration.correct(self.raw), expected.correct(self.raw)
        )

    def test_events_change_what_racer_knows_about_particles(self):
        without = self.load()
        with_events = self.load(particle_event_paths=[self.image_store])
        short = without._calibrator._dark.particle_calibration.charge_samples_adu
        full = with_events._calibrator._dark.particle_calibration.charge_samples_adu
        self.assertFalse(np.array_equal(np.sort(short), np.sort(full)))
        self.assertGreater(full.max(), short.max())

    def test_advanced_settings_route_matches_the_default_route(self):
        default = self.load(particle_event_paths=[self.image_store])
        tuned = self.load(
            particle_event_paths=[self.image_store],
            calibration_options={"spectrum_reference": {"minimum_sigma_adu": 0.25}},
        )
        self.assertEqual(
            tuned.calibration_options,
            {"spectrum_reference": {"minimum_sigma_adu": 0.25}},
        )
        np.testing.assert_array_equal(
            np.sort(tuned._calibrator._dark.particle_calibration.charge_samples_adu),
            np.sort(default._calibrator._dark.particle_calibration.charge_samples_adu),
        )
        self.assertEqual(tuned.particle_event_count, self.EVENTS)

    def test_mismatched_image_stack_is_rejected_before_any_fit(self):
        class OtherCollector:
            detector_rows = 16

        other = np.array(self.image_dark[:, :, :-1], copy=True)
        _bias, narrower = save_dark_noise_artifacts(
            self.root / "narrower.npy", other,
            collector=OtherCollector(), read_mode="image", exposure_ms=20000.0,
        )
        with self.assertRaisesRegex(ValueError, "same detector columns"):
            self.load(particle_event_paths=[narrower])

        _bias, other_camera = save_dark_noise_artifacts(
            self.root / "other_camera.npy", self.image_dark,
            collector=OtherCollector(), read_mode="image", exposure_ms=20000.0,
        )
        with self.assertRaisesRegex(ValueError, "collector_type"):
            self.load(particle_event_paths=[other_camera])

    def test_event_inputs_are_not_offered_as_numeric_settings(self):
        names = {
            spec.name
            for spec in calibration_parameter_specs(racer_raman)["spectrum_dark"]
        }
        self.assertFalse(names & {"particle_events", "event_rate"})
        self.assertIn("temporal_iterations", names)


if __name__ == "__main__":
    unittest.main()
