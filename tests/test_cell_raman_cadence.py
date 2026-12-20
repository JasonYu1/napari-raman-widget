"""Exercise the event path shared by the hardware and demo panels with in-memory devices."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from scipy.interpolate import interp1d
from useq import MDAEvent

from napari_raman_widget.live_cell_tracking import make_live_cell_engine_type
from test_autofocus_inheritance import _FocusBase, _installed_event_method
from test_live_cell_tracking import _Layer, _PointSource


class _RecordingBase(_FocusBase):
    """The installed engine operates these recorders instead of a microscope."""

    use_hardware_sequencing = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._rm_meta = {"channel": "BF", "z": [0]}
        self._rm_channel = "BF"
        self._rm_z = (0,)
        self._skip_imaging_for_same_pos = False
        self._autofocus_object = "laser"
        self._shutter_device = "laser"
        self._image_x = self._image_y = 100
        self._last_segments = {}
        self._batch = False
        self._scale = 1
        self._max_volt = 1.8
        self._default_rm_exp = 500
        self.cells = _PointSource(_Layer([[0, p, 0, 0, 15, 25] for p in (0, 1)]))
        self.aiming_sources.append(self.cells)
        self.try_setShutter = Mock()
        self.active_channel = "BF"
        self.exposure_ms = 10
        self.snapped_channels = []
        self.snapped_exposures = []
        self.try_set_config = Mock(side_effect=self._select_channel)
        self._mmc.getCurrentConfig = lambda group: self.active_channel
        self._mmc.setExposure = self._set_camera_exposure
        self._mmc.getExposure = lambda: self.exposure_ms
        self._transformer = SimpleNamespace(BF_to_volts=lambda xy, **kw: xy)
        self._spectra_collector = Mock()
        self._spectra_collector.collect_spectra_pts.side_effect = (
            lambda volts, exposure: np.ones((len(volts), 8))
        )
        self.raman_events = SimpleNamespace(ramanSpectraReady=Mock())

    @property
    def aiming_sources(self):
        return self._sources

    @aiming_sources.setter
    def aiming_sources(self, sources):
        self._sources = sources

    def update_aim(self, pos, event, img, use_same_img=False):
        self.aim_updates.append((event.index["t"], pos))
        labels = np.zeros((100, 100), dtype=np.uint16)
        labels[10:20, 20:45] = 1
        self._last_segments[pos] = labels
        layer = self.cells._points
        layer.data[layer.data[:, 1] == pos, -1] += 2

    def get_frame_metadata(self, event):
        return {}

    def _select_channel(self, group, config):
        self.active_channel = config

    def _set_camera_exposure(self, exposure):
        self.exposure_ms = exposure

    def try_setExp(self, exposure):
        self._mmc.setExposure(exposure)

    def try_snap_and_get_image(self):
        self.snapped_channels.append(self.active_channel)
        self.snapped_exposures.append(self.exposure_ms)
        return super().try_snap_and_get_image()


class CellRamanCadenceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        _RecordingBase.setup_event = _installed_event_method()
        _RecordingBase.exec_event = _installed_event_method("exec_event", ImagePayload=SimpleNamespace)
        _RecordingBase.record_raman = _installed_event_method("record_raman", logger=Mock())
        cls.engine_type = make_live_cell_engine_type(_RecordingBase)

    def event(self, t, p=0, z=0, channel="BF"):
        return MDAEvent(index={"t": t, "p": p, "c": 0, "z": z},
                        channel={"config": channel, "group": "Channel"},
                        exposure=10, z_pos=50 + 4*z)

    def test_sparse_schedules_keep_individual_visits_in_the_runner(self):
        # Use the real iterator without opening the microscope's shared log file.
        with patch.dict("os.environ", {"PYTEST_RUNNING": "1"}):
            from pymmcore_plus.mda import MDAEngine

        events = [self.event(t, z=z) for t in range(4) for z in (0, 1)]
        for tracking, raman in ((1, 3), (2, 1), (2, 3)):
            with self.subTest(tracking=tracking, raman=raman):
                engine = self.engine_type(refocus_every=tracking, raman_interval_timepoints=raman)
                self.assertEqual(list(MDAEngine.event_iterator(engine, events)), events)
        self.assertTrue(self.engine_type().use_hardware_sequencing)

    def test_independent_cadences_across_positions_planes_and_last_aim(self):
        engine = self.engine_type(autofocus_p=(0, 1), segment_and_track=True,
                                  refocus_every=2, raman_interval_timepoints=3)
        for t in range(7):
            for p in (0, 1):
                for z in (0, 1):
                    with self.subTest(t=t, p=p, z=z):
                        event = self.event(t, p, z)
                        engine.try_setShutter.reset_mock()
                        engine.try_set_config.reset_mock()
                        engine._spectra_collector.reset_mock()
                        engine.raman_events.ramanSpectraReady.reset_mock()
                        engine.setup_event(event)
                        frames = list(engine.exec_event(event))
                        self.assertEqual(len(frames), 1)
                        self.assertEqual(frames[0].event, event)
                        due = t % 3 == 0 and z == 0
                        self.assertEqual(engine.try_setShutter.called, due)
                        self.assertEqual(
                            any(call.args == ("Channel", "RM") for call in engine.try_set_config.call_args_list),
                            due,
                        )
                        # Includes the upstream target-priming exposure as well as spectroscopy.
                        self.assertEqual(engine._spectra_collector.collect_spectra_pts.call_count,
                                         2 if due else 0)
                        signal = engine.raman_events.ramanSpectraReady.emit
                        self.assertEqual(signal.call_count, int(due))
                        if due:
                            points = signal.call_args.args[2]
                            expected_col = 25 + 2 * (t // 2 + 1)
                            np.testing.assert_allclose(points, [[.15, expected_col / 100]])
        expected = [(t, p) for t in (0, 2, 4, 6) for p in (0, 1)]
        self.assertEqual(engine.aim_updates, expected)
        self.assertEqual([(t, p) for t, p, _ in engine.autofocus_calls], expected)

    def test_default_collects_each_time_and_nonpositive_or_fractional_intervals_fail(self):
        engine = self.engine_type(autofocus=False, segment_and_track=False)
        for t in range(3):
            event = self.event(t)
            engine.setup_event(event)
            self.assertEqual(len(list(engine.exec_event(event))), 1)
        self.assertEqual(engine.raman_events.ramanSpectraReady.emit.call_count, 3)
        for value in (0, -1, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.engine_type(raman_interval_timepoints=value)

    def test_explicit_rm_channel_on_off_time_does_not_illuminate_or_emit_an_rm_image(self):
        engine = self.engine_type(autofocus=False, segment_and_track=False, raman_interval_timepoints=2)
        engine._rm_channel = "RM"
        event = self.event(1, channel="RM")
        engine.setup_event(event)
        self.assertEqual(list(engine.exec_event(event)), [])
        self.assertNotIn(("Channel", "RM"), [call.args for call in engine.try_set_config.call_args_list])
        engine.try_setShutter.assert_not_called()
        engine._spectra_collector.collect_spectra_pts.assert_not_called()
        engine.raman_events.ramanSpectraReady.emit.assert_not_called()

    def test_on_cell_autofocus_is_held_on_skipped_raman_frames_but_tracking_still_runs(self):
        for object_name, focus_point, expect_focus in (
            ("laser", [.15, .27], False),  # the cell's exact last aim
            ("glass", [.16, .24], False),  # inside the same segmented cell
            ("laser", [.50, .50], True),   # background
            ("laser", [float("nan"), .50], False),
            ("laser", [1.0, .50], False),
            ("software", [.15, .27], True),
        ):
            with self.subTest(object=object_name, focus_point=focus_point):
                engine = self.engine_type(autofocus_p=(0,), segment_and_track=True,
                                          raman_interval_timepoints=2)
                engine._autofocus_object = object_name
                engine.setup_event(self.event(0))
                engine._segment_channel = "RM"
                focus_source = engine.aiming_sources[0]
                focus_source.get_mda_points = Mock(return_value=np.array([focus_point]))
                engine.try_set_config.reset_mock()
                engine.autofocus_calls.clear()
                skipped = self.event(1)
                engine.setup_event(skipped)
                self.assertEqual(len(list(engine.exec_event(skipped))), 1)
                self.assertEqual(bool(engine.autofocus_calls), expect_focus)
                self.assertEqual(engine.aim_updates, [(0, 0), (1, 0)])
                self.assertNotIn(("Channel", "RM"),
                                 [call.args for call in engine.try_set_config.call_args_list])
                engine._spectra_collector.collect_spectra_pts.assert_not_called()

    def test_brightfield_after_laser_autofocus_on_a_skipped_plane_and_time(self):
        def focus_using_rm(engine, last_z, point, t, p):
            engine.try_set_config("Channel", "RM")
            return _FocusBase.autofocus_w_raman(engine, last_z, point, t, p)

        engine = self.engine_type(autofocus_p=(0,), segment_and_track=False,
                                  raman_interval_timepoints=3)
        skipped = self.event(1, z=1)
        with patch.object(_RecordingBase, "autofocus_w_raman", focus_using_rm):
            engine.setup_event(skipped)
            frames = list(engine.exec_event(skipped))
        self.assertEqual(len(frames), 1)
        self.assertEqual([(t, p) for t, p, _ in engine.autofocus_calls], [(1, 0)])
        self.assertEqual(engine.snapped_channels, ["BF"])
        engine._spectra_collector.collect_spectra_pts.assert_not_called()
        engine.raman_events.ramanSpectraReady.emit.assert_not_called()

    def test_installed_laser_focus_primes_at_its_own_site_on_tracking_only_frame(self):
        engine = self.engine_type(autofocus_p=(0,), segment_and_track=True,
                                  raman_interval_timepoints=3, raman_offset=0)
        engine._autofocus_search_range = 2
        engine._fine_search_range = .5
        engine._search_pts = engine._fine_search_pts = 3
        engine._last_operation_reloaded = False
        focus_site = (.72, .64)
        engine.aiming_sources[0].get_mda_points = Mock(return_value=np.array([focus_site]))
        skipped = self.event(1)
        # Simulate the galvo still parked at the last measured cell on entry.
        galvo_site = tuple(engine.cells.get_mda_points(skipped)[0])
        self.assertNotEqual(galvo_site, focus_site)
        laser_actions = []

        def prime_galvo(points, exposure):
            nonlocal galvo_site
            for xy in points:
                galvo_site = tuple(xy)
                laser_actions.append(("prime", galvo_site, exposure))
            return np.ones((len(points), 8))

        def shutter(device, opened):
            laser_actions.append(("open" if opened else "close", galvo_site, device))

        def capture_focus_image():
            laser_actions.append(("scan", galvo_site, engine.active_channel))
            return np.full((4, 4), 100 - abs(engine.current_z - 50))

        engine._spectra_collector.collect_spectra_pts.side_effect = prime_galvo
        engine.try_setShutter.side_effect = shutter
        engine.try_setAutoShutter = Mock()
        engine.try_snap = capture_focus_image
        installed_focus = _installed_event_method("autofocus_w_raman", tqdm=iter)
        with patch.object(_RecordingBase, "autofocus_w_raman", installed_focus):
            engine.setup_event(skipped)
            frames = list(engine.exec_event(skipped))

        self.assertEqual(laser_actions, [
            ("prime", focus_site, 100), ("prime", focus_site, 100),
            ("open", focus_site, "laser"),
            *[("scan", focus_site, "RM")] * (engine._search_pts + engine._fine_search_pts),
            ("close", focus_site, "laser"),
        ])
        self.assertEqual([call.args for call in engine.try_setAutoShutter.call_args_list],
                         [(False,), (True,)])
        self.assertEqual(engine.snapped_channels, ["BF", "BF"])
        self.assertEqual([frame.event for frame in frames], [skipped])
        self.assertEqual(engine.aim_updates, [(1, 0)])
        engine.raman_events.ramanSpectraReady.emit.assert_not_called()

    def test_custom_trigger_channel_skip_preserves_image_and_metadata_on_early_close(self):
        engine = self.engine_type(autofocus=False, segment_and_track=False,
                                  raman_interval_timepoints=3)
        engine._rm_channel = "GFP"
        original_meta = engine._rm_meta = {"channel": "GFP", "z": [0]}
        skipped = self.event(1, channel="GFP")
        engine.setup_event(skipped)
        frames = iter(engine.exec_event(skipped))
        try:
            self.assertEqual(next(frames).event, skipped)
            self.assertEqual(engine.snapped_channels, ["GFP"])
        finally:
            frames.close()
        self.assertIs(engine._rm_meta, original_meta)
        engine.try_setShutter.assert_not_called()
        engine._spectra_collector.collect_spectra_pts.assert_not_called()
        engine.raman_events.ramanSpectraReady.emit.assert_not_called()
        scheduled = self.event(3, channel="GFP")
        engine.setup_event(scheduled)
        self.assertEqual(len(list(engine.exec_event(scheduled))), 1)
        self.assertEqual(engine._spectra_collector.collect_spectra_pts.call_count, 2)
        engine.raman_events.ramanSpectraReady.emit.assert_called_once()

    def test_laser_focus_exposure_at_each_snap_is_independent_of_brightfield(self):
        installed_focus = _installed_event_method("autofocus_w_raman", tqdm=iter, interp1d=interp1d)
        custom = {"laser_autofocus_exposure_ms": 0.037}
        for mode, settings, expected in (
            ("laser", {}, 0.1),
            ("laser", custom, 0.037),
            ("software", custom, 10),
        ):
            with self.subTest(mode=mode, settings=settings):
                engine = self.engine_type(autofocus_p=(0,), segment_and_track=True,
                                          raman_offset=0, raman_interval_timepoints=3, **settings)
                engine._autofocus_object = mode
                engine._autofocus_search_range, engine._search_pts = 2, 5
                engine._fine_search_range, engine._fine_search_pts = 0.5, 3
                engine._last_operation_reloaded = False
                engine.try_setAutoShutter = Mock()
                engine.software_autofocus = lambda images: (None, images.mean(axis=(1, 2)))
                scan = []

                def capture_focus_image():
                    scan.append((engine.current_z, engine.active_channel, engine.exposure_ms))
                    return np.full((4, 4), 100 - abs(engine.current_z - 50))

                engine.try_snap = capture_focus_image
                event = self.event(1).replace(exposure=27)
                with patch.object(_RecordingBase, "autofocus_w_raman", installed_focus):
                    engine.setup_event(event)
                    self.assertEqual(len(list(engine.exec_event(event))), 1)

                planes = [48, 49, 50, 51, 52]
                if mode == "laser":
                    planes.extend([49.5, 50, 50.5])
                channel = "RM" if mode == "laser" else "BF"
                self.assertEqual(scan, [(z, channel, expected) for z in planes])
                self.assertEqual(engine.snapped_channels, ["BF", "BF"])
                self.assertEqual(engine.snapped_exposures, [10, 27])

    def test_laser_focus_exposure_must_be_finite_and_positive(self):
        for value in (0, -0.1, float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.engine_type(laser_autofocus_exposure_ms=value)

    def test_laser_focus_restores_existing_camera_exposure_when_a_snap_fails(self):
        engine = self.engine_type(autofocus_p=(0,), segment_and_track=False,
                                  raman_interval_timepoints=3, laser_autofocus_exposure_ms=0.037)
        engine._autofocus_search_range, engine._search_pts = 2, 5
        engine.try_setAutoShutter = Mock()
        engine._mmc.setExposure(41.25)
        event = self.event(1).replace(exposure=None)

        def failed_snap():
            self.assertEqual(engine.exposure_ms, 0.037)
            raise RuntimeError("simulated camera error")

        engine.try_snap = failed_snap
        with patch.object(_RecordingBase, "autofocus_w_raman",
                          _installed_event_method("autofocus_w_raman", tqdm=iter)):
            with self.assertRaisesRegex(RuntimeError, "simulated camera error"):
                engine.setup_event(event)
        self.assertEqual(engine.exposure_ms, 41.25)
        engine.try_setExp(0.1)
        self.assertEqual(engine.exposure_ms, 0.1)
