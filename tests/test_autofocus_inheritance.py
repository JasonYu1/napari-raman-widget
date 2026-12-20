"""Offline focus propagation checks against the installed engine's event logic."""

from __future__ import annotations

import ast
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from napari_raman_widget.live_cell_tracking import make_live_cell_engine_type


def _installed_event_method(name="setup_event", **globals_):
    """Load only the real event method, without importing or opening hardware."""
    spec = find_spec("raman_mda_engine")
    if spec is None or not spec.submodule_search_locations:
        raise unittest.SkipTest("raman-mda-engine source is not installed")
    source_path = Path(next(iter(spec.submodule_search_locations))) / "_engine.py"
    if not source_path.is_file():
        raise unittest.SkipTest("raman-mda-engine event source is unavailable")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    engine = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "RamanEngine"
    )
    method = next(
        node for node in engine.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    module = ast.parse("from __future__ import annotations\n")
    module.body.append(method)
    namespace = {
        "np": np,
        "time": SimpleNamespace(sleep=lambda seconds: None),
        **globals_,
    }
    exec(compile(module, str(source_path), "exec"), namespace)
    return namespace[name]


class _FocusBase:
    """In-memory stage, autofocus results, and image acquisition endpoints."""

    def __init__(
        self,
        *,
        autofocus=True,
        autofocus_p=(0, 3),
        refocus_every=1,
        z_rel=(0.0, 4.0),
        raman_offset=10.0,
        segment_and_track=False,
        focus_results=None,
    ):
        self._autofocus = autofocus
        self._autofocus_p = np.asarray(autofocus_p, dtype=int)
        self._refocus_every = refocus_every
        self._raman_glass_offset = raman_offset
        self._segment_and_track = segment_and_track
        self._segment_channel = "BF"
        self._z_rel = tuple(z_rel)
        self.focus_results = dict(focus_results or {})
        self.current_z = 50.0
        self.z_moves = []
        self.autofocus_calls = []
        self.image_z = []
        self.aim_updates = []
        self._mmc = SimpleNamespace(
            getXPosition=lambda: 0.0,
            getYPosition=lambda: 0.0,
            setExposure=lambda exposure: None,
        )
        self.aiming_sources = [SimpleNamespace(
            name="autofocus",
            get_mda_points=lambda event, transform=False: np.asarray([[0.5, 0.5]]),
        )]
        self.setup_sequence()

    def setup_sequence(self, *args, **kwargs):
        self._last_pos = (-1, -1)
        self._last_best_z = {}
        self._last_images = {}
        return "sequence-ready"

    def try_set_XYPosition(self, x, y):
        pass

    def try_set_config(self, group, config):
        pass

    def try_setExp(self, exposure):
        pass

    def try_set_ZPosition(self, value):
        self.current_z = float(value)
        self.z_moves.append(self.current_z)

    def try_get_ZPosition(self):
        return self.current_z

    def autofocus_w_raman(self, last_z, point, t, p):
        self.autofocus_calls.append((t, p, float(last_z)))
        proposed = self.focus_results.get((t, p), last_z)
        self.try_set_ZPosition(proposed)
        return last_z, proposed, None

    def try_snap_and_get_image(self):
        self.image_z.append(self.current_z)
        return np.zeros((4, 4), dtype=float)

    def try_snap_image(self):
        # The pinned engine reads a previously snapped image in a separate call.
        self._snapped_image = self.try_snap_and_get_image()

    def try_get_image(self):
        self._last_operation_reloaded = False
        return self._snapped_image


def _record_aim_update(self, pos, event, image, use_same_img=False):
    self.aim_updates.append((event.index.get("t", 0), pos, self.current_z))


class AutofocusInheritanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _FocusBase.setup_event = _installed_event_method()
        cls.engine_type = type(
            "OfflineFocusEngine",
            (make_live_cell_engine_type(_FocusBase),),
            {"update_aim": _record_aim_update},
        )

    def setUp(self):
        self.output = StringIO()
        stdout = redirect_stdout(self.output)
        stdout.__enter__()
        self.addCleanup(stdout.__exit__, None, None, None)

    def make_engine(self, **kwargs):
        self.messages = []
        return self.engine_type(tracking_log=self.messages.append, **kwargs)

    def event(self, t, p, z=0, *, z_pos=50.0, channel="BF"):
        index = {"t": t, "p": p}
        if z is not None:
            index["z"] = z
        return SimpleNamespace(
            index=index,
            x_pos=None,
            y_pos=None,
            z_pos=z_pos,
            channel=SimpleNamespace(group="Channel", config=channel),
            exposure=10.0,
        )

    def stack(self, engine, t, p):
        planes = []
        for index, relative_z in enumerate(engine._z_rel):
            engine.setup_event(self.event(t, p, index, z_pos=50.0 + relative_z))
            planes.append(engine.current_z)
        return planes

    def test_skipped_positions_receive_refreshed_preceding_focus_each_timepoint(self):
        engine = self.make_engine(focus_results={
            (0, 0): 100.0, (0, 3): 200.0,
            (1, 0): 102.0, (1, 3): 203.0,
        })
        for t, bases in ((0, [100, 100, 100, 200, 200]),
                         (1, [102, 102, 102, 203, 203])):
            for p, base in enumerate(bases):
                with self.subTest(t=t, p=p):
                    self.assertEqual(self.stack(engine, t, p), [base, base + 4])
                    self.assertEqual(engine._last_best_z[p], base)
        self.assertEqual([(t, p) for t, p, _ in engine.autofocus_calls],
                         [(0, 0), (0, 3), (1, 0), (1, 3)])
        self.assertTrue(any("[autofocus reuse]" in message for message in self.messages))

    def test_temporally_skipped_autofocus_keeps_each_preceding_position_group(self):
        engine = self.make_engine(refocus_every=3, focus_results={
            (0, 0): 100.0, (0, 3): 200.0,
            (3, 0): 102.0, (3, 3): 203.0,
        })
        for t in range(4):
            bases = [100, 100, 100, 200, 200] if t < 3 else [102, 102, 102, 203, 203]
            for p, base in enumerate(bases):
                with self.subTest(t=t, p=p):
                    self.assertEqual(self.stack(engine, t, p), [base, base + 4])
        self.assertEqual([(t, p) for t, p, _ in engine.autofocus_calls],
                         [(0, 0), (0, 3), (3, 0), (3, 3)])

    def test_inherited_base_applies_imaging_and_stack_offsets_only_once(self):
        engine = self.make_engine(
            autofocus_p=(0,), z_rel=(2.0, 6.0), raman_offset=11.0,
            segment_and_track=True, focus_results={(0, 0): 100.0, (1, 0): 103.0},
        )
        for t, base in ((0, 100.0), (1, 103.0)):
            self.stack(engine, t, 0)
            self.assertEqual(self.stack(engine, t, 1), [base + 2, base + 6])
            self.assertEqual(engine._last_best_z[1], base)
            self.assertEqual(engine.image_z[-1], base + 11)
        self.assertEqual(len(engine.aim_updates), 4)

    def test_rejected_focus_proposal_propagates_guarded_previous_focus(self):
        engine = self.make_engine(autofocus_p=(0,), focus_results={
            (0, 0): 100.0, (1, 0): 120.0,
        })
        self.stack(engine, 0, 0)
        self.stack(engine, 0, 1)
        engine._last_best_z[1] = 90.0
        self.stack(engine, 1, 0)
        self.assertEqual(self.stack(engine, 1, 1), [100.0, 104.0])
        self.assertEqual(engine._last_best_z[0], 100.0)
        self.assertEqual(engine._last_best_z[1], 100.0)
        self.assertIn("[autofocus safeguard] rejected", self.output.getvalue())

    def test_first_autofocus_position_does_not_inherit_later_position_cache(self):
        engine = self.make_engine(focus_results={(1, 0): 101.0})
        engine._last_best_z = {0: 100.0, 1: 100.0, 3: 200.0, 4: 200.0}
        self.assertEqual(self.stack(engine, 1, 0), [101.0, 105.0])
        self.assertEqual(engine.autofocus_calls, [(1, 0, 100.0)])

    def test_unavailable_nearest_autofocus_uses_earlier_available_source(self):
        engine = self.make_engine(autofocus_p=(0, 3, 6))
        engine._last_best_z = {0: 102.0, 4: 95.0, 6: 900.0}
        self.assertEqual(self.stack(engine, 1, 4), [102.0, 106.0])
        self.assertEqual(engine.autofocus_calls, [])

    def test_nonfinite_autofocus_baseline_is_not_propagated(self):
        for invalid in (None, float("nan"), float("inf")):
            with self.subTest(invalid=invalid):
                engine = self.make_engine(autofocus_p=(0, 3))
                engine._last_best_z = {0: 101.0, 3: invalid, 4: 90.0}
                self.assertEqual(self.stack(engine, 1, 4), [101.0, 105.0])

    def test_no_preceding_focus_initializes_sequence_base_without_double_z_offset(self):
        for old_value in ("missing", None, float("nan"), float("inf")):
            with self.subTest(old_value=old_value):
                engine = self.make_engine(autofocus_p=(3,), z_rel=(2.0, 6.0))
                engine._last_best_z = {3: 300.0}
                if old_value != "missing":
                    engine._last_best_z[1] = old_value
                engine.setup_event(self.event(1, 1, 1, z_pos=106.0))
                self.assertEqual(engine._last_best_z[1], 100.0)
                self.assertEqual(engine.current_z, 106.0)
                self.assertEqual(engine.autofocus_calls, [])

    def test_no_preceding_focus_preserves_own_finite_base(self):
        engine = self.make_engine(autofocus_p=(3,))
        engine._last_best_z = {1: 91.0, 3: 300.0}
        self.assertEqual(self.stack(engine, 1, 1), [91.0, 95.0])
        self.assertEqual(engine._last_best_z[1], 91.0)

    def test_missing_sequence_z_uses_initial_stage_fallback_without_future_cache(self):
        engine = self.make_engine(autofocus_p=(3,))
        engine.current_z = 87.0
        engine._last_best_z = {3: 300.0}
        engine.setup_event(self.event(1, 1, 0, z_pos=None))
        self.assertEqual(engine._last_best_z[1], 87.0)
        self.assertEqual(engine.current_z, 87.0)

    def test_same_position_extra_planes_and_channels_do_not_refresh_again(self):
        engine = self.make_engine(autofocus_p=(0,))
        engine._last_best_z = {0: 100.0, 1: 90.0}
        engine.setup_event(self.event(1, 1, 0))
        message_count = len(self.messages)
        engine._last_best_z[0] = 102.0
        engine.setup_event(self.event(1, 1, 1, z_pos=54.0))
        self.assertEqual(engine.current_z, 104.0)
        engine.setup_event(self.event(1, 1, 1, z_pos=54.0, channel="GFP"))
        self.assertEqual(engine.current_z, 104.0)
        self.assertEqual(len(self.messages), message_count)
        self.assertEqual(engine.autofocus_calls, [])

    def test_no_z_axis_finishes_at_inherited_base_without_raman_offset(self):
        engine = self.make_engine(autofocus_p=(0,), raman_offset=11.0)
        engine._last_best_z = {0: 100.0, 1: 90.0}
        engine.setup_event(self.event(1, 1, None, z_pos=50.0))
        self.assertEqual(engine._last_best_z[1], 100.0)
        self.assertEqual(engine.current_z, 100.0)
        engine.setup_event(self.event(1, 1, None, z_pos=50.0, channel="GFP"))
        self.assertEqual(engine.current_z, 100.0)

    def test_sequence_reset_does_not_reuse_prior_run_focus(self):
        engine = self.make_engine(autofocus_p=(0,), focus_results={(0, 0): 100.0})
        self.stack(engine, 0, 0)
        self.stack(engine, 0, 1)
        self.assertEqual(engine.setup_sequence(), "sequence-ready")
        engine.focus_results[(0, 0)] = 300.0
        self.stack(engine, 0, 0)
        self.assertEqual(self.stack(engine, 0, 1), [300.0, 304.0])
        self.assertEqual(len(engine.autofocus_calls), 2)

    def test_autofocus_disabled_preserves_existing_position_behavior(self):
        for tracking in (False, True):
            with self.subTest(tracking=tracking):
                engine = self.make_engine(autofocus=False, segment_and_track=tracking)
                engine._last_best_z = {0: 100.0, 1: 91.0}
                engine.setup_event(self.event(1, 1, 1, z_pos=54.0))
                self.assertEqual(engine._last_best_z[1], 91.0)
                self.assertEqual(engine.current_z, 95.0 if tracking else 54.0)
                self.assertEqual(engine.autofocus_calls, [])
                self.assertFalse(any("[autofocus reuse]" in text for text in self.messages))


if __name__ == "__main__":
    unittest.main()
