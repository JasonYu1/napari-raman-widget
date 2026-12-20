"""GUI and camera-state integration checks with no microscope connection."""

from dataclasses import dataclass, replace
import ast
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from qtpy.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout
from useq import MDASequence

from napari_raman_widget import trench_fov_workflow as workflow
from napari_raman_widget.microfluidics_ui import add_trench_pillar_toggle
from napari_raman_widget.trench_tracking import DEFAULT_TRENCH_CONFIG


class _Viewer:
    def __init__(self):
        self.layers = []

    def add_image(self, data, **kwargs):
        layer = SimpleNamespace(data=data, **kwargs)
        self.layers.append(layer)
        return layer

    add_labels = add_image


class _Points:
    def __init__(self):
        self.data = []
        self.metadata = {}

    def add(self, point):
        self.data.append(point)


def _create_sources(viewer, transformer, no_autofocus):
    sources = []
    for _ in range(1 if no_autofocus else 2):
        points = _Points()
        viewer.layers.append(points)
        sources.append(SimpleNamespace(_points=points))
    return sources


@dataclass
class _Settings:
    center_yx: tuple = (12.0, 16.0)
    radius_px: float = 10.0


class TrenchFovWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_controls_construct_without_hardware_and_use_bounded_defaults(self):
        owner = QWidget()
        owner.run_trench_fov_selection = Mock()
        layout = QVBoxLayout(owner)
        workflow.add_trench_selection_filter_controls(owner, layout)
        workflow.add_trench_fov_controls(owner, layout)
        self.assertEqual(owner.sel_trench_tip_distance_input.value(), 30.)
        self.assertEqual(owner.sel_trench_tip_distance_input.minimum(), 0.)
        self.assertEqual(owner.sel_trench_circularity_input.value(), .65)
        self.assertEqual(owner.sel_trench_circularity_input.minimum(), 0.)
        self.assertEqual(owner.sel_trench_circularity_input.maximum(), 1.)
        self.assertTrue(owner.trench_fov_box.isAncestorOf(owner.sel_trench_tip_distance_input))
        self.assertFalse(owner.trench_fov_box.isAncestorOf(owner.sel_trench_circularity_input))
        self.assertEqual(owner.trench_fov_count_input.value(), 10)
        self.assertEqual(owner.trench_fov_min_cells_input.value(), 2)
        self.assertEqual(owner.trench_fov_min_cells_input.minimum(), 1)
        self.assertEqual(owner.trench_fov_min_cells_input.maximum(), 1000)
        self.assertEqual(owner.trench_fov_max_cells_input.value(), 0)
        self.assertEqual(owner.trench_fov_max_cells_input.text(), "No limit")
        self.assertEqual(owner.trench_fov_xrange_input.value(), 100)
        self.assertEqual(owner.trench_fov_xstep_input.value(), 50)
        self.assertEqual(owner.trench_fov_tolerance_input.value(), 40)
        self.assertEqual(owner.trench_fov_tip_motion_tolerance_input.value(), 80)
        self.assertEqual(owner.trench_fov_move_input.value(), 100)
        self.assertEqual(owner.trench_fov_exposure_input.value(), 10)
        owner.trench_fov_box.setChecked(True)
        owner.run_trench_fov_btn.click()
        owner.run_trench_fov_selection.assert_called_once()
        owner.close()
        owner.deleteLater()

    def test_active_acquisition_prevents_even_hardware_preparation(self):
        core = Mock()
        owner = SimpleNamespace(
            _acquisition_jobs=SimpleNamespace(available=Mock(return_value=False)),
            core=core,
        )
        self.assertFalse(workflow.start_trench_fov_selection(owner))
        self.assertEqual(core.mock_calls, [])

    def test_workflow_import_does_not_load_segmentation_or_hardware_runtime(self):
        code = (
            "import sys; import napari_raman_widget.trench_fov_workflow; "
            "forbidden = ('torch', 'cellpose', 'raman_mda_engine', 'pymmcore_plus', "
            "'napari_raman_widget.selection.trench_fov'); "
            "assert not any(name in sys.modules for name in forbidden), "
            "[name for name in forbidden if name in sys.modules]"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code], text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_mda_recheck_precedes_live_camera_stop(self):
        core = Mock()
        core.mda.is_running.return_value = True
        owner = SimpleNamespace(
            _acquisition_jobs=SimpleNamespace(available=Mock(return_value=True), start=Mock()),
            core=core, status=QLabel(), main_window=object(),
            _make_point_transformer=Mock(), _toggle_demo_live=Mock(),
        )
        numbers = {
            "sel_cy_input": 12, "sel_cx_input": 16, "sel_r_input": 10,
            "trench_fov_xrange_input": 0, "trench_fov_yrange_input": 0,
            "trench_fov_xstep_input": 50, "trench_fov_ystep_input": 50,
            "trench_fov_count_input": 2, "trench_fov_min_cells_input": 2, "sel_npf_input": 2,
            "trench_fov_max_cells_input": 0,
            "trench_fov_tolerance_input": 20, "trench_fov_move_input": 100,
            "trench_fov_tip_motion_tolerance_input": 35,
            "sel_bkd_input": 10, "trench_fov_exposure_input": 10,
            "sel_sqsize_input": 0, "sel_sqn_input": 1,
            "sel_trench_tip_distance_input": 30, "sel_trench_circularity_input": .65,
        }
        for name, value in numbers.items():
            setattr(owner, name, SimpleNamespace(value=Mock(return_value=value)))
        owner.sel_af_combo = SimpleNamespace(currentText=lambda: "laser")
        owner.sel_cellpose_combo = SimpleNamespace(currentText=lambda: "cyto2")
        with (
            patch.object(workflow, "_sequence_control", return_value=Mock()),
            patch("napari_raman_widget.selection.automatic.get_seq_from_napari", return_value=MDASequence()),
        ):
            self.assertFalse(workflow.start_trench_fov_selection(owner, is_demo=True))
        self.assertIn("MDA is running", owner.status.text())
        owner._toggle_demo_live.assert_not_called()
        core.stopSequenceAcquisition.assert_not_called()
        owner._acquisition_jobs.start.assert_not_called()

    def test_pitch_and_selection_settings_are_snapshotted_for_the_survey_worker(self):
        survey_folders = set()
        for minimum, maximum, tip_distance, circularity in ((1, 0, 0., 0.), (3, 5, 47.5, 1.)):
            with self.subTest(minimum=minimum, tip_distance=tip_distance, circularity=circularity):
                owner = QWidget()
                owner.run_trench_fov_selection = Mock()
                layout = QVBoxLayout(owner)
                add_trench_pillar_toggle(owner, layout)
                workflow.add_trench_selection_filter_controls(owner, layout)
                workflow.add_trench_fov_controls(owner, layout)
                owner.trench_pitch_input.setValue(93.5)
                owner.trench_fov_min_cells_input.setValue(minimum)
                owner.trench_fov_max_cells_input.setValue(maximum)
                owner.trench_fov_tip_motion_tolerance_input.setValue(27)
                owner.sel_trench_tip_distance_input.setValue(tip_distance)
                owner.sel_trench_circularity_input.setValue(circularity)
                owner.core = Mock()
                owner.core.mda.is_running.return_value = False
                owner.core.isSequenceRunning.return_value = False
                owner._acquisition_jobs = SimpleNamespace(
                    available=Mock(return_value=True), start=Mock(return_value=True),
                )
                owner.status = QLabel()
                owner.main_window = object()
                owner._make_point_transformer = Mock()
                owner._toggle_demo_live = Mock()
                for name, value in {
                    "sel_cy_input": 12, "sel_cx_input": 16, "sel_r_input": 10,
                    "sel_npf_input": 1, "sel_bkd_input": 10,
                    "sel_sqsize_input": 0, "sel_sqn_input": 1,
                }.items():
                    setattr(owner, name, SimpleNamespace(value=lambda value=value: value))
                owner.sel_af_combo = SimpleNamespace(currentText=lambda: "laser")
                owner.sel_cellpose_combo = SimpleNamespace(currentText=lambda: "cyto2")
                with (
                    TemporaryDirectory() as active_folder,
                    patch.object(workflow.Path, "cwd", return_value=Path(active_folder)) as cwd,
                    patch.object(workflow, "_sequence_control", return_value=Mock()),
                    patch("napari_raman_widget.selection.automatic.get_seq_from_napari", return_value=MDASequence()),
                    patch.object(workflow, "_survey_with_bf") as survey,
                    patch.object(workflow, "install_trench_selection") as install,
                ):
                    self.assertTrue(workflow.start_trench_fov_selection(owner, is_demo=True), owner.status.text())
                    _, operation, complete = owner._acquisition_jobs.start.call_args.args
                    # A later edit must not alter the settings already handed to a job.
                    owner.trench_pitch_input.setValue(96.0)
                    owner.trench_fov_min_cells_input.setValue(minimum + 1)
                    owner.trench_fov_max_cells_input.setValue(10)
                    owner.trench_fov_tip_motion_tolerance_input.setValue(41)
                    owner.sel_trench_tip_distance_input.setValue(99.)
                    owner.sel_trench_circularity_input.setValue(.5)
                    cwd.return_value = Path(active_folder) / "later"
                    operation(Mock(), lambda: False)
                    settings = survey.call_args.args[1]
                    config = survey.call_args.kwargs["trench_tracking_config"]
                    self.assertEqual(config.pitch_px, 93.5)
                    complete({"survey": Mock()})
                    self.assertIs(install.call_args.kwargs["trench_tracking_config"], config)
                    survey_folder = survey.call_args.kwargs["skipped_image_dir"]
                    self.assertEqual(survey_folder.parent, Path(active_folder) / "trench_survey_skips")
                    self.assertFalse(survey_folder.parent.exists())
                    survey_folders.add(survey_folder.name)
                    self.assertEqual(settings.min_cells, minimum)
                    self.assertEqual(settings.max_cells, maximum or None)
                    self.assertEqual(settings.tip_motion_tolerance_px, 27)
                    self.assertEqual(settings.max_cells_per_fov, 1)
                    self.assertEqual(settings.minimum_tip_distance_px, tip_distance)
                    self.assertEqual(settings.minimum_circularity, circularity)
                owner.close()
                owner.deleteLater()
        self.assertEqual(len(survey_folders), 2)

    def test_both_widgets_forward_shared_filters_to_normal_automated_selection(self):
        package = Path(workflow.__file__).parent
        for filename in ("hardware_widget.py", "demo_widget.py"):
            with self.subTest(widget=filename):
                tree = ast.parse((package / filename).read_text(encoding="utf-8"))
                run = next(node for node in ast.walk(tree)
                           if isinstance(node, ast.FunctionDef) and node.name == "run_automated_selection")
                call = next(node for node in ast.walk(run)
                            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                            and node.func.id == "automated_point_selections")
                owner = SimpleNamespace(
                    sel_trench_tip_distance_input=SimpleNamespace(value=lambda: 42.),
                    sel_trench_circularity_input=SimpleNamespace(value=lambda: .73),
                )
                for keyword, expected in (("minimum_tip_distance_px", 42.), ("minimum_circularity", .73)):
                    expression = next(item.value for item in call.keywords if item.arg == keyword)
                    code = compile(ast.Expression(body=expression), filename, "eval")
                    self.assertEqual(eval(code, {"self": owner}), expected)
                shared_control_calls = [node for node in ast.walk(tree)
                                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                                        and node.func.id == "add_trench_selection_filter_controls"]
                self.assertEqual(len(shared_control_calls), 1)

    def _owner(self):
        viewer = _Viewer()
        old_points = _Points()
        viewer.layers.append(old_points)
        old_result = {"sources": [SimpleNamespace(_points=old_points)], "sentinel": True}
        owner = SimpleNamespace(
            viewer=viewer, selection_results=old_result, status=QLabel(),
            sel_batch_combo=Mock(), sel_center_cell_check=Mock(),
            sel_constrain_trenches_check=Mock(), mda_constrain_trenches_check=Mock(),
        )
        return owner, old_result, old_points

    def _result(self, *, stopped=False):
        fovs = []
        for index in range(2):
            fovs.append(SimpleNamespace(
                stage_xyz=(10 + index, 20 + index, 30.5),
                image=np.full((24, 32), index + 1, dtype=np.uint16),
                labels=np.full((24, 32), index + 1, dtype=np.uint32),
                cell_points_yx=np.array([[12.2, 16.3], [12.1, 6.5]]),
                background_yx=np.array([4., 16.]),
                anchor_yx=np.array([12.2, 16.3]),
                centering_error_px=.36, geometry_score=.88, trench_index=index,
            ))
        return SimpleNamespace(fovs=tuple(fovs), stopped=stopped)

    def _install(self, owner, result, control, **kwargs):
        sequence = MDASequence(stage_positions=[{"x": 999, "y": 999, "z": -999}])
        with patch("napari_raman_widget.selection.automatic._create_sources", _create_sources):
            workflow.install_trench_selection(
                owner, result, settings=_Settings(), sequence=sequence,
                sequence_control=control, point_transformer=object(),
                autofocus_object=kwargs.get("autofocus_object", "laser"), exposure_ms=10,
                trench_tracking_config=kwargs.get("trench_tracking_config"),
            )

    def test_installs_verified_stage_z_and_final_images_points_without_new_acquisition(self):
        owner, old_result, old_points = self._owner()
        control = Mock()
        self._install(
            owner, self._result(stopped=True), control,
            trench_tracking_config=replace(DEFAULT_TRENCH_CONFIG, pitch_px=93.5),
        )
        selected = owner.selection_results
        self.assertFalse(selected["batch"])
        self.assertTrue(selected["constrain_trenches"])
        config = selected["trench_tracking_config"]
        self.assertEqual(config.pitch_px, 93.5)
        self.assertEqual(config.maximum_step_px, 35)
        self.assertEqual(config.match_roi_yx, (0, 24, 0, 32))
        self.assertEqual(config.maximum_global_shift_yx, (48.75, 16.))
        self.assertEqual(config.tip_exclusion_depth_multiplier, DEFAULT_TRENCH_CONFIG.tip_exclusion_depth_multiplier)
        self.assertEqual(config.minimum_identity_overlap, DEFAULT_TRENCH_CONFIG.minimum_identity_overlap)
        self.assertEqual(config.track_cell_appearance, DEFAULT_TRENCH_CONFIG.track_cell_appearance)
        self.assertEqual(selected["trench_survey"]["trench_tracking_config"]["match_roi_yx"], (0, 24, 0, 32))
        self.assertEqual(selected["trench_survey"]["trench_tracking_config"]["pitch_px"], 93.5)
        self.assertEqual(selected["autofocus_object"], "laser")
        self.assertEqual([p.z for p in selected["new_seq"].stage_positions], [30.5, 30.5])
        self.assertEqual([p.x for p in selected["new_seq"].stage_positions], [10., 11.])
        np.testing.assert_array_equal(selected["autofocus_p"], [0, 1])
        self.assertFalse(any(layer is old_points for layer in owner.viewer.layers))
        self.assertEqual(owner.viewer.layers[0].data.shape, (1, 2, 1, 1, 24, 32))
        self.assertEqual(owner.viewer.layers[1].data.shape, (1, 2, 1, 1, 24, 32))
        self.assertEqual(selected["sources"][0]._points.data[0], [0, 0, 0, 0, 12.2, 16.3])
        self.assertEqual(selected["sources"][1]._points.data[1], [0, 1, 0, 0, 4., 16.])
        self.assertIn("stopped; kept 2", owner.status.text())
        control.setValue.assert_called_once_with(selected["new_seq"])

    def test_hardware_and_demo_use_current_pitch_for_mda_after_survey(self):
        from napari_raman_widget.microfluidics_ui import trench_mda_config_from_widget

        package = Path(workflow.__file__).parent
        for filename in ("hardware_widget.py", "demo_widget.py"):
            with self.subTest(widget=filename):
                tree = ast.parse((package / filename).read_text(encoding="utf-8"))
                run = next(node for node in ast.walk(tree)
                           if isinstance(node, ast.FunctionDef) and node.name == "run_raman_mda")
                constructor = next(node for node in ast.walk(run)
                                   if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                                   and node.func.id == "RamanEngine")
                expression = next(item.value for item in constructor.keywords
                                  if item.arg == "trench_tracking_config")
                self.assertIsInstance(expression, ast.Name)
                assignment = next(
                    node for node in ast.walk(run) if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == expression.id for target in node.targets)
                )
                code = compile(ast.Expression(body=assignment.value), filename, "eval")
                owner = SimpleNamespace(
                    selection_results={"trench_tracking_config": DEFAULT_TRENCH_CONFIG, "trench_survey": True},
                    trench_pitch_input=SimpleNamespace(value=lambda: 93.5),
                )
                scope = dict(self=owner, trench_mda_config_from_widget=trench_mda_config_from_widget,
                             constrain_trench_tracking=True)
                config = eval(code, scope)
                self.assertEqual(config.pitch_px, 93.5)
                self.assertEqual(config.maximum_global_shift_yx, (48.75, 672.))
                scope["constrain_trench_tracking"] = False
                self.assertIsNone(eval(code, scope))

    def test_no_autofocus_creates_only_cell_source(self):
        owner, _, _ = self._owner()
        self._install(owner, self._result(), Mock(), autofocus_object="None")
        self.assertEqual(len(owner.selection_results["sources"]), 1)
        self.assertEqual(len(owner.selection_results["autofocus_p"]), 0)

    def test_creates_fovs_without_any_preselected_stage_positions(self):
        owner, _, _ = self._owner()
        control = Mock()
        with patch("napari_raman_widget.selection.automatic._create_sources", _create_sources):
            workflow.install_trench_selection(
                owner, self._result(), settings=_Settings(), sequence=MDASequence(),
                sequence_control=control, point_transformer=object(),
                autofocus_object="laser", exposure_ms=10,
            )
        self.assertEqual(len(owner.selection_results["new_seq"].stage_positions), 2)
        control.setValue.assert_called_once()

    def test_empty_result_retains_previous_selection_and_layers(self):
        owner, previous, points = self._owner()
        control = Mock()
        self._install(owner, SimpleNamespace(fovs=(), stopped=False), control)
        self.assertIs(owner.selection_results, previous)
        self.assertEqual(owner.viewer.layers, [points])
        control.setValue.assert_not_called()
        self.assertIn("existing selection kept", owner.status.text())

    def test_failed_install_rolls_back_new_layers_and_keeps_selection(self):
        owner, previous, points = self._owner()
        control = Mock()
        control.setValue.side_effect = [RuntimeError("widget rejected"), None]
        with self.assertRaisesRegex(RuntimeError, "widget rejected"):
            self._install(owner, self._result(), control)
        self.assertIs(owner.selection_results, previous)
        self.assertEqual(owner.viewer.layers, [points])
        self.assertEqual(control.setValue.call_count, 2)

    def test_install_does_not_replace_selection_when_external_mda_starts(self):
        owner, previous, points = self._owner()
        owner.core = SimpleNamespace(mda=SimpleNamespace(is_running=lambda: True))
        control = Mock()
        with self.assertRaisesRegex(RuntimeError, "MDA is running"):
            self._install(owner, self._result(), control)
        self.assertIs(owner.selection_results, previous)
        self.assertEqual(owner.viewer.layers, [points])
        control.setValue.assert_not_called()

    def test_worker_restores_channel_and_exposure_after_success_and_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                core = Mock()
                core._napari_raman_core_access = None
                core.mda.is_running.return_value = False
                core.getCurrentConfig.return_value = "GFP"
                core.getExposure.return_value = 55.
                result = SimpleNamespace(stopped=False)
                with patch("napari_raman_widget.selection.trench_fov.run_trench_survey") as run:
                    run.return_value = result
                    if fail:
                        run.side_effect = RuntimeError("segmentation failed")
                        with self.assertRaisesRegex(RuntimeError, "segmentation failed"):
                            workflow._survey_with_bf(core, _Settings(), 10., Mock(), Mock(), lambda: False)
                    else:
                        survey_folder = Path("fixtures") / "skips" / "test-survey"
                        self.assertEqual(
                            workflow._survey_with_bf(core, _Settings(), 10., Mock(), Mock(), lambda: False,
                                                     skipped_image_dir=survey_folder),
                            {"survey": result, "stopped": False},
                        )
                        self.assertEqual(run.call_args.kwargs["skipped_image_dir"], survey_folder)
                self.assertEqual([call.args for call in core.setConfig.call_args_list], [("Channel", "BF"), ("Channel", "GFP")])
                self.assertEqual([call.args for call in core.setExposure.call_args_list], [(10.,), (55.,)])

    def test_worker_does_not_change_hardware_if_mda_started_before_execution(self):
        core = Mock()
        core.mda.is_running.return_value = True
        with self.assertRaisesRegex(RuntimeError, "MDA is running"):
            workflow._survey_with_bf(core, _Settings(), 10., Mock(), Mock(), lambda: False)
        core.getCurrentConfig.assert_not_called()
        core.setConfig.assert_not_called()
        core.setXYPosition.assert_not_called()

    def test_worker_skips_restore_if_an_external_mda_started(self):
        core = Mock()
        core._napari_raman_core_access = None
        core.mda.is_running.return_value = False
        core.getCurrentConfig.return_value = "GFP"
        core.getExposure.return_value = 55.

        def new_mda(*args, **kwargs):
            core.mda.is_running.return_value = True
            raise RuntimeError("MDA started")

        with patch("napari_raman_widget.selection.trench_fov.run_trench_survey", side_effect=new_mda):
            with self.assertRaisesRegex(RuntimeError, "MDA started"):
                workflow._survey_with_bf(core, _Settings(), 10., Mock(), Mock(), lambda: False)
        self.assertEqual([call.args for call in core.setConfig.call_args_list], [("Channel", "BF")])
        self.assertEqual([call.args for call in core.setExposure.call_args_list], [(10.,)])

    def test_worker_rechecks_mda_between_snapshot_and_channel_mutation(self):
        core = Mock()
        core._napari_raman_core_access = None
        core.mda.is_running.side_effect = [False, False, True, True]
        core.getCurrentConfig.return_value = "GFP"
        core.getExposure.return_value = 55.
        with self.assertRaisesRegex(RuntimeError, "MDA is running"):
            workflow._survey_with_bf(core, _Settings(), 10., Mock(), Mock(), lambda: False)
        core.setConfig.assert_not_called()
        core.setExposure.assert_not_called()


if __name__ == "__main__":
    unittest.main()
