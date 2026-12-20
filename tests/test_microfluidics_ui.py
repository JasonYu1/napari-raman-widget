"""Visibility and preference checks without a running microscope or models."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtWidgets import QApplication, QCheckBox, QLabel, QVBoxLayout, QWidget

from napari_raman_widget import microfluidics_ui
from napari_raman_widget.trench_fov_workflow import (
    add_trench_fov_controls, add_trench_selection_filter_controls,
)
from napari_raman_widget.ui_helpers import make_collapsible
from napari_raman_widget.widget_preferences import widget_settings
from test_mda_advanced_ui import WIDGETS, make_mda_owner


PREFERENCE = "show_trench_pillar_options"


class MicrofluidicsUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.settings_path = Path(self.temporary.name) / "preferences.ini"
        self.preferences = patch.object(
            microfluidics_ui, "widget_settings",
            side_effect=lambda: widget_settings(self.settings_path),
        )
        self.preferences.start()
        self.owners = []

    def tearDown(self):
        for owner in self.owners:
            owner.close()
            owner.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.preferences.stop()
        self.temporary.cleanup()

    def simple_owner(self):
        owner = QWidget()
        self.owners.append(owner)
        layout = QVBoxLayout(owner)
        microfluidics_ui.add_trench_pillar_toggle(owner, layout)
        return owner

    def integrated_owner(self, filename):
        # Reuse the actual MDA layout and toggle methods from each widget.
        owner = make_mda_owner(filename, show_trench_pillar_options=False)
        self.owners.append(owner)
        owner.show_trench_pillar_options_check.deleteLater()
        owner.loading_box = make_collapsible("Loading")
        loading_layout = QVBoxLayout()
        microfluidics_ui.add_trench_pillar_toggle(owner, loading_layout)
        owner.loading_box.setLayout(loading_layout)
        owner.layout().insertWidget(0, owner.loading_box)

        owner.sel_box = make_collapsible("Automated selection")
        selection_layout = QVBoxLayout()
        for name in ("sel_suppress_pillars_check", "sel_constrain_trenches_check"):
            control = QCheckBox(name)
            setattr(owner, name, control)
            selection_layout.addWidget(control)
        owner.run_trench_fov_selection = Mock()
        add_trench_selection_filter_controls(owner, selection_layout)
        add_trench_fov_controls(owner, selection_layout)
        owner.sel_box.setLayout(selection_layout)
        owner.layout().addWidget(owner.sel_box)
        owner.trench_fov_box.setChecked(True)
        owner.mda_advanced_box.setChecked(True)
        microfluidics_ui.update_trench_pillar_visibility(owner)
        QApplication.processEvents()
        return owner

    def selection_controls(self, owner):
        return [
            owner.sel_suppress_pillars_check,
            owner.sel_constrain_trenches_check,
            owner.trench_pitch_input,
            owner.trench_selection_filter_controls,
            owner.sel_trench_circularity_input,
            *owner.trench_selection_filter_controls.findChildren(QLabel),
            owner.trench_fov_box,
            *owner.trench_fov_box.findChildren(QWidget),
        ]

    def assert_selection_visible(self, owner, visible):
        for control in self.selection_controls(owner):
            self.assertEqual(control.isVisible(), visible, repr(control))

    def assert_tracking_visible(self, owner, visible):
        for name in ("mda_suppress_pillars_check", "mda_constrain_trenches_check"):
            self.assertEqual(getattr(owner, name).isVisible(), visible, name)

    def test_default_is_off_and_construction_does_not_save_a_preference(self):
        owner = self.simple_owner()
        self.assertFalse(owner.show_trench_pillar_options_check.isChecked())
        self.assertFalse(widget_settings(self.settings_path).contains(PREFERENCE))

    def test_pitch_can_change_between_runs_and_preserves_survey_bounds(self):
        from napari_raman_widget.selection.trench_fov import survey_trench_config

        owner = self.simple_owner()
        owner.selection_results = {}
        first = microfluidics_ui.trench_mda_config_from_widget(owner)
        self.assertEqual(first.pitch_px, 92.5)

        owner.selection_results = {
            "trench_survey": True,
            "trench_tracking_config": survey_trench_config(config=first),
        }
        owner.trench_pitch_input.setValue(95.0)
        second = microfluidics_ui.trench_mda_config_from_widget(owner)
        self.assertEqual(second.pitch_px, 95.0)
        self.assertEqual(second.maximum_global_shift_yx, (49.5, 672.0))
        self.assertEqual(second.match_roi_yx, (0, 1024, 0, 1344))
        self.assertEqual(second.minimum_geometry_score, first.minimum_geometry_score)
        self.assertEqual(first.pitch_px, 92.5)
        self.assertEqual(owner.selection_results["trench_tracking_config"].pitch_px, 92.5)

    def test_preference_ui_import_does_not_load_hardware_or_models(self):
        code = (
            "import sys; import napari_raman_widget.microfluidics_ui; "
            "forbidden = ('torch', 'cellpose', 'raman_mda_engine', 'pymmcore_plus', "
            "'napari_raman_widget.trench_tracking'); "
            "assert not any(name in sys.modules for name in forbidden), "
            "[name for name in forbidden if name in sys.modules]"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_checked_and_unchecked_states_restore_from_fresh_settings(self):
        first = self.simple_owner()
        first.show_trench_pillar_options_check.setChecked(True)
        self.assertTrue(widget_settings(self.settings_path).value(PREFERENCE, type=bool))
        second = self.simple_owner()
        self.assertTrue(second.show_trench_pillar_options_check.isChecked())
        second.show_trench_pillar_options_check.setChecked(False)
        self.assertFalse(widget_settings(self.settings_path).value(PREFERENCE, type=bool))
        third = self.simple_owner()
        self.assertFalse(third.show_trench_pillar_options_check.isChecked())

    def test_master_hides_all_trench_rows_and_survey_children(self):
        for filename in WIDGETS:
            with self.subTest(filename=filename):
                settings = widget_settings(self.settings_path)
                settings.setValue(PREFERENCE, False)
                settings.sync()
                owner = self.integrated_owner(filename)
                owner.mda_seg_track_check.setChecked(True)
                self.assert_selection_visible(owner, False)
                self.assert_tracking_visible(owner, False)
                for name in (
                    "mda_max_move_input", "_max_move_label", "mda_seg_ch_combo",
                    "mda_seg_model_combo", "mda_seg_scale_input", "mda_seg_crop_combo",
                ):
                    self.assertTrue(getattr(owner, name).isVisible(), name)
                owner.show_trench_pillar_options_check.setChecked(True)
                self.assert_selection_visible(owner, True)
                self.assert_tracking_visible(owner, True)

    def test_tracking_requires_both_master_and_segment_and_track(self):
        for filename in WIDGETS:
            with self.subTest(filename=filename):
                owner = self.integrated_owner(filename)
                owner.show_trench_pillar_options_check.setChecked(True)
                self.assert_selection_visible(owner, True)
                self.assert_tracking_visible(owner, False)
                owner.mda_seg_track_check.setChecked(True)
                self.assert_tracking_visible(owner, True)
                owner.show_trench_pillar_options_check.setChecked(False)
                for checked in (False, True, False, True):
                    owner.mda_seg_track_check.setChecked(checked)
                    self.assert_tracking_visible(owner, False)
                self.assert_selection_visible(owner, False)
                owner.show_trench_pillar_options_check.setChecked(True)
                self.assert_tracking_visible(owner, True)

    def test_hiding_and_reopening_groups_preserves_settings_and_visibility(self):
        for filename in WIDGETS:
            with self.subTest(filename=filename):
                owner = self.integrated_owner(filename)
                owner.show_trench_pillar_options_check.setChecked(True)
                owner.mda_seg_track_check.setChecked(True)
                for name in (
                    "sel_suppress_pillars_check", "sel_constrain_trenches_check",
                    "mda_suppress_pillars_check", "mda_constrain_trenches_check",
                ):
                    getattr(owner, name).setChecked(True)
                owner.sel_trench_tip_distance_input.setValue(47.5)
                owner.trench_pitch_input.setValue(95.0)
                owner.sel_trench_circularity_input.setValue(.78)
                owner.trench_fov_min_cells_input.setValue(4)
                owner.show_trench_pillar_options_check.setChecked(False)
                for group in (owner.loading_box, owner.sel_box, owner.mda_advanced_box):
                    group.setChecked(False)
                    group.setChecked(True)
                owner.mda_seg_track_check.setChecked(False)
                owner.mda_seg_track_check.setChecked(True)
                self.assert_selection_visible(owner, False)
                self.assert_tracking_visible(owner, False)
                owner.show_trench_pillar_options_check.setChecked(True)
                self.assert_selection_visible(owner, True)
                self.assert_tracking_visible(owner, True)
                for name in (
                    "sel_suppress_pillars_check", "sel_constrain_trenches_check",
                    "mda_suppress_pillars_check", "mda_constrain_trenches_check",
                ):
                    self.assertTrue(getattr(owner, name).isChecked(), name)
                self.assertEqual(owner.sel_trench_tip_distance_input.value(), 47.5)
                self.assertEqual(owner.trench_pitch_input.value(), 95.0)
                self.assertEqual(owner.sel_trench_circularity_input.value(), .78)
                self.assertEqual(owner.trench_fov_min_cells_input.value(), 4)
                self.assertFalse(owner.mda_seg_crop_combo.isEnabled())


if __name__ == "__main__":
    unittest.main()
