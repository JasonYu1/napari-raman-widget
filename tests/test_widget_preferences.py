"""Persistent UI preferences use a stable namespace and isolated test stores."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from napari_raman_widget import widget_preferences


class WidgetPreferencesTests(unittest.TestCase):
    def test_default_namespace_does_not_depend_on_application_metadata(self):
        with patch.object(widget_preferences, "QSettings") as settings:
            widget_preferences.widget_settings()
        settings.assert_called_once_with("napari-raman-widget", "widget-preferences")

    def test_values_round_trip_in_new_settings_instance_without_losing_other_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preferences.ini"
            first = widget_preferences.widget_settings(path)
            first.setValue("show_trench_pillar_options", True)
            first.sync()
            second = widget_preferences.widget_settings(path)
            self.assertTrue(second.value("show_trench_pillar_options", False, type=bool))
            second.setValue("output_folder", str(Path(directory) / "results"))
            second.sync()
            third = widget_preferences.widget_settings(path)
            self.assertTrue(third.value("show_trench_pillar_options", False, type=bool))
            self.assertEqual(third.value("output_folder"), str(Path(directory) / "results"))
            third.setValue("show_trench_pillar_options", False)
            third.sync()
            reopened = widget_preferences.widget_settings(path)
            self.assertFalse(reopened.value("show_trench_pillar_options", True, type=bool))


if __name__ == "__main__":
    unittest.main()
