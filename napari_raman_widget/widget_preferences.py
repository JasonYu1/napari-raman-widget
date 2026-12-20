"""Small machine-local UI preferences shared by hardware and demo panels."""

from __future__ import annotations

from pathlib import Path

from qtpy.QtCore import QSettings


def widget_settings(path: str | Path | None = None) -> QSettings:
    """Use an explicit namespace, or an isolated INI file for tests.

    No acquisition settings or image data are loaded by this helper. The
    namespace does not depend on Napari's current QApplication metadata.
    """
    if path is not None:
        return QSettings(str(path), QSettings.IniFormat)
    return QSettings("napari-raman-widget", "widget-preferences")
