"""Shared controls for trench and pillar workflows."""

from dataclasses import replace

from qtpy.QtCore import QSettings
from qtpy.QtWidgets import QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel, QWidget

from .widget_preferences import widget_settings


def add_trench_pillar_toggle(owner, loading_layout):
    """Create the Loading preference without initializing acquisition tools."""
    checkbox = QCheckBox("Show trench and pillar options")
    owner.show_trench_pillar_options_check = checkbox
    checkbox.setToolTip(
        "Show trench/pillar selection, FOV discovery and tracking options. "
        "Remembered between launches. Hiding options preserves their settings."
    )
    try:
        checked = widget_settings().value(
            "show_trench_pillar_options", False, type=bool
        )
    except (TypeError, ValueError, RuntimeError) as error:
        print(f"[widget preferences] Could not read trench/pillar visibility: {error}")
        checked = False
    checkbox.setChecked(checked)

    def changed(checked):
        update_trench_pillar_visibility(owner)
        try:
            settings = widget_settings()
            settings.setValue("show_trench_pillar_options", bool(checked))
            settings.sync()
            if settings.status() != QSettings.NoError:
                print("[widget preferences] Could not save trench/pillar visibility")
        except (OSError, RuntimeError) as error:
            print(f"[widget preferences] Could not save trench/pillar visibility: {error}")

    checkbox.toggled.connect(changed)
    loading_layout.addWidget(checkbox)

    config = trench_tracking_config_from_widget(owner)
    row = QWidget()
    pitch_layout = QHBoxLayout(row)
    pitch_layout.setContentsMargins(0, 0, 0, 0)
    label = QLabel("Trench pitch:")
    pitch = QDoubleSpinBox()
    pitch.setDecimals(2)
    pitch.setRange(1.0, float(config.reference_image_shape_yx[0]))
    pitch.setSingleStep(0.5)
    pitch.setValue(config.pitch_px)
    pitch.setSuffix(" px")
    pitch.setToolTip(
        "Center-to-center trench spacing in full-resolution camera pixels. "
        "Applies to the next trench selection, survey, refinement or Raman run."
    )
    label.setBuddy(pitch)
    pitch_layout.addWidget(label)
    pitch_layout.addWidget(pitch, 1)
    owner.trench_pitch_input = pitch
    owner.trench_pitch_controls = row
    row.setVisible(checked)
    loading_layout.addWidget(row)


def trench_tracking_config_from_widget(owner, config=None):
    """Snapshot the displayed pitch, retaining any other configuration fields."""
    if config is None:
        from .trench_tracking import DEFAULT_TRENCH_CONFIG

        config = DEFAULT_TRENCH_CONFIG
    pitch = getattr(owner, "trench_pitch_input", None)
    return config if pitch is None else replace(config, pitch_px=pitch.value())


def trench_mda_config_from_widget(owner):
    """Use the current pitch and retain registration bounds for surveyed FOVs."""
    selection = owner.selection_results
    config = trench_tracking_config_from_widget(
        owner, selection.get("trench_tracking_config"),
    )
    if selection.get("trench_survey"):
        from .selection.trench_fov import survey_trench_config

        config = survey_trench_config(config.reference_image_shape_yx, config=config)
    return config


def update_trench_pillar_visibility(owner):
    """Combine the master preference with each control's existing conditions."""
    shown = owner.show_trench_pillar_options_check.isChecked()
    for name in (
        "sel_suppress_pillars_check", "sel_constrain_trenches_check",
        "trench_pitch_controls", "trench_selection_filter_controls", "trench_fov_box",
    ):
        control = getattr(owner, name, None)
        if control is not None:
            control.setVisible(shown)
    tracking = getattr(owner, "mda_seg_track_check", None)
    show_tracking = shown and tracking is not None and tracking.isChecked()
    for name in ("mda_suppress_pillars_check", "mda_constrain_trenches_check"):
        control = getattr(owner, name, None)
        if control is not None:
            control.setVisible(show_tracking)
