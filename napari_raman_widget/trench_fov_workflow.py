"""GUI orchestration for occupied-trench surveys, separate from the MDA."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
from qtpy.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget

from .ui_helpers import make_collapsible


def add_trench_selection_filter_controls(owner, layout):
    """Add the shared circularity filter outside the trench survey dropdown."""
    owner.trench_selection_filter_controls = QWidget()
    filters_layout = QVBoxLayout(owner.trench_selection_filter_controls)
    filters_layout.setContentsMargins(0, 0, 0, 0)
    for name, label, value, maximum, step, tip in (
        (
            "sel_trench_circularity_input", "Minimum mask circularity:", 0.65,
            1.0, 0.05,
            "Trench automated selection only: reject masks below this "
            "4π × area / perimeter² score before counting or selecting cells. "
            "A circle scores near 1; zero disables this filter.",
        ),
    ):
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        control = QDoubleSpinBox()
        control.setRange(0.0, maximum)
        control.setDecimals(2)
        control.setSingleStep(step)
        control.setValue(value)
        control.setToolTip(tip)
        row.addWidget(control)
        filters_layout.addLayout(row)
        setattr(owner, name, control)
    layout.addWidget(owner.trench_selection_filter_controls)


def add_trench_fov_controls(owner, layout):
    """Add controls without importing segmentation models or reading hardware."""
    box = make_collapsible("Automated FOV + cell selection for trenches", expanded=False)
    owner.trench_fov_box = box
    controls = QVBoxLayout()
    description = QLabel(
        "Start on a focused trench region. Find trenches within the selected cell count range, "
        "center each leftmost cell in the circle, and select cells/background. "
        "Uses Center/Radius, N per FOV, Cellpose, circularity, autofocus choice "
        "and aiming pattern above, plus the tip-distance filter below. One FOV per "
        "trench; individual-point collection. "
        "Background stays outside the left outer device wall (about 45 px, "
        "15–50 px away); it may sit outside the circle when necessary. "
        "If wall-based placement fails, use background 250 px left of the "
        "circle center at the same Y, when that point is in view and clear. "
        "No autofocus is performed during this search."
    )
    description.setWordWrap(True)
    controls.addWidget(description)

    def number(name, label, value, minimum, maximum, *, integer=False, tip=""):
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        widget = QSpinBox() if integer else QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        if not integer:
            widget.setDecimals(2)
        widget.setValue(value)
        widget.setToolTip(tip)
        row.addWidget(widget)
        controls.addLayout(row)
        setattr(owner, name, widget)

    number("trench_fov_count_input", "Requested FOVs:", 10, 1, 1000, integer=True)
    number(
        "trench_fov_min_cells_input", "Minimum cells per trench:", 2, 1, 1000,
        integer=True,
        tip="Required number of distinct valid cells in a trench, checked before and after centering. Independent of N per FOV.",
    )
    number(
        "trench_fov_max_cells_input", "Maximum cells per trench:", 0, 0, 1000,
        integer=True,
        tip="Skip trenches with more than this many distinct valid cells before or after centering. "
        "N per FOV controls how many cells are selected for Raman acquisition.",
    )
    owner.trench_fov_max_cells_input.setSpecialValueText("No limit")
    number(
        "sel_trench_tip_distance_input", "Minimum tip distance (px):", 30.0, 0.0, 10000.0,
        tip="Trench automated selection only: require the mask center of mass "
        "to be this far inward from the closed tip, measured along the "
        "trench axis in full-resolution pixels. Zero disables this filter.",
    )
    owner.sel_trench_tip_distance_input.setSingleStep(5.0)
    for axis, default_range, default_step in (("x", 100, 50), ("y", 20, 10)):
        number(
            f"trench_fov_{axis}range_input", f"Search {axis.upper()} range (+/- µm):",
            default_range, 0, 10000,
            tip="Survey tile centers around the current stage position. Zero searches the current coordinate only.",
        )
        number(
            f"trench_fov_{axis}step_input", f"Search {axis.upper()} step (µm):",
            default_step, 0.01, 10000,
            tip="Choose overlapping fields so trenches are fully visible in at least one image.",
        )
    number(
        "trench_fov_tip_motion_tolerance_input", "Trench tip prediction tolerance (px):", 80, 0.1, 100,
        tip="Maximum distance between the predicted and detected trench tip after a stage move, "
        "measured in full-resolution image pixels. The centering tolerance below applies to the cell.",
    )
    number(
        "trench_fov_tolerance_input", "Centering tolerance (px):", 40, 0.1, 100,
        tip="Accept only after a fresh BF image verifies the same cell within this distance of the circle center.",
    )
    number(
        "trench_fov_move_input", "Max centering move (µm):", 100, 0.1, 1000,
        tip="Maximum cumulative centering displacement from a survey tile. At most two additional correction moves.",
    )
    number("trench_fov_exposure_input", "Survey BF exposure (ms):", 10, 0.1, 10000)
    note = QLabel(
        "Search ranges bound survey tile centers; centering can extend beyond "
        "them by Max centering move. Verified FOVs replace the existing FOV "
        "list and selection. Stop keeps completed FOVs. No detections leave "
        "the existing selection unchanged. The stage returns to its starting XY. "
        "Skipped centering attempts save images under trench_survey_skips in the active output folder."
    )
    note.setWordWrap(True)
    controls.addWidget(note)
    owner.run_trench_fov_btn = QPushButton("Find trench FOVs + select cells")
    owner.run_trench_fov_btn.clicked.connect(owner.run_trench_fov_selection)
    controls.addWidget(owner.run_trench_fov_btn)
    box.setLayout(controls)
    layout.addWidget(box)


def _sequence_control(owner):
    if owner.main_window is None:
        raise RuntimeError("napari-micromanager MDA widget is unavailable")
    try:
        control = owner.main_window._dock_widgets["MDA"].children()[4]
    except (KeyError, IndexError, AttributeError) as error:
        raise RuntimeError("Cannot find the MDA sequence control") from error
    if not callable(getattr(control, "setValue", None)):
        raise RuntimeError("The MDA sequence control cannot accept new FOVs")
    return control


def _assert_idle(core):
    running = getattr(getattr(core, "mda", None), "is_running", False)
    if bool(running() if callable(running) else running):
        raise RuntimeError("An MDA is running; trench discovery was not started")


def _survey_with_bf(core, settings, exposure_ms, pixel_to_stage, progress, cancelled, *,
                    skipped_image_dir=None, trench_tracking_config=None):
    """Worker-only camera configuration, restored even if discovery fails."""
    from .acquisition.control import check_cancelled
    from .selection.trench_fov import run_trench_survey

    check_cancelled(cancelled)
    _assert_idle(core)
    gate = getattr(core, "_napari_raman_core_access", None)
    def hardware_context():
        return gate.exclusive() if gate is not None else nullcontext()

    with hardware_context():
        _assert_idle(core)
        channel = str(core.getCurrentConfig("Channel"))
        exposure = float(core.getExposure())
    try:
        with hardware_context():
            check_cancelled(cancelled)
            _assert_idle(core)
            core.setConfig("Channel", "BF")
            core.waitForSystem()
            core.setExposure(float(exposure_ms))
        # The survey locks each move/wait/snap itself. Do not hold the gate
        # during segmentation: GUI hardware readback must not block Stop.
        result = run_trench_survey(
            core, settings, pixel_to_stage=pixel_to_stage,
            progress=progress, cancel_check=cancelled, skipped_image_dir=skipped_image_dir,
            trench_tracking_config=trench_tracking_config,
        )
    finally:
        with hardware_context():
            try:
                _assert_idle(core)
            except RuntimeError:
                print(
                    "[trench survey] An MDA started during discovery; "
                    "leaving its channel and exposure untouched."
                )
            else:
                # Still restore exposure if restoring the channel fails.
                try:
                    if channel:
                        core.setConfig("Channel", channel)
                        core.waitForSystem()
                finally:
                    core.setExposure(exposure)
    return {"survey": result, "stopped": result.stopped}


def start_trench_fov_selection(owner, *, is_demo=False):
    """Snapshot GUI settings and start one cancellable, exclusive survey job."""
    if not owner._acquisition_jobs.available():
        return False
    if owner.core is None:
        owner.status.setText("Status: not connected")
        return False
    try:
        from .calibration.models import apply_vandermonde_model, load_vandermonde_model
        from .microfluidics_ui import trench_tracking_config_from_widget
        from .selection.automatic import get_seq_from_napari, _is_no_autofocus
        from .selection.trench_fov import TrenchSurveySettings

        control = _sequence_control(owner)
        sequence = get_seq_from_napari(owner.main_window)
        autofocus_object = owner.sel_af_combo.currentText()
        trench_tracking_config = trench_tracking_config_from_widget(owner)
        settings = TrenchSurveySettings(
            center_yx=(float(owner.sel_cy_input.value()), float(owner.sel_cx_input.value())),
            radius_px=float(owner.sel_r_input.value()),
            x_range_um=float(owner.trench_fov_xrange_input.value()),
            y_range_um=float(owner.trench_fov_yrange_input.value()),
            x_step_um=float(owner.trench_fov_xstep_input.value()),
            y_step_um=float(owner.trench_fov_ystep_input.value()),
            max_fovs=int(owner.trench_fov_count_input.value()),
            min_cells=int(owner.trench_fov_min_cells_input.value()),
            max_cells=int(owner.trench_fov_max_cells_input.value()) or None,
            max_cells_per_fov=int(owner.sel_npf_input.value()),
            minimum_tip_distance_px=float(owner.sel_trench_tip_distance_input.value()),
            minimum_circularity=float(owner.sel_trench_circularity_input.value()),
            tip_motion_tolerance_px=float(owner.trench_fov_tip_motion_tolerance_input.value()),
            centering_tolerance_px=float(owner.trench_fov_tolerance_input.value()),
            max_centering_move_um=float(owner.trench_fov_move_input.value()),
            cellpose_model=owner.sel_cellpose_combo.currentText() or "cyto2",
            background_clearance_px=float(owner.sel_bkd_input.value()),
            include_background=not _is_no_autofocus(autofocus_object),
            stage_settle_time=0.0 if is_demo else 0.2,
        )
        exposure_ms = float(owner.trench_fov_exposure_input.value())
        if is_demo:
            pixel_to_stage = lambda offset_xy: -np.asarray(offset_xy, dtype=float)
        else:
            path = owner.sel_vdm_path.text().strip()
            if not path:
                raise ValueError("Load a pixel-to-stage Vandermonde model in Loading first")
            coefficients, degree = load_vandermonde_model(path)

            def pixel_to_stage(offset_xy):
                return apply_vandermonde_model(offset_xy, coefficients, degree)

        transformer = owner._make_point_transformer(
            float(owner.sel_sqsize_input.value()), int(owner.sel_sqn_input.value()),
        )
        # The applied output folder is the working directory. Only a skipped
        # attempt creates the survey's image directory.
        survey_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:12]}"
        skipped_image_dir = Path.cwd() / "trench_survey_skips" / survey_id
        core = owner.core
        # Live camera timers belong to the GUI thread. Availability above means
        # this stops only idle live imaging, never an MDA or Raman worker.
        _assert_idle(core)
        if is_demo:
            owner._toggle_demo_live(False)
        else:
            core.stopSequenceAcquisition()
        sequence_running = getattr(core, "isSequenceRunning", None)
        if callable(sequence_running) and sequence_running():
            raise RuntimeError("Live imaging is still running; cannot start trench discovery")

        def operation(progress, cancelled):
            return _survey_with_bf(
                core, settings, exposure_ms, pixel_to_stage, progress, cancelled,
                skipped_image_dir=skipped_image_dir,
                trench_tracking_config=trench_tracking_config,
            )

        def complete(result):
            install_trench_selection(
                owner, result["survey"], settings=settings, sequence=sequence,
                sequence_control=control, point_transformer=transformer,
                autofocus_object=autofocus_object, exposure_ms=exposure_ms,
                trench_tracking_config=trench_tracking_config,
            )

        return owner._acquisition_jobs.start("Trench FOV + cell selection", operation, complete)
    except Exception as error:
        owner.status.setText(f"Status: cannot start trench FOV selection — {error}")
        return False


def install_trench_selection(
    owner, result, *, settings, sequence, sequence_control, point_transformer,
    autofocus_object, exposure_ms, trench_tracking_config=None,
):
    """GUI-only installation of verified coordinates and their final BF masks."""
    from .selection.automatic import _add_point, _create_sources, _is_no_autofocus
    from .selection.trench_fov import survey_trench_config

    if not result.fovs:
        state = "stopped" if result.stopped else "complete"
        owner.status.setText(
            f"Status: trench search {state}; no verified occupied FOVs — existing selection kept"
        )
        return
    core = getattr(owner, "core", None)
    if core is not None:
        _assert_idle(core)
    no_autofocus = _is_no_autofocus(autofocus_object)
    positions = [
        {"x": float(fov.stage_xyz[0]), "y": float(fov.stage_xyz[1]),
         "z": float(fov.stage_xyz[2]), "name": f"Trench {index:03d}"}
        for index, fov in enumerate(result.fovs)
    ]
    new_sequence = sequence.replace(
        stage_positions=positions, axis_order=("t", "p", "c", "z"),
        time_plan={"interval": 0, "loops": 1}, z_plan={"range": 0, "step": 1},
        channels=({"config": "BF", "group": "Channel", "exposure": float(exposure_ms)},),
    )
    images = np.stack([fov.image for fov in result.fovs])[None, :, None, None]
    masks = np.stack([fov.labels for fov in result.fovs])[None, :, None, None]
    trench_tracking_config = survey_trench_config(
        result.fovs[0].image.shape, config=trench_tracking_config,
    )
    metadata = {
        "trench_fov_survey": True,
        "survey_status": "stopped" if result.stopped else "complete",
        "settings": asdict(settings),
        "trench_tracking_config": asdict(trench_tracking_config),
        "fovs": [
            {"stage_xyz": tuple(fov.stage_xyz), "anchor_yx": tuple(fov.anchor_yx),
             "centering_error_px": float(fov.centering_error_px),
             "geometry_score": float(fov.geometry_score), "trench_index": int(fov.trench_index)}
            for fov in result.fovs
        ],
    }
    previous = getattr(owner, "selection_results", None)
    old_layers = tuple(owner.viewer.layers)
    old_ids = {id(layer) for layer in old_layers}
    try:
        owner.viewer.add_image(images, name="Trench survey BF", metadata=metadata)
        owner.viewer.add_labels(masks, name="Trench survey cell masks", opacity=0.35, metadata=metadata)
        sources = _create_sources(owner.viewer, point_transformer, no_autofocus)
        for index, fov in enumerate(result.fovs):
            for point in fov.cell_points_yx:
                _add_point(sources[0], index, point)
            if not no_autofocus:
                if fov.background_yx is None:
                    raise ValueError("A verified FOV is missing its background point")
                _add_point(sources[1], index, fov.background_yx)
        sequence_control.setValue(new_sequence)
    except Exception:
        for layer in tuple(owner.viewer.layers):
            if id(layer) not in old_ids:
                owner.viewer.layers.remove(layer)
        sequence_control.setValue(sequence)
        raise
    owner.selection_results = {
        "sources": sources,
        "autofocus_p": np.arange(len(result.fovs), dtype=int) if not no_autofocus else np.empty(0, dtype=int),
        "new_seq": new_sequence,
        "autofocus_object": autofocus_object,
        "batch": False,
        "constrain_trenches": True,
        "trench_tracking_config": trench_tracking_config,
        "trench_survey": metadata,
    }
    prior_points = {
        id(source._points) for source in (previous or {}).get("sources", ())
    }
    for layer in old_layers:
        if id(layer) in prior_points or getattr(layer, "metadata", {}).get("trench_fov_survey"):
            if layer in owner.viewer.layers:
                owner.viewer.layers.remove(layer)
    owner.sel_batch_combo.setCurrentText("False")
    owner.sel_center_cell_check.setChecked(False)
    owner.sel_constrain_trenches_check.setChecked(True)
    owner.mda_constrain_trenches_check.setChecked(True)
    cell_count = sum(len(fov.cell_points_yx) for fov in result.fovs)
    state = "stopped; kept" if result.stopped else "selected"
    owner.status.setText(
        f"Status: trench search {state} {len(result.fovs)} verified FOV(s), "
        f"{cell_count} cell(s) — ready for Raman MDA"
    )
