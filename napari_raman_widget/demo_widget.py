"""Standalone hardware-free Raman demonstration widget."""

import os
import time
import uuid
from datetime import datetime
from pathlib import Path

import napari
import numpy as np
import xarray as xr
from qtpy.QtCore import Qt, QThread, QTimer, QUrl
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .acquisition import unload
from .acquisition.control import check_cancelled
from .calibration import (
    CoordTransformer,
    ManualImageSelector,
    StagePointPicker,
    apply_vandermonde,
    apply_vandermonde_model,
    fit_vandermonde,
    load_vandermonde_model,
    save_vandermonde_model,
)
from .demo import DemoWorld, configure_demo_channels, create_demo_backend
from .engine_compat import pillar_suppression_kwargs
from .field_help import apply_tooltips
from .figure_panel import FigurePanel
from .log_window import LogWindow, _StdoutRedirector
from .acquisition_jobs import AcquisitionJobs
from .trench_fov_workflow import (
    add_trench_fov_controls, add_trench_selection_filter_controls,
    start_trench_fov_selection,
)
from .scan_workflows import start_calibration, start_reference, start_grid_scan
from .live_cell_tracking import (
    DEFAULT_LASER_AUTOFOCUS_EXPOSURE_MS, DEFAULT_MAX_AUTOFOCUS_Z_SHIFT_UM,
    DEFAULT_MAX_TRACKING_MOVEMENT_PX, make_live_cell_engine_type,
)
from .live_spectra import LiveSpectrumWorker
from .plot_windows import (
    DatasetViewerWindow,
    DetectorImageWindow,
    SpectrumWindow,
)
from .position_specs import resolve_position_specs
from .mda_preflight import confirm_raman_mda
from .microfluidics_ui import (
    add_trench_pillar_toggle, trench_mda_config_from_widget,
    trench_tracking_config_from_widget, update_trench_pillar_visibility,
)
from .output_folder import add_output_folder_controls, apply_output_folder
from .point_collection import collect_repeated_spectra
from .plot_workspace import show_plot, show_plot_workspace
from .qt_messages import install_qt_message_filter
from .racer_ui import (
    add_racer_calibration_controls,
    clear_racer_calibration,
    matching_racer_calibration,
)
from .selection import (
    add_mask_with_hole,
    automated_point_selections,
    center_manual_selections,
    grid_point_selections,
    manual_point_selections,
    refine_cell_source_points,
)
from .spectral_calibration_ui import (
    add_spectral_calibration_loader,
    browse_spectral_calibration,
    load_spectral_calibration,
    spectral_calibration_created,
)
from .spectra import (
    racer_detector_signature,
    save_collection_record,
    save_dark_noise_artifacts,
    spectral_bias_from_dark_noise,
)
from .ui_helpers import (
    align_form_rows,
    make_collapsible,
    make_panel_header,
    make_workflow_tabs,
)
from .workflows import set_up_new_seq


class _DemoCoordinateTransformer:
    """Map normalized brightfield coordinates into simulated galvo volts."""

    def BF_to_RM(self, X, Y=None):
        coordinates = np.asarray(X, dtype=float)
        if coordinates.ndim == 1:
            if Y is None:
                if coordinates.shape != (2,):
                    raise ValueError(
                        "coordinates must contain x and y values"
                    )
                coordinates = coordinates.reshape(1, 2)
            else:
                coordinates = np.column_stack((coordinates, Y))
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError("coordinates must have shape (N, 2)")
        return coordinates.copy()

    def RM_to_volts(self, X, Y=None, max_volts=0.6):
        coordinates = self.BF_to_RM(X, Y)
        return 2 * float(max_volts) * coordinates - float(max_volts)

    def BF_to_volts(self, X, Y=None, max_volts=0.6):
        return self.RM_to_volts(X, Y, max_volts=max_volts)


_DEMO_BASE_TIMING_SECONDS = 0.45


class DemoWidget(QWidget):
    def __init__(
        self,
        viewer: napari.Viewer,
        *,
        show_ai_assistant: bool = False,
    ):
        super().__init__()
        install_qt_message_filter()
        self.viewer = viewer
        self.core = None
        self.collector = None
        self.daq = None
        self.transformer = None
        self.vandermonde = None
        self.demo_backend = None
        self.default_engine = None
        self.calibration_ds = None
        self.calibrator = None
        self.selector = None
        self.scan_ds = None
        self.main_window = None
        self.selection_results = None
        self.mda_channel_rows = []
        self.mda_writer = None
        self.px2stage_picker = None
        self.px2stage_xy = None
        self._live_raman_thread = None
        self._live_raman_worker = None
        self._live_raman_window = None
        self._live_raman_context = None
        self._live_control_states = []
        self._collect_dark_after_live_stop = False

        self.manual_link = QPushButton("Help")
        self.manual_link.setFlat(True)
        self.manual_link.setToolTip("Open the user manual")
        self.manual_link.clicked.connect(self.open_user_manual)

        # ================= LOADING SECTION =================
        loading_box = make_collapsible("Loading", expanded=True)
        self.loading_box = loading_box
        loading_layout = QVBoxLayout()
        self.loading_settings_box = make_collapsible(
            "Configuration and calibration", expanded=False
        )
        self.loading_settings_box.setLayout(loading_layout)
        loading_shell_layout = QVBoxLayout()
        add_trench_pillar_toggle(self, loading_shell_layout)
        loading_shell_layout.addWidget(self.loading_settings_box)

        # Compatibility fields used by shared workflow code. They are not
        # displayed and are never used to load physical devices.
        self.hardware_config_controls = QWidget()
        self.cfg_path = QLineEdit()
        self.tf_path = QLineEdit()
        self.sel_vdm_path = QLineEdit()

        add_spectral_calibration_loader(self, loading_layout)

        loading_layout.addWidget(QLabel("Dark noise (optional .npy):"))
        dark_noise_layout = QHBoxLayout()
        self.dark_noise_path = QLineEdit()
        self.dark_noise_path.setPlaceholderText(
            "None (raw spectra only)"
        )
        dark_noise_browse = QPushButton("...")
        dark_noise_browse.setFixedWidth(30)
        dark_noise_browse.clicked.connect(self.browse_dark_noise)
        self.clear_dark_noise_btn = QPushButton("Clear")
        self.clear_dark_noise_btn.setToolTip(
            "Use None (raw spectra) for new collections; existing plots "
            "and a running live collection are unchanged"
        )
        self.clear_dark_noise_btn.clicked.connect(self.clear_dark_noise)
        dark_noise_layout.addWidget(self.dark_noise_path)
        dark_noise_layout.addWidget(dark_noise_browse)
        dark_noise_layout.addWidget(self.clear_dark_noise_btn)
        loading_layout.addLayout(dark_noise_layout)

        add_racer_calibration_controls(self, loading_layout)

        loading_layout.addWidget(
            QLabel("Output folder (new saves; click Apply folder):")
        )
        out_row = QHBoxLayout()
        self.out_path = QLineEdit()
        self.out_path.setPlaceholderText("(current directory)")
        out_browse = QPushButton("...")
        out_browse.setFixedWidth(30)
        out_browse.clicked.connect(self.browse_out)
        out_row.addWidget(self.out_path)
        out_row.addWidget(out_browse)
        loading_layout.addLayout(out_row)
        add_output_folder_controls(self, out_row, loading_layout)

        self.demo_mode_check = QCheckBox("Demonstration mode")
        self.demo_mode_check.setToolTip(
            "Use simulated microscope, DAQ, and Raman hardware."
        )
        self.demo_mode_check.toggled.connect(self._update_connection_mode)
        loading_shell_layout.addWidget(self.demo_mode_check)
        # Demo mode has its own DemoWidget and launch_demo_napari.py entry
        # point.  Keep this internal switch for that subclass, but do not show
        # it in the production hardware widget.
        self.demo_mode_check.hide()

        self.demo_controls = QWidget()
        demo_controls_layout = QVBoxLayout()

        demo_xy_row = QHBoxLayout()
        self._demo_x_label = QLabel("Stage X (um):")
        demo_xy_row.addWidget(self._demo_x_label)
        self.demo_x_input = QDoubleSpinBox()
        self.demo_x_input.setRange(-100_000.0, 100_000.0)
        self.demo_x_input.setDecimals(2)
        demo_xy_row.addWidget(self.demo_x_input)
        self._demo_y_label = QLabel("Y (um):")
        demo_xy_row.addWidget(self._demo_y_label)
        self.demo_y_input = QDoubleSpinBox()
        self.demo_y_input.setRange(-100_000.0, 100_000.0)
        self.demo_y_input.setDecimals(2)
        demo_xy_row.addWidget(self.demo_y_input)
        demo_controls_layout.addLayout(demo_xy_row)

        demo_z_row = QHBoxLayout()
        self._demo_z_label = QLabel("Stage Z (um):")
        demo_z_row.addWidget(self._demo_z_label)
        self.demo_z_input = QDoubleSpinBox()
        self.demo_z_input.setRange(-10_000.0, 10_000.0)
        self.demo_z_input.setDecimals(2)
        demo_z_row.addWidget(self.demo_z_input)
        self.demo_move_btn = QPushButton("Move stage")
        self.demo_move_btn.clicked.connect(self._move_demo_stage)
        demo_z_row.addWidget(self.demo_move_btn)
        demo_controls_layout.addLayout(demo_z_row)

        demo_image_row = QHBoxLayout()
        self.demo_snap_btn = QPushButton("Snap image")
        self.demo_snap_btn.clicked.connect(self._snap_demo_image)
        self.demo_live_check = QCheckBox("Live mode")
        self.demo_live_check.toggled.connect(self._toggle_demo_live)
        demo_image_row.addWidget(self.demo_snap_btn)
        demo_image_row.addWidget(self.demo_live_check)
        demo_controls_layout.addLayout(demo_image_row)

        self._demo_duplicate_controls = [
            self._demo_x_label,
            self.demo_x_input,
            self._demo_y_label,
            self.demo_y_input,
            self._demo_z_label,
            self.demo_z_input,
            self.demo_move_btn,
            self.demo_snap_btn,
            self.demo_live_check,
        ]

        demo_speed_row = QHBoxLayout()
        demo_speed_row.addWidget(QLabel("Cell motion speed:"))
        self.demo_speed_input = QDoubleSpinBox()
        self.demo_speed_input.setRange(0.1, 5.0)
        self.demo_speed_input.setValue(1.0)
        self.demo_speed_input.setSingleStep(0.1)
        self.demo_speed_input.setDecimals(1)
        self.demo_speed_input.setSuffix("x")
        self.demo_speed_input.valueChanged.connect(self._update_demo_speed)
        demo_speed_row.addWidget(self.demo_speed_input)
        demo_controls_layout.addLayout(demo_speed_row)

        self.demo_controls.setLayout(demo_controls_layout)
        self.demo_controls.setVisible(False)
        self.demo_controls.setEnabled(False)
        loading_shell_layout.addWidget(self.demo_controls)

        self.demo_live_timer = QTimer(self)
        self.demo_live_timer.setInterval(150)
        self.demo_live_timer.timeout.connect(self._update_demo_live_frame)

        # Wavelength control
        wl_row = QHBoxLayout()
        wl_row.addWidget(QLabel("Center \u03bb (nm):"))
        self.wl_current_label = QLabel("\u2014")
        self.wl_current_label.setStyleSheet("font-weight: bold;")
        wl_row.addWidget(self.wl_current_label)
        loading_layout.addLayout(wl_row)

        wl_set_row = QHBoxLayout()
        self.wl_input = QDoubleSpinBox()
        self.wl_input.setRange(0, 2000)
        self.wl_input.setDecimals(2)
        self.wl_input.setValue(785.0)
        self.wl_input.setSuffix(" nm")
        self.wl_update_btn = QPushButton("Update \u03bb")
        self.wl_update_btn.setEnabled(False)
        self.wl_update_btn.clicked.connect(self.update_wavelength)
        wl_set_row.addWidget(self.wl_input, 2)
        wl_set_row.addWidget(self.wl_update_btn, 1)
        loading_layout.addLayout(wl_set_row)

        # Grating control
        grating_row = QHBoxLayout()
        grating_row.addWidget(QLabel("Grating:"))
        self.grating_combo = QComboBox()
        self.grating_combo.setEnabled(False)
        self.grating_update_btn = QPushButton("Update grating")
        self.grating_update_btn.setEnabled(False)
        self.grating_update_btn.clicked.connect(self.update_grating)
        grating_row.addWidget(self.grating_combo, 2)
        grating_row.addWidget(self.grating_update_btn, 1)
        loading_layout.addLayout(grating_row)

        self.connect_btn = QPushButton("Restart demonstration")
        self.disconnect_btn = QPushButton("Disconnect")
        self.reload_tf_btn = QPushButton("Reload transformer")
        self.disconnect_btn.setEnabled(False)
        self.reload_tf_btn.setEnabled(False)
        self.connect_btn.clicked.connect(self.connect)
        self.disconnect_btn.clicked.connect(self.disconnect)
        self.reload_tf_btn.clicked.connect(self.reload_transformer)

        loading_layout.addWidget(self.reload_tf_btn)
        loading_shell_layout.addWidget(self.connect_btn)
        loading_shell_layout.addWidget(self.disconnect_btn)

        loading_box.setLayout(loading_shell_layout)

        # ================= COLLECT SPECTRUM SECTION =================
        raman_box = make_collapsible(
            "Collect spectra using points layer", expanded=False
        )
        self.raman_box = raman_box
        raman_layout = QVBoxLayout()

        exp_row = QHBoxLayout()
        exp_row.addWidget(QLabel("Exposure (ms):"))
        self.exposure_input = QDoubleSpinBox()
        self.exposure_input.setRange(1, 1_000_000)
        self.exposure_input.setValue(1000)
        self.exposure_input.setDecimals(1)
        exp_row.addWidget(self.exposure_input)
        raman_layout.addLayout(exp_row)

        n_row = QHBoxLayout()
        n_row.addWidget(QLabel("N (repeats, >=2):"))
        self.n_input = QSpinBox()
        self.n_input.setRange(2, 50_000)
        self.n_input.setValue(3)
        self.n_input.setToolTip(
            "Finite collections require at least 2 repeats; RACER "
            "calibration stores require at least 3, and many more are "
            "recommended."
        )
        n_row.addWidget(self.n_input)
        raman_layout.addLayout(n_row)

        self.live_collect_check = QCheckBox(
            "Live: acquire and refresh until stopped"
        )
        self.live_collect_check.toggled.connect(
            self._update_collect_live_fields
        )
        raman_layout.addWidget(self.live_collect_check)

        read_mode_row = QHBoxLayout()
        read_mode_row.addWidget(QLabel("Read mode:"))
        self.collect_read_mode_combo = QComboBox()
        self.collect_read_mode_combo.addItem(
            "Full vertical binning (FVB)", "fvb"
        )
        self.collect_read_mode_combo.addItem("Single-track", "single_track")
        self.collect_read_mode_combo.addItem("Image", "image")
        self.collect_read_mode_combo.setCurrentIndex(0)
        read_mode_row.addWidget(self.collect_read_mode_combo)
        raman_layout.addLayout(read_mode_row)

        self.collect_single_track_controls = QWidget()
        single_track_layout = QVBoxLayout(self.collect_single_track_controls)
        single_track_layout.setContentsMargins(0, 0, 0, 0)
        track_center_row = QHBoxLayout()
        track_center_row.addWidget(QLabel("Track center (row):"))
        self.collect_track_center_input = QSpinBox()
        self.collect_track_center_input.setRange(0, 65_535)
        self.collect_track_center_input.setValue(185)
        track_center_row.addWidget(self.collect_track_center_input)
        single_track_layout.addLayout(track_center_row)
        track_height_row = QHBoxLayout()
        track_height_row.addWidget(QLabel("Track height (rows):"))
        self.collect_track_height_input = QSpinBox()
        self.collect_track_height_input.setRange(2, 65_535)
        self.collect_track_height_input.setValue(140)
        track_height_row.addWidget(self.collect_track_height_input)
        single_track_layout.addLayout(track_height_row)
        raman_layout.addWidget(self.collect_single_track_controls)
        self.collect_single_track_controls.hide()
        self.collect_read_mode_combo.currentIndexChanged.connect(
            self._update_collect_read_mode_fields
        )
        raman_box.toggled.connect(self._update_collect_read_mode_fields)

        save_row = QHBoxLayout()
        save_row.addWidget(QLabel("Save as (blank = don't save):"))
        self.collect_save_input = QLineEdit()
        self.collect_save_input.setPlaceholderText(
            "base filename (one .zarr dataset)"
        )
        save_row.addWidget(self.collect_save_input)
        raman_layout.addLayout(save_row)

        self.collect_btn = QPushButton("Collect spectra at selected point")
        self.collect_btn.clicked.connect(self.collect_raman)
        raman_layout.addWidget(self.collect_btn)

        self.collect_dark_noise_btn = QPushButton("Collect dark noise")
        self.collect_dark_noise_btn.clicked.connect(self.collect_dark_noise)
        raman_layout.addWidget(self.collect_dark_noise_btn)

        raman_box.setLayout(raman_layout)

        # ================= LASER AIMING CALIBRATION SECTION =================
        calib_box = make_collapsible("Laser aiming calibration", expanded=False)
        self.calib_box = calib_box
        calib_layout = QVBoxLayout()

        cal_n_row = QHBoxLayout()
        cal_n_row.addWidget(QLabel("N (repeats):"))
        self.cal_n_input = QSpinBox()
        self.cal_n_input.setRange(1, 1000)
        self.cal_n_input.setValue(20)
        cal_n_row.addWidget(self.cal_n_input)
        calib_layout.addLayout(cal_n_row)

        cal_exp_row = QHBoxLayout()
        cal_exp_row.addWidget(QLabel("Exposure (ms):"))
        self.cal_exp_input = QDoubleSpinBox()
        self.cal_exp_input.setRange(1, 1_000_000)
        self.cal_exp_input.setValue(1000)
        self.cal_exp_input.setDecimals(1)
        cal_exp_row.addWidget(self.cal_exp_input)
        calib_layout.addLayout(cal_exp_row)

        cal_volts_row = QHBoxLayout()
        cal_volts_row.addWidget(QLabel("Max volts:"))
        self.cal_volts_input = QDoubleSpinBox()
        self.cal_volts_input.setRange(0.01, 10.0)
        self.cal_volts_input.setValue(1.8)
        self.cal_volts_input.setDecimals(2)
        self.cal_volts_input.setSingleStep(0.1)
        cal_volts_row.addWidget(self.cal_volts_input)
        calib_layout.addLayout(cal_volts_row)

        cal_grid_row = QHBoxLayout()
        cal_grid_row.addWidget(QLabel("Grid size:"))
        self.cal_grid_input = QSpinBox()
        self.cal_grid_input.setRange(2, 100)
        self.cal_grid_input.setValue(10)
        cal_grid_row.addWidget(self.cal_grid_input)
        calib_layout.addLayout(cal_grid_row)

        cal_thres_row = QHBoxLayout()
        cal_thres_row.addWidget(QLabel("Threshold:"))
        self.cal_thres_input = QDoubleSpinBox()
        self.cal_thres_input.setRange(0.0, 100.0)
        self.cal_thres_input.setValue(1.0)
        self.cal_thres_input.setDecimals(2)
        self.cal_thres_input.setSingleStep(0.1)
        cal_thres_row.addWidget(self.cal_thres_input)
        calib_layout.addLayout(cal_thres_row)

        self.calibrate_btn = QPushButton("Run calibration")
        self.calibrate_btn.clicked.connect(self.run_calibration)
        calib_layout.addWidget(self.calibrate_btn)

        # --- recalibration (shown when checked) ---
        self.recal_check = QCheckBox("Recalibration")
        self.recal_check.setChecked(False)
        self.recal_check.toggled.connect(self._toggle_recal_fields)
        calib_layout.addWidget(self.recal_check)

        self._recal_help = QLabel(
            "Opens manual selector on the last calibration dataset.\n"
            "Click points, Enter to advance, Backspace to go back,\n"
            "R to reset, N to mark as NaN. Close window when done,\n"
            "then click Save to write the new model."
        )
        self._recal_help.setWordWrap(True)
        calib_layout.addWidget(self._recal_help)
        model_name_row = QHBoxLayout()
        self._recal_model_name_label = QLabel("Model name:")
        model_name_row.addWidget(self._recal_model_name_label)
        self.model_name_input = QLineEdit()
        self.model_name_input.setPlaceholderText("model_2026-01-08")
        model_name_row.addWidget(self.model_name_input)
        calib_layout.addLayout(model_name_row)
        self.open_selector_btn = QPushButton("Open manual selector")
        self.open_selector_btn.clicked.connect(self.open_selector)
        calib_layout.addWidget(self.open_selector_btn)
        self.save_model_btn = QPushButton("Save recalibrated model")
        self.save_model_btn.clicked.connect(self.save_recalibration)
        calib_layout.addWidget(self.save_model_btn)

        # collect recal widgets so they can be hidden as a group
        self._recal_widgets = [
            self._recal_help,
            self._recal_model_name_label, self.model_name_input,
            self.open_selector_btn, self.save_model_btn,
        ]
        self._toggle_recal_fields(False)   # hidden until checked

        calib_box.setLayout(calib_layout)

        # ================= COLLECT REFERENCE SPECTRA SECTION =================
        ref_box = make_collapsible("Axial background scan", expanded=False)
        ref_layout = QVBoxLayout()

        ref_name_row = QHBoxLayout()
        ref_name_row.addWidget(QLabel("Name:"))
        self.ref_name_input = QLineEdit()
        self.ref_name_input.setPlaceholderText("testing")
        ref_name_row.addWidget(self.ref_name_input)
        ref_layout.addLayout(ref_name_row)

        ref_exp_row = QHBoxLayout()
        ref_exp_row.addWidget(QLabel("Exposure (ms):"))
        self.ref_exp_input = QDoubleSpinBox()
        self.ref_exp_input.setRange(1, 1_000_000)
        self.ref_exp_input.setValue(1000)
        self.ref_exp_input.setDecimals(1)
        ref_exp_row.addWidget(self.ref_exp_input)
        ref_layout.addLayout(ref_exp_row)

        ref_n_row = QHBoxLayout()
        ref_n_row.addWidget(QLabel("N (spectra per z):"))
        self.ref_n_input = QSpinBox()
        self.ref_n_input.setRange(1, 1000)
        self.ref_n_input.setValue(5)
        ref_n_row.addWidget(self.ref_n_input)
        ref_layout.addLayout(ref_n_row)

        ref_range_row = QHBoxLayout()
        ref_range_row.addWidget(QLabel("Search range (um):"))
        self.ref_range_input = QDoubleSpinBox()
        self.ref_range_input.setRange(0.1, 1000.0)
        self.ref_range_input.setValue(10)
        self.ref_range_input.setDecimals(1)
        ref_range_row.addWidget(self.ref_range_input)
        ref_layout.addLayout(ref_range_row)

        ref_pts_row = QHBoxLayout()
        ref_pts_row.addWidget(QLabel("Search pts:"))
        self.ref_pts_input = QSpinBox()
        self.ref_pts_input.setRange(2, 500)
        self.ref_pts_input.setValue(20)
        ref_pts_row.addWidget(self.ref_pts_input)
        ref_layout.addLayout(ref_pts_row)

        self.ref_collect_btn = QPushButton("Preview axial scan…")
        self.ref_collect_btn.clicked.connect(self.collect_reference)
        ref_layout.addWidget(self.ref_collect_btn)

        ref_box.setLayout(ref_layout)

        # ================= SPATIAL MAPPING SECTION =================
        scan_box = make_collapsible("Spatial mapping", expanded=False)
        scan_layout = QVBoxLayout()

        scan_hint = QLabel(
            "Select a Shapes ROI (rectangle, ellipse, or polygon), or a 2D "
            "Labels layer to scan all non-zero labels. Background is excluded."
        )
        scan_hint.setWordWrap(True)
        scan_layout.addWidget(scan_hint)

        scan_name_row = QHBoxLayout()
        scan_name_row.addWidget(QLabel("File name:"))
        self.scan_name_input = QLineEdit()
        self.scan_name_input.setPlaceholderText("scan_label")
        scan_name_row.addWidget(self.scan_name_input)
        scan_layout.addLayout(scan_name_row)

        scan_exp_row = QHBoxLayout()
        scan_exp_row.addWidget(QLabel("Raman exposure (ms):"))
        self.scan_exp_input = QDoubleSpinBox()
        self.scan_exp_input.setRange(1, 1_000_000)
        self.scan_exp_input.setValue(1000)
        self.scan_exp_input.setDecimals(1)
        scan_exp_row.addWidget(self.scan_exp_input)
        scan_layout.addLayout(scan_exp_row)

        scan_layout.addWidget(self._make_scan_sampling_controls())

        scan_z_row = QHBoxLayout()
        scan_z_row.addWidget(QLabel("Z offset (um):"))
        self.scan_z_input = QDoubleSpinBox()
        self.scan_z_input.setRange(-1000, 1000)
        self.scan_z_input.setValue(4)
        self.scan_z_input.setDecimals(2)
        self.scan_z_input.setSingleStep(0.5)
        scan_z_row.addWidget(self.scan_z_input)
        scan_layout.addLayout(scan_z_row)

        # Z-scan option
        self.scan_zscan_check = QCheckBox("Z-scan (multi-plane Raman)")
        self.scan_zscan_check.setChecked(False)
        self.scan_zscan_check.toggled.connect(self._toggle_zscan_fields)
        scan_layout.addWidget(self.scan_zscan_check)

        self.scan_zrange_row = QHBoxLayout()
        self._zscan_range_label = QLabel("Z range (+/- um):")
        self.scan_zrange_row.addWidget(self._zscan_range_label)
        self.scan_zrange_input = QDoubleSpinBox()
        self.scan_zrange_input.setRange(0.1, 1000.0)
        self.scan_zrange_input.setValue(5.0)
        self.scan_zrange_input.setDecimals(1)
        self.scan_zrange_input.setSingleStep(0.5)
        self.scan_zrange_row.addWidget(self.scan_zrange_input)
        scan_layout.addLayout(self.scan_zrange_row)

        self.scan_zsteps_row = QHBoxLayout()
        self._zscan_steps_label = QLabel("Z steps:")
        self.scan_zsteps_row.addWidget(self._zscan_steps_label)
        self.scan_zsteps_input = QSpinBox()
        self.scan_zsteps_input.setRange(2, 500)
        self.scan_zsteps_input.setValue(10)
        self.scan_zsteps_row.addWidget(self.scan_zsteps_input)
        scan_layout.addLayout(self.scan_zsteps_row)

        # Hide z-scan fields initially
        self._zscan_range_label.setVisible(False)
        self.scan_zrange_input.setVisible(False)
        self._zscan_steps_label.setVisible(False)
        self.scan_zsteps_input.setVisible(False)

        scan_layout.addWidget(QLabel(
            "Extra channels (BF is always captured before & after):"
        ))
        self.channel_rows_layout = QVBoxLayout()
        scan_layout.addLayout(self.channel_rows_layout)
        self.channel_rows = []

        self.add_channel_btn = QPushButton("+ Add channel")
        self.add_channel_btn.clicked.connect(self._add_channel_row)
        scan_layout.addWidget(self.add_channel_btn)

        self.scan_btn = QPushButton("Preview grid scan…")
        self.scan_btn.clicked.connect(self.run_grid_scan)
        scan_layout.addWidget(self.scan_btn)

        scan_box.setLayout(scan_layout)

        # ================= GENERATE STAGE GRID SECTION =================
        grid_box = make_collapsible("Generate stage grid", expanded=False)
        self.grid_box = grid_box
        grid_layout = QVBoxLayout()

        grid_layout.addWidget(QLabel(
            "Creates a grid of stage positions around the CURRENT stage XY,\n"
            "each carrying the same single fixed point (non-batch)."
        ))

        grid_af_row = QHBoxLayout()
        grid_af_row.addWidget(QLabel("Autofocus object:"))
        self.grid_af_combo = QComboBox()
        self.grid_af_combo.addItems(
            ["None", "laser", "software", "quartz", "glass", "cell"]
        )
        grid_af_row.addWidget(self.grid_af_combo)
        grid_layout.addLayout(grid_af_row)
        # let the grid combo also drive the MDA autofocus-field visibility
        self.grid_af_combo.currentTextChanged.connect(self._toggle_autofocus_fields)

        # Fixed point in image (pixel) coordinates -- same point at every FOV.
        fovx_row = QHBoxLayout()
        fovx_row.addWidget(QLabel("FOV x (px):"))
        self.grid_fovx_input = QSpinBox()
        self.grid_fovx_input.setRange(0, 100000)
        self.grid_fovx_input.setValue(256)
        fovx_row.addWidget(self.grid_fovx_input)
        grid_layout.addLayout(fovx_row)

        fovy_row = QHBoxLayout()
        fovy_row.addWidget(QLabel("FOV y (px):"))
        self.grid_fovy_input = QSpinBox()
        self.grid_fovy_input.setRange(0, 100000)
        self.grid_fovy_input.setValue(256)
        fovy_row.addWidget(self.grid_fovy_input)
        grid_layout.addLayout(fovy_row)

        # Stage grid extent / spacing (real stage units, +/- range about current).
        xr_row = QHBoxLayout()
        xr_row.addWidget(QLabel("X range (+/- um):"))
        self.grid_xrange_input = QDoubleSpinBox()
        self.grid_xrange_input.setRange(0.0, 1_000_000)
        self.grid_xrange_input.setValue(100.0)
        self.grid_xrange_input.setDecimals(2)
        self.grid_xrange_input.setSingleStep(10.0)
        xr_row.addWidget(self.grid_xrange_input)
        grid_layout.addLayout(xr_row)

        yr_row = QHBoxLayout()
        yr_row.addWidget(QLabel("Y range (+/- um):"))
        self.grid_yrange_input = QDoubleSpinBox()
        self.grid_yrange_input.setRange(0.0, 1_000_000)
        self.grid_yrange_input.setValue(100.0)
        self.grid_yrange_input.setDecimals(2)
        self.grid_yrange_input.setSingleStep(10.0)
        yr_row.addWidget(self.grid_yrange_input)
        grid_layout.addLayout(yr_row)

        xs_row = QHBoxLayout()
        xs_row.addWidget(QLabel("X step (um):"))
        self.grid_xstep_input = QDoubleSpinBox()
        self.grid_xstep_input.setRange(0.01, 1_000_000)
        self.grid_xstep_input.setValue(50.0)
        self.grid_xstep_input.setDecimals(2)
        self.grid_xstep_input.setSingleStep(5.0)
        xs_row.addWidget(self.grid_xstep_input)
        grid_layout.addLayout(xs_row)

        ys_row = QHBoxLayout()
        ys_row.addWidget(QLabel("Y step (um):"))
        self.grid_ystep_input = QDoubleSpinBox()
        self.grid_ystep_input.setRange(0.01, 1_000_000)
        self.grid_ystep_input.setValue(50.0)
        self.grid_ystep_input.setDecimals(2)
        self.grid_ystep_input.setSingleStep(5.0)
        ys_row.addWidget(self.grid_ystep_input)
        grid_layout.addLayout(ys_row)

        # Number of identical points placed per position (>=2 for the DAQ,
        # which needs at least 2 samples per channel).
        reps_row = QHBoxLayout()
        reps_row.addWidget(QLabel("Repeats (points per position, >=2):"))
        self.grid_repeats_input = QSpinBox()
        self.grid_repeats_input.setRange(2, 1000)
        self.grid_repeats_input.setValue(2)
        reps_row.addWidget(self.grid_repeats_input)
        grid_layout.addLayout(reps_row)

        # Skip the slow per-position BF pre-scan; use a zero-memory blank
        # placeholder layer to establish dims instead.
        self.grid_blank_check = QCheckBox("Skip BF pre-scan (use blank images)")
        self.grid_blank_check.setChecked(True)
        grid_layout.addWidget(self.grid_blank_check)
        self.run_grid_sel_btn = QPushButton("Generate grid")
        self.run_grid_sel_btn.clicked.connect(self.run_grid_selection)
        grid_layout.addWidget(self.run_grid_sel_btn)

        grid_box.setLayout(grid_layout)

        # ================= AUTOMATED CELL SELECTION SECTION =================
        self.sel_box = make_collapsible("Automated cell selection", expanded=False)
        sel_box = self.sel_box
        sel_layout = QVBoxLayout()

        sel_layout.addWidget(QLabel("Mask region (shared by both buttons):"))

        cy_row = QHBoxLayout()
        cy_row.addWidget(QLabel("Center Y:"))
        self.sel_cy_input = QSpinBox()
        self.sel_cy_input.setRange(0, 100000)
        self.sel_cy_input.setValue(256)
        cy_row.addWidget(self.sel_cy_input)
        sel_layout.addLayout(cy_row)

        cx_row = QHBoxLayout()
        cx_row.addWidget(QLabel("Center X:"))
        self.sel_cx_input = QSpinBox()
        self.sel_cx_input.setRange(0, 100000)
        self.sel_cx_input.setValue(256)
        cx_row.addWidget(self.sel_cx_input)
        sel_layout.addLayout(cx_row)

        r_row = QHBoxLayout()
        r_row.addWidget(QLabel("Radius:"))
        self.sel_r_input = QSpinBox()
        self.sel_r_input.setRange(1, 100000)
        self.sel_r_input.setValue(100)
        r_row.addWidget(self.sel_r_input)
        sel_layout.addLayout(r_row)

        mask_btn_row = QHBoxLayout()
        self.add_mask_btn = QPushButton("Add mask")
        self.add_mask_btn.clicked.connect(self.add_mask)
        self.click_center_btn = QPushButton("Click to center")
        self.click_center_btn.setCheckable(True)
        self.click_center_btn.toggled.connect(self._toggle_click_to_center)
        mask_btn_row.addWidget(self.add_mask_btn)
        mask_btn_row.addWidget(self.click_center_btn)
        sel_layout.addLayout(mask_btn_row)

        sel_layout.addWidget(QLabel("Automated point selection:"))

        af_row = QHBoxLayout()
        af_row.addWidget(QLabel("Autofocus object:"))
        self.sel_af_combo = QComboBox()
        self.sel_af_combo.addItems(
            ["laser", "software", "quartz", "glass", "cell", "None"]
        )
        af_row.addWidget(self.sel_af_combo)
        sel_layout.addLayout(af_row)

        npf_row = QHBoxLayout()
        npf_row.addWidget(QLabel("N per FOV:"))
        self.sel_npf_input = QSpinBox()
        self.sel_npf_input.setRange(1, 1000)
        self.sel_npf_input.setValue(6)
        npf_row.addWidget(self.sel_npf_input)
        sel_layout.addLayout(npf_row)

        # Center-cell mode: split each FOV into one new stage position per
        # detected cell, each shifted so that cell sits exactly at center.
        self.sel_center_cell_check = QCheckBox(
            "Center cell (split FOV into one position per cell, centered)"
        )
        self.sel_center_cell_check.setChecked(False)
        sel_layout.addWidget(self.sel_center_cell_check)

        shape_row = QHBoxLayout()
        shape_row.addWidget(QLabel("Aiming pattern:"))
        self.sel_shape_combo = QComboBox()
        self.sel_shape_combo.addItems(["Square", "Circle"])
        shape_row.addWidget(self.sel_shape_combo)
        sel_layout.addLayout(shape_row)

        sq_size_row = QHBoxLayout()
        sq_size_row.addWidget(QLabel("Pattern size (px):"))
        self.sel_sqsize_input = QDoubleSpinBox()
        self.sel_sqsize_input.setRange(0.0, 10000.0)
        self.sel_sqsize_input.setValue(30)
        self.sel_sqsize_input.setDecimals(1)
        self.sel_sqsize_input.setSingleStep(1.0)
        sq_size_row.addWidget(self.sel_sqsize_input)
        sel_layout.addLayout(sq_size_row)

        sq_n_row = QHBoxLayout()
        sq_n_row.addWidget(QLabel("N_x (subpoints):"))
        self.sel_sqn_input = QSpinBox()
        self.sel_sqn_input.setRange(1, 100)
        self.sel_sqn_input.setValue(1)
        sq_n_row.addWidget(self.sel_sqn_input)
        sel_layout.addLayout(sq_n_row)


        bkd_row = QHBoxLayout()
        bkd_row.addWidget(QLabel("Background distance (px):"))
        self.sel_bkd_input = QDoubleSpinBox()
        self.sel_bkd_input.setRange(0.0, 1_000_000.0)
        self.sel_bkd_input.setValue(80)
        self.sel_bkd_input.setDecimals(1)
        bkd_row.addWidget(self.sel_bkd_input)
        sel_layout.addLayout(bkd_row)

        batch_row = QHBoxLayout()
        batch_row.addWidget(QLabel("Integrated batch collection:"))
        self.sel_batch_combo = QComboBox()
        self.sel_batch_combo.addItems(["False", "True"])
        batch_row.addWidget(self.sel_batch_combo)
        sel_layout.addLayout(batch_row)

        sel_cp_row = QHBoxLayout()
        sel_cp_row.addWidget(QLabel("Cellpose model:"))
        self.sel_cellpose_combo = QComboBox()
        try:
            from cellpose import models as _cp_models
            _sel_model_names = list(_cp_models.MODEL_NAMES)
        except Exception:
            _sel_model_names = ["cyto2"]
        self.sel_cellpose_combo.addItems(_sel_model_names)
        if "cyto2" in _sel_model_names:
            self.sel_cellpose_combo.setCurrentText("cyto2")
        sel_cp_row.addWidget(self.sel_cellpose_combo)
        sel_layout.addLayout(sel_cp_row)

        self.sel_suppress_pillars_check = QCheckBox(
            "Exclude rectangular trap pillars from cell targets"
        )
        self.sel_suppress_pillars_check.setChecked(False)
        sel_layout.addWidget(self.sel_suppress_pillars_check)

        self.sel_constrain_trenches_check = QCheckBox(
            "Select cells only inside learned trapezoid trenches (Bud model)"
        )
        self.sel_constrain_trenches_check.setChecked(False)
        self.sel_constrain_trenches_check.toggled.connect(self.sel_cellpose_combo.setDisabled)
        self.sel_constrain_trenches_check.setToolTip(
            "Within the circular selection region, use the bundled Bud model "
            "on each registered trench, keep its native outlines, "
            "and place background outside the left outer device wall, "
            "using nearby pixels outside the circle when necessary."
        )
        sel_layout.addWidget(self.sel_constrain_trenches_check)
        add_trench_selection_filter_controls(self, sel_layout)

        self.run_selection_btn = QPushButton("Run automated selection")
        self.run_selection_btn.clicked.connect(self.run_automated_selection)
        sel_layout.addWidget(self.run_selection_btn)

        add_trench_fov_controls(self, sel_layout)

        refine_scale_row = QHBoxLayout()
        refine_scale_row.addWidget(QLabel("Refinement scale:"))
        self.refine_scale_input = QSpinBox()
        self.refine_scale_input.setRange(1, 16)
        self.refine_scale_input.setValue(4)
        refine_scale_row.addWidget(self.refine_scale_input)
        sel_layout.addLayout(refine_scale_row)

        self.refine_cell_points_btn = QPushButton(
            "Refine cell points to centers"
        )
        self.refine_cell_points_btn.clicked.connect(
            self.refine_selected_cell_points
        )
        sel_layout.addWidget(self.refine_cell_points_btn)

        manual_row = QHBoxLayout()
        self.run_manual_btn = QPushButton("Manual selection")
        self.run_manual_btn.clicked.connect(self.run_manual_selection)
        self.center_manual_btn = QPushButton("Center clicked cells")
        self.center_manual_btn.clicked.connect(self.center_manual_cells)
        manual_row.addWidget(self.run_manual_btn)
        manual_row.addWidget(self.center_manual_btn)
        sel_layout.addLayout(manual_row)

        sel_box.setLayout(sel_layout)

        # ================= RUN RAMAN MDA SECTION =================
        mda_box = make_collapsible("Run Raman MDA", expanded=False)
        self.mda_box = mda_box
        mda_layout = QVBoxLayout()
        self.mda_advanced_box = make_collapsible("Advanced", expanded=False)
        self.mda_advanced_box.setToolTip(
            "Show autofocus, position, tracking, and refocus settings. "
            "Collapsing this section keeps your settings."
        )
        mda_advanced_layout = QVBoxLayout()

        mda_layout.addWidget(QLabel(
            "Run automated cell selection first; this uses its sources "
            "& autofocus_p."
        ))

        mda_dir_row = QHBoxLayout()
        mda_dir_row.addWidget(QLabel("Writer output dir:"))
        self.mda_dir_input = QLineEdit()
        self.mda_dir_input.setText("data/run")
        mda_dir_row.addWidget(self.mda_dir_input)
        mda_layout.addLayout(mda_dir_row)

        afp_row = QHBoxLayout()
        afp_row.addWidget(QLabel("Autofocus positions:"))
        self.mda_afp_input = QLineEdit()
        self.mda_afp_input.setText("")
        self.mda_afp_input.setPlaceholderText(
            "N=every Nth; commas=exact; blank=selection"
        )
        afp_row.addWidget(self.mda_afp_input)
        mda_advanced_layout.addLayout(afp_row)

        imgp_row = QHBoxLayout()
        imgp_row.addWidget(QLabel("Imaging positions:"))
        self.mda_imgp_input = QLineEdit()
        self.mda_imgp_input.setText("")
        self.mda_imgp_input.setPlaceholderText(
            "N=every Nth; commas=exact; blank=selection"
        )
        imgp_row.addWidget(self.mda_imgp_input)
        mda_advanced_layout.addLayout(imgp_row)

        raman_off_row = QHBoxLayout()
        raman_off_row.addWidget(QLabel("Raman glass offset (um):"))
        self.mda_raman_off_input = QDoubleSpinBox()
        self.mda_raman_off_input.setRange(-1000, 1000)
        self.mda_raman_off_input.setValue(5.0)
        self.mda_raman_off_input.setDecimals(2)
        self.mda_raman_off_input.setSingleStep(0.1)
        raman_off_row.addWidget(self.mda_raman_off_input)
        mda_layout.addLayout(raman_off_row)

        af_range_row = QHBoxLayout()
        self._af_range_label = QLabel("Autofocus search range:")
        af_range_row.addWidget(self._af_range_label)
        self.mda_af_range_input = QDoubleSpinBox()
        self.mda_af_range_input.setRange(0.1, 1000)
        self.mda_af_range_input.setValue(6)
        self.mda_af_range_input.setDecimals(2)
        self.mda_af_range_input.setSingleStep(0.5)
        af_range_row.addWidget(self.mda_af_range_input)
        mda_advanced_layout.addLayout(af_range_row)

        af_reject_row = QHBoxLayout()
        self._af_reject_label = QLabel("Maximum autofocus Z jump (um):")
        af_reject_row.addWidget(self._af_reject_label)
        self.mda_af_reject_input = QDoubleSpinBox()
        self.mda_af_reject_input.setRange(0.1, 1000)
        self.mda_af_reject_input.setValue(DEFAULT_MAX_AUTOFOCUS_Z_SHIFT_UM)
        self.mda_af_reject_input.setDecimals(2)
        self.mda_af_reject_input.setSingleStep(0.5)
        af_reject_row.addWidget(self.mda_af_reject_input)
        mda_advanced_layout.addLayout(af_reject_row)

        # Coarse autofocus search points (all autofocus objects)
        search_pts_row = QHBoxLayout()
        self._search_pts_label = QLabel("Autofocus search pts:")
        search_pts_row.addWidget(self._search_pts_label)
        self.mda_search_pts_input = QSpinBox()
        self.mda_search_pts_input.setRange(2, 500)
        self.mda_search_pts_input.setValue(8)
        search_pts_row.addWidget(self.mda_search_pts_input)
        mda_advanced_layout.addLayout(search_pts_row)

        laser_exposure_row = QHBoxLayout()
        self._laser_af_exposure_label = QLabel("Laser autofocus camera exposure (ms):")
        laser_exposure_row.addWidget(self._laser_af_exposure_label)
        self.mda_laser_af_exposure_input = QDoubleSpinBox()
        self.mda_laser_af_exposure_input.setDecimals(3)
        self.mda_laser_af_exposure_input.setRange(0.001, 1_000_000)
        self.mda_laser_af_exposure_input.setSingleStep(0.01)
        self.mda_laser_af_exposure_input.setValue(DEFAULT_LASER_AUTOFOCUS_EXPOSURE_MS)
        laser_exposure_row.addWidget(self.mda_laser_af_exposure_input)
        mda_advanced_layout.addLayout(laser_exposure_row)

        # Laser autofocus FINE scan range
        fine_range_row = QHBoxLayout()
        self._fine_range_label = QLabel("Laser fine search range (+/- um):")
        fine_range_row.addWidget(self._fine_range_label)
        self.mda_fine_range_input = QDoubleSpinBox()
        self.mda_fine_range_input.setRange(0.1, 1000)
        self.mda_fine_range_input.setValue(1.5)
        self.mda_fine_range_input.setDecimals(2)
        self.mda_fine_range_input.setSingleStep(0.5)
        fine_range_row.addWidget(self.mda_fine_range_input)
        mda_advanced_layout.addLayout(fine_range_row)

        # Laser autofocus FINE scan points
        fine_pts_row = QHBoxLayout()
        self._fine_pts_label = QLabel("Laser fine search pts:")
        fine_pts_row.addWidget(self._fine_pts_label)
        self.mda_fine_pts_input = QSpinBox()
        self.mda_fine_pts_input.setRange(2, 500)
        self.mda_fine_pts_input.setValue(8)
        fine_pts_row.addWidget(self.mda_fine_pts_input)
        mda_advanced_layout.addLayout(fine_pts_row)

        # Show/hide autofocus fields based on the selected autofocus object.
        self.sel_af_combo.currentTextChanged.connect(self._toggle_autofocus_fields)
        self._toggle_autofocus_fields(self.sel_af_combo.currentText())

        # Segment-and-track toggle (independent of autofocus)
        self.mda_seg_track_check = QCheckBox(
            "Segment and track (update aiming)"
        )
        self.mda_seg_track_check.setChecked(False)
        self.mda_seg_track_check.toggled.connect(self._toggle_seg_track_fields)
        mda_advanced_layout.addWidget(self.mda_seg_track_check)
        self.mda_auto_add_cells_check = QCheckBox(
            "Automatically add new cells"
        )
        self.mda_auto_add_cells_check.setChecked(False)
        mda_advanced_layout.addWidget(self.mda_auto_add_cells_check)
        self.mda_suppress_pillars_check = QCheckBox(
            "Exclude rectangular trap pillars from cell targets"
        )
        self.mda_suppress_pillars_check.setChecked(False)
        mda_advanced_layout.addWidget(self.mda_suppress_pillars_check)
        self.mda_constrain_trenches_check = QCheckBox(
            "Constrain cells to learned trapezoid trenches (Bud model)"
        )
        self.mda_constrain_trenches_check.setChecked(False)
        self.mda_constrain_trenches_check.setToolTip(
            "Use the bundled Bud model at native resolution and track cells "
            "relative to the registered trench walls."
        )
        self.mda_constrain_trenches_check.toggled.connect(
            self._toggle_trench_crop_control
        )
        mda_advanced_layout.addWidget(self.mda_constrain_trenches_check)
        # Seg-track options (shown only when the box is checked)
        max_move_row = QHBoxLayout()
        self._max_move_label = QLabel("Maximum tracking movement (px):")
        max_move_row.addWidget(self._max_move_label)
        self.mda_max_move_input = QDoubleSpinBox()
        self.mda_max_move_input.setRange(0.1, 10000.0)
        self.mda_max_move_input.setDecimals(1)
        self.mda_max_move_input.setSingleStep(1.0)
        self.mda_max_move_input.setValue(DEFAULT_MAX_TRACKING_MOVEMENT_PX)
        max_move_row.addWidget(self.mda_max_move_input)
        mda_advanced_layout.addLayout(max_move_row)
        seg_ch_row = QHBoxLayout()
        self._seg_ch_label = QLabel("Segment channel:")
        seg_ch_row.addWidget(self._seg_ch_label)
        self.mda_seg_ch_combo = QComboBox()
        self.mda_seg_ch_combo.addItem("BF")
        seg_ch_row.addWidget(self.mda_seg_ch_combo)
        mda_advanced_layout.addLayout(seg_ch_row)
        seg_scale_row = QHBoxLayout()
        self._seg_scale_label = QLabel("Image rescale factor:")
        seg_scale_row.addWidget(self._seg_scale_label)
        self.mda_seg_scale_input = QDoubleSpinBox()
        self.mda_seg_scale_input.setRange(1.0, 100.0)
        self.mda_seg_scale_input.setValue(2.0)
        self.mda_seg_scale_input.setDecimals(1)
        self.mda_seg_scale_input.setSingleStep(0.5)
        seg_scale_row.addWidget(self.mda_seg_scale_input)
        mda_advanced_layout.addLayout(seg_scale_row)
        
        # Cellpose model dropdown
        seg_model_row = QHBoxLayout()
        self._seg_model_label = QLabel("Cellpose model:")
        seg_model_row.addWidget(self._seg_model_label)
        self.mda_seg_model_combo = QComboBox()
        try:
            from cellpose import models as _cp_models
            model_names = list(_cp_models.MODEL_NAMES)
        except Exception:
            model_names = ["cyto2"]
        self.mda_seg_model_combo.addItems(model_names)
        if "cyto2" in model_names:
            self.mda_seg_model_combo.setCurrentText("cyto2")
        seg_model_row.addWidget(self.mda_seg_model_combo)
        mda_advanced_layout.addLayout(seg_model_row)
        # Crop-around-mask dropdown
        seg_crop_row = QHBoxLayout()
        self._seg_crop_label = QLabel("Crop image around mask:")
        seg_crop_row.addWidget(self._seg_crop_label)
        self.mda_seg_crop_combo = QComboBox()
        self.mda_seg_crop_combo.addItems(["True", "False"])
        seg_crop_row.addWidget(self.mda_seg_crop_combo)
        mda_advanced_layout.addLayout(seg_crop_row)
        # Tracking config file
        seg_track_cfg_row = QHBoxLayout()
        self._seg_track_cfg_label = QLabel("Tracking config (.json):")
        seg_track_cfg_row.addWidget(self._seg_track_cfg_label)
        self.mda_track_cfg_input = QLineEdit()
        self.mda_track_cfg_input.setText("particle_config.json")
        self.mda_track_cfg_input.setPlaceholderText("particle_config.json")
        self._seg_track_cfg_browse = QPushButton("...")
        self._seg_track_cfg_browse.setFixedWidth(30)
        self._seg_track_cfg_browse.clicked.connect(self.browse_tracking_cfg)
        seg_track_cfg_row.addWidget(self.mda_track_cfg_input)
        seg_track_cfg_row.addWidget(self._seg_track_cfg_browse)
        mda_advanced_layout.addLayout(seg_track_cfg_row)
        # hidden until seg-track is checked
        self._toggle_seg_track_fields(False)

        mda_exp_row = QHBoxLayout()
        mda_exp_row.addWidget(QLabel("Exposure per cell (ms):"))
        self.mda_exp_input = QDoubleSpinBox()
        self.mda_exp_input.setRange(1, 1_000_000)
        self.mda_exp_input.setValue(1000)
        self.mda_exp_input.setDecimals(1)
        mda_exp_row.addWidget(self.mda_exp_input)
        mda_layout.addLayout(mda_exp_row)

        loops_row = QHBoxLayout()
        loops_row.addWidget(QLabel("Loops (time points):"))
        self.mda_loops_input = QSpinBox()
        self.mda_loops_input.setRange(1, 1_000_000)
        self.mda_loops_input.setValue(100)
        loops_row.addWidget(self.mda_loops_input)
        mda_layout.addLayout(loops_row)

        interval_row = QHBoxLayout()
        interval_row.addWidget(QLabel("Interval (s):"))
        self.mda_interval_input = QDoubleSpinBox()
        self.mda_interval_input.setRange(0.0, 1_000_000)
        self.mda_interval_input.setValue(600)
        self.mda_interval_input.setDecimals(1)
        interval_row.addWidget(self.mda_interval_input)
        mda_layout.addLayout(interval_row)

        # Refocus / re-segment cadence: run autofocus AND segment-and-track
        # only every Nth timepoint (1 = every timepoint).
        refocus_row = QHBoxLayout()
        refocus_row.addWidget(QLabel("Refocus & segment every (timepoints):"))
        self.mda_refocus_input = QSpinBox()
        self.mda_refocus_input.setRange(1, 1_000_000)
        self.mda_refocus_input.setValue(1)
        refocus_row.addWidget(self.mda_refocus_input)
        mda_advanced_layout.addLayout(refocus_row)

        raman_interval_row = QHBoxLayout()
        raman_interval_row.addWidget(QLabel("Collect cell Raman every (time points):"))
        self.mda_raman_interval_input = QSpinBox()
        self.mda_raman_interval_input.setRange(1, 1_000_000)
        self.mda_raman_interval_input.setValue(1)
        raman_interval_row.addWidget(self.mda_raman_interval_input)
        mda_advanced_layout.addLayout(raman_interval_row)

        zrel_row = QHBoxLayout()
        zrel_row.addWidget(QLabel("Z relative (comma-sep um):"))
        self.mda_zrel_input = QLineEdit()
        self.mda_zrel_input.setText("0, 4")
        self.mda_zrel_input.setPlaceholderText("e.g. 0, 3.33")
        zrel_row.addWidget(self.mda_zrel_input)
        mda_layout.addLayout(zrel_row)

        rz_row = QHBoxLayout()
        rz_row.addWidget(QLabel("Raman z indices:"))
        self.mda_rz_input = QLineEdit()
        self.mda_rz_input.setText("0")
        self.mda_rz_input.setPlaceholderText("e.g. 0, 1")
        rz_row.addWidget(self.mda_rz_input)
        mda_layout.addLayout(rz_row)

        mda_layout.addWidget(QLabel(
            "Extra fluorescence channels (added to the sequence):"
        ))
        self.mda_channel_rows_layout = QVBoxLayout()
        mda_layout.addLayout(self.mda_channel_rows_layout)

        self.mda_add_channel_btn = QPushButton("+ Add channel")
        self.mda_add_channel_btn.clicked.connect(
            lambda: self._add_mda_channel_row()
        )
        mda_layout.addWidget(self.mda_add_channel_btn)

        self.mda_advanced_box.setLayout(mda_advanced_layout)
        mda_layout.addWidget(self.mda_advanced_box)

        mda_btns_row = QHBoxLayout()
        self.run_mda_btn = QPushButton("Run Raman MDA")
        self.run_mda_btn.clicked.connect(self.run_raman_mda)
        self.stop_mda_btn = QPushButton("Stop")
        self.stop_mda_btn.clicked.connect(self.stop_raman_mda)
        mda_btns_row.addWidget(self.run_mda_btn, 3)
        mda_btns_row.addWidget(self.stop_mda_btn, 1)

        mda_layout.addLayout(mda_btns_row)

        mda_box.setLayout(mda_layout)

        # ================= DATASET TOOLS SECTION =================
        dataset_box = make_collapsible("Dataset tools", expanded=False)
        self.dataset_box = dataset_box
        dataset_layout = QVBoxLayout()
        self.gen_dataset_btn = QPushButton("Generate dataset")
        self.gen_dataset_btn.clicked.connect(self.generate_dataset)
        dataset_layout.addWidget(self.gen_dataset_btn)
        dataset_box.setLayout(dataset_layout)

        # ================= PIXEL-TO-STAGE CALIBRATION SECTION =================
        px2stage_box = make_collapsible(
            "Pixel-to-stage calibration", expanded=False
        )
        self.px2stage_box = px2stage_box
        px2stage_layout = QVBoxLayout()
        self.px2stage_check = QCheckBox("Enable calibration tools")
        self.px2stage_check.setChecked(False)
        self.px2stage_check.toggled.connect(self._toggle_px2stage_fields)
        px2stage_layout.addWidget(self.px2stage_check)

        self._px2s_help = QLabel(
            "Pick the same feature at each grid position to fit a "
            "pixel-to-stage Vandermonde model. Stage XY comes from the "
            "dataset's useq_sequence attribute."
        )
        self._px2s_help.setWordWrap(True)
        px2stage_layout.addWidget(self._px2s_help)

        px2s_ds_row = QHBoxLayout()
        self._px2s_ds_label = QLabel("Dataset (.zarr):")
        px2s_ds_row.addWidget(self._px2s_ds_label)
        self.px2stage_ds_path = QLineEdit()
        self.px2stage_ds_path.setPlaceholderText("data/dataset/ds_run_7.zarr")
        self._px2s_ds_browse = QPushButton("...")
        self._px2s_ds_browse.setFixedWidth(30)
        self._px2s_ds_browse.clicked.connect(self.browse_px2stage_ds)
        px2s_ds_row.addWidget(self.px2stage_ds_path)
        px2s_ds_row.addWidget(self._px2s_ds_browse)
        px2stage_layout.addLayout(px2s_ds_row)

        px2s_deg_row = QHBoxLayout()
        self._px2s_deg_label = QLabel("Vandermonde degree:")
        px2s_deg_row.addWidget(self._px2s_deg_label)
        self.px2stage_degree_input = QSpinBox()
        self.px2stage_degree_input.setRange(1, 5)
        self.px2stage_degree_input.setValue(1)
        px2s_deg_row.addWidget(self.px2stage_degree_input)
        px2stage_layout.addLayout(px2s_deg_row)

        self.px2stage_pick_btn = QPushButton("Pick points...")
        self.px2stage_pick_btn.clicked.connect(self.open_pixel_stage_picker)
        px2stage_layout.addWidget(self.px2stage_pick_btn)

        px2s_name_row = QHBoxLayout()
        self._px2s_name_label = QLabel("Model file:")
        px2s_name_row.addWidget(self._px2s_name_label)
        self.px2stage_name_input = QLineEdit()
        self.px2stage_name_input.setText("vandermonde_model.json")
        px2s_name_row.addWidget(self.px2stage_name_input)
        px2stage_layout.addLayout(px2s_name_row)

        self.px2stage_save_btn = QPushButton("Fit && save model")
        self.px2stage_save_btn.clicked.connect(self.fit_and_save_pixel_stage)
        px2stage_layout.addWidget(self.px2stage_save_btn)

        # collect the px2stage widgets so they can be hidden as a group
        self._px2stage_widgets = [
            self._px2s_help,
            self._px2s_ds_label, self.px2stage_ds_path, self._px2s_ds_browse,
            self._px2s_deg_label, self.px2stage_degree_input,
            self.px2stage_pick_btn,
            self._px2s_name_label, self.px2stage_name_input,
            self.px2stage_save_btn,
        ]
        # hidden until the box is checked
        self._toggle_px2stage_fields(False)

        px2stage_box.setLayout(px2stage_layout)
        grid_layout.addWidget(px2stage_box)

        self.chat_panel = None
        if show_ai_assistant:
            from .chat_panel import ChatPanel

            self.chat_panel = ChatPanel(self)

        # # ================= LIVE STAGE POSITION =================
        # self.pos_label = QLabel("Stage:  X --  Y --")
        # self.pos_label.setStyleSheet(
        #     "QLabel { border-top: 1px solid palette(mid); padding: 4px; "
        #     "font-family: monospace; }"
        # )
        # outer.addWidget(self.pos_label)

        # ================= STATUS BAR (bottom) =================
        self.status = QLabel("Status: disconnected")
        self.status.setStyleSheet(
            "QLabel { border-top: 1px solid palette(mid); padding: 4px; }"
        )
        self.status.setWordWrap(True)

        workflow_groups = [
            ("Setup", [loading_box, calib_box]),
            ("Selection", [grid_box, self.sel_box]),
            ("Acquire", [raman_box, ref_box, scan_box, mda_box]),
            ("Analysis", [dataset_box]),
        ]
        if self.chat_panel is not None:
            workflow_groups.append(("Assistant", [self.chat_panel]))
        self.workflow_tabs = make_workflow_tabs(
            workflow_groups,
            parent=self,
            expanding_tabs={"Assistant"},
        )
        align_form_rows(
            [
                loading_box,
                calib_box,
                grid_box,
                self.sel_box,
                raman_box,
                ref_box,
                scan_box,
                mda_box,
            ]
        )

        header, self.plots_btn = make_panel_header(
            self.manual_link,
            lambda: self._show_plot_workspace(),
        )
        wrapper = QVBoxLayout(self)
        wrapper.setContentsMargins(0, 0, 0, 0)
        wrapper.setSpacing(0)
        wrapper.addWidget(header)
        wrapper.addWidget(self.workflow_tabs, 1)
        self._acquisition_jobs = AcquisitionJobs(self)
        wrapper.addWidget(self._acquisition_jobs.panel)
        # Status stays visible while the active workflow tab scrolls.
        wrapper.addWidget(self.status)

        # The workspace releases result references when their tabs are closed.
        self._plot_windows = []
        update_trench_pillar_visibility(self)
        # attach hover help text to every field
        apply_tooltips(self)
        # # Poll the stage position periodically for the live X/Y/Z readout.
        # self._pos_timer = QTimer(self)
        # self._pos_timer.setInterval(500)  # ms
        # self._pos_timer.timeout.connect(self._update_position_label)
        # self._pos_timer.start()

        self._configure_standalone_demo()

    def _configure_standalone_demo(self) -> None:
        """Apply demo-only UI defaults and connect the simulated core."""
        self.demo_mode_check.setChecked(True)
        self.demo_mode_check.hide()
        self.connect_btn.hide()
        self.disconnect_btn.hide()
        self.reload_tf_btn.hide()
        self.hardware_config_controls.hide()
        for widget in self._demo_duplicate_controls:
            widget.hide()
        self.grid_box.setEnabled(True)
        self.grid_box.setToolTip(
            "Generate simulated stage positions around the current shared stage XY."
        )
        self.px2stage_box.hide()
        self.px2stage_check.hide()
        for widget in self._px2stage_widgets:
            widget.hide()
        self.loading_box.toggled.connect(
            lambda _checked: self._apply_demo_visibility()
        )

        for combo in (self.grid_af_combo, self.sel_af_combo):
            combo.clear()
            combo.addItem("software")
            combo.setCurrentText("software")
            combo.setEnabled(False)
            combo.setToolTip("Demo mode uses software autofocus only.")

        if self.sel_cellpose_combo.findText("nuclei") >= 0:
            self.sel_cellpose_combo.setCurrentText("nuclei")
            self.sel_cellpose_combo.setToolTip(
                "The nuclei Cellpose model is the best match for simulated spheres."
            )

        if self.mda_seg_model_combo.findText("nuclei") < 0:
            self.mda_seg_model_combo.addItem("nuclei")
        self.mda_seg_track_check.toggled.connect(
            self._default_demo_tracking_model
        )
        self.demo_live_timer.setInterval(
            int(round(_DEMO_BASE_TIMING_SECONDS * 1000))
        )
        self._connect_single_core_demo()

    def _default_demo_tracking_model(self, checked: bool) -> None:
        """Use the nuclei model whenever demo tracking is enabled."""
        if checked:
            self.mda_seg_model_combo.setCurrentText("nuclei")

    def _apply_demo_visibility(self) -> None:
        """Keep simulator-only removals hidden after sections reopen."""
        for widget in self._demo_duplicate_controls:
            widget.hide()
        self.px2stage_box.hide()
        self.px2stage_check.hide()
        for widget in self._px2stage_widgets:
            widget.hide()

    def _connect_single_core_demo(self) -> None:
        """Install FakeDemoCamera on the core shared with MM dock widgets."""
        import threading

        from mda_simulator.mmcore import FakeDemoCamera
        from pymmcore_plus import CMMCorePlus

        core = CMMCorePlus.instance()
        loaded_devices = {str(device) for device in core.getLoadedDevices()}
        if not (loaded_devices - {"Core"}):
            core.loadSystemConfiguration()
        configure_demo_channels(core)
        if not hasattr(core, "_lock") and not hasattr(core, "lock"):
            core.lock = threading.RLock()

        width = int(core.getImageWidth())
        height = int(core.getImageHeight())
        world = DemoWorld(image_width=width, image_height=height)
        self._fake_camera = FakeDemoCamera(
            world,
            timing=_DEMO_BASE_TIMING_SECONDS,
            core=core,
        )
        self._connect_demo_backend(
            create_demo_backend(core=core, world=world)
        )

        result = self.viewer.window.add_plugin_dock_widget(
            "napari-micromanager"
        )
        if isinstance(result, tuple) and len(result) >= 2:
            self.main_window = result[1]

        self.default_engine = core.mda.engine
        self.status.setText(
            "Status: demonstration ready (single Micro-Manager core)"
        )

    def _show_plot_workspace(self):
        """Reopen the dockable plot and log workspace."""
        return show_plot_workspace(self)

    def _show_plot(self, panel):
        """Present one result or log in the shared plot workspace."""
        return show_plot(self, panel)

    def open_user_manual(self, _link=None):
        pdf_path = (
            Path(__file__).resolve().parent
            / "resources"
            / "napari-raman-widget-manual.pdf"
        )

        if not pdf_path.exists():
            QMessageBox.warning(
                self,
                "Manual not found",
                f"The user manual could not be found:\n{pdf_path}",
            )
            return

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(pdf_path)))

    # -------- file pickers --------
    def browse_spectral_calibration(self):
        browse_spectral_calibration(self)

    def load_spectral_calibration(
        self, _checked=False, *, show_success=True
    ):
        return load_spectral_calibration(self, show_success=show_success)

    def _spectral_calibration_created(self, calibration, path):
        spectral_calibration_created(self, calibration, path)

    def browse_cfg(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Micro-Manager config", "",
            "Config files (*.cfg);;All files (*)",
        )
        if path:
            self.cfg_path.setText(path)

    def browse_tf(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select transformer model", "",
            "JSON files (*.json);;All files (*)",
        )
        if path:
            self.tf_path.setText(path)

    def browse_out(self):
        path = QFileDialog.getExistingDirectory(
            self, "Select output folder", self.out_path.text().strip() or str(Path.cwd())
        )
        if path:
            self.out_path.setText(path)

    def apply_output_folder(self, _checked=False):
        """Apply a new output directory without reconnecting the simulator."""
        return apply_output_folder(self)

    def browse_vandermonde(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Vandermonde model", "",
            "JSON files (*.json);;All files (*)",
        )
        if path:
            self.sel_vdm_path.setText(path)

    def browse_dark_noise(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select dark-noise spectra",
            "",
            "NumPy arrays (*.npy);;All files (*)",
        )
        if path:
            self.dark_noise_path.setText(path)

    def clear_dark_noise(self):
        """Use no dark-noise correction for subsequent collections."""
        self.dark_noise_path.clear()
        self.status.setText("Status: dark noise is None for new collections")

    def browse_tracking_cfg(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select tracking config", "",
            "JSON files (*.json);;All files (*)",
        )
        if path:
            self.mda_track_cfg_input.setText(path)

    # -------- helpers --------
    def _get_image_xy(self):
        """Return (X_size, Y_size) from the camera via the core if connected,
        else from the first image layer in the viewer. Falls back to
        (1344, 1024) if neither is available."""
        if self.core is not None:
            try:
                return int(self.core.getImageWidth()), int(self.core.getImageHeight())
            except Exception:
                pass
        from napari.layers import Image
        for layer in self.viewer.layers:
            if isinstance(layer, Image):
                shape = layer.data.shape
                Y, X = shape[-2], shape[-1]
                return int(X), int(Y)
        return 1344, 1024
    
    def _load_vandermonde(self):
        """Load the Vandermonde model from the path in the selection section.
        Stores (C, degree) on self.vandermonde. Returns a status fragment."""
        path = self.sel_vdm_path.text().strip()
        if not path:
            self.vandermonde = None
            return " (no vandermonde)"
        try:
            C, degree = load_vandermonde_model(path)
            self.vandermonde = (C, degree)
            return f" (vandermonde deg={degree} OK)"
        except Exception as e:
            self.vandermonde = None
            return f" (vandermonde load failed: {e})"

    def _make_point_transformer(self, size_px, n):
        """Build the selected aiming transformer from a pixel size.

        Converts px -> normalized using image width. Square uses it as edge
        length, Circle as radius.
        """
        img_x, _ = self._get_image_xy()
        from .demo.transformer import make_demo_point_transformer

        return make_demo_point_transformer(
            self.sel_shape_combo.currentText(),
            size_px,
            n,
            img_x,
        )

    def _pt_to_volts(self, pt):
        X, Y = self._get_image_xy()
        return self.transformer.BF_to_volts(
            (pt.reshape(1, -1)) / np.array([Y, X]),
            max_volts=1.8,
        )

    def _parse_float_list(self, text, label="list"):
        """Parse a comma-separated string of floats."""
        parts = [p.strip() for p in text.split(",") if p.strip()]
        if not parts:
            raise ValueError(f"{label} is empty")
        try:
            return [float(p) for p in parts]
        except ValueError:
            raise ValueError(
                f"{label} contains non-numeric entries: {text!r}"
            )

    def _parse_int_list(self, text, label="list"):
        """Parse a comma-separated string of ints."""
        parts = [p.strip() for p in text.split(",") if p.strip()]
        if not parts:
            raise ValueError(f"{label} is empty")
        try:
            return [int(p) for p in parts]
        except ValueError:
            raise ValueError(
                f"{label} contains non-integer entries: {text!r}"
            )

    def _update_position_label(self):
        """Poll the stage for X/Y and update the live readout label.

        Z is deliberately NOT read here: reading the focus device on a timer can
        contend with the engine while it drives Z during acquisition. X/Y live
        only. Never raises; transient failures keep the last good reading."""
        if self.core is None:
            self.pos_label.setText("Stage:  X --  Y --")
            return
        try:
            x = self.core.getXPosition()
            y = self.core.getYPosition()
            self.pos_label.setText(
                f"Stage:  X {x:9.2f}  Y {y:9.2f}"
            )
        except Exception:
            # transient failure (device busy, reload in progress) -- leave the
            # last good reading up rather than flickering an error.
            pass

    def _make_scan_sampling_controls(self):
        """Build ROI sampling settings without involving hardware."""
        controls = QWidget()
        layout = QVBoxLayout(controls)
        layout.setContentsMargins(0, 0, 0, 0)
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Sampling:"))
        self.scan_sampling_mode_combo = QComboBox()
        self.scan_sampling_mode_combo.addItem("Total points", "count")
        self.scan_sampling_mode_combo.addItem("Pixel spacing", "spacing")
        mode_row.addWidget(self.scan_sampling_mode_combo)
        layout.addLayout(mode_row)

        self.scan_count_controls = QWidget()
        count_row = QHBoxLayout(self.scan_count_controls)
        count_row.setContentsMargins(0, 0, 0, 0)
        count_row.addWidget(QLabel("Target points per Z plane:"))
        self.scan_total_points_input = QSpinBox()
        self.scan_total_points_input.setRange(2, 250_000)
        self.scan_total_points_input.setValue(400)
        count_row.addWidget(self.scan_total_points_input)
        layout.addWidget(self.scan_count_controls)
        self.scan_count_hint = QLabel(
            "Uniform X/Y spacing is chosen automatically. Point count is "
            "approximate; review target and actual counts before starting."
        )
        self.scan_count_hint.setWordWrap(True)
        layout.addWidget(self.scan_count_hint)

        self.scan_spacing_controls = QWidget()
        spacing_row = QHBoxLayout(self.scan_spacing_controls)
        spacing_row.setContentsMargins(0, 0, 0, 0)
        spacing_row.addWidget(QLabel("Spacing (X and Y):"))
        self.scan_spacing_input = QDoubleSpinBox()
        self.scan_spacing_input.setRange(0.01, 100_000.0)
        self.scan_spacing_input.setDecimals(2)
        self.scan_spacing_input.setSuffix(" px")
        self.scan_spacing_input.setValue(10.0)
        spacing_row.addWidget(self.scan_spacing_input)
        layout.addWidget(self.scan_spacing_controls)
        self.scan_sampling_mode_combo.currentIndexChanged.connect(
            self._update_scan_sampling_fields
        )
        self._update_scan_sampling_fields()
        return controls

    def _update_scan_sampling_fields(self, _index=None):
        count_mode = self.scan_sampling_mode_combo.currentData() == "count"
        self.scan_count_controls.setVisible(count_mode)
        self.scan_count_hint.setVisible(count_mode)
        self.scan_spacing_controls.setVisible(not count_mode)

    def _toggle_zscan_fields(self, checked):
        """Show/hide the z-scan range and steps fields."""
        self._zscan_range_label.setVisible(checked)
        self.scan_zrange_input.setVisible(checked)
        self._zscan_steps_label.setVisible(checked)
        self.scan_zsteps_input.setVisible(checked)

    def _toggle_seg_track_fields(self, checked):
        """Show/hide the segment-channel and rescale fields."""
        self.mda_auto_add_cells_check.setVisible(checked)
        update_trench_pillar_visibility(self)
        self._max_move_label.setVisible(checked)
        self.mda_max_move_input.setVisible(checked)
        self._seg_ch_label.setVisible(checked)
        self.mda_seg_ch_combo.setVisible(checked)
        self._seg_scale_label.setVisible(checked)
        self.mda_seg_scale_input.setVisible(checked)
        self._seg_model_label.setVisible(checked)
        self.mda_seg_model_combo.setVisible(checked)
        self._seg_crop_label.setVisible(checked)
        self.mda_seg_crop_combo.setVisible(checked)
        self._seg_track_cfg_label.setVisible(checked)
        self.mda_track_cfg_input.setVisible(checked)
        self._seg_track_cfg_browse.setVisible(checked)
        self._toggle_trench_crop_control(self.mda_constrain_trenches_check.isChecked())

    def _toggle_trench_crop_control(self, checked):
        """Show that learned trench inputs replace the circular crop."""

        enabled = not bool(checked)
        tracking = self.mda_seg_track_check.isChecked()
        self._seg_model_label.setText("Trench model: cellpose_buds_ft" if checked else "Cellpose model:")
        self._seg_scale_label.setText("Native camera resolution (1×)" if checked else "Image rescale factor:")
        self.mda_seg_model_combo.setVisible(tracking and enabled)
        self.mda_seg_scale_input.setVisible(tracking and enabled)
        self._seg_crop_label.setEnabled(enabled)
        self.mda_seg_crop_combo.setEnabled(enabled)
        message = (
            "Ignored while trench constraints are enabled; Cellpose receives "
            "one trench-shaped input nearest the selection circle's center."
            if checked
            else "Whether segmentation is cropped to the circular mask region."
        )
        self._seg_crop_label.setToolTip(message)
        self.mda_seg_crop_combo.setToolTip(message)

    def _toggle_px2stage_fields(self, checked):
        """Show/hide the pixel-to-stage calibration fields."""
        for w in self._px2stage_widgets:
            w.setVisible(checked)

    def _toggle_recal_fields(self, checked):
        """Show/hide the recalibration fields."""
        for w in self._recal_widgets:
            w.setVisible(checked)

    def _toggle_autofocus_fields(self, method):
        """Show/hide the MDA autofocus fields based on the chosen object.

        - None  : hide everything (no autofocus).
        - laser : show coarse/fine scan fields and laser camera exposure.
        - other : show coarse range/pts only.
        """
        method = (method or "").lower()
        has_autofocus = method not in ("none", "")
        is_laser = method == "laser"

        # coarse fields: shown for any real autofocus object
        self._af_range_label.setVisible(has_autofocus)
        self.mda_af_range_input.setVisible(has_autofocus)
        self._af_reject_label.setVisible(has_autofocus)
        self.mda_af_reject_input.setVisible(has_autofocus)
        self._search_pts_label.setVisible(has_autofocus)
        self.mda_search_pts_input.setVisible(has_autofocus)

        # Laser autofocus settings.
        self._laser_af_exposure_label.setVisible(is_laser)
        self.mda_laser_af_exposure_input.setVisible(is_laser)
        self._fine_range_label.setVisible(is_laser)
        self.mda_fine_range_input.setVisible(is_laser)
        self._fine_pts_label.setVisible(is_laser)
        self.mda_fine_pts_input.setVisible(is_laser)

    def _reapply_toggles(self):
        self._toggle_seg_track_fields(self.mda_seg_track_check.isChecked())
        self._toggle_trench_crop_control(
            self.mda_constrain_trenches_check.isChecked()
        )
        self._toggle_zscan_fields(self.scan_zscan_check.isChecked())
        self._toggle_autofocus_fields(self.sel_af_combo.currentText())
        self._toggle_px2stage_fields(self.px2stage_check.isChecked())
        self._toggle_recal_fields(self.recal_check.isChecked())
        self._apply_demo_visibility()

    # -------- channel row helpers --------
    def _available_channels(self):
        """Query MM for available channels in the 'Channel' group, excluding BF."""
        if self.core is None:
            return []
        try:
            channels = list(self.core.getAvailableConfigs("Channel"))
            return [c for c in channels if c != "BF"]
        except Exception:
            return []

    def _add_channel_row(self, *, channel=None, exposure=500.0):
        """Append a new channel row to the spatial-mapping section."""
        row = QHBoxLayout()
        combo = QComboBox()
        combo.setEditable(False)
        available = self._available_channels()
        if available:
            combo.addItems(available)
            if channel and channel in available:
                combo.setCurrentText(channel)
        else:
            combo.addItem("(connect first)")
            combo.setEnabled(False)

        exp_spin = QDoubleSpinBox()
        exp_spin.setRange(1, 1_000_000)
        exp_spin.setValue(exposure)
        exp_spin.setDecimals(1)
        exp_spin.setSuffix(" ms")

        remove_btn = QPushButton("x")
        remove_btn.setFixedWidth(30)

        row.addWidget(combo, 2)
        row.addWidget(exp_spin, 1)
        row.addWidget(remove_btn)
        self.channel_rows_layout.addLayout(row)

        entry = {
            "row": row, "combo": combo, "exp": exp_spin, "remove": remove_btn,
        }
        self.channel_rows.append(entry)
        remove_btn.clicked.connect(lambda: self._remove_channel_row(entry))

    def _remove_channel_row(self, entry):
        """Remove a channel row from the layout and the bookkeeping list."""
        while entry["row"].count():
            item = entry["row"].takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
        self.channel_rows_layout.removeItem(entry["row"])
        if entry in self.channel_rows:
            self.channel_rows.remove(entry)

    def _add_mda_channel_row(self, *, channel=None, exposure=10.0):
        """Append a channel row to the MDA section."""
        row = QHBoxLayout()
        combo = QComboBox()
        combo.setEditable(False)
        try:
            available_all = (
                list(self.core.getAvailableConfigs("Channel"))
                if self.core else []
            )
        except Exception:
            available_all = []
        if available_all:
            combo.addItems(available_all)
            if channel and channel in available_all:
                combo.setCurrentText(channel)
        else:
            combo.addItem("(connect first)")
            combo.setEnabled(False)

        exp_spin = QDoubleSpinBox()
        exp_spin.setRange(1, 1_000_000)
        exp_spin.setValue(exposure)
        exp_spin.setDecimals(1)
        exp_spin.setSuffix(" ms")

        remove_btn = QPushButton("x")
        remove_btn.setFixedWidth(30)

        row.addWidget(combo, 2)
        row.addWidget(exp_spin, 1)
        row.addWidget(remove_btn)
        self.mda_channel_rows_layout.addLayout(row)

        entry = {
            "row": row, "combo": combo, "exp": exp_spin, "remove": remove_btn,
        }
        self.mda_channel_rows.append(entry)
        remove_btn.clicked.connect(lambda: self._remove_mda_channel_row(entry))

    def _remove_mda_channel_row(self, entry):
        while entry["row"].count():
            item = entry["row"].takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
        self.mda_channel_rows_layout.removeItem(entry["row"])
        if entry in self.mda_channel_rows:
            self.mda_channel_rows.remove(entry)

    def _refresh_channel_combos(self):
        """Repopulate every channel combo with the current MM channel list."""
        available_no_bf = self._available_channels()
        try:
            available_all = (
                list(self.core.getAvailableConfigs("Channel"))
                if self.core else []
            )
        except Exception:
            available_all = []

        for entry in self.channel_rows:
            combo = entry["combo"]
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            if available_no_bf:
                combo.addItems(available_no_bf)
                combo.setEnabled(True)
                if current in available_no_bf:
                    combo.setCurrentText(current)
            else:
                combo.addItem("(connect first)")
                combo.setEnabled(False)
            combo.blockSignals(False)

        for entry in self.mda_channel_rows:
            combo = entry["combo"]
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            if available_all:
                combo.addItems(available_all)
                combo.setEnabled(True)
                if current in available_all:
                    combo.setCurrentText(current)
            else:
                combo.addItem("(connect first)")
                combo.setEnabled(False)
            combo.blockSignals(False)
        
        combo = self.mda_seg_ch_combo
        current = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        if available_all:
            combo.addItems(available_all)
            combo.setCurrentText(current if current in available_all else "BF")
        else:
            combo.addItem("BF")
        combo.blockSignals(False)

    def _prepare_for_selection(self):
        """Read, normalize, and write back the napari MM MDA sequence."""
        try:
            self.core.stopSequenceAcquisition()
        except Exception as e:
            print(f"[live mode stop] {e}")

        if self.main_window is None:
            raise RuntimeError("napari-micromanager MDA widget is unavailable")

        try:
            mda_dock = self.main_window._dock_widgets["MDA"]
            mda_settings = mda_dock.children()[4]
        except Exception as e:
            raise RuntimeError(f"couldn't locate napari MDA controls: {e}") from e

        try:
            from raman_mda_engine.utils import get_seq_from_napari
            from useq import Channel, TIntervalLoops, ZRangeAround
            import datetime as _dt

            seq = get_seq_from_napari(self.main_window)
            replacements = {
                "axis_order": ("t", "p", "c", "z"),
                "z_plan": ZRangeAround(range=0.0, step=1.0),
                "time_plan": TIntervalLoops(
                    interval=_dt.timedelta(seconds=0), loops=1
                ),
            }
            if not seq.stage_positions:
                stage_x, stage_y = self.core.getXYPosition()
                replacements["stage_positions"] = [
                    {
                        "x": float(stage_x),
                        "y": float(stage_y),
                        "z": float(self.core.getPosition()),
                    }
                ]
            replacements["channels"] = (
                Channel(config="BF", exposure=10.0),
            )
            new_seq = seq.replace(**replacements)
            if hasattr(mda_settings, "setValue"):
                mda_settings.setValue(new_seq)
                print(
                    "[mda setup] get_seq_from_napari -> "
                    f"{len(new_seq.stage_positions)} position(s), BF, "
                    "z=single, t=1; pushed to MDA widget"
                )
            else:
                raise RuntimeError("napari MDA sequence control has no setValue")
            return new_seq
        except Exception as e:
            raise RuntimeError(f"failed to prepare napari MDA sequence: {e}") from e

    # -------- dataset generation --------
    def generate_dataset(self):
        # Let the user pick which run folder to load.
        default_dir = self.mda_dir_input.text().strip() or "data/run"
        run_dir = QFileDialog.getExistingDirectory(
            self, "Select MDA run folder", default_dir
        )
        if not run_dir:
            return  # user cancelled

        batch = self.sel_batch_combo.currentText() == "True"

        log = LogWindow(title="Dataset generation log")
        self._show_plot(log)

        self.status.setText("Status: generating dataset...")
        self.repaint()

        try:
            from .dataset import load_experiment
            from pathlib import Path

            run_path = Path(run_dir)
            run_name = run_path.name              # e.g. "run_9"
            parent = run_path.parent              # e.g. "data/"
            dataset_dir = parent / "dataset"      # e.g. "data/dataset/"

            os.makedirs(dataset_dir, exist_ok=True)
            zarr_path = str(dataset_dir / f"ds_{run_name}.zarr")
            pkl_path = str(dataset_dir / f"df_{run_name}.pkl")

            with _StdoutRedirector(log):
                df, df_locs, da = load_experiment(
                    run_dir, zarr_output=zarr_path, batch=batch,
                )
                df.to_pickle(pkl_path)
                print(f"Saved DataFrame to {pkl_path}")

            log.append(f"\n--- dataset ready: {len(df)} spectra ---\n")

            win = DatasetViewerWindow(
                df,
                da,
                title=f"Dataset: {run_name}",
                spectral_calibration=self.spectral_calibration,
            )
            self._show_plot(win)

            self.status.setText(
                f"Status: dataset generated ({len(df)} spectra) "
                f"-> {zarr_path}, {pkl_path}"
            )
        except Exception as e:
            log.append(f"\n--- generation failed: {e} ---\n")
            self.status.setText(f"Status: dataset generation failed - {e}")

    
    def browse_px2stage_ds(self):
        # zarr stores are directories
        path = QFileDialog.getExistingDirectory(
            self, "Select dataset (.zarr)", "data/dataset"
        )
        if path:
            self.px2stage_ds_path.setText(path)
 
    def open_pixel_stage_picker(self):
        """Open the frame-by-frame point picker on the selected dataset."""
        import json as _json
        path = self.px2stage_ds_path.text().strip()
        if not path:
            self.status.setText("Status: select a dataset (.zarr) first")
            return
        try:
            ds = xr.open_zarr(path)
            if "useq_sequence" not in ds.attrs:
                self.status.setText(
                    "Status: dataset has no useq_sequence attr -- "
                    "regenerate it with the current loader"
                )
                return
            seq = _json.loads(ds.attrs["useq_sequence"])
            self.px2stage_xy = np.array(
                [[s["x"], s["y"]] for s in seq["stage_positions"]]
            )
            # one frame per position: first t / c / z
            imgs = ds["image"].isel(t=0, c=0, z=0).values
            if len(imgs) != len(self.px2stage_xy):
                print(
                    f"[px2stage] warning: {len(imgs)} frames vs "
                    f"{len(self.px2stage_xy)} stage positions"
                )
            panel = FigurePanel(
                title="Pixel-to-stage point picker",
                instructions=(
                    "Click a feature. Enter: next frame; Backspace: previous; "
                    "R: clear point; N: skip frame. Use the toolbar to zoom. "
                    "Finish with Fit & save model in Generate stage grid."
                ),
            )
            self.px2stage_picker = StagePointPicker(imgs, figure=panel.figure)
            panel.add_cleanup(self.px2stage_picker.close)
            self._show_plot(panel)
            self.status.setText(
                f"Status: picker open ({len(imgs)} frames) -- click through, "
                "then Fit & save in Generate stage grid"
            )
        except Exception as e:
            self.status.setText(f"Status: picker failed -- {e}")
 
    def fit_and_save_pixel_stage(self):
        """Fit the centered Vandermonde model on picked points and save it."""
        if self.px2stage_picker is None or self.px2stage_xy is None:
            self.status.setText("Status: no picked points -- pick points first")
            return
        log = LogWindow(title="Pixel-to-stage fit log")
        self._show_plot(log)
        try:
            points = np.asarray(self.px2stage_picker.points, dtype=float)
            xy = self.px2stage_xy
            n = min(len(points), len(xy))
            points, xy = points[:n], xy[:n]
            valid = ~np.isnan(points).any(axis=1)
            degree = int(self.px2stage_degree_input.value())
            n_terms = (degree + 1) * (degree + 2) // 2
            if valid.sum() < n_terms:
                self.status.setText(
                    f"Status: need >= {n_terms} points for degree {degree}, "
                    f"got {valid.sum()}"
                )
                return
            with _StdoutRedirector(log):
                img_center = points[valid].mean(axis=0)
                xy_center = xy[valid].mean(axis=0)
                points_c = points[valid] - img_center
                xy_c = xy[valid] - xy_center
                print(f"Fitting on {valid.sum()}/{n} points")
                print(f"img_center={img_center}, xy_center={xy_center}")
                # RMSE comparison across degrees (offset domain)
                for deg in (1, 2, 3):
                    if valid.sum() < (deg + 1) * (deg + 2) // 2:
                        print(f"degree={deg}  (not enough points)")
                        continue
                    C_deg = fit_vandermonde(points_c, xy_c, deg)
                    res = xy_c - apply_vandermonde(points_c, C_deg, deg)
                    rmse = np.sqrt(np.mean(res**2, axis=0))
                    print(
                        f"degree={deg}  RMSE: x={rmse[0]:.4f}, y={rmse[1]:.4f}"
                    )
                C = fit_vandermonde(points_c, xy_c, degree)
                # sanity check: stage step for a 5 px x-offset
                test = apply_vandermonde(np.array([[5.0, 0.0]]), C, degree)[0]
                print(f"5px-x step -> stage (degree={degree}): {test}")
            # save dialog so the user can rename / choose location
            default_name = (
                self.px2stage_name_input.text().strip()
                or "vandermonde_model.json"
            )
            if not default_name.lower().endswith(".json"):
                default_name += ".json"
            save_path, _ = QFileDialog.getSaveFileName(
                self, "Save Vandermonde model", default_name,
                "JSON files (*.json);;All files (*)",
            )
            if not save_path:
                self.status.setText("Status: save cancelled")
                return
            save_vandermonde_model(
                save_path, C, degree,
                img_center=img_center, xy_center=xy_center,
            )
            self.px2stage_name_input.setText(save_path)
            # make it immediately usable by center-cell mode
            self.sel_vdm_path.setText(save_path)
            log.append(f"\n--- saved {save_path} ---\n")
            self.status.setText(
                f"Status: Vandermonde model (degree={degree}) saved -> "
                f"{save_path}"
            )
        except Exception as e:
            log.append(f"\n--- fit failed: {e} ---\n")
            self.status.setText(f"Status: pixel-to-stage fit failed -- {e}")

    # -------- loading actions --------
    def _update_connection_mode(self, demo_enabled: bool) -> None:
        """Keep the standalone widget in simulation mode."""
        self.connect_btn.setText("Restart demonstration")
        self.demo_controls.setVisible(True)

    def _set_demo_image(self, image) -> None:
        """Show a simulated camera frame in one reusable napari layer."""
        world = getattr(getattr(self, "demo_backend", None), "world", None)
        if world is not None:
            image = world.render_color_image()
        layer_name = "Demo sample"
        try:
            layer = self.viewer.layers[layer_name]
            layer.data = image
            layer.rgb = image.ndim == 3 and image.shape[-1] in (3, 4)
        except (KeyError, TypeError, ValueError):
            self.viewer.add_image(
                image,
                name=layer_name,
                rgb=image.ndim == 3 and image.shape[-1] in (3, 4),
            )

    def _snap_demo_image(self) -> None:
        """Acquire and display one frame from the simulated camera."""
        if self.demo_backend is None or self.core is None:
            self.status.setText("Status: demonstration is not connected")
            return
        self.core.snapImage()
        self._set_demo_image(self.core.getImage())
        self.status.setText("Status: demonstration image snapped")

    def _update_demo_live_frame(self) -> None:
        """Advance the virtual sample and display the next live frame."""
        if self.demo_backend is None or self.core is None:
            self._toggle_demo_live(False)
            return
        self.demo_backend.world.time_index += 1
        self.core.snapImage()
        self._set_demo_image(self.core.getImage())

    def _update_demo_speed(self, speed: float) -> None:
        """Set simulated cell-motion speed by changing the live frame rate."""
        speed = max(float(speed), 0.1)
        timing = _DEMO_BASE_TIMING_SECONDS / speed
        self.demo_live_timer.setInterval(max(60, int(round(timing * 1000))))
        fake_camera = getattr(self, "_fake_camera", None)
        if fake_camera is not None:
            fake_camera.timing = max(0.09, timing)

    def _toggle_demo_live(self, enabled: bool) -> None:
        """Start or stop timer-driven simulated live imaging."""
        if enabled and self.demo_backend is None:
            self.demo_live_check.blockSignals(True)
            self.demo_live_check.setChecked(False)
            self.demo_live_check.blockSignals(False)
            self.status.setText("Status: connect demonstration mode first")
            return
        if enabled:
            self.core.startContinuousSequenceAcquisition(150)
            self.demo_live_timer.start()
            self.status.setText("Status: demonstration live mode running")
        else:
            self.demo_live_timer.stop()
            if self.core is not None and self.demo_backend is not None:
                self.core.stopSequenceAcquisition()
            if self.demo_live_check.isChecked():
                self.demo_live_check.blockSignals(True)
                self.demo_live_check.setChecked(False)
                self.demo_live_check.blockSignals(False)

    def _move_demo_stage(self) -> None:
        """Move the simulated XYZ stage and refresh the camera image."""
        if self.demo_backend is None or self.core is None:
            self.status.setText("Status: demonstration is not connected")
            return
        x = float(self.demo_x_input.value())
        y = float(self.demo_y_input.value())
        z = float(self.demo_z_input.value())
        self.core.setXYPosition(x, y)
        self.core.setPosition(z)
        self._snap_demo_image()
        self.status.setText(
            f"Status: demonstration stage moved to "
            f"X={x:.2f}, Y={y:.2f}, Z={z:.2f} um"
        )

    def _connect_demo_backend(self, backend=None) -> None:
        """Connect this widget to the simulated microscope backend."""
        backend = backend or create_demo_backend()
        self.demo_backend = backend
        self.core = backend.core
        self.daq = backend.daq
        self.collector = backend.collector
        self._configure_collect_detector_rows()
        self.transformer = getattr(
            backend, "transformer", _DemoCoordinateTransformer()
        )
        self.default_engine = self.core.mda.engine
        self.vandermonde = None

        self._set_demo_image(self.core.snap())
        x, y = self.core.getXYPosition()
        self.demo_x_input.setValue(x)
        self.demo_y_input.setValue(y)
        self.demo_z_input.setValue(self.core.getPosition())
        self.demo_controls.setEnabled(True)
        self.calib_box.setEnabled(False)
        self.calib_box.setToolTip(
            "Laser aiming calibration is not used by the fake collector."
        )

        self._refresh_channel_combos()
        self.wl_update_btn.setEnabled(True)
        self.refresh_wavelength()
        self.grating_update_btn.setEnabled(True)
        self.refresh_gratings()

        self.status.setText(
            "Status: demonstration connected OK "
            "(simulated image and Raman hardware)"
        )
        self.connect_btn.setEnabled(False)
        self.disconnect_btn.setEnabled(True)
        self.reload_tf_btn.setEnabled(False)
        self.demo_mode_check.setEnabled(False)

    def connect(self):
        """Reconnect the simulator; this widget never opens real hardware."""
        if self.demo_backend is None:
            self._connect_single_core_demo()
    def reload_transformer(self):
        tf = self.tf_path.text().strip()
        if not tf:
            self.status.setText("Status: no transformer path set")
            return
        try:
            self.transformer = CoordTransformer.from_json(tf)
            vdm_msg = self._load_vandermonde()
            self.status.setText(f"Status: transformer reloaded OK{vdm_msg}")
        except Exception as e:
            self.status.setText(f"Status: transformer reload failed -- {e}")

    def refresh_wavelength(self):
        """Read and display the current center wavelength."""
        if self.collector is None:
            return
        try:
            wl = self.collector.get_wavelength()
            self.wl_current_label.setText(f"{wl:.2f} nm")
            self.wl_input.setValue(wl)
        except Exception as e:
            self.wl_current_label.setText(f"error: {e}")

    def update_wavelength(self):
        """Set a new center wavelength on the spectrometer."""
        if self.collector is None:
            self.status.setText("Status: not connected")
            return
        wl = float(self.wl_input.value())
        try:
            self.collector.set_wavelength(wl)
            self.refresh_wavelength()
            self.status.setText(f"Status: wavelength set to {wl:.2f} nm")
        except Exception as e:
            self.status.setText(f"Status: wavelength update failed -- {e}")

    def refresh_gratings(self):
        if self.collector is None:
            return
        try:
            n = int(self.collector.get_number_gratings())
            current = int(self.collector.get_grating())
            # ensure the list is at least long enough to hold `current`
            n = max(n, current)
            self.grating_combo.blockSignals(True)
            self.grating_combo.clear()
            self.grating_combo.addItems([str(i) for i in range(1, n + 1)])
            self.grating_combo.blockSignals(False)
            idx = current - 1
            if 0 <= idx < self.grating_combo.count():
                self.grating_combo.setCurrentIndex(idx)
            self.grating_combo.setEnabled(True)
            print(f"[gratings] n={n} current={current} "
                  f"count={self.grating_combo.count()} "
                  f"shown={self.grating_combo.currentText()}")
        except Exception as e:
            self.status.setText(f"Status: couldn't read gratings -- {e}")

    def update_grating(self):
        """Move the turret to the selected grating, then report groove
        density and center wavelength in the status bar."""
        if self.collector is None:
            self.status.setText("Status: not connected")
            return
        text = self.grating_combo.currentText()
        if not text:
            self.status.setText("Status: no grating selected")
            return
        grating = int(text)
        self.status.setText(f"Status: moving to grating {grating}...")
        self.repaint()
        try:
            self.collector.set_grating(grating)
            lines, blaze, home, offset = self.collector.get_grating_info(grating)
            wl = self.collector.get_wavelength()
            self.refresh_wavelength()               # keep lambda display in sync
            self.status.setText(
                f"Status: grating {grating} set -- {lines:.0f} grooves/mm, "
                f"center {wl:.2f} nm"
            )
        except Exception as e:
            self.status.setText(f"Status: grating update failed -- {e}")

    def disconnect(self):
        if self._acquisition_jobs.is_running:
            self._acquisition_jobs.request_stop()
            self.status.setText("Status: stopping acquisition; disconnect after it finishes")
            return
        if self._live_raman_worker is not None:
            self._stop_live_raman()
            return
        self._toggle_demo_live(False)
        try:
            if self.core is not None:
                unload(self.core)
        except Exception as e:
            print(f"unload error: {e}")
        self.core = None
        self.collector = None
        self.daq = None
        self.transformer = None
        self.default_engine = None
        self.calibration_ds = None
        self.calibrator = None
        self.selector = None
        self.scan_ds = None
        self.main_window = None
        self.selection_results = None
        self.mda_writer = None
        self.px2stage_picker = None
        self.px2stage_xy = None
        self.vandermonde = None
        self.demo_backend = None
        clear_racer_calibration(self)
        self.status.setText("Status: disconnected")
        self.connect_btn.setEnabled(True)
        self.disconnect_btn.setEnabled(False)
        self.reload_tf_btn.setEnabled(False)
        self.wl_update_btn.setEnabled(False)
        self.grating_update_btn.setEnabled(False)
        self.grating_combo.setEnabled(False)
        self.grating_combo.clear()
        self.wl_current_label.setText("\u2014")
        self.demo_mode_check.setEnabled(True)
        self.demo_controls.setEnabled(False)
        self.calib_box.setEnabled(True)
        self.calib_box.setToolTip("")
        self._update_connection_mode(self.demo_mode_check.isChecked())

    # -------- raman collection --------
    def _raman_image_center_yx(self):
        """Return the center of the active/newest image in napari coordinates."""
        active = self.viewer.layers.selection.active
        if isinstance(active, napari.layers.Image):
            height, width = np.asarray(active.data).shape[-2:]
            return np.array([height / 2.0, width / 2.0], dtype=float)

        for layer in reversed(list(self.viewer.layers)):
            if isinstance(layer, napari.layers.Image):
                height, width = np.asarray(layer.data).shape[-2:]
                return np.array([height / 2.0, width / 2.0], dtype=float)

        width, height = self._get_image_xy()
        return np.array([height / 2.0, width / 2.0], dtype=float)

    def _ensure_raman_points_layer(self):
        """Select a Points layer, creating a centered point when needed."""
        active = self.viewer.layers.selection.active
        if isinstance(active, napari.layers.Points):
            layer = active
        else:
            point_layers = [
                layer
                for layer in self.viewer.layers
                if isinstance(layer, napari.layers.Points)
            ]
            layer = point_layers[-1] if point_layers else None

        if layer is None:
            center = self._raman_image_center_yx()
            layer = self.viewer.add_points(
                center.reshape(1, 2),
                name="Raman points",
            )
            self.viewer.layers.selection.active = layer
            layer.selected_data = {0}
            self.status.setText(
                "Status: created Raman points layer at the image center"
            )
            return layer

        data = np.asarray(layer.data)
        if data.ndim != 2 or len(data) == 0:
            center = self._raman_image_center_yx()
            layer.add(center.reshape(1, 2))
            data = np.asarray(layer.data)
            layer.selected_data = {len(data) - 1}

        self.viewer.layers.selection.active = layer
        return layer

    def _raman_point_from_active_layer(self):
        """Return the selected (or newest) point from the active Points layer."""
        layer = self._ensure_raman_points_layer()

        data = np.asarray(layer.data)
        if data.ndim != 2 or len(data) == 0 or data.shape[1] < 2:
            raise ValueError("the active Points layer does not contain a point")

        selected = sorted(int(i) for i in layer.selected_data)
        point_index = selected[-1] if selected else len(data) - 1
        return np.asarray(data[point_index, -2:], dtype=float), point_index

    def _set_scan_imaging_channel(self):
        """Select a valid simulated bright-field camera channel."""
        configs = list(self.core.getAvailableConfigs("Channel"))
        if configs:
            preferred = "BF" if "BF" in configs else configs[0]
            self.core.setConfig("Channel", preferred)

    def _set_scan_raman_mode(self, enabled):
        """No shutter operation is required by the simulated collector."""
        return

    def _update_collect_read_mode_fields(self, _index=None):
        """Show detector-track options only for single-track readout."""
        mode = self.collect_read_mode_combo.currentData()
        self.collect_single_track_controls.setVisible(
            self.raman_box.isChecked() and mode == "single_track"
        )

    def _collect_read_mode_options(self, read_mode):
        options = {}
        if read_mode != "fvb":
            options["read_mode"] = read_mode
        if read_mode == "single_track":
            options.update(
                track_center=int(self.collect_track_center_input.value()),
                track_height=int(self.collect_track_height_input.value()),
            )
        return options

    def _load_spectral_bias(self):
        path_text = self.dark_noise_path.text().strip()
        if not path_text:
            return None
        path = Path(path_text).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"dark-noise file not found: {path}")
        dark_noise = np.load(path, allow_pickle=False)
        return spectral_bias_from_dark_noise(dark_noise)

    def collect_dark_noise(self):
        """Stop demo live acquisition and save dark calibration artifacts."""
        if self.live_collect_check.isChecked():
            self.live_collect_check.setChecked(False)
        if self._live_raman_worker is not None:
            self._collect_dark_after_live_stop = True
            self.collect_dark_noise_btn.setEnabled(False)
            self.collect_dark_noise_btn.setText(
                "Waiting for live exposure to stop..."
            )
            self._stop_live_raman()
            return
        self._collect_dark_after_live_stop = False

        if self.collector is None or self.daq is None:
            self.status.setText("Status: not connected")
            return
        if not self._acquisition_jobs.available():
            return

        try:
            read_mode = self.collect_read_mode_combo.currentData()
            exposure = float(self.exposure_input.value())
            repeats = int(self.n_input.value())
            read_mode_options = self._collect_read_mode_options(read_mode)
            collector = self.collector
            output_path = (
                Path.cwd()
                / f"dark_noise_{exposure:g}ms_{uuid.uuid4()}.npy"
            )
            if self.demo_live_check.isChecked():
                self.demo_live_check.setChecked(False)
            if self.core is not None:
                try:
                    self.core.stopSequenceAcquisition()
                except Exception:
                    pass
        except Exception as error:
            self.status.setText(
                f"Status: dark-noise collection failed -- {error}"
            )
            return

        noun = "frames" if read_mode == "image" else "spectra"

        def operation(progress, cancelled):
            collection_started_at = datetime.now().astimezone()
            collection_started = time.perf_counter()
            dark_noise = collect_repeated_spectra(
                collector.collect_spectra_image_points,
                np.zeros(2, dtype=float),
                repeats,
                exposure,
                read_mode_options=read_mode_options,
                progress=progress,
                cancelled=cancelled,
                stage_prefix=f"Collecting simulated dark {noun}",
            )
            check_cancelled(cancelled)
            collection_elapsed = time.perf_counter() - collection_started
            collection_finished_at = datetime.now().astimezone()
            progress(repeats, repeats, "Saving dark calibration artifacts")
            npy_path, racer_store = save_dark_noise_artifacts(
                output_path,
                dark_noise,
                collector=collector,
                read_mode=read_mode,
                exposure_ms=exposure,
                metadata={
                    "collection_started_at": collection_started_at.isoformat(),
                    "collection_finished_at": collection_finished_at.isoformat(),
                    "collection_elapsed_seconds": collection_elapsed,
                },
            )
            return {
                "dark_noise": dark_noise,
                "npy_path": npy_path,
                "racer_store": racer_store,
                "collection_elapsed": collection_elapsed,
            }

        def complete(result):
            dark_noise = result["dark_noise"]
            npy_path = result["npy_path"]
            racer_store = result["racer_store"]
            title = (
                f"Dark noise | {read_mode} | {repeats}x{exposure:.0f} ms"
            )
            if read_mode == "image":
                window = DetectorImageWindow(
                    dark_noise,
                    title=title,
                    spectral_calibration=self.spectral_calibration,
                )
            else:
                spectral_bias = spectral_bias_from_dark_noise(dark_noise)
                self.dark_noise_path.setText(str(npy_path.resolve()))
                window = SpectrumWindow(
                    dark_noise,
                    title=title,
                    spectral_calibration=self.spectral_calibration,
                    calibration_changed=self._spectral_calibration_created,
                    spectral_bias=spectral_bias,
                )
            self._show_plot(window)
            if racer_store is not None and npy_path is not None:
                message = (
                    f"dark bias selected for this session -> {npy_path}; "
                    f"RACER closed-shutter calibration -> {racer_store}"
                )
            elif racer_store is not None:
                message = (
                    "image dark frames saved as RACER closed-shutter "
                    f"calibration -> {racer_store}; spectral bias unchanged"
                )
            else:
                message = (
                    f"dark bias selected for this session -> {npy_path}; "
                    "RACER does not support single-track readout"
                )
            if racer_store is not None and repeats < 3:
                message += (
                    "; warning: RACER requires at least 3 frames, so this "
                    "store cannot be fitted"
                )
            self.status.setText(
                f"Status: {message}; "
                f"{result['collection_elapsed']:.3f} s"
            )

        self._acquisition_jobs.start(
            "Dark-noise collection", operation, complete
        )

    def _update_collect_live_fields(self, checked=None):
        """Switch between finite repeats and one-at-a-time live collection."""
        if checked is None:
            checked = self.live_collect_check.isChecked()
        if self._live_raman_worker is None:
            self.n_input.setEnabled(not checked)
            self.collect_save_input.setEnabled(not checked)
            self.collect_btn.setText(
                "Start live spectra at selected point"
                if checked
                else "Collect spectra at selected point"
            )
        self.collect_save_input.setToolTip(
            "Live display is not saved. Turn off Live to save a finite "
            "repeated collection."
            if checked
            else "Optional base filename for one xarray .zarr dataset."
        )

    def _configure_collect_detector_rows(self):
        """Constrain single-track fields to the simulated detector."""
        detector_rows = int(getattr(self.collector, "detector_rows", 256))
        self.collect_track_center_input.setRange(0, detector_rows - 1)
        self.collect_track_center_input.setValue(min(185, detector_rows - 1))
        self.collect_track_height_input.setRange(2, detector_rows)
        self.collect_track_height_input.setValue(min(140, detector_rows))

    def collect_raman(self):
        if self._live_raman_worker is not None:
            self._stop_live_raman()
            return
        if self.collector is None or self.daq is None:
            self.status.setText("Status: not connected")
            return
        if self.transformer is None:
            self.status.setText("Status: no transformer loaded")
            return
        exposure = float(self.exposure_input.value())
        N = int(self.n_input.value())
        read_mode = self.collect_read_mode_combo.currentData()

        if self.live_collect_check.isChecked():
            self._start_live_raman(exposure, read_mode)
            return

        if not self._acquisition_jobs.available():
            return

        try:
            pt, point_index = self._raman_point_from_active_layer()
            spectral_bias = (
                self._load_spectral_bias()
                if read_mode != "image"
                else None
            )
            bias_available = spectral_bias is not None
            target = np.asarray(pt, dtype=float)
            read_mode_options = self._collect_read_mode_options(read_mode)
            save_name = self.collect_save_input.text().strip()
            track_center = (
                int(self.collect_track_center_input.value())
                if read_mode == "single_track"
                else None
            )
            track_height = (
                int(self.collect_track_height_input.value())
                if read_mode == "single_track"
                else None
            )
            dark_noise_file = (
                self.dark_noise_path.text().strip()
                if bias_available
                else None
            )
            collector = self.collector
            daq = self.daq
        except Exception as error:
            self.status.setText(f"Status: collection failed -- {error}")
            return

        def operation(progress, cancelled):
            collection_started_at = datetime.now().astimezone()
            collection_started = time.perf_counter()
            daq.galvo.stop()
            daq.galvo.start()
            spec = collect_repeated_spectra(
                collector.collect_spectra_image_points,
                target,
                N,
                exposure,
                read_mode_options=read_mode_options,
                progress=progress,
                cancelled=cancelled,
                point_index=point_index,
            )
            collection_elapsed = time.perf_counter() - collection_started
            collection_finished_at = datetime.now().astimezone()
            wavelength = float(collector.get_wavelength())
            grating = int(collector.get_grating())
            peak = float(np.max(spec))

            saved_msg = ""
            if save_name:
                progress(N, N, "Saving selected-point spectra")
                store_path = save_collection_record(
                    save_name,
                    spec,
                    {
                        "record_type": "point_layer_raman_collection",
                        "format_version": 1,
                        "collection_started_at": collection_started_at.isoformat(),
                        "collection_finished_at": collection_finished_at.isoformat(),
                        "collection_elapsed_seconds": collection_elapsed,
                        "point_index": point_index,
                        "point_yx": pt.tolist(),
                        "read_mode": read_mode,
                        "track_center": track_center,
                        "track_height": track_height,
                        "exposure_ms": exposure,
                        "repeats": N,
                        "center_wavelength_nm": wavelength,
                        "grating": grating,
                        "peak_intensity": peak,
                        "spectral_bias_available": bias_available,
                        "dark_noise_file": dark_noise_file,
                        **(
                            {
                                "racer_role": "open_reference_candidate",
                                "units": "ADU",
                                "gain_e_per_adu": 0.7,
                                "saturation_adu": 65535.0,
                                "gain_source": "racer_default_assumption",
                                "racer_detector_signature": (
                                    racer_detector_signature(
                                        collector,
                                        spec,
                                        read_mode,
                                        exposure,
                                    )
                                ),
                            }
                            if read_mode in {"fvb", "image"}
                            else {}
                        ),
                    },
                )
                saved_msg = f" -> {store_path}"
                print(f"Saved collection dataset to {store_path}")

            return {
                "spec": spec,
                "collection_elapsed": collection_elapsed,
                "wavelength": wavelength,
                "grating": grating,
                "peak": peak,
                "saved_msg": saved_msg,
            }

        def complete(result):
            spec = result["spec"]
            wavelength = result["wavelength"]
            grating = result["grating"]
            title = (
                f"Raman point {point_index} | RM | {read_mode} | "
                f"{wavelength:.1f} nm | grating {grating} | "
                f"{exposure:.0f} ms"
            )
            racer_calibration = matching_racer_calibration(
                self, spec, exposure, read_mode
            )
            if read_mode == "image":
                win = DetectorImageWindow(
                    spec,
                    title=title,
                    spectral_calibration=self.spectral_calibration,
                    cosmic_ray_calibration=racer_calibration,
                    exposure_ms=exposure,
                )
            else:
                win = SpectrumWindow(
                    spec,
                    title=title,
                    spectral_calibration=self.spectral_calibration,
                    calibration_changed=self._spectral_calibration_created,
                    spectral_bias=spectral_bias,
                    cosmic_ray_calibration=racer_calibration,
                    exposure_ms=exposure,
                )
            self._show_plot(win)

            self.status.setText(
                f"Status: collected point {point_index} on RM, "
                f"{N}x{exposure:.0f} ms, {wavelength:.1f} nm, "
                f"grating {grating}, {read_mode}, "
                f"{result['collection_elapsed']:.3f} s, "
                f"peak {result['peak']:.1f}{result['saved_msg']}"
            )

        self._acquisition_jobs.start(
            "Selected-point spectra", operation, complete
        )

    def _start_live_raman(self, exposure, read_mode):
        """Start simulated one-frame acquisition cycles off the UI thread."""
        try:
            pt, point_index = self._raman_point_from_active_layer()
            spectral_bias = (
                self._load_spectral_bias()
                if read_mode != "image"
                else None
            )
            self.daq.galvo.stop()
            self.daq.galvo.start()

            read_mode_options = self._collect_read_mode_options(read_mode)

            wavelength = float(self.collector.get_wavelength())
            grating = int(self.collector.get_grating())
            title = (
                f"Raman point {point_index} | RM | {read_mode} | "
                f"{wavelength:.1f} nm | grating {grating} | "
                f"{exposure:.0f} ms"
            )
            collector = self.collector
            point = np.asarray(pt, dtype=float).reshape(1, 2)

            def acquire_one():
                return collector.collect_spectra_image_points(
                    point, exposure, **read_mode_options
                )

            thread = QThread(self)
            worker = LiveSpectrumWorker(
                acquire_one,
                minimum_cycle_seconds=exposure / 1000.0,
            )
            worker.moveToThread(thread)
            thread.started.connect(worker.run)
            worker.spectrum_ready.connect(self._on_live_raman_spectrum)
            worker.failed.connect(self._on_live_raman_failed)
            worker.finished.connect(thread.quit)
            worker.finished.connect(worker.deleteLater)
            thread.finished.connect(self._on_live_raman_finished)

            self._live_raman_thread = thread
            self._live_raman_worker = worker
            self._live_raman_window = None
            self._live_raman_context = {
                "point_index": point_index,
                "read_mode": read_mode,
                "exposure": exposure,
                "wavelength": wavelength,
                "grating": grating,
                "title": title,
                "count": 0,
                "failed": None,
                "spectral_bias": spectral_bias,
            }
            self._set_live_raman_controls(True)
            self.collect_btn.setText("Stop live spectra")
            self.status.setText(
                f"Status: live collection started at point {point_index}; "
                "waiting for spectrum 1..."
            )
            thread.start()
        except Exception as error:
            self.status.setText(f"Status: live collection failed -- {error}")

    def _on_live_raman_spectrum(self, spec, count, elapsed):
        context = self._live_raman_context
        if context is None:
            return
        context["count"] = count
        if context.get("plot_closed"):
            return
        title = f"{context['title']} | live #{count}"
        if self._live_raman_window is None:
            racer_calibration = matching_racer_calibration(
                self,
                spec,
                context["exposure"],
                context["read_mode"],
            )
            if context["read_mode"] == "image":
                window = DetectorImageWindow(
                    spec,
                    title=title,
                    spectral_calibration=self.spectral_calibration,
                    cosmic_ray_calibration=racer_calibration,
                    exposure_ms=context["exposure"],
                )
            else:
                window = SpectrumWindow(
                    spec,
                    title=title,
                    spectral_calibration=self.spectral_calibration,
                    calibration_changed=self._spectral_calibration_created,
                    spectral_bias=context.get("spectral_bias"),
                    cosmic_ray_calibration=racer_calibration,
                    exposure_ms=context["exposure"],
                )
            self._show_plot(window)
            self._live_raman_window = window
        elif context["read_mode"] == "image":
            self._live_raman_window.update_frames(spec, title=title)
        else:
            self._live_raman_window.update_spectrum(spec, title=title)

        peak = float(np.max(spec))
        self.status.setText(
            f"Status: live point {context['point_index']}, spectrum {count}, "
            f"{context['exposure']:.0f} ms, {elapsed:.3f} s elapsed, "
            f"peak {peak:.1f}"
        )

    def _stop_live_raman(self):
        worker = self._live_raman_worker
        if worker is None:
            return
        worker.request_stop()
        self.collect_btn.setEnabled(False)
        self.collect_btn.setText("Stopping after current exposure...")
        self.status.setText(
            "Status: live stop requested; waiting for the current exposure"
        )

    def _on_live_raman_failed(self, message):
        if self._live_raman_context is not None:
            self._live_raman_context["failed"] = message
        self.status.setText(f"Status: live collection failed -- {message}")

    def _on_live_raman_finished(self):
        context = self._live_raman_context or {}
        failed = context.get("failed")
        count = context.get("count", 0)
        thread = self._live_raman_thread
        self._live_raman_worker = None
        self._live_raman_thread = None
        self._live_raman_context = None
        self._live_raman_window = None
        self._set_live_raman_controls(False)
        self.collect_btn.setEnabled(True)
        self._update_collect_live_fields()
        collect_dark = self._collect_dark_after_live_stop
        self._collect_dark_after_live_stop = False
        if not failed and not collect_dark:
            self.status.setText(
                f"Status: live collection stopped after {count} spectrum"
                f"{'s' if count != 1 else ''}"
            )
        if thread is not None:
            thread.deleteLater()
        if collect_dark:
            self.collect_dark_noise_btn.setEnabled(True)
            self.collect_dark_noise_btn.setText("Collect dark noise")
            QTimer.singleShot(0, self.collect_dark_noise)

    def _set_live_raman_controls(self, running):
        controls = (
            self.loading_box,
            self.calib_box,
            self.grid_box,
            self.sel_box,
            self.exposure_input,
            self.n_input,
            self.live_collect_check,
            self.collect_read_mode_combo,
            self.collect_single_track_controls,
            self.collect_save_input,
            self.load_racer_calibration_btn,
            self.clear_racer_calibration_btn,
            self.racer_calibration_settings_btn,
            self.racer_calibration_path_controls,
        )
        if running:
            # Preserve each control's own state, even inside collapsed groups.
            self._live_control_states = [
                (control, control.isEnabledTo(control.parentWidget()))
                for control in controls
            ]
            for control, _enabled in self._live_control_states:
                control.setEnabled(False)
        else:
            for control, enabled in self._live_control_states:
                control.setEnabled(enabled)
            self._live_control_states = []

    # -------- laser aiming calibration --------
    def run_calibration(self):
        """Snapshot settings and start the shared, stoppable workflow."""
        return start_calibration(self)

    # -------- recalibration --------
    def open_selector(self):
        if self.calibration_ds is None:
            self.status.setText(
                "Status: no calibration dataset -- run calibration first"
            )
            return
        try:
            panel = FigurePanel(
                title="Manual laser calibration",
                instructions=(
                    "Click the laser spot. Enter: accept and advance; "
                    "Backspace: previous image. Finish with Save recalibrated "
                    "model in Setup."
                ),
            )
            self.selector = ManualImageSelector(
                self.calibration_ds, figure=panel.figure
            )
            panel.add_cleanup(self.selector.close)
            self._show_plot(panel)
            self.status.setText(
                "Status: selector open -- click through, then save"
            )
        except Exception as e:
            self.status.setText(f"Status: selector failed -- {e}")

    def save_recalibration(self):
        if self.selector is None:
            self.status.setText("Status: no selector -- open it first")
            return
        if self.calibrator is None:
            self.status.setText(
                "Status: no calibrator -- run calibration first"
            )
            return
        if self.calibration_ds is None:
            self.status.setText("Status: no calibration dataset")
            return

        model_name = self.model_name_input.text().strip()
        if not model_name:
            self.status.setText("Status: enter a model name")
            return

        try:
            selected_points = self.selector.selected_points
            self.calibrator.save_new_model(
                self.calibration_ds, selected_points, model_name
            )
            self.transformer = CoordTransformer.from_json(f"{model_name}.json")
            self.tf_path.setText(f"{model_name}.json")
            self.status.setText(f"Status: saved & loaded {model_name}.json OK")
        except Exception as e:
            self.status.setText(f"Status: save failed -- {e}")

    # -------- collect reference spectra --------
    def collect_reference(self):
        """Snapshot settings and start the shared, stoppable workflow."""
        return start_reference(self)

    # -------- spatial mapping --------
    def run_grid_scan(self):
        """Snapshot settings and start the shared, stoppable workflow."""
        return start_grid_scan(self)

    # -------- automated cell selection --------
    def add_mask(self):
        """Add the masked overlay to the viewer using current center/radius."""

        X, Y = self._get_image_xy()
        cy = int(self.sel_cy_input.value())
        cx = int(self.sel_cx_input.value())
        r = int(self.sel_r_input.value())

        try:
            add_mask_with_hole(
                self.viewer,
                image_size=(Y, X),
                circle_center=(cy, cx),
                circle_radius=r,
                small_circle_radius=10,
                color=(255, 0, 0),
                alpha=60,
                small_circle_color=(0, 255, 0),
                small_circle_alpha=255,
            )
            self.status.setText(
                f"Status: mask added at ({cy},{cx}) r={r} OK"
            )
        except Exception as e:
            self.status.setText(f"Status: add_mask failed -- {e}")

    def run_trench_fov_selection(self):
        """Run the combined trench survey using demo pixel-to-stage motion."""
        return start_trench_fov_selection(self, is_demo=True)

    def run_automated_selection(self):
        if self.core is None:
            self.status.setText("Status: not connected")
            return
        if self.default_engine is None:
            self.status.setText("Status: no default engine -- reconnect")
            return

        cy = int(self.sel_cy_input.value())
        cx = int(self.sel_cx_input.value())
        r = int(self.sel_r_input.value())
        autofocus_object = self.sel_af_combo.currentText()
        N_per_fov = int(self.sel_npf_input.value())
        sq_size = float(self.sel_sqsize_input.value())
        sq_n = int(self.sel_sqn_input.value())
        bkd_thres = float(self.sel_bkd_input.value())
        batch = self.sel_batch_combo.currentText() == "True"

        center_cell = self.sel_center_cell_check.isChecked()
        vandermonde_model_path = self.sel_vdm_path.text().strip()
        cellpose_model = self.sel_cellpose_combo.currentText() or "cyto2"
        suppress_pillars = self.sel_suppress_pillars_check.isChecked()
        constrain_trenches = self.sel_constrain_trenches_check.isChecked()

        log = LogWindow(title="Automated selection log")
        self._show_plot(log)

        self.status.setText(
            "Status: running Cellpose from the napari MDA sequence..."
        )
        self.repaint()

        try:
            with _StdoutRedirector(log):
                self._prepare_for_selection()
                self.core.register_mda_engine(self.default_engine)
                point_transformer = self._make_point_transformer(sq_size, sq_n)
                no_autofocus = (
                    autofocus_object is None
                    or str(autofocus_object).strip().lower()
                    in {"", "none"}
                )

                selection_limit = (
                    N_per_fov
                    if center_cell or no_autofocus
                    else N_per_fov + 1
                )

                sources, autofocus_p, new_seq = automated_point_selections(
                    self.core,
                    self.viewer,
                    self.main_window,
                    point_transformer,
                    N=selection_limit,
                    center=(cy, cx),
                    radius=r,
                    autofocus_object=autofocus_object,
                    bkd_thres=bkd_thres,
                    batch=batch,
                    center_cell=center_cell,
                    vandermonde_model_path=(
                        vandermonde_model_path
                        if center_cell
                        else None
                    ),
                    cellpose_model=cellpose_model,
                    direct_pixel_to_stage=True,
                    stage_settle_time=0.0,
                    image_settle_time=0.0,
                    block_mda=True,
                    show_masks=True,
                    cellpose_upsample=3,
                    cell_point_refiner=(
                        self.demo_backend.world.snap_points_to_cell_centers
                    ),
                    suppress_pillars=suppress_pillars,
                    constrain_trenches=constrain_trenches,
                    trench_tracking_config=trench_tracking_config_from_widget(self),
                    minimum_tip_distance_px=float(self.sel_trench_tip_distance_input.value()),
                    minimum_circularity=float(self.sel_trench_circularity_input.value()),
                )
            cell_point_count = sum(
                len(source._points.data)
                for source in sources
                if "cell" in str(getattr(source, "name", "")).lower()
            )
            if cell_point_count == 0:
                self.selection_results = None
                log.append(
                    "\n--- Cellpose returned no selectable cells; "
                    "inspect the Cellpose mask layer ---\n"
                )
                self.status.setText(
                    "Status: Cellpose found no selectable cells -- "
                    "inspect 'Cellpose mask p0' and adjust Center/Radius"
                )
                return
            self.selection_results = {
                "sources": sources,
                "autofocus_p": autofocus_p,
                "new_seq": new_seq,
                "constrain_trenches": constrain_trenches,
            }
            if constrain_trenches:
                self.mda_constrain_trenches_check.setChecked(True)
            n_new = len(new_seq.stage_positions)
            log.append("\n--- selection complete ---\n")
            extra = (
                f" ({n_new} centered positions)" if center_cell else ""
            )
            self.status.setText(
                f"Status: Cellpose selected {cell_point_count} cell point(s); "
                f"quick BF MDA complete{extra} -- then Run Raman MDA"
            )
        except Exception as e:
            log.append(f"\n--- selection failed: {e} ---\n")
            self.status.setText(f"Status: selection failed -- {e}")


    def _toggle_click_to_center(self, checked):
        """Arm/disarm one-shot click-to-center mode."""
        if checked:
            if self._click_center_cb not in self.viewer.mouse_drag_callbacks:
                self.viewer.mouse_drag_callbacks.append(self._click_center_cb)
            self.status.setText(
                "Status: click-to-center ARMED -- click a spot in the image"
            )
        else:
            try:
                self.viewer.mouse_drag_callbacks.remove(self._click_center_cb)
            except ValueError:
                pass

    def refine_selected_cell_points(self):
        """Re-segment selected FOVs and snap only cell points to centroids."""
        if self.core is None:
            self.status.setText("Status: not connected")
            return
        if self.selection_results is None:
            self.status.setText(
                "Status: run automated, manual, or grid selection first"
            )
            return

        sources = self.selection_results.get("sources", ())
        cell_source = next(
            (
                source
                for source in sources
                if "cell" in str(getattr(source, "name", "")).lower()
            ),
            None,
        )
        if cell_source is None:
            self.status.setText("Status: selection has no cells layer")
            return

        log = LogWindow(title="Refine cell points log")
        self._show_plot(log)
        self.status.setText(
            "Status: acquiring BF images and refining cell points..."
        )
        self.repaint()

        try:
            with _StdoutRedirector(log):
                result = refine_cell_source_points(
                    self.core,
                    cell_source,
                    self.selection_results["new_seq"],
                    center_yx=(
                        float(self.sel_cy_input.value()),
                        float(self.sel_cx_input.value()),
                    ),
                    radius=float(self.sel_r_input.value()),
                    max_distance=80.0,
                    cellpose_model=(
                        self.sel_cellpose_combo.currentText() or "cyto2"
                    ),
                    channel=(self.mda_seg_ch_combo.currentText() or "BF"),
                    stage_settle_time=0.0,
                    segmentation_scale=int(self.refine_scale_input.value()),
                    cellpose_upsample=3,
                    point_refiner=(
                        self.demo_backend.world.snap_points_to_cell_centers
                        if self.demo_backend is not None
                        else None
                    ),
                    suppress_pillars=self.sel_suppress_pillars_check.isChecked(),
                    constrain_trenches=(
                        self.sel_constrain_trenches_check.isChecked()
                    ),
                    trench_tracking_config=trench_mda_config_from_widget(self),
                )
            log.append(
                "\n--- refinement complete: "
                f"{result['moved']} moved, "
                f"{result['unmatched']} unmatched ---\n"
            )
            self.status.setText(
                f"Status: refined {result['matched']}/{result['total']} "
                f"cell point(s); {result['moved']} moved"
            )
        except Exception as e:
            log.append(f"\n--- refinement failed: {e} ---\n")
            self.status.setText(f"Status: point refinement failed -- {e}")

    def _click_center_cb(self, viewer, event):
        """napari mouse callback: fires on press while armed."""
        if event.button != 1:          # left click only
            return
        yx = np.array(event.position[-2:], dtype=float)
        # disarm BEFORE moving so a slow move can't eat a second click
        self.click_center_btn.setChecked(False)
        self._move_clicked_to_center(yx)

    def _move_clicked_to_center(self, yx):
        """Move the stage so the clicked pixel lands at (cy, cx)."""
        if self.core is None:
            self.status.setText("Status: not connected")
            return
        try:
            cy = int(self.sel_cy_input.value())
            cx = int(self.sel_cx_input.value())
            offset_yx = yx - np.array([cy, cx], dtype=float)
            stage_dx, stage_dy = offset_yx[1], offset_yx[0]
            x, y = self.core.getXYPosition()
            self.core.setXYPosition(float(x + stage_dx), float(y + stage_dy))
            self.core.waitForSystem()
            self._snap_demo_image()
            self.status.setText(
                f"Status: directly centered ({yx[0]:.0f},{yx[1]:.0f}) "
                f"at ({cy},{cx}) [dX={-stage_dx:.2f}, dY={-stage_dy:.2f}]"
            )
        except Exception as e:
            self.status.setText(f"Status: click-to-center failed -- {e}")

    def run_manual_selection(self):
        """Create empty point-source layers for hand-clicking, mirroring the
        automated selection's (sources, autofocus_p, new_seq) contract.

        N cells-per-FOV is fixed up front by the 'N per FOV' spinbox. In batch
        mode positions are repeated N times and you click N cells per FOV; in
        non-batch mode you click freely."""
        if self.core is None:
            self.status.setText("Status: not connected")
            return
        if self.default_engine is None:
            self.status.setText("Status: no default engine -- reconnect")
            return

        autofocus_object = self.sel_af_combo.currentText()
        N_per_fov = int(self.sel_npf_input.value())
        sq_size = float(self.sel_sqsize_input.value())
        sq_n = int(self.sel_sqn_input.value())
        batch = self.sel_batch_combo.currentText() == "True"

        log = LogWindow(title="Manual selection log")
        self._show_plot(log)

        self.status.setText("Status: setting up manual selection...")
        self.repaint()

        try:
            with _StdoutRedirector(log):
                self._prepare_for_selection()
                self.core.register_mda_engine(self.default_engine)
                point_transformer = self._make_point_transformer(sq_size, sq_n)
                sources, autofocus_p, new_seq = manual_point_selections(
                    self.core, self.viewer, self.main_window,
                    point_transformer,
                    N=N_per_fov,
                    autofocus_object=autofocus_object,
                    batch=batch,
                )

            self.selection_results = {
                "sources": sources,
                "autofocus_p": autofocus_p,
                "new_seq": new_seq,
            }
            hint = (
                f"click {N_per_fov} cell(s) per FOV"
                if batch else "click points freely"
            )
            log.append("\n--- manual layers ready ---\n")
            self.status.setText(
                f"Status: manual selection ready ({len(sources)} layer(s)) -- "
                f"{hint}, then Run Raman MDA"
            )
        except Exception as e:
            log.append(f"\n--- manual selection failed: {e} ---\n")
            self.status.setText(f"Status: manual selection failed -- {e}")

    def center_manual_cells(self):
        """Convert hand-clicked cells (from a non-batch manual selection)
        into one centered stage position per cell via the Vandermonde model."""
        if self.core is None:
            self.status.setText("Status: not connected")
            return
        if self.selection_results is None:
            self.status.setText(
                "Status: run Manual selection and click cells first"
            )
            return
        if self.sel_batch_combo.currentText() == "True":
            self.status.setText(
                "Status: centering requires a NON-batch manual selection"
            )
            return
        vandermonde_model_path = self.sel_vdm_path.text().strip()
        autofocus_object = self.sel_af_combo.currentText()
        cy = int(self.sel_cy_input.value())
        cx = int(self.sel_cx_input.value())
        sq_size = float(self.sel_sqsize_input.value())
        sq_n = int(self.sel_sqn_input.value())
        log = LogWindow(title="Center clicked cells log")
        self._show_plot(log)
        self.status.setText("Status: centering clicked cells...")
        self.repaint()
        try:
            with _StdoutRedirector(log):
                point_transformer = self._make_point_transformer(sq_size, sq_n)
                sources, autofocus_p, new_seq = center_manual_selections(
                    self.core, self.viewer, self.main_window,
                    point_transformer,
                    sources=self.selection_results["sources"],
                    vandermonde_model_path=vandermonde_model_path,
                    autofocus_object=autofocus_object,
                    center=(cy, cx),
                    direct_pixel_to_stage=True,
                )
            self.selection_results = {
                "sources": sources,
                "autofocus_p": autofocus_p,
                "new_seq": new_seq,
                "autofocus_object": autofocus_object,
                "batch": False,
            }
            n_new = len(new_seq.stage_positions)
            log.append("\n--- centering complete ---\n")
            self.status.setText(
                f"Status: centered {n_new} cell position(s) -- "
                "then Run Raman MDA"
            )
        except Exception as e:
            log.append(f"\n--- centering failed: {e} ---\n")
            self.status.setText(f"Status: centering failed -- {e}")

    def run_grid_selection(self):
        """Build a grid of stage positions around the current stage XY, each
        carrying the same single fixed point (grid_point_selections). No
        autofocus, non-batch. Stores the (sources, autofocus_p, new_seq) that
        Run Raman MDA consumes."""
        if self.core is None:
            self.status.setText("Status: not connected")
            return
        if self.default_engine is None:
            self.status.setText("Status: no default engine -- reconnect")
            return

        fov_x = int(self.grid_fovx_input.value())
        fov_y = int(self.grid_fovy_input.value())
        x_range = float(self.grid_xrange_input.value())
        y_range = float(self.grid_yrange_input.value())
        x_step = float(self.grid_xstep_input.value())
        y_step = float(self.grid_ystep_input.value())
        repeats = int(self.grid_repeats_input.value())
        sq_size = float(self.sel_sqsize_input.value())
        sq_n = int(self.sel_sqn_input.value())
        autofocus_object = self.grid_af_combo.currentText()

        log = LogWindow(title="Stage grid log")
        self._show_plot(log)

        self.status.setText("Status: generating stage grid...")
        self.repaint()

        try:
            with _StdoutRedirector(log):
                self.core.register_mda_engine(self.default_engine)
                from useq import MDASequence

                origin_x, origin_y = self.core.getXYPosition()
                demo_sequence = MDASequence(
                    stage_positions=[
                        {
                            "x": float(origin_x),
                            "y": float(origin_y),
                            "z": float(self.core.getPosition()),
                        }
                    ],
                    channels=[{"config": "BF", "exposure": 10.0}],
                    z_plan={"range": 0.0, "step": 1.0},
                    time_plan={"interval": 0.0, "loops": 1},
                )
                point_transformer = self._make_point_transformer(sq_size, sq_n)
                sources, autofocus_p, new_seq = grid_point_selections(
                    self.core, self.viewer, self.main_window,
                    point_transformer,
                    fov_x=fov_x, fov_y=fov_y,
                    x_range=x_range, y_range=y_range,
                    x_step=x_step, y_step=y_step,
                    repeats=repeats,
                    use_blank_images=self.grid_blank_check.isChecked(),
                    autofocus_object=autofocus_object,
                    sequence=demo_sequence,
                    block_mda=True,
                )

            self.selection_results = {
                "sources": sources,
                "autofocus_p": autofocus_p,
                "new_seq": new_seq,
                "autofocus_object": autofocus_object,
                "batch": False,
            }
            n_pos = len(autofocus_p)
            log.append("\n--- stage grid ready ---\n")
            self.status.setText(
                f"Status: stage grid ready ({n_pos} positions, "
                f"{repeats} pts each at ({fov_x},{fov_y})) -- then Run Raman MDA"
            )
        except Exception as e:
            log.append(f"\n--- stage grid failed: {e} ---\n")
            self.status.setText(f"Status: stage grid failed -- {e}")

    # -------- run raman MDA --------
    def run_raman_mda(self):
        if not confirm_raman_mda(self, demo=True):
            return
        if self.core is None:
            self.status.setText("Status: not connected")
            return
        if self.collector is None or self.transformer is None:
            self.status.setText(
                "Status: collector/transformer missing -- reconnect"
            )
            return
        if self.selection_results is None:
            self.status.setText(
                "Status: no selection results -- "
                "run automated selection first"
            )
            return

        sources = self.selection_results["sources"]
        autofocus_p = self.selection_results["autofocus_p"]
        new_seq = self.selection_results["new_seq"]
        demo_cell_point_count = sum(
            len(source._points.data)
            for source in sources
            if "cell" in str(getattr(source, "name", "")).lower()
        )
        if demo_cell_point_count == 0:
            self.status.setText(
                "Status: no automated cell points -- run selection again"
            )
            return
        n_pos = len(new_seq.stage_positions)
        afp_text = self.mda_afp_input.text().strip()
        imgp_text = self.mda_imgp_input.text().strip()
        try:
            autofocus_values, imaging_values = resolve_position_specs(
                afp_text,
                imgp_text,
                n_pos,
                autofocus_p,
            )
        except ValueError as e:
            self.status.setText(f"Status: {e}")
            return
        autofocus_p = np.asarray(autofocus_values, dtype=int)
        image_p = np.asarray(imaging_values, dtype=int)
        if afp_text and afp_text.lower() != "none":
            print(f"[autofocus_p] manual override: {autofocus_p.tolist()}")
        if imgp_text and imgp_text.lower() != "none":
            print(f"[image_p] manual override: {image_p.tolist()}")

        af_choice = self.selection_results.get(
            "autofocus_object", self.sel_af_combo.currentText()
        )
        autofocus_enabled = af_choice not in ("None", "none", "", None)
        autofocus_object = af_choice if autofocus_enabled else "laser"
        segment_and_track = self.mda_seg_track_check.isChecked()
        maximum_tracking_movement_px = float(self.mda_max_move_input.value())
        auto_add_new_cells = (
            segment_and_track
            and self.mda_auto_add_cells_check.isChecked()
        )
        suppress_pillars = (
            segment_and_track
            and self.mda_suppress_pillars_check.isChecked()
        )
        constrain_trench_tracking = (
            segment_and_track
            and self.mda_constrain_trenches_check.isChecked()
        )
        trench_config = (
            trench_mda_config_from_widget(self) if constrain_trench_tracking else None
        )
        batch = self.selection_results.get(
            "batch", self.sel_batch_combo.currentText() == "True"
        )
        if auto_add_new_cells and batch:
            self.status.setText(
                "Status: automatically adding new cells is not supported "
                "in integrated batch mode"
            )
            return
        sq_size = float(self.sel_sqsize_input.value())
        sq_n = int(self.sel_sqn_input.value())
        if batch and self._make_point_transformer(sq_size, sq_n).multiplier < 2:
            self.status.setText(
                "Status: batch mode needs a pattern with >= 2 points "
                "(increase N)"
            )
            return

        out_dir = self.mda_dir_input.text().strip() or "data/run"
        os.makedirs(out_dir, exist_ok=True)
        raman_offset = float(self.mda_raman_off_input.value())
        af_range = float(self.mda_af_range_input.value())
        maximum_autofocus_z_shift_um = float(
            self.mda_af_reject_input.value()
        )
        search_pts = int(self.mda_search_pts_input.value())
        laser_autofocus_exposure_ms = float(self.mda_laser_af_exposure_input.value())
        fine_search_range = float(self.mda_fine_range_input.value())
        fine_search_pts = int(self.mda_fine_pts_input.value())
        total_exp = float(self.mda_exp_input.value())
        loops = int(self.mda_loops_input.value())
        interval = float(self.mda_interval_input.value())
        refocus_every = int(self.mda_refocus_input.value())
        raman_interval_timepoints = int(self.mda_raman_interval_input.value())
        segment_channel = self.mda_seg_ch_combo.currentText() or "BF"
        seg_scale = float(self.mda_seg_scale_input.value())
        cellpose_model = self.mda_seg_model_combo.currentText() or "cyto2"
        segment_crop = (
            self.mda_seg_crop_combo.currentText() == "True"
            and not constrain_trench_tracking
        )
        tracking_config = self.mda_track_cfg_input.text().strip() or "particle_config.json"
        cy = int(self.sel_cy_input.value())
        cx = int(self.sel_cx_input.value())
        circle_center=(cy, cx)
        circle_radius = int(self.sel_r_input.value())

        try:
            z_relative = self._parse_float_list(
                self.mda_zrel_input.text(), "Z relative"
            )
            raman_z_indices = self._parse_int_list(
                self.mda_rz_input.text(), "Raman z indices"
            )
        except ValueError as e:
            self.status.setText(f"Status: {e}")
            return

        extra_channels = []
        seen = set()
        for entry in self.mda_channel_rows:
            if not entry["combo"].isEnabled():
                continue
            ch = entry["combo"].currentText()
            if not ch or ch in seen:
                continue
            seen.add(ch)
            extra_channels.append((ch, float(entry["exp"].value())))

        log = LogWindow(title="Raman MDA log")
        log.append(self._confirmed_mda_summary + "\n\n")
        self._show_plot(log)

        self.status.setText("Status: starting Raman MDA...")
        self.repaint()

        try:
            import datetime as _dt
            from useq import ZRelativePositions
            from raman_mda_engine import (
                RamanEngine as BaseRamanEngine,
                RamanTiffAndNumpyWriter,
            )
            try:
                img_x = int(self.core.getImageWidth())
                img_y = int(self.core.getImageHeight())
            except Exception:
                img_x, img_y = self._get_image_xy()
            RamanEngine = make_live_cell_engine_type(BaseRamanEngine)

            with _StdoutRedirector(log):
                engine = RamanEngine(
                    spectra_collector=self.collector,
                    transformer=self.transformer,
                    batch=batch,
                    autofocus=autofocus_enabled,
                    autofocus_p=autofocus_p,
                    image_p=image_p,
                    autofocus_object=autofocus_object,
                    maximum_autofocus_z_shift_um=(
                        maximum_autofocus_z_shift_um
                    ),
                    segment_and_track=segment_and_track,
                    tracking_log=log.append,
                    maximum_tracking_movement_px=maximum_tracking_movement_px,
                    auto_add_new_cells=auto_add_new_cells,
                    constrain_trench_tracking=constrain_trench_tracking,
                    trench_tracking_config=trench_config,
                    scale=seg_scale,
                    segment_channel=segment_channel,
                    cellpose_model=cellpose_model,
                    segment_crop=segment_crop,
                    tracking_config=tracking_config,
                    raman_glass_offset=raman_offset,
                    autofocus_search_range=af_range,
                    laser_autofocus_exposure_ms=laser_autofocus_exposure_ms,
                    search_pts=search_pts,
                    fine_search_range=fine_search_range,
                    fine_search_pts=fine_search_pts,
                    refocus_every=refocus_every,
                    raman_interval_timepoints=raman_interval_timepoints,
                    image_x=img_x,
                    image_y=img_y,
                    skip_imaging_for_same_pos=True,
                    config_file=self.cfg_path.text().strip() or "test3.cfg",
                    circle_center=circle_center,
                    circle_radius=circle_radius,
                    shutter_device=None,
                    **pillar_suppression_kwargs(
                        BaseRamanEngine,
                        suppress_pillars,
                    ),
                )

                self.core.register_mda_engine(engine)

                self.mda_writer = RamanTiffAndNumpyWriter(out_dir)
                engine.tracking_writer = self.mda_writer
                engine.aiming_sources = sources

                point_transformer = self._make_point_transformer(sq_size, sq_n)

                if batch:
                    final_seq = set_up_new_seq(
                        self.main_window, point_transformer, engine,
                        seq=new_seq, total_exposure=total_exp,
                        batch=batch, z_plan="middle",
                    )
                else:
                    final_seq = set_up_new_seq(
                        self.main_window, point_transformer, engine,
                        seq=new_seq,
                        total_exposure=(
                            total_exp * point_transformer.multiplier
                        ),
                        batch=batch, z_plan="middle",
                    )

                new_time_plan = final_seq.time_plan.replace(
                    loops=loops,
                    interval=_dt.timedelta(seconds=interval),
                )
                new_z_plan = ZRelativePositions(relative=z_relative)

                from useq import Channel

                sequence_channels = (
                    Channel(config="BF", exposure=10.0),
                    Channel(config="RM", exposure=10.0),
                )

                final_seq = final_seq.replace(
                    axis_order=("t", "p", "c", "z"),
                    time_plan=new_time_plan,
                    z_plan=new_z_plan,
                    channels=sequence_channels,
                )

                if "raman" in final_seq.metadata:
                    final_seq.metadata["raman"]["z"] = raman_z_indices
                    final_seq.metadata["raman"]["refocus_every"] = refocus_every
                    final_seq.metadata["raman"]["raman_interval_timepoints"] = raman_interval_timepoints
                    if trench_config is not None:
                        final_seq.metadata["raman"]["trench_pitch_px"] = trench_config.pitch_px
                    if autofocus_enabled and autofocus_object == "laser":
                        final_seq.metadata["raman"]["laser_autofocus_exposure_ms"] = laser_autofocus_exposure_ms
                    final_seq.metadata["raman"]["channel"] = "RM"
                else:
                    print(
                        "[warn] final_seq.metadata has no 'raman' key; "
                        "skipping raman['z']"
                    )

                print(
                    f"Starting MDA: {loops} loops, interval={interval}s, "
                    f"z_rel={z_relative}, raman_z={raman_z_indices}, "
                    f"autofocus={autofocus_enabled} ({af_choice}), "
                    f"laser_af_exposure_ms={laser_autofocus_exposure_ms:g}, "
                    f"max_af_jump={maximum_autofocus_z_shift_um}um, "
                    f"segment_and_track={segment_and_track}, "
                    f"max_tracking_movement={maximum_tracking_movement_px}px, "
                    f"auto_add_new_cells={auto_add_new_cells}, "
                    f"suppress_pillars={suppress_pillars}, "
                    "constrain_trench_tracking="
                    f"{constrain_trench_tracking}, "
                    f"search_pts={search_pts}, fine_range={fine_search_range}, "
                    f"fine_pts={fine_search_pts}, refocus_every={refocus_every}, "
                    f"cell_raman_every={raman_interval_timepoints}, "
                    f"image=({img_x}x{img_y}), "
                    f"extra channels={[ch for ch, _ in extra_channels]}, "
                    f"demo_cell_points={demo_cell_point_count}, "
                    f"shutter={engine._shutter_device!r}"
                )
                print(
                    f"[debug] engine._autofocus={engine._autofocus}, "
                    f"engine._segment_and_track={engine._segment_and_track}, "
                    "engine._auto_add_new_cells="
                    f"{getattr(engine, '_auto_add_new_cells', False)}, "
                    "engine._suppress_pillars="
                    f"{getattr(engine, '_suppress_pillars', False)}, "
                    "engine._constrain_trench_tracking="
                    f"{getattr(engine, '_constrain_trench_tracking', False)}"
                )
                self.core.run_mda(final_seq)

            log.append("\n--- MDA started ---\n")
            self.status.setText(
                "Status: Raman MDA started OK "
                f"({demo_cell_point_count} selected cell points, shutter=None)"
            )
        except Exception as e:
            log.append(f"\n--- MDA failed: {e} ---\n")
            self.status.setText(f"Status: MDA failed -- {e}")

    def stop_raman_mda(self):
        if self.core is None:
            self.status.setText("Status: not connected")
            return
        try:
            # cancel() requests a clean stop; the MDA finishes its current
            # event and then exits. For an immediate halt, also stop sequence
            # acq.
            self.core.mda.cancel()
            try:
                self.core.stopSequenceAcquisition()
            except Exception:
                pass
            self.status.setText("Status: stop requested OK")
        except Exception as e:
            self.status.setText(f"Status: stop failed -- {e}")


__all__ = ["DemoWidget"]
