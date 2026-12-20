"""Central hover-help text for HardwareWidget fields.

Every entry in HELP is keyed by the *attribute name* of the widget on
HardwareWidget (e.g. "sel_af_combo" -> self.sel_af_combo). Call
``apply_tooltips(self)`` once at the end of HardwareWidget.__init__ to
attach all of these as hover tooltips.

The wording is drawn from the napari-raman-widget user manual, so the
tooltips and the PDF stay consistent. To edit help text, change the dict
below -- no changes to widget.py are needed.
"""

# NOTE: Qt wraps long tooltips on its own; use an embedded "\n" to force a
# line break. Keep entries to a sentence or two.
HELP = {
    # ================= LOADING =================
    "cfg_path": (
        "Micro-Manager device configuration (.cfg) loaded on Connect. "
    ),
    "tf_path": (
        "Coordinate transformer (.json) mapping bright-field pixels to Raman "
        "galvo volts. Required for point collection, calibration, reference, "
        "mapping and Raman MDA."
    ),
    "sel_vdm_path": (
        "Pixel-to-stage Vandermonde model (.json). Used only when cells are "
        "physically centered -- required by Center cell and Click to center."
    ),
    "spectral_calibration_path": (
        "Optional pixel-to-wavenumber calibration (.json), selected explicitly "
        "for this session. New plots always start in pixels; check Show "
        "wavenumber on a plot to apply the calibration."
    ),
    "out_path": (
        "Draft output folder; typing or browsing does not activate it. Click "
        "Apply folder to use it for future relative outputs (Connect also "
        "applies it); Active folder shows the directory currently in use."
    ),
    "apply_output_folder_btn": (
        "Create/validate the selected folder and make it the process-wide "
        "working directory without reconnecting; existing files are not "
        "moved and absolute output paths stay unchanged. Stop all Raman/demo "
        "acquisitions, live imaging and MDA before applying."
    ),
    "wl_input": (
        "Desired spectrometer center wavelength (nm). The bold label shows "
        "the hardware value. Update is enabled only after connecting."
    ),
    "wl_update_btn": "Apply the wavelength above to the spectrometer.",
    "grating_combo": (
        "Installed gratings (1-based), populated after connecting. The "
        "current grating is pre-selected."
    ),
    "grating_update_btn": (
        "Move the turret to the selected grating and report groove density "
        "and center wavelength. Wait for motion to finish before acquiring."
    ),
    "connect_btn": (
        "Unload old devices, load the CFG, open the napari-micromanager dock, "
        "create the collector/DAQ, load both models, and refresh channels, "
        "wavelength and gratings."
    ),
    "disconnect_btn": (
        "Unload devices and clear all calibration, selection, writer and "
        "model state."
    ),
    "reload_tf_btn": (
        "Reload the Raman transformer AND Vandermonde model from disk without "
        "reconnecting hardware."
    ),

    # ============ COLLECT SPECTRA (points layer) ============
    "exposure_input": "Integration time used by the spectrum collector (ms).",
    "n_input": (
        "Number of identical copies of the transformed galvo coordinate "
        "acquired. Minimum of 2 is enforced (DAQ needs >= 2 samples)."
    ),
    "live_collect_check": (
        "Acquire one detector frame per exposure, refresh the same plot, and "
        "continue until Stop is clicked. Live display is not saved."
    ),
    "collect_read_mode_combo": (
        "FVB returns the current full-vertical-binned spectrum; single-track "
        "returns one spectrum from the configured detector rows; image "
        "returns a full 2-D detector frame."
    ),
    "collect_track_center_input": (
        "Center detector row used only for single-track readout. It must be "
        "within the connected detector's vertical pixel range."
    ),
    "collect_track_height_input": (
        "Number of adjacent detector rows summed in single-track mode "
        "(minimum 2)."
    ),
    "dark_noise_path": (
        "Optional NumPy .npy array containing repeated dark spectra acquired "
        "with matching exposure and detector readout settings. Leave blank "
        "for raw plots only. Starts as None each session; Clear removes the "
        "current selection."
    ),
    "collect_dark_noise_btn": (
        "Stop camera or Raman live acquisition, close the Raman shutter, "
        "and collect repeated dark spectra or frames in a background job "
        "with measured progress and Stop/Log controls. Completed FVB runs "
        "save matching .npy bias and RACER closed-shutter .zarr files; Image "
        "runs save the .zarr calibration. Interrupted runs are discarded."
    ),
    "collect_save_input": (
        "Optional base filename. Saves detector data, settings, and measured "
        "timing together in one xarray .zarr dataset under the working "
        "directory. Blank = display only."
    ),
    "collect_btn": (
        "Create a centered Raman Points layer when none exists, restart the "
        "galvo, transform the selected (or newest) point, then collect once "
        "or start/stop live acquisition."
    ),

    # ============ LASER AIMING CALIBRATION ============
    "cal_n_input": (
        "Spectra acquired per calibration target. More repeats increase time "
        "but can stabilize detection."
    ),
    "cal_exp_input": "Raman exposure used by the calibrator (ms).",
    "cal_volts_input": (
        "Galvanometer-voltage extent of the calibration. Keep within the "
        "confirmed operating range of the rig."
    ),
    "cal_grid_input": (
        "Calibration sampling density (grid side). Larger grids need "
        "substantially more measurements."
    ),
    "cal_thres_input": (
        "Detection threshold used to accept/localize calibration responses "
        "(interpreted by Calibrator)."
    ),
    "calibrate_btn": (
        "Acquire a new calibration dataset in the background with real "
        "progress in the task strip and log. Stop waits for the current "
        "hardware step; a calibration cancelled before saving is not saved. "
        "Click a result point to inspect its recorded spectrum."
    ),
    "recal_check": (
        "Reveal the controls for manually correcting the current calibration."
    ),
    "model_name_input": (
        "Base filename for the corrected transformer. Save writes "
        "<name>.json, loads it immediately, and updates the Loading path."
    ),
    "open_selector_btn": (
        "Open the last calibration dataset for correction. Click a point; "
        "Enter=advance, Backspace=back, R=reset, N=mark frame NaN."
    ),
    "save_model_btn": (
        "Save the corrected transformer as <Model name>.json and immediately "
        "activate it."
    ),

    # ============ AXIAL BACKGROUND SCAN ============
    "ref_name_input": "Human-readable prefix for the saved output.",
    "ref_exp_input": "Exposure for each Raman spectrum (ms).",
    "ref_n_input": "Replicate spectra acquired at each axial (Z) position.",
    "ref_range_input": (
        "Half-range (um) around the starting Z; the scan spans -range..+range. "
        "Verify objective clearance."
    ),
    "ref_pts_input": "Number of axial samples across the full search interval.",
    "ref_collect_btn": (
        "Preview the selected point, Z positions, repeats, duration lower "
        "bound, and output path before starting the axial background scan. "
        "The scan restores the original Z; it does not choose a focus. "
        "Stop waits for the current batch and saves completed Z planes as "
        "an explicitly partial reference dataset."
    ),

    # ============ SPATIAL MAPPING ============
    "scan_name_input": "Label inserted into the saved Zarr filename.",
    "scan_exp_input": "Exposure at every Raman grid coordinate (ms).",
    "scan_sampling_mode_combo": (
        "Both modes clip a uniform equal-X/Y square lattice to the selected "
        "ROI. Total points automatically calculates the spacing for an "
        "approximate target count per Z plane; Pixel spacing uses your chosen "
        "spacing. Select one closed rectangle, ellipse, or polygon; at least "
        "two sample points are required. An active 2D Labels layer instead "
        "uses all non-zero label pixels; zero background is excluded."
    ),
    "scan_total_points_input": (
        "Target number of Raman points per Z plane (2 to 250,000), not a grid "
        "side. Uniform X/Y spacing is calculated automatically, then the "
        "square grid is clipped to the ROI. The actual count is approximate; "
        "review target versus actual count and calculated spacing in the preview. "
        "For Labels, the target covers all non-zero labels together, not each label."
    ),
    "scan_spacing_input": (
        "Same X and Y spacing in image pixels for a square sampling lattice "
        "clipped to the selected ROI. The preview reports the actual count; "
        "at least two points must fit."
    ),
    "scan_z_input": (
        "Base Raman Z = current Z minus this offset (um). The stage returns to "
        "its original Z during normal completion or stop cleanup."
    ),
    "scan_zscan_check": (
        "Collect the full Raman grid at multiple Z planes instead of one."
    ),
    "scan_zrange_input": (
        "Half-range (+/- um) around the base Raman Z. Z-scan only."
    ),
    "scan_zsteps_input": "Evenly spaced planes across the full Z range.",
    "add_channel_btn": (
        "Add a Micro-Manager channel + exposure snapped once per scan. "
        "Duplicates are ignored; BF is excluded (always captured before/after)."
    ),
    "scan_btn": (
        "Preview sampling points inside one selected closed rectangle, ellipse, "
        "or polygon ROI in the active Shapes layer, or all non-zero labels "
        "in an aligned 2D Labels layer. Shows uniform X/Y spacing, "
        "target versus actual point count, Z positions, total spectra, exposure-only "
        "duration, and output path. Start scan turns off camera live mode and "
        "creates a read-only Points layer for a label-based scan. Stop "
        "waits for the current batch, closes the Raman shutter, restores Z, "
        "and saves completed spectra as an explicitly partial scan."
    ),

    # ============ GENERATE STAGE GRID ============
    "grid_af_combo": (
        "Autofocus mode attached to the generated positions. Also controls "
        "which MDA autofocus fields are visible."
    ),
    "grid_fovx_input": (
        "Fixed image X pixel used at every field of view (paired with FOV y)."
    ),
    "grid_fovy_input": (
        "Fixed image Y pixel used at every field of view (paired with FOV x)."
    ),
    "grid_xrange_input": (
        "Half-width (+/- um) of the stage grid about the current X. Total "
        "span is twice this."
    ),
    "grid_yrange_input": (
        "Half-width (+/- um) of the stage grid about the current Y. Total "
        "span is twice this."
    ),
    "grid_xstep_input": (
        "Stage spacing in X (um). Confirm positions stay within stage/sample "
        "limits."
    ),
    "grid_ystep_input": (
        "Stage spacing in Y (um). Confirm positions stay within stage/sample "
        "limits."
    ),
    "grid_repeats_input": (
        "Identical points at each stage position. Minimum of 2 required by "
        "the DAQ."
    ),
    "grid_blank_check": (
        "Use blank placeholder images to establish dimensions. Turn off when "
        "real per-position BF images are needed."
    ),
    "run_grid_sel_btn": (
        "Stop live mode, prepare the MDA sequence, build the stage grid, and "
        "prepare sources / autofocus_p / new_seq for Run Raman MDA."
    ),

    # ============ AUTOMATED CELL SELECTION ============
    "sel_cy_input": (
        "Center of the circular permitted region (Y pixel). Same value is "
        "passed to the Raman MDA engine."
    ),
    "sel_cx_input": (
        "Center of the circular permitted region (X pixel). Same value is "
        "passed to the Raman MDA engine."
    ),
    "sel_r_input": (
        "Radius of the permitted circular region (px). Also passed to the "
        "Raman MDA engine."
    ),
    "add_mask_btn": (
        "Add a red masked overlay with a green center marker to inspect the "
        "permitted region before selection."
    ),
    "click_center_btn": (
        "Arm a one-shot viewer click that moves the stage so the clicked "
        "feature reaches Center Y/X. Needs a Vandermonde model + hardware; "
        "commands stage motion."
    ),
    "sel_af_combo": (
        "Autofocus strategy saved with the selection. None disables autofocus "
        "in the later MDA."
    ),
    "sel_npf_input": (
        "Requested cell count per FOV. Automated selection passes N+1 to its "
        "helper; in manual batch mode it is the exact clicks per FOV."
    ),
    "sel_center_cell_check": (
        "Split detections into one new stage position per cell, each shifted "
        "so the cell sits at the center. Requires the Vandermonde model."
    ),
    "sel_shape_combo": (
        "Shape of the Raman subpoint pattern placed around each selected cell."
    ),
    "sel_sqsize_input": "Spatial extent of the aiming point pattern (px).",
    "sel_sqn_input": (
        "Pattern sampling parameter. Batch MDA requires the resulting pattern "
        "multiplier to be at least 2."
    ),
    "sel_bkd_input": (
        "Distance threshold (px) used by automated selection for background "
        "placement."
    ),
    "sel_batch_combo": (
        "Batch vs individual point handling. Must agree with how the dataset "
        "is later generated."
    ),
    "sel_cellpose_combo": (
        "Model used for ordinary cell selection. Learned trenches use the bundled Bud model."
    ),
    "sel_suppress_pillars_check": (
        "Run Cellpose normally, then remove labels whose rotated mask fits "
        "at least 75% of the measured 78 x 56 px pillar rectangle."
    ),
    "run_selection_btn": (
        "Prepare the MDA widget, run Cellpose-based selection, create source "
        "layers and a new sequence, and store them for Raman MDA."
    ),
    "refine_scale_input": (
        "Cellpose downscaling used by Refine cell points. The default 4 is "
        "faster; use 1 for full-resolution segmentation when cells are small. "
        "Only the Center/Radius ROI is processed, and the model is reused."
    ),
    "refine_cell_points_btn": (
        "After any selection, acquire fresh BF images and move each cells-layer "
        "point to the center of its segmented cell. Progress appears in the "
        "refinement log; autofocus points and stage positions are not changed."
    ),
    "run_manual_btn": (
        "Create empty point-source layers to hand-click cells. Batch = click "
        "exactly N per FOV before starting; non-batch = click freely, including "
        "while the MDA is running. Live additions and moves are preserved "
        "across tracking refreshes."
    ),
    "center_manual_btn": (
        "Turn each clicked cell (non-batch) into a centered stage position via "
        "the Vandermonde model, replacing the selection results."
    ),

    # ============ RUN RAMAN MDA ============
    "mda_dir_input": (
        "Directory for Raman TIFF/NumPy outputs. Blank uses data/run."
    ),
    "mda_afp_input": (
        "A single positive integer N autofocuses every Nth position starting "
        "at 0. A comma-separated value such as 0,2,5 uses exactly those "
        "zero-based indices. Other positions reuse the preceding autofocus "
        "position's latest accepted Z at each time point. "
        "Blank or 'None' uses the selection."
    ),
    "mda_imgp_input": (
        "A single positive integer N images every Nth position starting at 0. "
        "A comma-separated value such as 0,2,5 uses exactly those zero-based "
        "indices. Blank or 'None' uses the original selection, independently "
        "of any autofocus override."
    ),
    "mda_raman_off_input": "Axial offset used for the Raman measurement (um).",
    "mda_af_range_input": "Coarse autofocus range. Hidden if autofocus is None.",
    "mda_af_reject_input": (
        "Maximum accepted autofocus Z change from the previous position, "
        "applied after the first time point. At t=0, any finite change is "
        "allowed. Non-finite results always restore the previous Z."
    ),
    "mda_search_pts_input": "Coarse autofocus sample count.",
    "mda_laser_af_exposure_input": (
        "Camera exposure for each laser autofocus image during the coarse and fine "
        "Z scans, in milliseconds. Default 0.1 ms. Cell Raman spectra use the "
        "separate exposure per cell setting."
    ),
    "mda_fine_range_input": (
        "Fine autofocus half-range (+/- um). Shown only for laser autofocus."
    ),
    "mda_fine_pts_input": "Fine laser-autofocus sample count.",
    "mda_seg_track_check": (
        "Re-segment images and update aiming during the time series."
    ),
    "mda_max_move_input": (
        "Maximum accepted tracking movement per update in full-resolution "
        "image pixels (default 35). Applies to regular, pillar, and trench "
        "tracking. Trench aims also have a hard 35-pixel camera limit. "
        "Trench matches are ranked by brightfield correlation minus 0.0005 times "
        "squared displacement from the registered prediction."
    ),
    "mda_auto_add_cells_check": (
        "After each tracking refresh after the first time point, add one "
        "target for every newly appearing segmented cell. Manual points added "
        "during acquisition are preserved. Available only in non-batch mode."
    ),
    "mda_suppress_pillars_check": (
        "Run Cellpose normally, then remove labels whose rotated mask fits "
        "at least 75% of the measured 78 x 56 px pillar rectangle."
    ),
    "mda_constrain_trenches_check": (
        "Segment and track only the learned trench containing or nearest "
        "the selection circle's center in the first frame. Keep that trench "
        "as the device drifts, sharing its alignment between segmentation "
        "and tracking. Use its full safe interior without "
        "circular clipping, excluding half a flat-tip length inward from the tip. "
        "Cell masks can reach 28 camera pixels farther toward the opening. "
        "A cell that crosses this boundary keeps its observed contour. "
        "The bundled Bud Cellpose model segments the straightened brightfield trench "
        "at native resolution. Motion-only btrack, cell image features and neighboring "
        "cell movements help maintain identity. The tracker checks group motion in both "
        "directions. A cell linked by its two flanking neighbors is marked yellow. "
        "Each cell can receive one Raman point "
        "and must retain at least 50% of its previous area. Automatic moves stay within "
        "35 camera pixels or the smaller configured limit. Yellow marks an uncertain "
        "on-cell landing or a hold at the previous aim. Raman flags these spectra as uncertain. "
        "Drag a point to correct its aim. Manual drags and "
        "tracking decisions are saved in the run's aiming/tracking.log."
    ),
    "mda_seg_ch_combo": "Micro-Manager channel used for segmentation.",
    "mda_seg_scale_input": (
        "Image scale used during segmentation. Minimum value is 1."
    ),
    "mda_seg_model_combo": (
        "Cellpose model for time-series re-segmentation (cyto2 preferred)."
    ),
    "mda_seg_crop_combo": (
        "Whether segmentation is cropped to the circular mask region. "
        "Ignored in trench mode: the trench initially nearest the "
        "selection circle's center follows device drift and replaces the circular crop."
    ),
    "mda_track_cfg_input": "Particle-tracking configuration file (.json).",
    "mda_exp_input": (
        "Total exposure while building the Raman sequence (ms). In non-batch "
        "mode it is multiplied by the aiming-pattern multiplier."
    ),
    "mda_loops_input": "Number of temporal repetitions (time points).",
    "mda_interval_input": "Requested interval between time points (s).",
    "mda_refocus_input": (
        "Run enabled autofocus and aim tracking at time point 0 and every N "
        "time points after that, including time points between Raman collections."
    ),
    "mda_raman_interval_input": (
        "Collect target spectra at time point 0 and every N time points after that. "
        "For example, 3 collects at 0, 3, 6, and so on. Autofocus and tracking "
        "follow the separate refocus and segment interval."
    ),
    "mda_zrel_input": (
        "Relative Z planes (comma-separated um) that replace the sequence Z "
        "plan, e.g. '0, 4'. Must parse as floats."
    ),
    "mda_rz_input": (
        "0-based indices into the Z list where Raman is requested. Every "
        "index must exist (two Z values -> valid indices 0 and 1)."
    ),
    "mda_add_channel_btn": (
        "Add any Micro-Manager channel (incl. BF) to the sequence. Duplicates "
        "ignored; added channels inherit the first channel as a template."
    ),
    "run_mda_btn": (
        "Build and launch the final t,p,c,z acquisition using the selection "
        "sources, replaced time/Z plans and Raman metadata."
    ),
    "stop_mda_btn": (
        "Request MDA cancellation and stop sequence acquisition; the current "
        "hardware event may finish before exit."
    ),
    "gen_dataset_btn": (
        "Load a completed run directory (using the current batch value) and "
        "write ds_<run>.zarr + df_<run>.pkl, then open the dataset viewer."
    ),

    # ---- pixel-to-stage calibration (inside Generate stage grid) ----
    "px2stage_check": "Reveal the Vandermonde pixel-to-stage calibration workflow.",
    "px2stage_ds_path": (
        "Generated dataset (.zarr) with a JSON useq_sequence attribute and one "
        "image per stage position."
    ),
    "px2stage_degree_input": (
        "Polynomial degree. Degree d needs >= (d+1)(d+2)/2 valid points; "
        "prefer the lowest degree with adequate residuals."
    ),
    "px2stage_pick_btn": (
        "Open images position by position; click the same feature in each "
        "frame. Skipped/NaN frames are excluded."
    ),
    "px2stage_name_input": (
        "Suggested save name; a save dialog still asks for the final location."
    ),
    "px2stage_save_btn": (
        "Center coordinates, report degree 1-3 RMSE, fit the selected degree, "
        "and save JSON (also copied into Loading's Vandermonde field)."
    ),
}


def apply_tooltips(widget):
    """Attach every HELP entry as a hover tooltip on the matching attribute
    of ``widget`` (a HardwareWidget). Missing attributes are skipped, so it's
    safe to call even if some fields are renamed or removed.

    Returns the number of tooltips actually applied (handy as a coverage
    check during development).
    """
    applied = 0
    for attr, text in HELP.items():
        w = getattr(widget, attr, None)
        if w is not None and hasattr(w, "setToolTip"):
            w.setToolTip(text)
            applied += 1
    return applied
