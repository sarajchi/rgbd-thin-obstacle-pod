# Processed data

These files contain the corrected experimental geometry and derived measurements for 108 trials. They do not include raw camera images. Depth and geometric lengths use millimetres unless a column specifies otherwise; image coordinates and disparities are in pixels.

| File | Records | Description |
| --- | ---: | --- |
| plan.csv | 108 | Nominal trial number, repetition and geometric configuration. |
| trial_results.csv | 108 | Trial-level outcomes and geometric predictors at the predefined 10 mm tolerance. |
| frame_results.csv | 9,720 | Zero-based frame index, ROI fraction satisfying the 10 mm criterion, and frame decision. |
| tolerance_sensitivity.csv | 540 | Five tolerances per trial, number of successful frames, and binary trial decision. |
| depth_diagnostics.csv | 108 | ROI non-zero fraction, depth quantiles, and adjacent-background depth summaries. |
| roi_annotations.json | 108 | RGB centreline endpoints, reference frame 45, corrected native depth endpoints and ROI size. |
| calibration.json | 1 | Numerical intrinsics, extrinsics, baseline, depth scale and stream settings; serial number omitted. |

## Key variables

- `trial`: unique trial identifier from 1 to 108; filename provides a link to the original recording.
- `repeat`: independent repetition within a nominal configuration (1–3).
- `d_mm`, `Zo_mm`, `centre_clearance_mm`: nominal diameter, camera-to-axis distance and axis-to-background separation. The latter is ΔZ, not a surface-to-background clearance.
- `diameter_used_mm`, `measured_Zo_mm`, `measured_centre_clearance_mm`: geometry used for computing predictors.
- `front_depth_mm`, `centre_depth_mm`, `background_depth_mm`: nominal front surface, axis and background depths.
- `projected_width_px`, `disparity_difference_px`: geometry-aware predictors.
- `roi_pixels`: pixel count in the fixed native-depth ROI.
- `valid_fraction`: fraction of all ROI pixels meeting the criterion, including invalid returns in the denominator.
- `frame_detected`: binary frame pass; `successful_frames`: the number of passing frames (0–90).
- `detected`: binary trial outcome (1 if at least 45 frames pass, otherwise 0).
- `tolerance_mm`: depth tolerance associated with the sensitivity outcome.
- `legacy_roi_pixels`, `legacy_native_depth_roi_pixels`, `roi_changed_pixels`, `roi_IoU`: historical versus corrected projection diagnostics. Only corrected masks are used in the reported detection scoring.
- `roi_nonzero_fraction` and adjacent-background statistics: descriptive depth diagnostics, not independent proof of the cause of measurement errors.

The raw acquisition used legacy field labels that were corrected after the experimenter confirmed both distances were physically referenced to the cylinder axis. The processed data and analysis here use that corrected geometry. The 50 mm outcome is exploratory; frame-level fractions are available here only for 10 mm. The 50 mm and other sensitivity labels are derived from the raw recordings using the same fixed ROIs and spatial/temporal criteria.
