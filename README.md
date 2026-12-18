# Geometry-aware modelling of RGB-D detection reliability for thin obstacles

Research code and processed experimental data supporting the manuscript **Geometry-Aware Modelling of RGB-D Detection Reliability for Thin Obstacles in Industrial Robotic Inspection**.

## Study overview

The study investigates the reliability of depth-consistent detection of thin cylindrical obstacles using an Intel RealSense D435i stereoscopic RGB-D camera. The experimental design comprises 108 trials over 36 geometric configurations.

| Experimental factor | Levels |
| --- | --- |
| Obstacle diameter, d | 4, 8, 16, 32 mm |
| Camera-to-cylinder-axis distance, Zₒ | 500, 1000, 1500 mm |
| Cylinder-axis-to-background separation, ΔZ | 25, 100, 300 mm |
| Repetitions | 3 per configuration |
| Depth acquisition | 848 × 480, 30 frames/s |
| RGB acquisition | 640 × 480, 30 frames/s |
| Frames per trial | 90 |

Both geometric distances are referenced to the cylinder axis. The background depth is Zᵦ = Zₒ + ΔZ. The native depth stream calibration is device-specific: horizontal focal length 427.4292 pixels; stereo baseline 50.0779 mm.

## Geometry-aware probability of detection

The geometric predictors are the nominal projected obstacle width and foreground-to-background disparity difference:

$$
w=\frac{f_xd}{Z_o},\qquad
\Delta s=f_xB\left(\frac{1}{Z_o}-\frac{1}{Z_o+\Delta Z}\right).
$$

A fixed region of interest is projected from visually verified RGB centreline endpoints onto the native depth grid using the independent reference geometry and camera calibration. The valid depth range accounts for cylindrical curvature and limits background inclusion:

$$
Z_o-\frac{d}{2}-\varepsilon\le Z_p\le
\min\left(Z_o+\varepsilon,\frac{Z_o+Z_b}{2}\right).
$$

Invalid returns count as misses. A frame passes when at least 50% of ROI pixels meet the criterion; a trial passes when at least 50% of frames pass. The predefined tolerance is 10 mm. Sensitivity is assessed at 5, 10, 20, 30 and 50 mm; the 50 mm model comparison is exploratory.

The proposed model is an L2-regularised logistic regression using projected width and disparity difference. It is compared with physical-geometry and projected-width logistic regressions, plus a training-fold prevalence-only reference. All logistic models use the same regularisation strength (C = 1); scaling is fitted independently within each training fold. Six-fold grouped cross-validation keeps all three repetitions of a configuration together and uses identical group assignments at both tolerances. The figures use full-data fitted probabilities restricted to the convex hull of the sampled features; model evaluation uses held-out predictions.

## Selected results

| Depth tolerance | Successful trials | Detection rate | Geometry-aware Brier score | Prevalence-only Brier score |
| --- | ---: | ---: | ---: | ---: |
| 10 mm (predefined) | 4/108 | 3.7% | 0.0384 | 0.0369 |
| 50 mm (exploratory) | 39/108 | 36.1% | 0.1984 | 0.2501 |

At 10 mm, the prevalence-only reference performs best in Brier score and log loss. At 50 mm, the geometry-aware model achieves the lowest Brier score and log loss of the evaluated models, but its expected calibration error exceeds those of the two geometric baselines. Brier scores are comparable between models within a tolerance, not directly across distinct binary outcomes. Increased observed detection rates at larger tolerances reflect the relaxed depth acceptance criterion, not improved physical sensing.

![Observed detection rates by tolerance](figures/Fig2_ToleranceComparison.png)

![Fitted detection probabilities by tolerance](figures/Fig3_ToleranceComparison.png)

## Repository contents

- `data/`: corrected processed trial data, primary frame-level results, trial-level sensitivity outcomes, ROI annotations, calibration, and experimental plan. See [data dictionary](data/README.md).
- `scripts/analyse_results.py`: grouped validation, model fitting, metrics, sensitivity summaries, figures and LaTeX tables.
- `scripts/reprocess_raw.py`: raw-data processing implementation (requires the original raw archive, which is not included).
- `results/`: reference metrics, held-out predictions, coefficients, and LaTeX tables.
- `figures/`: reference PDF and PNG figures.

## Reproduce the reported analyses

Tested with Python 3.12.16 and the package versions listed in `requirements.txt`. From the repository root:

```bash
python -m pip install -r requirements.txt
python scripts/analyse_results.py
```

No camera or raw recording is required to reproduce the reported model evaluations from the included processed files. The script writes outputs to `reproduced_results/` and does not overwrite the reference data or figures.

To regenerate the processed tables from the original recordings, obtain the separate raw archive (including unmodified device calibration, original plan and annotations). Run the raw processing script with explicit paths, for example:

```bash
python scripts/reprocess_raw.py --root PATH_TO_ORIGINAL_EXPERIMENTS --annotations data/roi_annotations.json --out PATH_TO_NEW_OUTPUT
```

The raw script expects the original `plan.csv` and `trials/T001.npz` to `T108.npz` together with `trials/calibration.json`. Its legacy input field `rear_clearance_mm` represents the experimentally confirmed cylinder-axis-to-background distance, not surface clearance. The public processed plan uses the corrected column name `centre_clearance_mm`.

## Data availability and limitations

This repository contains derived experimental measurements, not the original RGB/depth recordings. The camera serial number is omitted from the published calibration metadata; numerical intrinsics, extrinsics, baseline and scale are retained. Raw data deposition and any associated persistent identifier will be provided separately if authorised and released. No raw-data archive link or publication acceptance is claimed here.

The study uses one camera and a controlled static obstacle configuration. With three repetitions per configuration, empirical rates have limited statistical resolution. The fitted operating envelopes are descriptive, not validated collision-safety boundaries. Independent validation and probability calibration remain necessary.

## Manuscript and reuse

Associated manuscript: *Geometry-Aware Modelling of RGB-D Detection Reliability for Thin Obstacles in Industrial Robotic Inspection*. Publication details and any approved reuse licence will be added when confirmed. No open-source or open-data licence is asserted by this draft.

