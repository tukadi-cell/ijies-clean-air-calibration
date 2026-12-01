# Research artifact — Fault-Tolerant Gas Leak Identification with a Hazard-Conservative Decision Layer and Clean-Air Calibration

Artifact accompanying the manuscript submitted to the *International Journal of Intelligent Engineering and Systems* (IJIES):

> Tukadi, S. Muharom, W. S. Pambudi, M. Rivai, T. Mujiono, E. L. Talakua, "Fault-Tolerant Gas Leak Identification Using an Infrared Camera, MOS Gas Sensors, and Deep Learning with a Hazard-Conservative Decision Layer and Clean-Air Calibration".

Corresponding author: Tukadi (tukadi@itats.ac.id)

## Contents

| Folder | Content |
|---|---|
| `code/` | Analysis cells (Python) in the order in which they were run, the base pipeline notebook, and the figure scripts |
| `results/` | Result tables (CSV/JSON) produced by each cell; every number in the manuscript is taken from these files |
| `figures/` | Figures 1-3 of the manuscript at print size (all text 10 pt), the editable PowerPoint of Figure 2, and the original images in `figures/source/` |

## Cross-check in one command

```bash
pip install pandas tabulate
python verify_tables.py
```

`verify_tables.py` needs only the files in `results/` (no dataset, no GPU, no training). It

1. rebuilds Tables 2-7 of the manuscript from the result files and prints them, and
2. compares **471 reported quantities** (every cell of Tables 2-7 and every number in the abstract, Sections 2.6-3.7 and the conclusion) with the value in the result file, rounded to the decimals printed in the manuscript,

and writes the outcome, with the source file of each number, to [`CROSSCHECK.md`](CROSSCHECK.md). Current result: **470 OK, 0 mismatch, 1 not in the exported files** (the healthy internal flag rates in Section 3.2, which need the frame-level detector scores and are printed by `code/R4d_final_degraded_mode.py`). The exit code is 0 only when nothing mismatches, so the check can also run in CI.

## How the cells are run

The cells are Jupyter cells that share one kernel. Run them in this order:

1. `00_base_pipeline_3-Fusion.ipynb` — data loading, preprocessing (background subtraction, pseudo-absorbance, normalization fitted on the training split only), and the five baseline models of [25] (the JIDMIS dataset article).
2. `R1_lengkap.py` — fault model (Table 1) and robustness of the baseline models.
3. `R2_modality_dropout.py` — robust training (IF-retrained, IF+MD, IF+FA, IF+MD+FA), five seeds.
4. `R2b_leave_one_fault_out.py` — leave-one-fault-type-out models and retained gain G, Eq. (4).
5. `R4_*.py`, `R4b_*.py`, `R4c_*.py`, `R4d_final_degraded_mode.py` — fault detectors and the hazard-conservative decision rule (DM v3, Table 3).
6. `R4e_simulasi_kamera_realistis.py` — camera-fault variants with sensor noise (Table 4).
7. `R7_penghalusan_temporal.py` — causal temporal smoothing (configuration S).
8. `R8_ambang_adaptif.py` — clean-air threshold calibration and re-referencing (B, C, D).
9. `R78_gabungan.py` — combined configurations S+B and S+D (Table 5, Figure 3).
10. `R9_lima_seed.py`, `R9b_lima_seed_SB.py` — five training seeds (Table 6).
11. `R10_ketidakpastian.py`, `R10b_ketidakpastian_unseen.py` — uncertainty-based gating (Table 2, Section 3.2).
12. `R11_rekaman_bootstrap_beban.py` — event-level detection and operator workload with recording-level bootstrap (Table 7).
13. `R12_kestabilan_kalibrasi.py` — stability of the calibration (window length, block bootstrap, another day).

Each cell checks that the variables of the previous cells exist and writes its results to `riset_lanjutan_<cell>/`. The path `BASE_DIR` in the base notebook must point to the local copy of the dataset.

## Where the numbers in the manuscript come from

| Manuscript item | Result file(s) |
|---|---|
| Section 3.1 (AUDC, clean accuracy, missed leaks) | `results/T0_baseline/tabel_*.csv`; `results/R1/`; `results/R2/R2_AUDC_*.csv` (incl. `R2_AUDC_all_seeds.csv` for the SD), `R2_clean_performance.csv`, `R2_missed_leaks_max_severity_*.csv`; `results/R2b/R2b_LOFO_*.csv` |
| Table 2 (AUROC of detectors and uncertainty indicators) | `results/R4/R4_detector_s1_*.csv`; `results/R10/R10_auroc_*.csv`; `results/R10/R10b_auroc_unseen_*.csv` |
| Section 3.2 and Table 3 (DM v3 vs. fusion models, coverage, cost area, uncertainty gates) | `results/R4d/R4d_summary_for_paper.csv`; `results/R10/R10_decision_summary.csv`, `R10b_decision_summary_unseen.csv` |
| Table 4 (camera-fault model) | `results/R4e/R4e_summary.csv`, `R4e_detector_all.csv`, `R4e_noise_stats.csv` |
| Section 3.4 (smoothing, calibration thresholds) | `results/R7/R7_summary_for_paper.csv`; `results/R8/R8_summary_for_paper.csv`, `R8_thresholds.csv`, `R8_healthy_flag_rates.csv` |
| Table 5 and Figure 3 (configurations, seed 42) | `results/R78/R78_summary_for_paper.csv`, `R78_thresholds.csv` |
| Table 6 (five seeds) | `results/R9/R9_mean_sd_for_paper.csv`, `R9b_mean_sd_for_paper.csv`, `R9b_per_seed_all.csv` |
| Table 7 and Section 3.6 (events and workload) | `results/R11/R11_events_max_severity.csv`, `R11_operator_burden_healthy.csv`, `R11_summary_ci.csv`, `R11_per_recording.csv` |
| Calibration stability (Section 3.4) | `results/R12/R12_holdout_by_source.csv`, `R12_thresholds_by_source.csv`, `R12_SB_range_over_sources.csv` |

Key values (holdout, five seeds, `results/R9/R9b_mean_sd_for_paper.csv`): missed leak frames at s = 1 summed over nine faults, A = 337.20 ± 20.28, S+B = 2.40 ± 1.95; flammable-to-non-flammable errors, A = 52.80 ± 3.27, S+B = 0.00 ± 0.00; healthy coverage of S+B = 94.22 ± 0.22 %.

## Figures

| File | Manuscript | Made by |
|---|---|---|
| `figures/Figure1a_experimental_setup.png` | Figure 1(a), experimental setup | `python code/fig1a_relabel_10pt.py figures/source/setup_photo_original.png figures/Figure1a_experimental_setup.png 3.86` (labels redrawn at 10 pt for a 3.86-in print width) |
| `figures/Figure1b_thermal_input.png` | Figure 1(b), raw temperature and pseudo-absorbance during a gas release | `python code/fig1b_compose_10pt.py figures/source/thermal_input_original.png figures/Figure1b_thermal_input.png 2.46` (heatmap pixels enlarged 4x without interpolation; panel titles at 10 pt above the images) |
| `figures/Figure1c_sensor_response.png` | Figure 1(c), normalized MOS responses during an R-134a release | the three curves were digitized from the original image of the preliminary sensor test (`figures/source/sensor_response_original.png`) by colour tracing per pixel column: `python code/fig1c_digitize.py` → `results/Fig1c/fig1c_digitized.csv` (columns `*_found` = 0 mark interpolated points where curves overlap); redrawn at 10 pt with `python code/fig1c_plot_10pt.py` |
| `figures/Figure2_decision_layer.png`, `.pptx` | Figure 2, hazard-conservative decision layer | `node code/fig2_decision_layer_pptx.js` (needs `pptxgenjs`); the PNG is the slide exported at 600 dpi and cropped |
| `figures/Figure3{a,b,c,d}_configurations.png` | Figure 3(a)-(d), configurations on the holdout set (IF+MD+FA, seed 42) | `python code/fig3_panels_10pt.py results/R78/R78_summary_for_paper.csv figures` |

## Software

Re-running the experiments: Python 3, NumPy, pandas, scikit-learn, SciPy, TensorFlow/Keras, and Matplotlib (see `requirements.txt`). The cross-check needs only pandas and tabulate.

## Data availability

The dataset of [25] (raw thermal-camera and MOS-sensor recordings of one acquisition session: 28 internal and 12 holdout recordings) is **private and is not included in this repository**. It is shared through Google Drive by the corresponding author (Tukadi, tukadi@itats.ac.id) on reasonable request. The cross-check (`verify_tables.py`) does not need the dataset; re-running the experiments in `code/` does.

## License

Code: MIT License (`LICENSE`). Result files and figures: CC BY 4.0.

## Notes on scope

All faults are simulated; all results come from one acquisition session, and the holdout is a within-session chronological split. The three-frame event criterion and the 2-s episode merging gap are evaluation conventions, not operating procedures.
