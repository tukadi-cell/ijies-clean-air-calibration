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
2. compares **589 reported quantities** (every cell of Tables 2-9 and every number in the abstract, Sections 2.6-3.9 and the conclusion of the revised manuscript) with the value in the result file, rounded to the decimals printed in the manuscript,

and writes the outcome, with the source file of each number, to [`CROSSCHECK.md`](CROSSCHECK.md). Current result: **588 OK, 0 mismatch, 1 not in the exported files** (the healthy internal flag rates in Section 3.2, which need the frame-level detector scores and are printed by `code/R4d_final_degraded_mode.py`). The exit code is 0 only when nothing mismatches, so the check can also run in CI.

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
14. `R13_uji_gangguan_fisik_18okt.py`, `R13b_ringkasan_naskah.py`, `R13c_sensitivitas_ambang_terpilih.py` — frozen pipeline on the additional sessions of 18 Oct and 12 Dec 2026 with physical faults (Section 3.7, Table 8) and indicator flag rates at the selected thresholds (Section 3.2). Set `SES_DIR` to the session folder and `R13_SUB` to the output subfolder (`R13`, `R13_S2`) before running.
15. `R14_paket_reproduksi.py` — reproduction package: fault draws (hashes and masks) and per-frame decisions.
16. `R15_pembanding_sederhana.py` — simple policies (fusion alone, either-modality alarm, confidence and disagreement gates matched retrospectively to the healthy escalation rate of S+B) and deferral burden at matched safety (Section 3.8, Table 9).
17. `R16_alarm_dan_waktu.py` — alarm-only event metrics, longest time without warning, and time to first warning (Section 3.6).
18. `R16b_waktu_konfirmasi.py` — real-time confirmation times on the frame timestamps (third frame of the first three-frame run) from the per-frame decisions of R14 (Section 3.6); runs on `results/` alone.
19. `R17_bootstrap_berpasangan_biaya.py` — paired recording-level bootstrap (10,000 draws) and the 108-combination cost grid (Section 3.8).
20. `R18_pembanding_konformal.py` — split conformal prediction comparator (Table 9, row CP).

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
| Section 3.2, flag rates at the selected thresholds | `results/R13/R13_indicator_sensitivity_selected_thresholds.csv` |
| Section 3.7 and Table 8 (additional sessions, 18 Oct and 12 Dec 2026) | `results/R13/` (18 Oct) and `results/R13_S2/` (12 Dec): `R13_table_for_paper.csv`, `R13_per_recording.csv`, `R13_summary.csv`, `R13_thresholds.csv`, `R13_baseline_shift.csv` |
| Section 3.6, alarm-only metrics and timing | `results/R16/R16_summary.csv`, `R16_events_per_recording.csv`; confirmation times `results/R16b/R16b_summary.csv`, `R16b_confirmation_times_holdout.csv` |
| Section 3.8 and Table 9 (simple policies, conformal comparator, bootstrap, cost grid) | `results/R15/R15_summary.csv`, `R15_burden_matched_safety.csv`; `results/R18/R18_summary.csv`, `R18_holdout_healthy.csv`; `results/R17/R17_paired_bootstrap.csv`, `R17_cost_sensitivity_wins.csv` |
| Table 10 (scope of related studies) | taken from the cited articles, not from result files |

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

The dataset of [25] (raw thermal-camera and MOS-sensor recordings of one acquisition session: 28 internal and 12 holdout recordings) and the recordings of the sessions of 18 Oct and 12 Dec 2026 are **private and are not included in this repository**. It is shared through Google Drive by the corresponding author (Tukadi, tukadi@itats.ac.id) on reasonable request. The cross-check (`verify_tables.py`) does not need the dataset; re-running the experiments in `code/` does.

## License

Code: MIT License (`LICENSE`). Result files and figures: CC BY 4.0.

## Reproduction package

| File | Content |
|---|---|
| `manifests/recording_manifest_2026-10-04.csv` | All 50 recordings of the 4 Oct 2026 session in acquisition order: ID, role (internal, holdout, calibration), start and end time, frames |
| `manifests/pipeline_freeze_2026-12-11.csv` | SHA-256 of all 105 configuration, threshold and weight files of the complete pipeline (models, detectors, rule, smoothing and calibration). Committed as `037801f` and pushed to GitHub on 11 Dec 2026 at 11:07:34 UTC (18:07 WIB), before the session of 12 Dec 2026 began (see the repository activity log) |
| `manifests/archive_comparison_2026-10-23.csv` | Byte-level comparison of the pipeline files with the archive of 23 Oct 2026 (file times 17 Oct 2026) |
| `manifests/session_2026-10-18/fault_log.csv` | Start and end time and fault code of every recording of the 18 Oct 2026 session |
| `manifests/session_2026-12-12/fault_log.csv`, `README.md` | The same for the 12 Dec 2026 session, with notes on the failed first attempt, the repeated LPG recording, the camera-USB recordings without frames, and residual gas in the clean-air recordings |
| `results/R14/R14_fault_draws.csv` | Every simulated fault (data set, fault, severity, seed): frames changed and SHA-256 of the corrupted arrays, to verify that a re-run reproduces the same draws |
| `results/R14/R14_fault_masks.npz` | Bit-packed masks of the changed frames and pixels for every fault draw |
| `results/R14/R14_per_frame_decisions.csv.gz` | Per-frame decisions of IF+MD+FA (seed 42) for configurations A, S (internal and holdout) and S+B, S+D (holdout), healthy and at s = 1 for each fault: decided class or ESCALATE, maintenance alert, and the three flags |
| `results/R13/R13_per_recording.csv`, `results/R13_S2/R13_per_recording.csv` | Per-recording decisions of the 18 Oct and 12 Dec 2026 sessions, alarms, escalations and alerts separated |

`results/R2b/R2b_LOFO_external.csv` is the complete-holdout result of 17 Oct 2026; a re-run on 17 Nov 2026, made while the LPG holdout files were temporarily incomplete, is kept as `R2b_LOFO_external_incomplete_holdout_2026-11-17.csv` for transparency.

## Notes on scope

The faults of Sections 3.1-3.6 are simulated and come from one acquisition session; the holdout is chronological within each class but not across classes and was used during development (see the manifest and Section 2.5). Section 3.7 adds two later sessions with physical faults, both recorded after the decision rule had been fixed on 17 Oct 2026: the session of 18 Oct 2026 predates the choice of smoothing and calibration (its clean-air recording is used in Section 3.4, its leak recordings were not used in development), and only the session of 12 Dec 2026 was recorded after the complete pipeline freeze. The three-frame event criterion and the 2-s episode merging gap are evaluation conventions, not operating procedures; the onset of a three-frame run is known only in retrospect, and its real-time confirmation (third frame) is reported separately (R16b).

## Related publication of the same team

Tukadi, M. Rivai, T. Mujiono, "Multi-Filter Infrared Pattern Classification for HFC Refrigerant Leakage Detection Using CNN under Outdoor Conditions", IJIES Vol. 20, No. 1, 2027, pp. 1339–1361, doi: 10.22266/ijies2027.0131.59. It uses the same thermal camera with optical filters for camera-only HFC detection on a different dataset; no recording or result is shared with this artifact.
