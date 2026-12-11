# Manifests

## `recording_manifest_2026-10-04.csv`
All 50 recordings of the 4 October 2026 session in acquisition order, rebuilt from the image timestamps of the raw
`fused_dataset.csv` files (`Data0410` = internal, `Data0410_Eksternal` = holdout). A recording is a run of frames
without a gap longer than 2 s; holdout pieces separated by less than 5 s and spanning at most 65 s are merged into one
recording, as in the analysis code (`pieces` = 2 for `HO_background_1` and `HO_Cleanair_1`, each interrupted once).

- Acquisition order within the session: for each class, the seven internal recordings, then that class's holdout
  recordings, then the next class (background, clean air, isobutane, HFC, LPG). Internal recordings of isobutane,
  HFC and LPG were therefore acquired after the clean-air holdout recordings.
- Internal recordings used in the manuscript: 28 (clean air, isobutane, HFC, LPG; 3,301 frames).
- Holdout recordings scored in the manuscript: 12 (1,412 frames).
- `HO_background_1–3` (350 frames, 15:51:54–15:55:15) are the clean-air recording used for the clean-air threshold
  calibration and for re-referencing. They are not scored and are disjoint from the 350 frames of the clean-air holdout
  recordings `HO_Cleanair_1–3` (16:07:03–16:10:33).
- `INT_background_1–7` (826 frames) are the background reference used for the per-pixel noise statistics.

The LPG holdout CSV files were overwritten twice by later acquisitions (18 Oct and 15 Nov 2026) and restored from the
original copy of the 4 Oct recording on 17 Nov 2026; the images and sensor values are the original ones.

## `pipeline_freeze_2026-12-11.csv`
SHA-256 fingerprints, sizes and modification times of the trained models (base models, IF+MD+FA for five seeds,
leave-one-fault-type-out models, autoencoders), scalers, background reference, thresholds and configuration files,
recorded before the acquisition of new test sessions. The new sessions are evaluated with exactly these files.

## Comparison with the archive of 23 October 2026 (checked 11 Dec 2026)

`archive_comparison_2026-10-23.csv` compares configuration, threshold and result files in
`1. Data0410.zip` (archive of 23 Oct 2026; file times inside the archive are 17 Oct 2026) with the
current files. The modification times inside the archive show that the fusion models (R2, R2b),
the fault detectors and thresholds (R4) and the decision-rule steps R4b, R4c and R4d were all
produced on 17 Oct 2026. The configurations and thresholds of R2, R2b, R4, R4b, R4c and R4d are
byte-identical to the current files, as are the R1, R2, R4 and R4d result tables.

One exception: `R2b_LOFO_external.csv` and `R2b_degradation_all.csv` were regenerated on
17 Nov 2026 at 14:31 WIB, before the LPG holdout files were restored at 19:02 WIB the same day, so
that run evaluated the holdout without its LPG recordings (708 instead of 1,062 leak frames).
The model weights were loaded from the 17 Oct cache and are unchanged. The archived 17 Oct version,
computed on the complete holdout, is kept in `results/R2b/archive_2026-10-17_full_holdout/`.
The only manuscript value affected is the drift gain retained on the holdout:
13.75% (incomplete holdout) should read 13.88% (complete holdout).
