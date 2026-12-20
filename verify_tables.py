#!/usr/bin/env python3
"""
verify_tables.py - cross-check every table and every numerical claim of the manuscript
"Clean-Air Calibration of a Hazard-Conservative Decision Layer for Thermal-MOS Gas Identification"
against the exported result files in ./results.

Usage:   python verify_tables.py            (needs only Python 3.9+ and pandas)
Output:  - the manuscript Tables 2-7 rebuilt from ./results, printed to the console
         - CROSSCHECK.md: one row per reported number (manuscript value, source file, value in file, status)
Exit code 0 if every checkable number matches, 1 otherwise.

A number "matches" when the value in the result file, rounded to the number of decimals printed in the
manuscript, equals the manuscript value. Numbers that need frame-level scores (not exported) are listed
as NOT-IN-EXPORT, with the script that prints them.
"""
import os, re, sys
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, 'results')
ROWS = []   # (section, claim, manuscript, source, file value, status)


def f(path, **kw):
    return pd.read_csv(os.path.join(RES, path), **kw)


def ndp(s):
    s = str(s)
    return len(s.split('.')[1]) if '.' in s else 0


def check(section, claim, ms, val, source):
    """ms: manuscript value as printed (string); val: value from the result file (float)."""
    if isinstance(val, pd.Series):
        assert len(val) == 1, (claim, len(val)); val = val.iloc[0]
    if val is None or (isinstance(val, float) and pd.isna(val)):
        ROWS.append((section, claim, ms, source, 'n/a', 'MISSING')); return
    d = ndp(ms)
    ok = abs(float(ms) - float(val)) <= 0.5 * 10 ** (-d) + 1e-9
    ROWS.append((section, claim, ms, source, f'{float(val):.{max(d, 2)}f}', 'OK' if ok else 'MISMATCH'))


def note(section, claim, ms, source, status='NOT-IN-EXPORT'):
    ROWS.append((section, claim, ms, source, '-', status))


def hu(df, d=2):
    """round half up (as in the manuscript), not pandas' round-half-even on binary floats"""
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(1).scaleb(-d)
    return df.apply(lambda c: c.map(lambda x: float(Decimal(repr(float(x))).quantize(q, ROUND_HALF_UP))
                                    if isinstance(x, (int, float)) and not isinstance(x, bool) else x))


def pm(s):   # "93.23 ± 0.81" -> (93.23, 0.81)
    a, b = str(s).split('±'); return float(a), float(b)


FAULTS = ['Sensor: all channels dead', 'Sensor: drift', 'Sensor: noise', 'Sensor: MQ-2 (LPG) dead',
          'Camera: occlusion', 'Camera: global offset', 'Camera: blur', 'Camera: dead pixels', 'Camera: dead']

# ----------------------------------------------------------------------------------------------
# Table 2 - detector AUROC at s = 1 (R10, R10b)
# ----------------------------------------------------------------------------------------------
T2_MS = {  # fault: internal (camAE, senAE, cons, ens, softmax unseen), holdout (same)
    'Sensor: all channels dead': ('0.50 0.96 0.81 0.69 0.70', '0.50 0.91 0.89 0.63 0.61'),
    'Sensor: drift':             ('0.50 0.95 0.47 0.67 0.50', '0.50 0.83 0.40 0.60 0.44'),
    'Sensor: noise':             ('0.50 0.98 0.54 0.68 0.50', '0.50 0.97 0.53 0.63 0.46'),
    'Sensor: MQ-2 (LPG) dead':   ('0.50 0.96 0.58 0.59 0.58', '0.50 0.94 0.57 0.54 0.52'),
    'Camera: occlusion':         ('0.00 0.50 0.94 1.00 0.87', '0.00 0.50 0.91 0.98 0.78'),
    'Camera: global offset':     ('0.88 0.50 0.69 0.97 0.95', '0.84 0.50 0.67 0.93 0.86'),
    'Camera: blur':              ('0.00 0.50 0.55 0.88 0.77', '0.00 0.50 0.54 0.64 0.51'),
    'Camera: dead pixels':       ('0.64 0.50 0.60 0.95 0.74', '0.80 0.50 0.67 0.81 0.82'),
    'Camera: dead':              ('0.00 0.50 0.94 1.00 0.87', '0.00 0.50 0.91 0.98 0.78'),
}
t2 = {}
for k, (dn, tag) in enumerate([('internal', 'internal'), ('holdout', 'holdout')]):
    a = f(f'R10/R10_auroc_{tag}.csv', index_col=0)
    b = f(f'R10/R10b_auroc_unseen_{tag}.csv', index_col=0)
    cols = [a['camera AE'], a['sensor AE'], a['consistency'], a['ensemble entropy'], b['softmax (1-max p), unseen']]
    names = ['Camera AE', 'Sensor AE', 'Consist.', 'Ens. (seen)', 'Softmax (unseen)']
    t2[dn] = pd.concat(cols, axis=1, keys=names).loc[FAULTS]
    for fault, vals in T2_MS.items():
        for nm, ms in zip(names, vals[k].split()):
            src = f'R10/R10b_auroc_unseen_{tag}.csv' if nm.startswith('Softmax') else f'R10/R10_auroc_{tag}.csv'
            check('Table 2', f'{dn} | {fault} | {nm}', ms, t2[dn].loc[fault, nm], src)

# ----------------------------------------------------------------------------------------------
# Table 3 - decision rule DM v3 vs. fusion models without decision layer, seed 42 (R4d)
# ----------------------------------------------------------------------------------------------
_r4 = f('R4d/R4d_summary_for_paper.csv')
T3R_MS = [  # row label, policy in file, internal (cov, missed, cost), holdout, holdout re-referenced
    ('IF (baseline)', 'IF paper', '100.00 139 0.677', '100.00 354 0.539', '100.00 354 0.577'),
    ('IF+MD+FA', 'IF+MD+FA', '100.00 0 0.147', '100.00 213 0.209', '100.00 201 0.168'),
    ('DM v3 with IF', 'DM v3 (IF paper)', '99.72 0 0.378', '97.31 152 0.487', '98.37 87 0.456'),
    ('DM v3 with IF+MD+FA', 'DM v3 (IF+MD+FA)', '99.72 0 0.290', '97.38 152 0.431', '98.37 87 0.374'),
    ('IF+MD+FA, unseen fault', 'IF+MD+FA unseen', '100.00 472 1.076', '100.00 1062 1.047', '100.00 1062 1.137'),
    ('DM v3 with IF+MD+FA, unseen', 'DM v3 (IF+MD+FA unseen)', '99.72 0 0.395', '97.73 152 0.545', '98.37 87 0.488')]
K3 = ['Healthy coverage (%)', 'Missed leaks s=1, camera dead', 'Mean cost area, C_esc=1.0']
t3r = []
for lab, pol, *ms3 in T3R_MS:
    row = {'Decision policy': lab}
    for (dn, cal, tag), m in zip([('internal', 'none', 'Int.'), ('external', 'none', 'Hold.'), ('external', 'camera+sensor', 'Hold. re-ref.')], ms3):
        r = _r4[(_r4.data == dn) & (_r4.calibration == cal) & (_r4.policy == pol)].iloc[0]
        for k, v in zip(K3, m.split()):
            row[f'{tag} {k.split(",")[0].split(" (")[0]}'] = r[k]
            check('Table 3', f'{tag} | {lab} | {k}', v, r[k], 'R4d/R4d_summary_for_paper.csv')
    t3r.append(row)
t3r = pd.DataFrame(t3r).set_index('Decision policy')

# ----------------------------------------------------------------------------------------------
# Table 4 - camera-fault variants (R4e)
# ----------------------------------------------------------------------------------------------
e = f('R4e/R4e_summary.csv')
# unrounded AUROC from the full detector file (R4e_detector_s1.csv holds the same values rounded to 3 decimals)
_da = f('R4e/R4e_detector_all.csv'); _da = _da[_da.severity == 1.0]
DET3 = lambda data, fault, ind: float(_da[(_da.data == data) & (_da.fault == fault) & (_da.indicator == ind)].AUROC.iloc[0])
T3_MS = [  # label, fault in file, int (AE, cons, MD+FA, DM), holdout (AE, cons, MD+FA, DM)
    ('Background, noise-free (original)', 'Camera: dead', '0.00 0.94 4.0 0', '0.00 0.91 265.8 152'),
    ('Occlusion, noise-free (original)', 'Camera: occlusion', '0.00 0.94 4.0 0', '0.00 0.91 265.8 152'),
    ('Occlusion + noise', 'Camera: occlusion + noise', '0.85 0.95 221.0 0', '0.85 0.91 649.2 152'),
    ('Covered lens + noise', 'Camera: covered lens + noise', '0.86 0.95 226.2 0', '0.86 0.91 643.6 152'),
    ('Covered lens, +2 °C', 'Camera: covered lens, +2 °C', '1.00 0.95 241.0 0', '1.00 0.91 631.2 152'),
    ('Frozen frame', 'Camera: frozen frame', '0.52 0.49 0.0 0', '0.56 0.48 0.0 0'),
]
t3 = []
for lab, fault, mi, mh in T3_MS:
    row = {'Variant': lab}
    for dn, fd, ms in [('Int.', 'internal', mi), ('Hold.', 'external', mh)]:
        r = e[(e.data == fd) & (e.fault == fault)].iloc[0]
        v = [DET3(fd, fault, 'cam'), DET3(fd, fault, 'cons'),
             r['Missed s=1 IF+MD+FA mean'], r['Missed s=1 DM v3 (IF+MD+FA)']]
        for nm, x, m in zip(['AE', 'Consist.', 'MD+FA', 'DM v3'], v, ms.split()):
            row[f'{dn} {nm}'] = x
            check('Table 4', f'{dn} | {lab} | {nm}', m, x,
                  'R4e/R4e_detector_all.csv' if nm in ('AE', 'Consist.') else 'R4e/R4e_summary.csv')
    t3.append(row)
t3 = pd.DataFrame(t3).set_index('Variant')

# ----------------------------------------------------------------------------------------------
# Table 5 - configurations, IF+MD+FA, seed 42 (R78)
# ----------------------------------------------------------------------------------------------
s = f('R78/R78_summary_for_paper.csv')
s = s[s.policy == 'DM v3 (IF+MD+FA)']
C = {'miss': 'Missed leaks s=1, all faults (sum)', 'acc': 'Healthy accuracy (%)', 'cov': 'Healthy coverage (%)',
     'esc': 'Escalations s=1 (mean %)'}
T4_MS = [('internal', 'A', '4 98.30 99.72 11.38'), ('internal', 'S', '0 99.29 99.72 11.82'),
         ('holdout', 'A', '320 93.41 97.38 19.22'), ('holdout', 'S', '362 96.88 97.95 20.84'),
         ('holdout', 'B', '4 93.84 97.38 24.39'), ('holdout', 'S+B', '1 93.84 94.12 26.34'),
         ('holdout', 'C', '243 97.88 98.37 20.39'), ('holdout', 'D', '35 97.45 97.81 25.41'),
         ('holdout', 'S+D', '14 98.51 98.51 28.47')]
t4 = []
for dn, cf, ms in T4_MS:
    r = s[(s.data == dn) & (s.config == cf)].iloc[0]
    row = {'Set': dn, 'Config.': cf}
    for k, m in zip(['miss', 'acc', 'cov', 'esc'], ms.split()):
        row[k] = r[C[k]]; check('Table 5', f'{dn} | {cf} | {C[k]}', m, r[C[k]], 'R78/R78_summary_for_paper.csv')
    t4.append(row)
t4 = pd.DataFrame(t4); t4['miss'] = t4['miss'].astype(int); t4 = t4.rename(columns={'miss': 'Missed all', 'acc': 'Acc. (%)', 'cov': 'Cov. (%)', 'esc': 'Esc. (%)'})

# ----------------------------------------------------------------------------------------------
# Table 6 - five training seeds (R9b per-seed file, mean ± sample SD)
# ----------------------------------------------------------------------------------------------
p = f('R9/R9b_per_seed_all.csv')
MAP = {'A': 'A', 'S': 'FINAL S+D (int.: S)', 'S+D': 'FINAL S+D (int.: S)', 'S+B': 'FINAL S+B'}
K5 = ['Healthy accuracy (%)', 'Healthy coverage (%)', 'Missed leaks s=1, camera dead', 'Missed leaks s=1, all faults (sum)',
      'Flam→nonflam s=1 (sum)', 'Nonflam→flam s=1 (sum)', 'Escalations s=1 (mean %)', 'Mean cost area, C_esc=1']
T5_MS = [('internal', 'A', '98.16 0.14|99.69 0.06|0 0|6.8 6.3|176.6 32.5|20.4 2.1|12.23 0.90|0.298 0.011'),
         ('internal', 'S', '99.29 0.00|99.72 0.00|0 0|0.8 1.8|165.6 28.5|4.0 0.0|12.26 0.70|0.281 0.011'),
         ('holdout', 'A', '92.93 1.14|97.48 0.15|152 0|337.2 20.3|52.8 3.3|47.8 5.0|20.10 1.12|0.441 0.011'),
         ('holdout', 'S+D', '98.44 0.10|98.51 0.00|0 0|16.0 3.9|73.8 3.5|4.8 5.8|29.28 1.09|0.373 0.004'),
         ('holdout', 'S+B', '93.23 0.81|94.22 0.22|0 0|2.4 1.9|0.0 0.0|32.0 0.0|27.19 1.10|0.371 0.005')]
t5 = []
for dn, cf, ms in T5_MS:
    g = p[(p.data == dn) & (p.config == MAP[cf])]
    assert len(g) == 5, (dn, cf, len(g))
    row = {'Set': dn, 'Config.': cf}
    for k, m in zip(K5, ms.split('|')):
        mu, sd = g[k].mean(), g[k].std(ddof=1); mm, ms_ = m.split()
        row[k] = f'{mu:.{max(ndp(mm), 1)}f} ± {sd:.{max(ndp(ms_), 1)}f}'
        check('Table 6', f'{dn} | {cf} | {k} (mean)', mm, mu, 'R9/R9b_per_seed_all.csv')
        check('Table 6', f'{dn} | {cf} | {k} (SD)', ms_, sd, 'R9/R9b_per_seed_all.csv')
    t5.append(row)
t5 = pd.DataFrame(t5)
sel = f('R9/R9_selection_per_seed.csv')
check('3.5', 'all five seeds select the seed-42 operating point (1 = yes)', '1', float(sel['same as R4d (seed 42)'].all()),
      'R9/R9_selection_per_seed.csv')

# ----------------------------------------------------------------------------------------------
# Table 7 - event level and operator workload (R11)
# ----------------------------------------------------------------------------------------------
ev = f('R11/R11_events_max_severity.csv'); ob = f('R11/R11_operator_burden_healthy.csv')
T6_MS = {'A': ('2.49', '3.15', '1.41', '2.96', '32.68'), 'S': ('0.91', '2.24', '0', '2.25', '32.26'),
         'S+B': ('1.41', '1.16', '0', '6.07', '38.76'), 'S+D': ('0.75', '2.74', '0', '1.69', '44.62')}
K6 = ['escalation episodes / min', 'alert episodes / min', 'gas false-alarm episodes / min', 'escalation time (%)', 'alert time (%)']
t6 = []
for cf, ms in T6_MS.items():
    e1 = ev[(ev.data == 'holdout') & (ev.config == cf) & (ev.model == 'seen')].iloc[0]
    o = ob[(ob.data == 'holdout') & (ob.config == cf)].iloc[0]
    det_ = int(e1['gas recordings × faults'] - e1['missed leak events'])
    row = {'Config.': cf, 'Leak events detected': f"{det_} / {int(e1['gas recordings × faults'])}"}
    check('Table 7', f'{cf} | leak events detected (of 81)', '81', det_, 'R11/R11_events_max_severity.csv')
    for k, m in zip(K6, ms):
        row[k] = f"{o[k]:.2f} {o[k + ' CI95']}" if k + ' CI95' in o else f'{o[k]:.2f}'
        check('Table 7', f'{cf} | {k}', m, o[k], 'R11/R11_operator_burden_healthy.csv')
    t6.append(row)
t6 = pd.DataFrame(t6)

# ----------------------------------------------------------------------------------------------
# Abstract, Sections 3.1-3.7 and Conclusion - numbers in the running text
# ----------------------------------------------------------------------------------------------
# 3.1 clean accuracy of the five baselines (Sensor Only excluded) [21]
ti = f('T0_baseline/tabel_internal.csv', index_col=0); te = f('T0_baseline/tabel_eksternal.csv', index_col=0)
_c = f('R2/R2_clean_performance.csv', header=None)   # rows 0-1: two-row header (metric, data), row 2: 'model'
_ci = {(a, b): j for j, (a, b) in enumerate(zip(_c.iloc[0], _c.iloc[1]))}
_lf = _c[_c[0] == 'LF (paper)'].iloc[0]
lf_i, lf_e = float(_lf[_ci[('Accuracy (%)', 'internal')]]), float(_lf[_ci[('Accuracy (%)', 'external')]])
acc_i = [ti.loc['Akurasi', c] * 100 for c in ['Intermediate Fusion', 'Early Fusion', 'Kamera Saja']] + [lf_i]
acc_e = [te.loc['Akurasi', c] * 100 for c in ['Intermediate Fusion', 'Early Fusion', 'Kamera Saja']] + [lf_e]
check('3.1', 'clean accuracy, internal, min of baselines', '97.87', min(acc_i), 'T0_baseline/tabel_internal.csv + R2_clean_performance.csv')
check('3.1', 'clean accuracy, internal, max of baselines', '98.30', max(acc_i), 'T0_baseline/tabel_internal.csv + R2_clean_performance.csv')
check('3.1', 'clean accuracy, holdout, min of baselines', '96.88', min(acc_e), 'T0_baseline/tabel_eksternal.csv + R2_clean_performance.csv')
check('3.1', 'clean accuracy, holdout, max of baselines', '99.43', max(acc_e), 'T0_baseline/tabel_eksternal.csv + R2_clean_performance.csv')
a2i = f('R2/R2_AUDC_internal.csv', index_col=0); a2e = f('R2/R2_AUDC_external.csv', index_col=0)
check('3.1', 'Intermediate Fusion mean AUDC, internal', '79.47', a2i.loc['Mean (all faults)', 'IF (paper)'], 'R2/R2_AUDC_internal.csv')
check('3.1', 'Intermediate Fusion mean AUDC, holdout', '83.42', a2e.loc['Mean (all faults)', 'IF (paper)'], 'R2/R2_AUDC_external.csv')
mi = f('R2/R2_missed_leaks_max_severity_internal.csv', index_col=0); me = f('R2/R2_missed_leaks_max_severity_external.csv', index_col=0)
check('3.1', 'IF missed leak frames, camera dead, internal (of 472)', '139', mi.loc['Camera: dead', 'IF (paper)'], 'R2/R2_missed_leaks_max_severity_internal.csv')
check('3.1', 'IF missed leak frames, camera dead, holdout (of 1,062)', '354', me.loc['Camera: dead', 'IF (paper)'], 'R2/R2_missed_leaks_max_severity_external.csv')
check('3.1', 'leak frames internal (= Sensor Only missed, all channels dead)', '472', mi.loc['Sensor: all channels dead', 'SO (paper)'], 'R2/R2_missed_leaks_max_severity_internal.csv')
check('3.1', 'leak frames holdout', '1062', me.loc['Sensor: all channels dead', 'SO (paper)'], 'R2/R2_missed_leaks_max_severity_external.csv')
al = f('R2/R2_AUDC_all_seeds.csv'); g = al[al.model == 'IF+MD+FA'].groupby(['data', 'seed']).AUDC.mean()
for dn, mm, ss in [('internal', '94.33', '1.11'), ('external', '91.13', '0.92')]:
    check('3.1', f'IF+MD+FA five-seed mean AUDC, {dn}', mm, g[dn].mean(), 'R2/R2_AUDC_all_seeds.csv')
    check('3.1', f'IF+MD+FA five-seed SD of mean AUDC, {dn}', ss, g[dn].std(ddof=1), 'R2/R2_AUDC_all_seeds.csv')
check('3.1', 'IF+MD (dropout only) below IF, internal (1 = yes)', '1', float(a2i.loc['Mean (all faults)', 'IF+MD'] < 79.47), 'R2/R2_AUDC_internal.csv')
check('3.1', 'IF+MD (dropout only) below IF, holdout (1 = yes)', '1', float(a2e.loc['Mean (all faults)', 'IF+MD'] < 83.42), 'R2/R2_AUDC_external.csv')
li = f('R2b/R2b_LOFO_internal.csv'); le = f('R2b/R2b_LOFO_external.csv')
check('3.1', 'drift gain retained, internal (%)', '33.95', li[li.holdout == 'Sensor: drift']['Gain retained (%)'].iloc[0], 'R2b/R2b_LOFO_internal.csv')
check('3.1', 'drift gain retained, holdout (%)', '13.88', le[le.holdout == 'Sensor: drift']['Gain retained (%)'].iloc[0], 'R2b/R2b_LOFO_external.csv')
check('3.1', 'camera-loss group unseen, missed, camera dead, internal (all 472)', '472',
      li[(li.holdout == 'GROUP camera loss') & (li.fault == 'Camera: dead')]['Missed leaks s=1 unseen'].iloc[0], 'R2b/R2b_LOFO_internal.csv')
check('Abstract', 'IF missed share of leak frames under camera failure, max over sets ("up to a third")', '0.33', max(139 / 472, 354 / 1062) if (mi.loc['Camera: dead', 'IF (paper)'] == 139 and me.loc['Camera: dead', 'IF (paper)'] == 354) else 0, 'R2/R2_missed_leaks_max_severity_*.csv')
check('3.1', 'IF+MD+FA missed under camera failure, holdout (seen)', '265.8', me.loc['Camera: dead', 'IF+MD+FA'], 'R2/R2_missed_leaks_max_severity_external.csv')

# 3.2 detectors, uncertainty gates and DM v3
note('3.2', 'healthy internal flag rates of camera / sensor / consistency detectors', '5.11 / 9.65 / 1.13',
     'not exported (frame-level scores); printed by code/R4d_final_degraded_mode.py')
fr = f('R8/R8_healthy_flag_rates.csv').set_index('variant')
for k, m in zip(['cam', 'sen', 'cons'], ['4.25', '29.82', '16.29']):
    check('3.2', f'healthy holdout flag rate {k} (%)', m, fr.loc['A: train thr, train baseline', f'Flag rate {k} (%)'], 'R8/R8_healthy_flag_rates.csv')
dsum = f('R10/R10_decision_summary.csv'); ho = dsum[(dsum.data == 'holdout') & (dsum.config == 'gate')]
check('3.2', 'ensemble gate, missed under camera failure, holdout', '0', ho[ho.policy == 'Ensemble gate']['Missed leaks s=1, camera dead'].iloc[0], 'R10/R10_decision_summary.csv')
check('3.2', 'uncertainty gates, healthy holdout escalation, min (%)', '8.85', 100 - ho['Healthy coverage (%)'].max(), 'R10/R10_decision_summary.csv')
check('3.2', 'uncertainty gates, healthy holdout escalation, max (%)', '13.24', 100 - ho['Healthy coverage (%)'].min(), 'R10/R10_decision_summary.csv')
du = f('R10/R10b_decision_summary_unseen.csv').set_index(['data', 'policy']).sort_index()
for dn, pol, m in [('internal', 'Softmax gate (unseen)', '421'), ('internal', 'MC dropout gate (unseen)', '434'),
                   ('holdout', 'Softmax gate (unseen)', '982'), ('holdout', 'MC dropout gate (unseen)', '964')]:
    check('3.2', f'{pol}, missed under camera failure, {dn}', m, du.loc[(dn, pol), 'Missed leaks s=1, camera dead'], 'R10/R10b_decision_summary_unseen.csv')
r4d = f('R4d/R4d_summary_for_paper.csv').set_index(['data', 'calibration', 'policy']).sort_index()
X = lambda d, c, p_, k: r4d.loc[(d, c, p_), k]
for dn, m in [('internal', '99.72'), ('external', '97.38')]:
    check('3.2', f'DM v3 healthy coverage, {dn}', m, X(dn, 'none', 'DM v3 (IF+MD+FA)', 'Healthy coverage (%)'), 'R4d/R4d_summary_for_paper.csv')
for dn, m in [('internal', '0.290'), ('external', '0.431')]:
    check('3.2', f'DM v3 mean cost area, {dn}', m, X(dn, 'none', 'DM v3 (IF+MD+FA)', 'Mean cost area, C_esc=1.0'), 'R4d/R4d_summary_for_paper.csv')
for dn, m in [('internal', '0.147'), ('external', '0.209')]:
    check('3.2', f'IF+MD+FA alone mean cost area, {dn}', m, X(dn, 'none', 'IF+MD+FA', 'Mean cost area, C_esc=1.0'), 'R4d/R4d_summary_for_paper.csv')
for dn, a_, b_, c_, d_ in [('internal', '472', '0', '1.076', '0.395'), ('external', '1062', '152', '1.047', '0.545')]:
    check('3.2', f'unseen model, missed camera dead, {dn}, without rule', a_, X(dn, 'none', 'IF+MD+FA unseen', 'Missed leaks s=1, camera dead'), 'R4d/R4d_summary_for_paper.csv')
    check('3.2', f'unseen model, missed camera dead, {dn}, with rule', b_, X(dn, 'none', 'DM v3 (IF+MD+FA unseen)', 'Missed leaks s=1, camera dead'), 'R4d/R4d_summary_for_paper.csv')
    check('3.2', f'unseen model, mean cost area, {dn}, without rule', c_, X(dn, 'none', 'IF+MD+FA unseen', 'Mean cost area, C_esc=1.0'), 'R4d/R4d_summary_for_paper.csv')
    check('3.2', f'unseen model, mean cost area, {dn}, with rule', d_, X(dn, 'none', 'DM v3 (IF+MD+FA unseen)', 'Mean cost area, C_esc=1.0'), 'R4d/R4d_summary_for_paper.csv')
ce = ['Mean cost area, C_esc=0.25', 'Mean cost area, C_esc=0.5', 'Mean cost area, C_esc=1.0', 'Mean cost area, C_esc=2.0']
ok_i = all(X('internal', 'none', 'DM v3 (IF+MD+FA)', c) < X('internal', 'none', 'IF paper', c) for c in ce)
ok_e = all(X('external', 'none', 'DM v3 (IF+MD+FA)', c) < X('external', 'none', 'IF paper', c) for c in ce[:3]) and \
       X('external', 'none', 'DM v3 (IF+MD+FA)', ce[3]) >= X('external', 'none', 'IF paper', ce[3])
check('3.2', 'rule below IF for C_esc 0.25-2 internal and only up to 1 on holdout (1 = yes)', '1', float(ok_i and ok_e), 'R4d/R4d_summary_for_paper.csv')
check('3.2', 're-referencing: IF+MD+FA healthy holdout accuracy before', '97.45', X('external', 'none', 'IF+MD+FA', 'Healthy accuracy (%)'), 'R4d/R4d_summary_for_paper.csv')
check('3.2', 're-referencing: IF+MD+FA healthy holdout accuracy after', '99.93', X('external', 'camera+sensor', 'IF+MD+FA', 'Healthy accuracy (%)'), 'R4d/R4d_summary_for_paper.csv')
check('3.2', 're-referencing: missed camera dead with rule', '87', X('external', 'camera+sensor', 'DM v3 (IF+MD+FA)', 'Missed leaks s=1, camera dead'), 'R4d/R4d_summary_for_paper.csv')
s78 = f('R78/R78_summary_for_paper.csv').set_index(['data', 'config', 'policy']).sort_index()
Y = lambda d, c, k, p_='DM v3 (IF+MD+FA)': s78.loc[(d, c, p_), k]
check('3.2', 'holdout A flammable->non-flammable at s=1', '58', Y('holdout', 'A', 'Flam→nonflam s=1 (sum)'), 'R78/R78_summary_for_paper.csv')
check('3.2', 'holdout A healthy maintenance alerts (%)', '30.17', Y('holdout', 'A', 'Healthy alerts (%)'), 'R78/R78_summary_for_paper.csv')
check('3.2', 'holdout A healthy frames reported as gas', '20', Y('holdout', 'A', 'Healthy false alarms'), 'R78/R78_summary_for_paper.csv')

# 3.3 camera-fault model (R4e)
da = f('R4e/R4e_detector_all.csv'); d1 = da[(da.severity == 1.0) & da.fault.str.contains('noise|covered')]
cam = d1[d1.indicator == 'cam']; con = d1[d1.indicator == 'cons']
check('3.3', 'camera AE AUROC with noise, min', '0.85', cam.AUROC.min(), 'R4e/R4e_detector_all.csv')
check('3.3', 'camera AE AUROC with noise, max', '1.00', cam.AUROC.max(), 'R4e/R4e_detector_all.csv')
nz = cam[~cam.fault.str.contains(r'\+2')]
check('3.3', 'camera AE flag rate with noise, min (%)', '0.85', nz['Flag rate (%)'].min(), 'R4e/R4e_detector_all.csv')
check('3.3', 'camera AE flag rate with noise, max (%)', '1.28', nz['Flag rate (%)'].max(), 'R4e/R4e_detector_all.csv')
check('3.3', 'consistency AUROC for the variants, min', '0.91', con.AUROC.min(), 'R4e/R4e_detector_all.csv')
check('3.3', 'consistency AUROC for the variants, max', '0.95', con.AUROC.max(), 'R4e/R4e_detector_all.csv')
fz = da[(da.severity == 1.0) & (da.fault == 'Camera: frozen frame')]
check('3.3', 'frozen frame AUROC, min', '0.48', fz.AUROC.min(), 'R4e/R4e_detector_all.csv')
check('3.3', 'frozen frame AUROC, max', '0.56', fz.AUROC.max(), 'R4e/R4e_detector_all.csv')
ns = f('R4e/R4e_noise_stats.csv', index_col=0)['value']
check('2.7', 'background recording frames', '826', ns['frames'], 'R4e/R4e_noise_stats.csv')
check('2.7', 'median temporal SD of a pixel (°C)', '0.59', ns['sigma_median_C'], 'R4e/R4e_noise_stats.csv')

# 3.4 smoothing (R7), clean-air calibration (R8, R78), stability (R12)
r7 = f('R7/R7_summary_for_paper.csv').set_index(['data', 'W (frames)', 'policy']).sort_index()
Z = lambda d, w, k: r7.loc[(d, w, 'DM v3 (IF+MD+FA)'), k]
check('3.4', 'holdout healthy accuracy W=1', '93.41', Z('holdout', 1, 'Healthy accuracy (%)'), 'R7/R7_summary_for_paper.csv')
check('3.4', 'holdout healthy accuracy W=5', '96.88', Z('holdout', 5, 'Healthy accuracy (%)'), 'R7/R7_summary_for_paper.csv')
check('3.4', 'holdout healthy gas false alarms W=1', '20', Z('holdout', 1, 'Healthy false alarms'), 'R7/R7_summary_for_paper.csv')
check('3.4', 'holdout healthy gas false alarms W=5', '0', Z('holdout', 5, 'Healthy false alarms'), 'R7/R7_summary_for_paper.csv')
for w, m in [(1, '58'), (3, '7'), (5, '0'), (10, '0')]:
    check('3.4', f'holdout flammable->non-flammable W={w}', m, Z('holdout', w, 'Flam→nonflam s=1 (sum)'), 'R7/R7_summary_for_paper.csv')
for w, m in [(1, '98.30'), (3, '99.29'), (5, '99.29')]:
    check('3.4', f'internal healthy accuracy W={w}', m, Z('internal', w, 'Healthy accuracy (%)'), 'R7/R7_summary_for_paper.csv')
for w, m in [(1, '4'), (3, '0'), (5, '0')]:
    check('3.4', f'internal missed all faults W={w}', m, Z('internal', w, 'Missed leaks s=1, all faults (sum)'), 'R7/R7_summary_for_paper.csv')
check('3.4', 'holdout missed camera dead W=5', '160', Z('holdout', 5, 'Missed leaks s=1, camera dead'), 'R7/R7_summary_for_paper.csv')
al7 = [Z('holdout', w, 'Healthy alerts (%)') for w in (3, 5, 10)]
check('3.4', 'holdout healthy alerts with smoothing (W = 3-10), min (%)', '30.24', min(al7), 'R7/R7_summary_for_paper.csv')
check('3.4', 'holdout healthy alerts with smoothing (W = 3-10), max (%)', '33.64', max(al7), 'R7/R7_summary_for_paper.csv')
th = f('R8/R8_thresholds.csv', index_col=0)
for v, k, m in [('B: adapted thr, train baseline', 'sen p99.5', '0.0014'), ('B: adapted thr, train baseline', 'cons p95', '0.197'),
                ('A: train thr, train baseline', 'sen p99.5', '0.0089'), ('A: train thr, train baseline', 'cons p95', '0.354')]:
    check('3.4', f'threshold {k}, {v[:1]}', m, th.loc[v, k], 'R8/R8_thresholds.csv')
check('3.4', 'sensor flag rate, healthy holdout, B (%)', '37.04', fr.loc['B: adapted thr, train baseline', 'Flag rate sen (%)'], 'R8/R8_healthy_flag_rates.csv')
check('3.4', 'sensor flag rate, healthy holdout, A (%)', '29.82', fr.loc['A: train thr, train baseline', 'Flag rate sen (%)'], 'R8/R8_healthy_flag_rates.csv')
check('3.4', 'B missed camera dead', '0', Y('holdout', 'B', 'Missed leaks s=1, camera dead'), 'R78/R78_summary_for_paper.csv')
check('3.4', 'B missed all faults', '4', Y('holdout', 'B', 'Missed leaks s=1, all faults (sum)'), 'R78/R78_summary_for_paper.csv')
acc_r = [Y('holdout', c, 'Healthy accuracy (%)') for c in ('C', 'D', 'S+D')]
fnf_r = [Y('holdout', c, 'Flam→nonflam s=1 (sum)') for c in ('C', 'D', 'S+D')]
check('3.4', 're-referenced configs healthy accuracy, min', '97.45', min(acc_r), 'R78/R78_summary_for_paper.csv')
check('3.4', 're-referenced configs healthy accuracy, max', '98.51', max(acc_r), 'R78/R78_summary_for_paper.csv')
check('3.4', 're-referenced configs flammable->non-flammable, min', '80', min(fnf_r), 'R78/R78_summary_for_paper.csv')
check('3.4', 're-referenced configs flammable->non-flammable, max', '118', max(fnf_r), 'R78/R78_summary_for_paper.csv')
hc = s78.xs('holdout').xs('DM v3 (IF+MD+FA)', level='policy')
check('3.4', 'S+B mean cost area', '0.366', hc.loc['S+B', 'Mean cost area, C_esc=1'], 'R78/R78_summary_for_paper.csv')
check('3.4', 'lowest mean cost area of all configs (D)', '0.361', hc['Mean cost area, C_esc=1'].min(), 'R78/R78_summary_for_paper.csv')
check('3.4', 'S+B healthy frames escalated (%) = 100 - coverage', '5.88', 100 - hc.loc['S+B', 'Healthy coverage (%)'], 'R78/R78_summary_for_paper.csv')
check('3.4', 'A healthy frames escalated (%) = 100 - coverage', '2.62', 100 - hc.loc['A', 'Healthy coverage (%)'], 'R78/R78_summary_for_paper.csv')
U = 'DM v3 (IF+MD+FA unseen)'
check('3.4', 'unseen: missed all faults A', '400', Y('holdout', 'A', 'Missed leaks s=1, all faults (sum)', U), 'R78/R78_summary_for_paper.csv')
check('3.4', 'unseen: missed all faults S+B', '18', Y('holdout', 'S+B', 'Missed leaks s=1, all faults (sum)', U), 'R78/R78_summary_for_paper.csv')
check('3.4', 'unseen: mean cost area A', '0.545', Y('holdout', 'A', 'Mean cost area, C_esc=1', U), 'R78/R78_summary_for_paper.csv')
check('3.4', 'unseen: mean cost area S+B', '0.412', Y('holdout', 'S+B', 'Mean cost area, C_esc=1', U), 'R78/R78_summary_for_paper.csv')
r12 = f('R12/R12_holdout_by_source.csv')
wd = r12[(r12.variant == 'S+B') & (r12.policy == 'DM v3 (IF+MD+FA)') & ~r12.source.str.contains('other day|CI95')]
check('3.4', 'S+B within-day sources: max missed camera dead', '0', wd['Missed leaks s=1, camera dead'].max(), 'R12/R12_holdout_by_source.csv')
check('3.4', 'S+B within-day sources: missed all faults, min', '1', wd['Missed leaks s=1, all faults (sum)'].min(), 'R12/R12_holdout_by_source.csv')
check('3.4', 'S+B within-day sources: missed all faults, max', '3', wd['Missed leaks s=1, all faults (sum)'].max(), 'R12/R12_holdout_by_source.csv')
check('3.4', 'S+B within-day sources: max flammable->non-flammable', '0', wd['Flam→nonflam s=1 (sum)'].max(), 'R12/R12_holdout_by_source.csv')
check('3.4', 'S+B within-day sources: healthy coverage, min', '85.62', wd['Healthy coverage (%)'].min(), 'R12/R12_holdout_by_source.csv')
check('3.4', 'S+B within-day sources: healthy coverage, max', '96.18', wd['Healthy coverage (%)'].max(), 'R12/R12_holdout_by_source.csv')
t12 = f('R12/R12_thresholds_by_source.csv').set_index('source')
lo, hi = [float(x) for x in t12.loc['4 Oct, full (3.4 min)', 'thr W5 cons CI95 (block bootstrap)'].strip('[]').split(',')]
check('3.4', 'block-bootstrap CI of consistency threshold, lower', '0.188', lo, 'R12/R12_thresholds_by_source.csv')
check('3.4', 'block-bootstrap CI of consistency threshold, upper', '0.197', hi, 'R12/R12_thresholds_by_source.csv')
od = t12.loc['2026-10-18 S1 (other day)']; md = t12.loc['4 Oct, full (3.4 min)']
rat = [md['sensor mean isobutane_ppm (ppm)'] / od['sensor mean isobutane_ppm (ppm)'], md['sensor mean hfc_ppm (ppm)'] / od['sensor mean hfc_ppm (ppm)']]
check('3.4', 'other day: measurement-day / other-day sensor baseline (isobutane), "about nine"', '9', rat[0], 'R12/R12_thresholds_by_source.csv')
check('3.4', 'other day: measurement-day / other-day sensor baseline (HFC), "about nine"', '8', rat[1], 'R12/R12_thresholds_by_source.csv')
rr = [od['thr W1 cam / training'], od['thr W1 sen / training'], od['thr W1 cons / training']]
check('3.4', 'other day: thresholds / training, min', '2.8', min(rr), 'R12/R12_thresholds_by_source.csv')
check('3.4', 'other day: thresholds / training, max', '4.9', max(rr), 'R12/R12_thresholds_by_source.csv')
o12 = r12[(r12.variant == 'S+B') & (r12.policy == 'DM v3 (IF+MD+FA)') & r12.source.str.contains('other day')].iloc[0]
check('3.4', 'other day: S+B missed camera dead', '215', o12['Missed leaks s=1, camera dead'], 'R12/R12_holdout_by_source.csv')
check('2.6', 'clean-air recording frames', '350', t12.loc['4 Oct, full (3.4 min)', 'frames'], 'R12/R12_thresholds_by_source.csv')
check('2.6', 'clean-air recording duration (min)', '3.4', t12.loc['4 Oct, full (3.4 min)', 'duration (min)'], 'R12/R12_thresholds_by_source.csv')
check('3.4', 'earlier recording of the same day (min)', '9.5', t12.loc['4 Oct, internal background (earlier)', 'duration (min)'], 'R12/R12_thresholds_by_source.csv')

# 3.6 event level (R11 per recording)
pr = f('R11/R11_per_recording.csv')
q = pr[(pr.data == 'holdout') & (pr.config == 'A') & (pr.model == 'seen') & (pr.severity == 1.0) & pr['gas recording']]
qm = q[q['missed leak frames'] > 0]
check('3.6', 'A: missed leak frames summed over the per-recording table', '320', qm['missed leak frames'].sum(), 'R11/R11_per_recording.csv')
check('3.6', 'A: number of distinct recordings with missed frames (all R-134a)', '2', qm.recording.nunique(), 'R11/R11_per_recording.csv')
check('3.6', 'A: those recordings are R-134a (1 = yes)', '1', float((qm['class'] == 'HFC').all()), 'R11/R11_per_recording.csv')
check('3.6', 'A: faults involved (occlusion, camera dead, global offset)', '3', qm.fault.nunique(), 'R11/R11_per_recording.csv')
check('3.6', 'A: max missed frames in one recording', '81', qm['missed leak frames'].max(), 'R11/R11_per_recording.csv')
check('3.6', 'A: frames of that recording', '118', qm.loc[qm['missed leak frames'].idxmax(), 'frames'], 'R11/R11_per_recording.csv')
w = qm.loc[qm['missed leak frames'].idxmax()]
check('3.6', 'A: duration of those frames (s)', '41', w['missed leak frames'] / w['frames'] * w['minutes'] * 60, 'R11/R11_per_recording.csv')
check('3.6', 'A: latest first alarm or escalation (s)', '3.6', q['first alarm or escalation (s)'].max(), 'R11/R11_per_recording.csv')
sb = pr[(pr.data == 'holdout') & (pr.config == 'S+B') & (pr.model == 'seen') & (pr.severity == 1.0) & pr['gas recording']]
check('3.6', 'S+B alert time on healthy holdout recordings (%)', '38.76', ob[(ob.data == 'holdout') & (ob.config == 'S+B')]['alert time (%)'].iloc[0], 'R11/R11_operator_burden_healthy.csv')
check('3.6', 'S+B: max missed frames per event', '1', sb['missed leak frames'].max(), 'R11/R11_per_recording.csv')
ei = ev[(ev.data == 'internal') & (ev.model == 'seen')]
check('3.6', 'internal combinations detected (of 36)', '36', (ei['gas recordings × faults'] - ei['missed leak events']).min(), 'R11/R11_events_max_severity.csv')
hh = pr[(pr.data == 'holdout') & (pr.config == 'A') & (pr.model == 'seen') & (pr.fault == 'healthy')]
check('3.6', 'healthy holdout time used for episodes / min (min)', '12.0', hh.minutes.sum(), 'R11/R11_per_recording.csv')
check('3.6', 'healthy holdout recordings', '12', len(hh), 'R11/R11_per_recording.csv')

# Abstract / Discussion / Conclusion
b9 = p[(p.data == 'holdout')]
check('Abstract', 'missed leak frames A (five-seed mean)', '337.2', b9[b9.config == 'A']['Missed leaks s=1, all faults (sum)'].mean(), 'R9/R9b_per_seed_all.csv')
check('Abstract', 'missed leak frames S+B (five-seed mean)', '2.4', b9[b9.config == 'FINAL S+B']['Missed leaks s=1, all faults (sum)'].mean(), 'R9/R9b_per_seed_all.csv')
check('Abstract', 'flammable->non-flammable A', '52.8', b9[b9.config == 'A']['Flam→nonflam s=1 (sum)'].mean(), 'R9/R9b_per_seed_all.csv')
check('Abstract', 'flammable->non-flammable S+B', '0', b9[b9.config == 'FINAL S+B']['Flam→nonflam s=1 (sum)'].mean(), 'R9/R9b_per_seed_all.csv')
check('Abstract', 'healthy frames escalated by S+B (%) = 100 - coverage', '5.78', 100 - b9[b9.config == 'FINAL S+B']['Healthy coverage (%)'].mean(), 'R9/R9b_per_seed_all.csv')
check('3.7', 'S+B healthy frames escalated, five-seed mean (%)', '5.78', 100 - b9[b9.config == 'FINAL S+B']['Healthy coverage (%)'].mean(), 'R9/R9b_per_seed_all.csv')
check('3.7', 'S+B healthy maintenance alerts, five-seed mean (%)', '38.39', b9[b9.config == 'FINAL S+B']['Healthy alerts (%)'].mean(), 'R9/R9b_per_seed_all.csv')
check('3.7', 'maintenance-alert episodes / min, A', '3.15', ob[(ob.data == 'holdout') & (ob.config == 'A')]['alert episodes / min'].iloc[0], 'R11/R11_operator_burden_healthy.csv')
check('3.7', 'maintenance-alert episodes / min, S+B', '1.16', ob[(ob.data == 'holdout') & (ob.config == 'S+B')]['alert episodes / min'].iloc[0], 'R11/R11_operator_burden_healthy.csv')

# ----------------------------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------------------------
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print('=' * 100, '\nTable 2. Detector AUROC at s = 1, internal test set (file values, 3 decimals; manuscript shows 2)\n', t2['internal'])
print('\nTable 2 (cont.), holdout set\n', t2['holdout'])
print('\nTable 3. Decision rule vs. fusion models, seed 42\n', hu(t3r, 3))
print('\nTable 4. Camera-fault variants\n', hu(t3))
print('\nTable 5. Configurations, IF+MD+FA, seed 42\n', hu(t4).to_string(index=False))
print('\nTable 6. Five training seeds (mean ± SD)\n', t5.to_string(index=False))
print('\nTable 7. Event level and operator workload, holdout\n', t6.to_string(index=False))

# ---------- revision: independent sessions of 18 Oct and 12 Dec 2026 (Section 3.7, Table 8) ----------
COLS8 = ['missed leaks', 'correct gas alarms (% of leak frames)', 'escalated (% of leak frames)', 'flam->nonflam']
T8 = {'R13/R13_table_for_paper.csv': {'fusion only (no decision layer)': ['1186', '6.2', '0.0', '1'], 'A': ['0', '1.8', '98.2', '1'],
                                      'S+B': ['5', '7.4', '90.7', '0'], 'S+D': ['0', '30.0', '57.0', '70']},
      'R13_S2/R13_table_for_paper.csv': {'fusion only (no decision layer)': ['328', '31.7', '0.0', '0'], 'A': ['0', '3.4', '84.0', '60'],
                                         'S+B': ['0', '17.6', '28.1', '65'], 'S+D': ['75', '2.5', '94.6', '0']}}
for src, rows in T8.items():
    t8 = f(src); t8 = t8[t8.model == 'IF+MD+FA'].set_index('config')
    for cfg, vals in rows.items():
        for c, v in zip(COLS8, vals):
            check('Table 8', f'{src.split("/")[0]} {cfg}: {c}', v, t8.loc[cfg, c], src)

# ---------- revision: Table 9 (simple policies) ----------
t9 = f('R15/R15_summary.csv'); t9 = t9.set_index(['data', 'policy'])
T9 = {'Fusion only': ['430', '7', '1202', '0.0', '15', '344', '0.0'], 'Either-modality alarm': ['468', '7', '0', '0.0', '472', '50', '0.0'],
      'Confidence gate': ['138', '1', '983', '26.6', '8', '131', '19.0'], 'Disagreement gate': ['430', '6', '0', '100.0', '0', '45', '68.1'],
      'DM v3 A': ['320', '58', '0', '98.2', '0', '0', '84.0'], 'DM v3 S+B': ['1', '0', '5', '90.7', '118', '0', '28.1']}
for pol, v in T9.items():
    for (d_, c), val in zip([('holdout', 'missed leaks'), ('holdout', 'flam->nonflam'), ('session 18 Oct', 'missed leaks'), ('session 18 Oct', 'escalated (% leak)'),
                             ('session 18 Oct', 'gas false alarms'), ('session 12 Dec', 'missed leaks'), ('session 12 Dec', 'escalated (% leak)')], v):
        check('Table 9', f'{pol} {d_}: {c}', val, t9.loc[(d_, pol), c], 'R15/R15_summary.csv')
b9 = f('R15/R15_burden_matched_safety.csv').set_index('policy')
check('3.8', 'confidence gate healthy escalation at matched safety (%)', '8.29', b9.loc['Confidence gate', 'healthy frames escalated (%)'], 'R15/R15_burden_matched_safety.csv')
check('3.8', 'disagreement gate healthy escalation at matched safety (%)', '18.77', b9.loc['Disagreement gate', 'healthy frames escalated (%)'], 'R15/R15_burden_matched_safety.csv')

# ---------- revision: alarm-only event metrics (Section 3.6, last paragraph) ----------
e16 = f('R16/R16_summary.csv').set_index(['group', 'config'])
for (g, c, col, v) in [('holdout, nine faults', 'S+B', 'detected by automatic alarm', '73'), ('holdout, nine faults', 'S+B', 'detected by correct-gas alarm', '58'),
                       ('holdout, nine faults', 'A', 'detected by automatic alarm', '76'), ('holdout, nine faults', 'A', 'detected by correct-gas alarm', '68'),
                       ('holdout, nine faults', 'A', 'max longest time without warning (s)', '16.3'), ('holdout, nine faults', 'S+B', 'max longest time without warning (s)', '0.5'),
                       ('holdout, nine faults', 'A', 'max time to first warning (s)', '14.8'), ('holdout, nine faults', 'S+B', 'max time to first warning (s)', '0.0'),
                       ('session 18 Oct', 'S+B', 'max longest time without warning (s)', '2.5'), ('session 12 Dec', 'S+B', 'max longest time without warning (s)', '0.0'),
                       ('session 18 Oct', 'S+B', 'events', '12'), ('session 18 Oct', 'S+B', 'detected by automatic alarm', '3'), ('session 18 Oct', 'S+B', 'detected by correct-gas alarm', '3'),
                       ('session 12 Dec', 'S+B', 'events', '22'), ('session 12 Dec', 'S+B', 'detected by automatic alarm', '19'), ('session 12 Dec', 'S+B', 'detected by correct-gas alarm', '9')]:
    check('3.6', f'{g} {c}: {col}', v, e16.loc[(g, c), col], 'R16/R16_summary.csv')

# ---------- revision: paired bootstrap and cost sensitivity (end of Section 3.8) ----------
bt = f('R17/R17_paired_bootstrap.csv').set_index(['data', 'comparison', 'quantity'])
for q, vals in [('missed leaks (faults)', ('-319', '-789', '0')), ('flam->nonflam (faults)', ('-58', '-140', '-9')), ('mean cost per frame', ('-0.217', '-0.502', '0.007'))]:
    r = bt.loc[('holdout', 'S+B - A', q)]
    for col, v in zip(['difference', 'CI low', 'CI high'], vals): check('3.8', f'bootstrap S+B - A {q}: {col}', v, r[col], 'R17/R17_paired_bootstrap.csv')
wn = f('R17/R17_cost_sensitivity_wins.csv').set_index('data')
for d_, v in [('holdout', '108'), ('session 18 Oct', '29'), ('session 12 Dec', '42')]:
    check('3.8', f'cost grid: S+B lowest cost, {d_}', v, wn.loc[d_, 'S+B'], 'R17/R17_cost_sensitivity_wins.csv')

# ---------- revision: conformal comparator (Table 9, row CP) ----------
c18 = f('R18/R18_summary.csv').set_index(['data', 'policy']); h18 = f('R18/R18_holdout_healthy.csv').set_index('policy')
for (d_, c, v) in [('holdout', 'missed leaks', '0'), ('holdout', 'flam->nonflam', '1'), ('session 18 Oct', 'missed leaks', '881'), ('session 18 Oct', 'escalated (% leak)', '34.7'),
                   ('session 18 Oct', 'gas false alarms', '6'), ('session 12 Dec', 'missed leaks', '43'), ('session 12 Dec', 'escalated (% leak)', '30.9')]:
    check('Table 9', f'CP (0.05) {d_}: {c}', v, c18.loc[(d_, 'CP (0.05)'), c], 'R18/R18_summary.csv')
check('Table 9', 'CP (0.05) healthy holdout escalated (%)', '10.69', h18.loc['CP (0.05)', 'healthy holdout escalated (%)'], 'R18/R18_holdout_healthy.csv')

# ---------- revision: real-time confirmation times (Section 3.6, R16b) ----------
c16 = pd.read_csv(os.path.join(RES, 'R16b/R16b_summary.csv'), header=[0, 1], index_col=0)
for (cfg, col, stat, v) in [('S+B', 'warning_confirmed_s', 'max', '1.03'), ('A', 'warning_confirmed_s', 'max', '15.82'),
                            ('S+B', 'warning_confirmed_s', 'median', '1.02'), ('A', 'warning_confirmed_s', 'median', '1.02'),
                            ('A', 'warning_onset_s', 'max', '14.8'), ('S+B', 'warning_onset_s', 'max', '0.0')]:
    check('3.6', f'{cfg}: {col} ({stat})', v, c16.loc[cfg, (col, stat)], 'R16b/R16b_summary.csv')

R = pd.DataFrame(ROWS, columns=['Section', 'Reported quantity', 'Manuscript', 'Source file', 'Value in file', 'Status'])
n_ok, n_bad, n_na = (R.Status == 'OK').sum(), (R.Status.isin(['MISMATCH', 'MISSING'])).sum(), (R.Status == 'NOT-IN-EXPORT').sum()
with open(os.path.join(ROOT, 'CROSSCHECK.md'), 'w', encoding='utf-8') as fh:
    fh.write('# Cross-check of the manuscript against the result files\n\n')
    fh.write('Generated by `python verify_tables.py`. A value is **OK** when the number in the result file, rounded to the '
             'decimals printed in the manuscript, equals the manuscript value. Some summary files are already rounded '
             'to 3 decimals (e.g. R10 AUROC); a file value that lies exactly halfway (0.915) is accepted for both neighbours.\n\n')
    fh.write(f'**Summary:** {len(R)} reported quantities checked: {n_ok} OK, {n_bad} mismatch, {n_na} not in the exported files.\n\n')
    if n_bad:
        fh.write('## Mismatches\n\n')
        fh.write(R[R.Status.isin(['MISMATCH', 'MISSING'])].to_markdown(index=False) + '\n\n')
    fh.write('## All checks\n\n' + R.to_markdown(index=False) + '\n')
print(f'\n{len(R)} reported quantities: {n_ok} OK, {n_bad} MISMATCH, {n_na} NOT-IN-EXPORT -> CROSSCHECK.md')
if n_bad:
    print(R[R.Status.isin(['MISMATCH', 'MISSING'])].to_string(index=False))
sys.exit(1 if n_bad else 0)

