# ============================================================
# SEL R18 — PEMBANDING MUTAKHIR: SPLIT CONFORMAL PREDICTION (Angelopoulos & Bates, 2023) (R2-3)
# Skor nonkonformitas s = 1 - p_y dari IF+MD+FA seed 42 (dihaluskan W = 5), dikalibrasi pada subset validasi sehat (472 frame).
# Himpunan prediksi C(x) = {k : p_k >= 1 - q_hat}, q_hat = kuantil ceil((n+1)(1-alpha))/n dari skor kalibrasi.
#   CP (alpha)        : |C| = 1 -> kelas itu; selain itu eskalasi (klasifikasi selektif standar)
#   CP-hazard (alpha) : |C| = 1 -> kelas itu; C hanya berisi gas (>= 2) -> alarm dengan gas paling mungkin;
#                       C kosong atau berisi udara bersih dan gas -> eskalasi (varian konservatif-bahaya)
# alpha = 0.05 dan 0.10. Dievaluasi seperti SEL R15 (holdout sehat + sembilan gangguan s = 1, dua sesi).
# Syarat: setelah SEL R15 di kernel yang sama (memakai HO, metrics, policies, tau, kappa, SES_LIST, R13_CELL).
# ============================================================
import os, numpy as np, pandas as pd
R18_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R18'); os.makedirs(R18_DIR, exist_ok=True)
iv, sv, yv = RAW['val']; ov, gv = ORD['val']
Pv = smooth_P(predict_all(*apply_norm(nrm_p, iv, sv), {KEY: FUSION[KEY]}), ov, gv, W_FINAL)
sc = 1.0 - Pv[KEY][np.arange(len(yv)), yv]; n = len(sc)
QH = {a: float(np.quantile(sc, min(1.0, np.ceil((n + 1) * (1 - a)) / n), method='higher')) for a in (0.05, 0.10)}
print('q_hat:', {a: round(q, 4) for a, q in QH.items()})

def cp_policies(P5):
    F = P5[KEY]; out = {}
    for a, q in QH.items():
        C = F >= 1.0 - q; size = C.sum(1); top = F.argmax(1)
        single = size == 1; cls_single = np.where(single, C.argmax(1), top)
        out[f'CP ({a:.2f})'] = (cls_single, ~single, np.zeros(len(F), bool))
        only_gas = (~C[:, CLEAN]) & (size >= 2)
        gas_top = F[:, 1:].argmax(1) + 1
        yp = np.where(single, C.argmax(1), np.where(only_gas, gas_top, top))
        out[f'CP-hazard ({a:.2f})'] = (yp, ~(single | only_gas), np.zeros(len(F), bool))
    return out

ROWS18 = []
for fname, (P1, P5) in HO.items():
    for name, (yp, esc, al) in cp_policies(P5).items():
        ROWS18.append({'data': 'holdout', 'condition': fname, 'policy': name, **metrics(y0, yp, esc, al)})
P1h, P5h = HO['healthy']
cov_rows = [{'policy': f'CP ({a:.2f})', 'healthy holdout coverage (%)': 100 * (P5h[KEY] >= 1 - q)[np.arange(len(y0)), y0].mean(),
             'healthy holdout escalated (%)': 100 * ((P5h[KEY] >= 1 - q).sum(1) != 1).mean()} for a, q in QH.items()]
for ses_name, ses_dir, sub in SES_LIST:
    globals()['SES_DIR'] = ses_dir; globals()['R13_SUB'] = sub
    exec(open(R13_CELL).read(), globals())
    P5s = smooth_P({k: v for k, v in P0['train'].items()}, order, groups, W_FINAL)
    for name, (yp, esc, al) in cp_policies(P5s).items():
        ROWS18.append({'data': ses_name, 'condition': 'all recordings', 'policy': name, **metrics(y, yp, esc, al)})
R18 = pd.DataFrame(ROWS18); R18.round(2).to_csv(os.path.join(R18_DIR, 'R18_conformal_all.csv'), index=False)
agg = R18[R18.condition != 'healthy'].groupby(['data', 'policy'], sort=False).agg(
    {'leak frames': 'sum', 'missed leaks': 'sum', 'flam->nonflam': 'sum', 'gas false alarms': 'sum'}).reset_index()
S18 = R18[R18.condition == 'all recordings'][['data', 'policy', 'correct gas alarms (% leak)', 'escalated (% leak)']]
SUM18 = agg.merge(S18, on=['data', 'policy'], how='left'); SUM18.round(2).to_csv(os.path.join(R18_DIR, 'R18_summary.csv'), index=False)
COV = pd.DataFrame(cov_rows); COV.round(2).to_csv(os.path.join(R18_DIR, 'R18_holdout_healthy.csv'), index=False)
pd.set_option('display.width', 250); print(SUM18.round(1).to_string(index=False)); print(COV.round(2).to_string(index=False))
print("✅ SEL R18 selesai.")
