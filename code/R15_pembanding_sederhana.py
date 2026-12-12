# ============================================================
# SEL R15 — PEMBANDING SEDERHANA DAN BEBAN OPERATOR PADA KESELAMATAN SETARA (R1-0, R2-3)
# Kebijakan yang dibandingkan (semua memakai probabilitas IF+MD+FA seed 42 yang dihaluskan W = 5, kecuali A):
#   Fusion only        : argmax model fusi
#   Either-modality    : alarm bila Camera Only ATAU Sensor Only menunjukkan gas (1 - P(clean air) > 0.5);
#                        kelas gas = kelas gas paling mungkin dari model fusi; tidak ada eskalasi
#   Confidence gate    : eskalasi bila max P fusi < tau; selain itu argmax fusi
#   Disagreement gate  : eskalasi bila skor konsistensi > kappa; selain itu argmax fusi
#   DM v3 A / S+B      : aturan naskah (A: W = 1, ambang latih; S+B: W = 5, ambang udara bersih sesi)
# tau dan kappa dipilih sekali pada frame sehat holdout supaya eskalasi frame sehat sama dengan S+B (cakupan setara),
# lalu dibekukan untuk sesi 18 Okt dan 12 Des.
# Beban pada keselamatan setara: tau/kappa terkecil (eskalasi sehat paling sedikit) yang membuat jumlah bocor terlewat
# pada sembilan gangguan holdout (s = 1) tidak lebih dari S+B.
# Syarat: setelah SEL R78 dan R13 di kernel yang sama. Sesi dibaca ulang lewat SEL R13 (SES_LIST).
# ============================================================
import os, numpy as np, pandas as pd
R15_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R15'); os.makedirs(R15_DIR, exist_ok=True)
KEY = 'IF+MD+FA'; HZA = np.array([HAZARD[c] for c in class_names])
def pg(Pm): return 1.0 - Pm[:, CLEAN]

def policies(P1, P5, thrA, thrSB, tau, kappa):
    """P1: probabilitas tanpa penghalusan, P5: W = 5. Kembalikan {nama: (yp, esc, alert)}."""
    F = P5[KEY]; n = len(F); z = np.zeros(n, bool)
    gas_cls = F[:, 1:].argmax(1) + 1
    either = (pg(P5['CO']) > 0.5) | (pg(P5['SO']) > 0.5)
    out = {'Fusion only': (F.argmax(1), z, z),
           'Either-modality alarm': (np.where(either, gas_cls, CLEAN), z, z),
           'Confidence gate': (F.argmax(1), F.max(1) < tau, z),
           'Disagreement gate': (F.argmax(1), P5['cons'] > kappa, z)}
    out['DM v3 A'] = decide_c(P1, KEY, SEL_D, thrA)
    out['DM v3 S+B'] = decide_c(P5, KEY, SEL_D, thrSB)
    return out

def metrics(y, yp, esc, alert):
    ok = ~esc; ht, hp = HZA[y], HZA[yp]; gas = ht != 'none'; ca = ~gas
    return {'leak frames': int(gas.sum()), 'missed leaks': int((gas & (hp == 'none') & ok).sum()),
            'correct gas alarms (% leak)': 100 * ((yp == y) & ok & gas).sum() / max(gas.sum(), 1),
            'escalated (% leak)': 100 * (esc & gas).sum() / max(gas.sum(), 1),
            'flam->nonflam': int(((ht == 'flammable') & (hp == 'non-flammable') & ok).sum()),
            'nonflam->flam': int(((ht == 'non-flammable') & (hp == 'flammable') & ok).sum()),
            'clean-air frames': int(ca.sum()), 'gas false alarms': int((ca & (hp != 'none') & ok).sum()),
            'escalated (% clean air)': 100 * (esc & ca).sum() / max(ca.sum(), 1),
            'operator events (% frames)': 100 * (esc | alert).mean()}

# ---------- 1) holdout: sehat + sembilan gangguan (s = 1) ----------
i0, s0, bref, sref = EXT['none']; y0 = RAW['ext'][2]; order, groups = ORD['external']
bg = bref.reshape(FRAME_H, FRAME_W).astype(np.float32); ZERO_PPM = -sref
HO = {}
for fname, f in [('healthy', None)] + list(FAULTS.items()):
    img, sen = (i0, s0) if f is None else f(i0.copy(), s0.copy(), 1.0, np.random.RandomState(SEED_TEST))
    P1 = predict_all(*apply_norm(nrm_p, img, sen), {KEY: FUSION[KEY]}); HO[fname] = (P1, smooth_P(P1, order, groups, W_FINAL))
thrA, thrSB = dict(THR), T_BG[('train', W_FINAL)]
P1h, P5h = HO['healthy']
_, esc_sb, _ = decide_c(P5h, KEY, SEL_D, thrSB); cov = esc_sb.mean()
tau = float(np.quantile(P5h[KEY].max(1), cov)); kappa = float(np.quantile(P5h['cons'], 1 - cov))
print(f"Eskalasi sehat S+B = {cov*100:.2f}% -> tau = {tau:.4f}, kappa = {kappa:.4f}")
R15_ROWS = []
for fname, (P1, P5) in HO.items():
    for name, (yp, esc, al) in policies(P1, P5, thrA, thrSB, tau, kappa).items():
        R15_ROWS.append({'data': 'holdout', 'condition': fname, 'policy': name, **metrics(y0, yp, esc, al)})

# ---------- 2) beban pada keselamatan setara (holdout, sembilan gangguan) ----------
faults = [k for k in HO if k != 'healthy']
def total_missed(pol, thr_val):
    m = 0
    for k in faults:
        P1, P5 = HO[k]; F = P5[KEY]; esc = (F.max(1) < thr_val) if pol == 'conf' else (P5['cons'] > thr_val)
        yp = F.argmax(1); m += int(((HZA[y0] != 'none') & (HZA[yp] == 'none') & ~esc).sum())
    return m
sb_missed = sum(r['missed leaks'] for r in R15_ROWS if r['policy'] == 'DM v3 S+B' and r['condition'] != 'healthy')
burden = []
for pol, scores, grid in [('Confidence gate', P5h[KEY].max(1), np.unique(np.r_[0, np.quantile(P5h[KEY].max(1), np.linspace(0, 1, 401)), 1.0001])),
                          ('Disagreement gate', P5h['cons'], np.unique(np.r_[np.quantile(P5h['cons'], np.linspace(0, 1, 401)), -1e9]))]:
    best = None
    for t in (sorted(grid) if pol == 'Confidence gate' else sorted(grid, reverse=True)):
        if total_missed('conf' if pol == 'Confidence gate' else 'cons', t) <= sb_missed:
            esc_h = (scores < t) if pol == 'Confidence gate' else (scores > t); best = (t, esc_h.mean() * 100); break
    burden.append({'policy': pol, 'target missed leaks (S+B, nine faults)': sb_missed,
                   'threshold': None if best is None else best[0], 'healthy frames escalated (%)': None if best is None else best[1]})
burden.append({'policy': 'DM v3 S+B', 'target missed leaks (S+B, nine faults)': sb_missed, 'threshold': None, 'healthy frames escalated (%)': cov * 100})
BUR = pd.DataFrame(burden); BUR.round(3).to_csv(os.path.join(R15_DIR, 'R15_burden_matched_safety.csv'), index=False)
print(BUR.round(2).to_string(index=False))

# ---------- 3) dua sesi independen (tau, kappa beku) ----------
for ses_name, ses_dir, sub in SES_LIST:
    globals()['SES_DIR'] = ses_dir; globals()['R13_SUB'] = sub
    exec(open(R13_CELL).read(), globals())
    P1 = {k: v for k, v in P0['train'].items()}; P5 = smooth_P(P1, order, groups, W_FINAL)
    for name, (yp, esc, al) in policies(P1, P5, dict(THR), T_S['train'], tau, kappa).items():
        R15_ROWS.append({'data': ses_name, 'condition': 'all recordings', 'policy': name, **metrics(y, yp, esc, al)})
R15 = pd.DataFrame(R15_ROWS); R15.round(2).to_csv(os.path.join(R15_DIR, 'R15_policies_all.csv'), index=False)
agg = R15[R15.condition != 'healthy'].groupby(['data', 'policy'], sort=False).agg(
    {'leak frames': 'sum', 'missed leaks': 'sum', 'flam->nonflam': 'sum', 'nonflam->flam': 'sum', 'gas false alarms': 'sum'}).reset_index()
h = R15[R15.condition == 'healthy'][['policy', 'gas false alarms', 'escalated (% clean air)', 'operator events (% frames)', 'correct gas alarms (% leak)']]
h.columns = ['policy', 'healthy: gas false alarms', 'healthy: escalated clean air (%)', 'healthy: operator events (% frames)', 'healthy: correct alarms (% leak)']
S_ = R15[R15.condition == 'all recordings'][['data', 'policy', 'correct gas alarms (% leak)', 'escalated (% leak)', 'escalated (% clean air)', 'operator events (% frames)']]
SUM = agg.merge(S_, on=['data', 'policy'], how='left')
SUM.round(2).to_csv(os.path.join(R15_DIR, 'R15_summary.csv'), index=False); h.round(2).to_csv(os.path.join(R15_DIR, 'R15_holdout_healthy.csv'), index=False)
pd.set_option('display.width', 250); print(SUM.round(1).to_string(index=False)); print(h.round(2).to_string(index=False))
print("✅ SEL R15 selesai.")
