# ============================================================
# SEL R78 — GABUNGAN PENGHALUSAN TEMPORAL (R7) + AMBANG ADAPTIF DARI UDARA BERSIH (R8)
# Pertanyaan: apakah gabungan keduanya memberi 0 kebocoran terlewat saat kamera gagal (efek R8) DAN
#   0 kesalahan kategori bahaya / alarm palsu (efek R7) sekaligus? Berapa harga peringatan & eskalasinya?
# Konfigurasi (holdout):  A   = W 1, ambang latih, baseline latih            (= R4d)
#                         S   = W 5, ambang dari validasi yang dihaluskan    (= R7)
#                         B   = W 1, ambang dari rekaman udara bersih         (= R8 B)
#                         S+B = W 5, ambang dari rekaman udara bersih yang dihaluskan
#                         C   = W 1, ambang latih, baseline re-referenced     (= R4d camera+sensor)
#                         D   = W 1, ambang udara bersih, baseline re-referenced (= R8 D)
#                         S+D = W 5, ambang udara bersih dihaluskan, baseline re-referenced
#   Internal: hanya A dan S (tidak ada rekaman udara bersih terpisah untuk data internal).
# Tidak ada model yang dilatih ulang. Fungsi pembantu di sel ini juga dipakai SEL R9.
# Syarat: jalankan SETELAH SEL R7 dan SEL R8 di kernel yang sama (tanpa restart).
# Keluaran -> OUT_DIR\riset_lanjutan_R78 (CSV + PNG)
# ============================================================
import os, time, numpy as np, pandas as pd, matplotlib.pyplot as plt

need = ['causal_mean', 'smooth_P', 'ORD', 'P_val', 'SC', 'bgdf', 'decide_v3f', 'SEL_D', 'COMBOS_C', 'cname_c', 'THR', 'CAM_PCT',
        'predict_all', 'apply_norm', 'nrm_p', 'FAULTS', 'FAULT_ORDER', 'LEVELS', 'RAW', 'SEED_TEST', 'LOFO_M', 'lofo_key',
        'FUSION', 'pol_metrics', 'CM_COST', 'HAZARD', 'class_names', 'background_ref', 'sensor_bg', 'EXT', 'FRAME_H', 'FRAME_W']
miss = [k for k in need if k not in globals()]
assert not miss, f"Jalankan dulu SEL R7 dan SEL R8 (beserta prasyaratnya) di kernel ini. Belum ada: {miss}"
assert len(RAW['ext'][2]) == 1412, f"Holdout {len(RAW['ext'][2])} frame (seharusnya 1412) — periksa data LPG holdout."
R78_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R78'); os.makedirs(R78_DIR, exist_ok=True)
W_FINAL, C_ESC_R78 = 5, 1.0
t0 = time.time()

# ---------- pembantu (dipakai juga oleh R9) ----------
PCT_KEYS = sorted({('cam', CAM_PCT)} | {('sen', c['sen']) for c in COMBOS_C} | {('cons', c['cons']) for c in COMBOS_C})
def thr_from_scores(sc, W, order=None, groups=None):
    """Ambang = persentil skor sehat (setelah dihaluskan dengan jendela W) untuk semua persentil yang mungkin dipilih."""
    n = len(sc['cam'])
    order = np.arange(n, dtype=float) if order is None else order
    groups = np.zeros(n) if groups is None else groups
    s = {k: causal_mean(sc[k], order, groups, W) for k in ('cam', 'sen', 'cons')}
    T = dict(THR)
    for k, p in PCT_KEYS: T[(k, p)] = float(np.percentile(s[k], p))
    return T

def decide_c(P, key, combo, thr):
    global THR
    old = THR; THR = thr
    try: return decide_v3f(P, key, combo)
    finally: THR = old

HZ_ = np.array([HAZARD[c] for c in class_names])
def hz_err(y, yp, esc):
    ok = ~esc; ht, hp = HZ_[y], HZ_[yp]
    return {'Flam→nonflam': int(((ht == 'flammable') & (hp == 'non-flammable') & ok).sum()),
            'Nonflam→flam': int(((ht == 'non-flammable') & (hp == 'flammable') & ok).sum())}

def run_block(img0, sen0, y0, bref, sref, dname, order, groups, configs, fm, pol_keys, with_lofo=True, extra=None):
    """configs: daftar (nama, W, ambang, combo). Setiap gangguan × tingkat diprediksi sekali, lalu dihaluskan per W."""
    global bg, ZERO_PPM
    old = (bg, ZERO_PPM); bg = bref.reshape(FRAME_H, FRAME_W).astype(np.float32); ZERO_PPM = -sref; out = []
    try:
        for fname, f in FAULTS.items():
            h = lofo_key(fname); lk = f'LOFO {h}'; fmx = {**fm}
            if with_lofo and h in LOFO_M: fmx[lk] = (LOFO_M[h], 'r2')
            for s in LEVELS:
                img, sen = f(img0.copy(), sen0.copy(), s, np.random.RandomState(SEED_TEST))
                P0 = predict_all(*apply_norm(nrm_p, img, sen), fmx)
                PS = {W: smooth_P(P0, order, groups, W) for W in {c[1] for c in configs}}
                for cname, W, thr, combo in configs:
                    P = PS[W]
                    for key in list(pol_keys) + ([lk] if lk in P else []):
                        yp, esc, alert = decide_c(P, key, combo, thr)
                        out.append({'data': dname, 'config': cname, 'fault': fname, 'severity': s,
                                    'policy': 'DM v3 (IF+MD+FA unseen)' if key == lk else f'DM v3 ({key})', **(extra or {}),
                                    **pol_metrics(y0, yp, esc, alert), **hz_err(y0, yp, esc),
                                    'Cost of decided frames (per frame)': np.where(esc, 0.0, CM_COST[y0, yp]).mean(),
                                    'Escalation fraction': esc.mean()})
    finally:
        bg, ZERO_PPM = old
    return out

_trapz = getattr(np, 'trapezoid', None) or np.trapz
def cost_area(g, c_esc=1.0):
    g = g.sort_values('severity')
    return _trapz((g['Cost of decided frames (per frame)'] + c_esc * g['Escalation fraction']).to_numpy(), g['severity'].to_numpy())

def summarise(df, by):
    rows = []
    for key, qq in df.groupby(by, sort=False):
        n = len(RAW['test'][2]) if qq.data.iloc[0] == 'internal' else len(RAW['ext'][2])
        top = qq[qq.severity == 1.0]; h0 = qq[(qq.severity == 0) & (qq.fault == FAULT_ORDER[0])]; cd = top[top.fault == 'Camera: dead']
        rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))),
                     'Healthy accuracy (%)': h0['Accuracy (escalated = wrong)'].iloc[0] * 100,
                     'Healthy coverage (%)': h0['Coverage'].iloc[0] * 100,
                     'Healthy alerts (%)': h0['Maintenance alerts'].iloc[0] / n * 100,
                     'Healthy false alarms': int(h0['False alarms'].iloc[0]),
                     'Missed leaks s=1, camera dead': int(cd['Missed leaks'].iloc[0]) if len(cd) else np.nan,
                     'Missed leaks s=1, all faults (sum)': int(top['Missed leaks'].sum()),
                     'Flam→nonflam s=1 (sum)': int(top['Flam→nonflam'].sum()),
                     'Nonflam→flam s=1 (sum)': int(top['Nonflam→flam'].sum()),
                     'Escalations s=1 (mean %)': top['Escalation fraction'].mean() * 100,
                     'Mean cost area, C_esc=1': np.mean([cost_area(g) for _, g in qq.groupby('fault')])})
    return pd.DataFrame(rows)

# ---------- ambang per konfigurasi ----------
SC_VAL = {k: P_val[k] for k in ('cam', 'sen', 'cons')}
T_VAL = {W: thr_from_scores(SC_VAL, W, *ORD['val']) for W in (1, W_FINAL)}
T_BG = {(b, W): thr_from_scores(SC[b], W) for b in ('train', 'reref') for W in (1, W_FINAL)}
CFG_INT = [('A', 1, T_VAL[1], SEL_D), ('S', W_FINAL, T_VAL[W_FINAL], SEL_D)]
CFG_EXT = {'none': [('A', 1, dict(THR), SEL_D), ('S', W_FINAL, T_VAL[W_FINAL], SEL_D),
                    ('B', 1, T_BG[('train', 1)], SEL_D), ('S+B', W_FINAL, T_BG[('train', W_FINAL)], SEL_D)],
           'camera+sensor': [('C', 1, dict(THR), SEL_D), ('D', 1, T_BG[('reref', 1)], SEL_D),
                             ('S+D', W_FINAL, T_BG[('reref', W_FINAL)], SEL_D)]}
TT = pd.DataFrame({nm: {f'{k} p{p}': T[(k, p)] for k, p in [('cam', CAM_PCT), ('sen', SEL_D['sen']), ('cons', SEL_D['cons'])]}
                   for nm, _, T, _ in CFG_INT[:0] + CFG_EXT['none'] + CFG_EXT['camera+sensor']}).T
TT.to_csv(os.path.join(R78_DIR, 'R78_thresholds.csv')); print(f"Ambang per konfigurasi (holdout):\n{TT.round(5)}")

# ---------- evaluasi ----------
KEYS78 = ['IF paper', 'IF+MD+FA']
rows = run_block(*RAW['test'], background_ref, sensor_bg, 'internal', *ORD['internal'], CFG_INT, FUSION, KEYS78)
print("   internal selesai")
for calib, cfgs in CFG_EXT.items():
    i0, s0, bref, sref = EXT[calib]
    rows += run_block(i0, s0, RAW['ext'][2], bref, sref, 'external', *ORD['external'], cfgs, FUSION, KEYS78)
    print(f"   holdout | baseline {calib} selesai")
R78 = pd.DataFrame(rows); R78.to_csv(os.path.join(R78_DIR, 'R78_policy_all.csv'), index=False)

# kontrol: A dan C harus sama dengan R4d
if 'FIN' in globals():
    for cname, calib in [('A', 'none'), ('C', 'camera+sensor')]:
        q = R78[(R78.config == cname)].merge(FIN[FIN.calibration == calib], on=['data', 'fault', 'severity', 'policy'], suffixes=('_x', '_d'))
        print(f"Kontrol {cname} vs R4d ({len(q)} baris): selisih maks missed leaks = {(q['Missed leaks_x'] - q['Missed leaks_d']).abs().max()}")

S78 = summarise(R78, ['data', 'config', 'policy'])
S78['data'] = S78['data'].replace({'external': 'holdout'})
S78.round(3).to_csv(os.path.join(R78_DIR, 'R78_summary_for_paper.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(f"\n{'='*130}\nR78. RINGKASAN (W_FINAL = {W_FINAL} frame)\n{'='*130}\n{S78.round(2).to_string(index=False)}")

# ---------- gambar (teks bahasa Inggris) ----------
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 9})
d = S78[(S78.data == 'holdout') & (S78.policy == 'DM v3 (IF+MD+FA)')].set_index('config').loc[['A', 'S', 'B', 'S+B', 'C', 'D', 'S+D']]
mets = [('Missed leaks s=1, camera dead', 'Missed leaks, camera dead (s = 1)'), ('Flam→nonflam s=1 (sum)', 'Flammable→non-flammable (s = 1, sum)'),
        ('Healthy alerts (%)', 'Maintenance alerts, healthy (%)'), ('Mean cost area, C_esc=1', 'Mean cost area (nine faults)')]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.3))
for ax, (col, t) in zip(axes, mets):
    ax.bar(d.index, d[col], color=['#7f7f7f', '#9467bd', '#1f77b4', '#17becf', '#ff7f0e', '#2ca02c', '#98df8a'])
    for i, v in enumerate(d[col]): ax.text(i, v, f'{v:.3g}', ha='center', va='bottom', fontsize=7)
    ax.set_title(t, fontsize=9); ax.grid(axis='y', alpha=0.3)
fig.suptitle(f'Holdout set, DM v3 (IF+MD+FA): S = temporal smoothing ({W_FINAL} frames); B/D = clean-air thresholds; C/D = re-referenced baselines', fontsize=9)
plt.tight_layout(); p = os.path.join(R78_DIR, 'R78_combined.png'); fig.savefig(p, dpi=300, bbox_inches='tight'); plt.show()
print(f"⏱ R78: {(time.time() - t0) / 60:.1f} menit | gambar -> {p}")
print("✅ SEL R78 selesai. Kirim R78_summary_for_paper.csv, R78_thresholds.csv, dan R78_combined.png.")
