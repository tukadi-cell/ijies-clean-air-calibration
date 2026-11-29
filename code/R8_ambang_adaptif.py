# ============================================================
# SEL R8 — AMBANG DETEKTOR ADAPTIF DARI REKAMAN UDARA BERSIH (riset lanjutan IREA)
# Masalah: detektor sensor menandai 29,82% frame holdout yang sehat karena baseline sensor bergeser antara
#   rekaman awal (latih) dan rekaman akhir (holdout) dalam sesi yang sama -> banyak peringatan & eskalasi.
# Ide: ambang detektor (kamera, sensor, konsistensi) diestimasi ULANG dari rekaman udara bersih yang diambil
#   sebelum blok pengukuran (subfolder 'background' holdout, bukan data uji), dengan persentil yang sama
#   dengan titik kerja R4d. Model, normalisasi, dan aturan keputusan (decide_v3f) TIDAK diubah.
# Varian yang dibandingkan pada holdout:
#   A  ambang latih, baseline latih                (= R4d, tanpa kalibrasi)
#   B  ambang adaptif, baseline latih               (hanya ambang yang diperbarui)
#   C  ambang latih, baseline re-referenced         (= R4d camera+sensor)
#   D  ambang adaptif, baseline re-referenced       (keduanya diperbarui dari rekaman udara bersih)
#   Untuk B dan D juga dicoba aturan "hanya melonggarkan": ambang = max(ambang latih, ambang adaptif).
# Tidak ada model yang dilatih ulang.
# Syarat: jalankan SETELAH SEL R4c dan R4d (variabel ebg_files, raw_arrays_cal, bg_ext, sbg_ext, EXT dari R4c).
# Keluaran -> OUT_DIR\riset_lanjutan_R8 (CSV + PNG)
# ============================================================
import os, re, time, numpy as np, pandas as pd, matplotlib.pyplot as plt
from datetime import datetime, timedelta

need = ['decide_v3f', 'SEL_D', 'THR', 'CAM_PCT', 'predict_all', 'apply_norm', 'nrm_p', 'FAULTS', 'FAULT_ORDER', 'LEVELS',
        'RAW', 'SEED_TEST', 'LOFO_M', 'lofo_key', 'FUSION', 'pol_metrics', 'CM_COST', 'HAZARD', 'class_names',
        'background_ref', 'sensor_bg', 'EXT', 'FRAME_H', 'FRAME_W', 'SENSOR_COLS', 'ebg_files', 'ebg_dir',
        'raw_arrays_cal', 'bg_ext', 'sbg_ext', 'p_gas', 'OUT_DIR']
miss = [k for k in need if k not in globals()]
assert not miss, f"Jalankan dulu SEL 1, R2, R4, R4b, R4c, dan R4d di kernel ini. Belum ada: {miss}"
R8_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R8'); os.makedirs(R8_DIR, exist_ok=True)
C_ESC = 1.0
t0 = time.time()

# ---------- 1) rekaman udara bersih sebelum holdout: citra + bacaan sensor per frame ----------
def npy_time(p):
    m = re.search(r'_(\d{8})_(\d{6})_(\d+)\.npy$', os.path.basename(p))
    return datetime.strptime(m.group(1) + m.group(2) + m.group(3).ljust(6, '0')[:6], '%Y%m%d%H%M%S%f') if m else None
bgdf = pd.DataFrame({'npy_path': ebg_files, 'ts': [npy_time(p) for p in ebg_files]}).dropna().sort_values('ts')
lg = pd.read_csv(os.path.join(ebg_dir, 'gas_raw_log.csv')); lg['ts'] = pd.to_datetime(lg['timestamp'], errors='coerce')
for c in SENSOR_COLS: lg[c] = pd.to_numeric(lg[c], errors='coerce')
lg = lg.dropna(subset=['ts'] + SENSOR_COLS).sort_values('ts')
bgdf = pd.merge_asof(bgdf, lg[['ts'] + SENSOR_COLS], on='ts', direction='nearest', tolerance=pd.Timedelta(seconds=2)).dropna(subset=SENSOR_COLS)
print(f"Rekaman udara bersih: {len(ebg_files)} citra, {len(bgdf)} dengan bacaan sensor (selisih waktu ≤ 2 s), "
      f"{bgdf.ts.min()} – {bgdf.ts.max()}")
assert len(bgdf) >= 50, "Terlalu sedikit frame udara bersih yang berpasangan dengan bacaan sensor."

def scores(img, sen):
    P = predict_all(*apply_norm(nrm_p, img, sen), FUSION); return {k: P[k] for k in ('cam', 'sen', 'cons')}
SC = {'train': scores(*raw_arrays_cal(bgdf, background_ref, sensor_bg)),          # baseline latih
      'reref': scores(*raw_arrays_cal(bgdf, bg_ext, sbg_ext))}                     # baseline dari rekaman ini

SEN_P, CONS_P = SEL_D['sen'], SEL_D['cons']
KEYS = [('cam', CAM_PCT), ('sen', SEN_P), ('cons', CONS_P)]
def thr_from(sc, relax_only):
    T = dict(THR)
    for k, p in KEYS:
        a = float(np.percentile(sc[k], p)); T[(k, p)] = max(THR[(k, p)], a) if relax_only else a
    return T
VARIANTS = {   # nama: (kalibrasi baseline di EXT, ambang)
    'A: train thr, train baseline': ('none', dict(THR)),
    'B: adapted thr, train baseline': ('none', thr_from(SC['train'], False)),
    'B+: relax-only thr, train baseline': ('none', thr_from(SC['train'], True)),
    'C: train thr, re-referenced baseline': ('camera+sensor', dict(THR)),
    'D: adapted thr, re-referenced baseline': ('camera+sensor', thr_from(SC['reref'], False)),
    'D+: relax-only thr, re-referenced baseline': ('camera+sensor', thr_from(SC['reref'], True))}
TT = pd.DataFrame({v: {f'{k} p{p}': T[(k, p)] for k, p in KEYS} for v, (_, T) in VARIANTS.items()}).T
TT.to_csv(os.path.join(R8_DIR, 'R8_thresholds.csv')); print(f"\nAmbang per varian:\n{TT.round(5)}")

# ---------- 2) evaluasi holdout ----------
def decide_with(P, key, thr):
    global THR
    old = THR; THR = thr
    try: return decide_v3f(P, key, SEL_D)
    finally: THR = old

HZ = np.array([HAZARD[c] for c in class_names])
def hazard_err(y, yp, esc):
    ok = ~esc; ht, hp = HZ[y], HZ[yp]
    return {'Flam→nonflam': int(((ht == 'flammable') & (hp == 'non-flammable') & ok).sum()),
            'Nonflam→flam': int(((ht == 'non-flammable') & (hp == 'flammable') & ok).sum())}

y0 = RAW['ext'][2]; rows = []; flags = []
for calib in ['none', 'camera+sensor']:
    i0, s0, bref, sref = EXT[calib]
    old = (bg, ZERO_PPM); bg = bref.reshape(FRAME_H, FRAME_W).astype(np.float32); ZERO_PPM = -sref
    try:
        for fname, f in FAULTS.items():
            h = lofo_key(fname); lk = f'LOFO {h}'; fm = {**FUSION}
            if h in LOFO_M: fm[lk] = (LOFO_M[h], 'r2')
            for s in LEVELS:
                img, sen = f(i0.copy(), s0.copy(), s, np.random.RandomState(SEED_TEST))
                P = predict_all(*apply_norm(nrm_p, img, sen), fm)
                for vname, (vc, T) in VARIANTS.items():
                    if vc != calib: continue
                    if s == 0 and fname == FAULT_ORDER[0]:
                        flags.append({'variant': vname, **{f'Flag rate {k} (%)': (P[k] > T[(k, p)]).mean() * 100 for k, p in KEYS}})
                    pol = {'DM v3 (IF paper)': decide_with(P, 'IF paper', T), 'DM v3 (IF+MD+FA)': decide_with(P, 'IF+MD+FA', T)}
                    if lk in P: pol['DM v3 (IF+MD+FA unseen)'] = decide_with(P, lk, T)
                    for nm, (yp, esc, alert) in pol.items():
                        rows.append({'variant': vname, 'fault': fname, 'severity': s, 'policy': nm,
                                     **pol_metrics(y0, yp, esc, alert), **hazard_err(y0, yp, esc),
                                     'Cost of decided frames (per frame)': np.where(esc, 0.0, CM_COST[y0, yp]).mean(),
                                     'Escalation fraction': esc.mean()})
            print(f"   holdout | baseline {calib:14s} | {fname:28s} selesai")
    finally:
        bg, ZERO_PPM = old
R8 = pd.DataFrame(rows); R8.to_csv(os.path.join(R8_DIR, 'R8_policy_all.csv'), index=False)
FL = pd.DataFrame(flags); FL.round(2).to_csv(os.path.join(R8_DIR, 'R8_healthy_flag_rates.csv'), index=False)
print(f"\nLaju flag detektor pada frame holdout sehat:\n{FL.round(2).to_string(index=False)}")

# kontrol: varian A dan C harus sama dengan R4d
if 'FIN' in globals():
    for vname, calib in [('A: train thr, train baseline', 'none'), ('C: train thr, re-referenced baseline', 'camera+sensor')]:
        a = FIN[(FIN.data == 'external') & (FIN.calibration == calib)].merge(R8[R8.variant == vname], on=['fault', 'severity', 'policy'], suffixes=('_d', '_8'))
        dmax = (a['Missed leaks_d'] - a['Missed leaks_8']).abs().max() if len(a) else np.nan
        print(f"Kontrol {vname[:1]} vs R4d ({len(a)} baris): selisih maksimum missed leaks = {dmax} -> {'OK' if dmax == 0 else 'periksa!'}")

# ---------- 3) ringkasan siap paper ----------
_trapz = getattr(np, 'trapezoid', None) or np.trapz
def area(g):
    g = g.sort_values('severity')
    return _trapz((g['Cost of decided frames (per frame)'] + C_ESC * g['Escalation fraction']).to_numpy(), g['severity'].to_numpy())
n = len(y0); summ = []
for (vname, pol), qq in R8.groupby(['variant', 'policy'], sort=False):
    top = qq[qq.severity == 1.0]; h0 = qq[(qq.severity == 0) & (qq.fault == FAULT_ORDER[0])]; cd = top[top.fault == 'Camera: dead']
    dr = top[top.fault == 'Sensor: drift']
    summ.append({'variant': vname, 'policy': pol,
                 'Healthy accuracy (%)': h0['Accuracy (escalated = wrong)'].iloc[0] * 100,
                 'Healthy coverage (%)': h0['Coverage'].iloc[0] * 100,
                 'Healthy alerts (%)': h0['Maintenance alerts'].iloc[0] / n * 100,
                 'Missed leaks s=1, camera dead': int(cd['Missed leaks'].iloc[0]) if len(cd) else np.nan,
                 'Missed leaks s=1, all faults (sum)': int(top['Missed leaks'].sum()),
                 'Escalations s=1, drift': int(dr['Escalations'].iloc[0]) if len(dr) else np.nan,
                 'Escalations s=1 (mean %)': top['Escalation fraction'].mean() * 100,
                 'Flam→nonflam s=1 (sum)': int(top['Flam→nonflam'].sum()),
                 'Mean cost area, C_esc=1': np.mean([area(g) for _, g in qq.groupby('fault')])})
S8 = pd.DataFrame(summ); S8.round(3).to_csv(os.path.join(R8_DIR, 'R8_summary_for_paper.csv'), index=False)
pd.set_option('display.width', 250)
print(f"\n{'='*130}\nR8. RINGKASAN HOLDOUT (ambang adaptif dari rekaman udara bersih)\n{'='*130}\n{S8.round(2).to_string(index=False)}")

# area biaya per gangguan untuk DM v3 (IF+MD+FA) — melihat gangguan mana yang dirugikan oleh ambang adaptif
AF = (R8[R8.policy == 'DM v3 (IF+MD+FA)'].groupby(['fault', 'variant']).apply(area).unstack().loc[FAULT_ORDER, list(VARIANTS)])
AF.loc['Mean (all faults)'] = AF.mean(); AF.round(4).to_csv(os.path.join(R8_DIR, 'R8_cost_area_by_fault.csv'))
print(f"\nLuas biaya per gangguan, DM v3 (IF+MD+FA):\n{AF.round(3)}")

# ---------- 4) gambar (teks bahasa Inggris) ----------
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 9})
d = S8[S8.policy == 'DM v3 (IF+MD+FA)'].set_index('variant').loc[list(VARIANTS)]
lab = [v.split(':')[0] for v in d.index]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, (col, t) in zip(axes, [('Healthy alerts (%)', 'Maintenance alerts, healthy (%)'),
                               ('Healthy coverage (%)', 'Coverage, healthy (%)'),
                               ('Mean cost area, C_esc=1', 'Mean cost area (nine faults)')]):
    ax.bar(lab, d[col], color=['#7f7f7f', '#1f77b4', '#aec7e8', '#ff7f0e', '#2ca02c', '#98df8a'])
    for i, v in enumerate(d[col]): ax.text(i, v, f'{v:.2f}', ha='center', va='bottom', fontsize=7)
    ax.set_title(t, fontsize=9); ax.grid(axis='y', alpha=0.3)
fig.suptitle('Holdout set, DM v3 (IF+MD+FA): training vs. adapted detector thresholds (A–D+, see R8_thresholds.csv)', fontsize=9)
plt.tight_layout(); p = os.path.join(R8_DIR, 'R8_adaptive_thresholds.png'); fig.savefig(p, dpi=300, bbox_inches='tight'); plt.show()
print(f"⏱ R8: {(time.time() - t0) / 60:.1f} menit | gambar -> {p}")
print("✅ SEL R8 selesai. Kirim R8_summary_for_paper.csv, R8_thresholds.csv, R8_healthy_flag_rates.csv, "
      "R8_cost_area_by_fault.csv, dan R8_adaptive_thresholds.png.")
