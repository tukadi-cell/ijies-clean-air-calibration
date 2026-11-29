# ============================================================
# SEL R11 — METRIK PER REKAMAN, INTERVAL KEPERCAYAAN BOOTSTRAP TINGKAT REKAMAN, DAN BEBAN OPERATOR
# Menjawab ulasan supervisor isu 2 dan 4:
#  (a) frame berurutan tidak independen -> metrik per rekaman/kejadian + CI 95% dari bootstrap REKAMAN (bukan frame);
#  (b) beban operator dalam satuan operasional: episode eskalasi / peringatan perawatan / alarm palsu gas per rekaman
#      dan per menit, lama episode, dengan aturan penggabungan: frame bertanda yang berjarak <= MERGE_GAP_S digabung.
# Konfigurasi: internal A dan S; holdout A, S, S+B, S+D (model IF+MD+FA seed 42), serta model 'unseen' (LOFO) untuk A dan S+B.
# Tingkat keparahan yang dianalisis: s = 0 (sehat) dan s = 1 (semua frame terganggu).
# Definisi kejadian (per rekaman gas):
#   terdeteksi  = ada >= MIN_RUN frame berurutan dengan keputusan gas ATAU eskalasi (operator diberi perhatian);
#   terlewat    = tidak pernah terdeteksi selama rekaman;
#   salah kategori bahaya (rekaman) = mayoritas frame yang diputuskan (tanpa eskalasi) jatuh pada kategori bahaya yang salah
#                                      dengan arah mudah terbakar -> tidak mudah terbakar.
# Tidak ada model yang dilatih ulang.  Syarat: jalankan SETELAH SEL R78 (kernel yang sama; R9/R10 boleh sudah jalan).
# Keluaran -> OUT_DIR\riset_lanjutan_R11 (CSV)
# ============================================================
import os, re, time, numpy as np, pandas as pd
from datetime import datetime

need = ['smooth_P', 'decide_c', 'T_VAL', 'T_BG', 'W_FINAL', 'THR', 'SEL_D', 'predict_all', 'apply_norm', 'nrm_p', 'FAULTS',
        'FAULT_ORDER', 'RAW', 'SEED_TEST', 'LOFO_M', 'lofo_key', 'FUSION', 'HAZARD', 'class_names', 'EXT', 'background_ref',
        'sensor_bg', 'split_dfs', 'ext_df', 'GROUPS', 'FRAME_H', 'FRAME_W', 'OUT_DIR']
miss = [k for k in need if k not in globals()]
assert not miss, f"Jalankan dulu SEL R78 (dan prasyaratnya) di kernel ini. Belum ada: {miss}"
R11_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R11'); os.makedirs(R11_DIR, exist_ok=True)
MERGE_GAP_S, MIN_RUN, N_BOOT, SEVS = 2.0, 3, 1000, [0.0, 1.0]
rng_boot = np.random.RandomState(2026)
t0 = time.time()

# ---------- waktu (detik) dan rekaman per frame ----------
def frame_seconds(df):
    if 'image_timestamp' in df.columns:
        t = pd.to_datetime(df['image_timestamp'], errors='coerce')
        if t.notna().mean() > 0.9: return (t - pd.Timestamp('2000-01-01')).dt.total_seconds().to_numpy()
    col = 'npy_path' if 'npy_path' in df.columns else 'npy_file'
    def ft(p):
        m = re.search(r'_(\d{8})_(\d{6})_(\d+)\.npy$', os.path.basename(str(p)))
        return (datetime.strptime(m.group(1) + m.group(2) + m.group(3).ljust(6, '0')[:6], '%Y%m%d%H%M%S%f') - datetime(2000, 1, 1)).total_seconds() if m else np.nan
    return np.array([ft(p) for p in df[col]])
G_EXT = (globals().get('GROUPS_REC') or GROUPS)['external']
TIME = {'internal': (frame_seconds(split_dfs['test'].reset_index(drop=True)), np.asarray(GROUPS['internal'])),
        'external': (frame_seconds(ext_df.reset_index(drop=True)), np.asarray(G_EXT))}
for k, (t, g) in TIME.items():
    n = len(RAW['test'][2] if k == 'internal' else RAW['ext'][2])
    assert len(t) == n == len(g), f"{k}: jumlah waktu/rekaman ({len(t)}/{len(g)}) ≠ jumlah frame ({n})"
    assert np.isfinite(t).all(), f"{k}: ada waktu frame yang tidak terbaca"
    print(f"{k:8s}: {len(np.unique(g))} rekaman, {n} frame, interval median {np.median(np.diff(np.sort(t))):.2f} s")

HZ = np.array([HAZARD[c] for c in class_names]); GAS = HZ != 'none'

def episodes(flag, t):
    """Jumlah episode dan total durasi (s): frame bertanda berurutan dengan jeda <= MERGE_GAP_S digabung."""
    idx = np.where(flag)[0]
    if len(idx) == 0: return 0, 0.0, []
    tt = t[idx]; br = np.where(np.diff(tt) > MERGE_GAP_S)[0]
    starts = np.r_[0, br + 1]; ends = np.r_[br, len(tt) - 1]
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.5
    dur = [tt[e] - tt[s] + dt for s, e in zip(starts, ends)]
    return len(dur), float(np.sum(dur)), dur

def longest_run(flag):
    best = cur = 0
    for f in flag:
        cur = cur + 1 if f else 0; best = max(best, cur)
    return best

def per_recording(y, yp, esc, alert, t, g):
    rows = []
    for r in np.unique(g):
        i = np.where(g == r)[0]; i = i[np.argsort(t[i], kind='stable')]
        yt, pp, ee, aa, tt = y[i], yp[i], esc[i], alert[i], t[i]
        dur_min = (tt[-1] - tt[0] + np.median(np.diff(tt))) / 60 if len(tt) > 1 else 0.5 / 60
        gas_rec = bool(GAS[yt[0]]); dec = ~ee
        alarm = GAS[pp] & dec                                    # keputusan gas (tanpa eskalasi)
        ne, de, _ = episodes(ee, tt); na, da, _ = episodes(aa, tt); nf, df_, _ = episodes(alarm & (not gas_rec), tt)
        hz_dec = HZ[pp[dec]]
        maj = pd.Series(hz_dec).mode().iloc[0] if dec.any() else 'escalated'
        rows.append({'recording': r, 'class': class_names[yt[0]], 'gas recording': gas_rec, 'frames': len(i), 'minutes': dur_min,
                     'missed leak frames': int((GAS[yt] & ~GAS[pp] & dec).sum()),
                     'detected (event)': bool(longest_run(alarm | ee) >= MIN_RUN) if gas_rec else np.nan,
                     'first alarm or escalation (s)': (float(tt[np.argmax(alarm | ee)] - tt[0]) if (alarm | ee).any() else np.nan) if gas_rec else np.nan,
                     'flam→nonflam (majority)': bool(HZ[yt[0]] == 'flammable' and maj == 'non-flammable') if gas_rec else False,
                     'escalation episodes': ne, 'escalation time (s)': de,
                     'alert episodes': na, 'alert time (s)': da,
                     'gas false-alarm episodes': nf, 'gas false-alarm time (s)': df_})
    return pd.DataFrame(rows)

# ---------- keputusan per frame ----------
CFG = {'internal': [('A', 1, T_VAL[1]), ('S', W_FINAL, T_VAL[W_FINAL])],
       'external': [('A', 1, dict(THR)), ('S', W_FINAL, T_VAL[W_FINAL]), ('S+B', W_FINAL, T_BG[('train', W_FINAL)])]}
CFG_CS = [('S+D', W_FINAL, T_BG[('reref', W_FINAL)])]            # dengan baseline re-referenced
rec_rows = []
def run(dname, img0, sen0, y0, bref, sref, cfgs):
    global bg, ZERO_PPM
    t, g = TIME[dname]; old = (bg, ZERO_PPM); bg = bref.reshape(FRAME_H, FRAME_W).astype(np.float32); ZERO_PPM = -sref
    try:
        for fname, f in FAULTS.items():
            h = lofo_key(fname); lk = f'LOFO {h}'; fm = {**FUSION}
            if h in LOFO_M: fm[lk] = (LOFO_M[h], 'r2')
            for s in SEVS:
                if s == 0 and fname != FAULT_ORDER[0]: continue
                img, sen = f(img0.copy(), sen0.copy(), s, np.random.RandomState(SEED_TEST))
                P0 = predict_all(*apply_norm(nrm_p, img, sen), fm)
                for cname, W, thr in cfgs:
                    P = smooth_P(P0, t, g, W)
                    for key, model in [('IF+MD+FA', 'seen')] + ([(lk, 'unseen')] if lk in P and cname in ('A', 'S+B', 'S') else []):
                        yp, esc, al = decide_c(P, key, SEL_D, thr)
                        R = per_recording(y0, yp, esc, al, t, g)
                        R.insert(0, 'model', model); R.insert(0, 'config', cname); R.insert(0, 'severity', s)
                        R.insert(0, 'fault', 'healthy' if s == 0 else fname); R.insert(0, 'data', 'holdout' if dname == 'external' else dname)
                        rec_rows.append(R)
            print(f"   {dname:8s} | {fname:28s} selesai ({(time.time() - t0) / 60:.1f} menit)")
    finally:
        bg, ZERO_PPM = old
run('internal', *RAW['test'], background_ref, sensor_bg, CFG['internal'])
i0, s0, bref, sref = EXT['none']; run('external', i0, s0, RAW['ext'][2], bref, sref, CFG['external'])
i0, s0, bref, sref = EXT['camera+sensor']; run('external', i0, s0, RAW['ext'][2], bref, sref, CFG_CS)
REC = pd.concat(rec_rows, ignore_index=True); REC.to_csv(os.path.join(R11_DIR, 'R11_per_recording.csv'), index=False)

# ---------- ringkasan + bootstrap tingkat rekaman ----------
def stats(D):
    gas = D[D['gas recording']]; healthy_minutes = D['minutes'].sum()
    return {'gas recordings': len(gas), 'missed leak events': int((~gas['detected (event)'].astype(bool)).sum()) if len(gas) else 0,
            'missed leak frames': int(D['missed leak frames'].sum()),
            'flam→nonflam recordings (majority)': int(D['flam→nonflam (majority)'].sum()),
            'escalation episodes / min': D['escalation episodes'].sum() / healthy_minutes,
            'alert episodes / min': D['alert episodes'].sum() / healthy_minutes,
            'gas false-alarm episodes / min': D['gas false-alarm episodes'].sum() / healthy_minutes,
            'escalation time (%)': D['escalation time (s)'].sum() / (healthy_minutes * 60) * 100,
            'alert time (%)': D['alert time (s)'].sum() / (healthy_minutes * 60) * 100,
            'mean escalation episode (s)': D['escalation time (s)'].sum() / max(D['escalation episodes'].sum(), 1),
            'median first alarm/escalation (s)': gas['first alarm or escalation (s)'].median() if len(gas) else np.nan}
out = []
for key, D in REC.groupby(['data', 'fault', 'config', 'model'], sort=False):
    D = D.reset_index(drop=True); base = stats(D); recs = D['recording'].unique(); n = len(D)
    boot = [stats(D.iloc[rng_boot.randint(0, n, n)]) for _ in range(N_BOOT)]   # satu baris = satu rekaman
    B = pd.DataFrame(boot); row = dict(zip(['data', 'fault', 'config', 'model'], key)); row['recordings'] = len(recs)
    for k, v in base.items():
        row[k] = v
        if k in B and k not in ('gas recordings',):
            lo, hi = np.nanpercentile(B[k].astype(float), [2.5, 97.5]); row[k + ' CI95'] = f"[{lo:.3g}, {hi:.3g}]"
    out.append(row)
SUM = pd.DataFrame(out); SUM.to_csv(os.path.join(R11_DIR, 'R11_summary_ci.csv'), index=False)

# tabel ringkas untuk naskah: sehat (beban operator) dan s = 1 kamera mati / semua gangguan (keselamatan per kejadian)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
H = SUM[(SUM.fault == 'healthy') & (SUM.model == 'seen')][['data', 'config', 'recordings', 'escalation episodes / min', 'escalation episodes / min CI95',
     'alert episodes / min', 'alert episodes / min CI95', 'gas false-alarm episodes / min', 'gas false-alarm episodes / min CI95',
     'escalation time (%)', 'alert time (%)', 'mean escalation episode (s)']]
H.round(3).to_csv(os.path.join(R11_DIR, 'R11_operator_burden_healthy.csv'), index=False)
S1 = REC[REC.severity == 1.0].groupby(['data', 'config', 'model'], sort=False).apply(
    lambda D: pd.Series({'gas recordings × faults': int(D['gas recording'].sum()),
                         'missed leak events': int((D['gas recording'] & ~D['detected (event)'].fillna(True).astype(bool)).sum()),
                         'missed leak events, camera dead': int((D['gas recording'] & (D.fault == 'Camera: dead') & ~D['detected (event)'].fillna(True).astype(bool)).sum()),
                         'flam→nonflam recordings (majority)': int(D['flam→nonflam (majority)'].sum())})).reset_index()
S1.to_csv(os.path.join(R11_DIR, 'R11_events_max_severity.csv'), index=False)
print(f"\n{'='*130}\nR11. BEBAN OPERATOR PADA DATA SEHAT (episode per menit, CI95 bootstrap rekaman)\n{'='*130}\n{H.round(3).to_string(index=False)}")
print(f"\n{'='*130}\nR11. KEJADIAN PADA s = 1 (jumlah atas 9 gangguan; terdeteksi = >= {MIN_RUN} frame berurutan alarm/eskalasi)\n{'='*130}\n{S1.to_string(index=False)}")
print(f"\n⏱ R11: {(time.time() - t0) / 60:.1f} menit")
print("✅ SEL R11 selesai. File: R11_operator_burden_healthy.csv, R11_events_max_severity.csv, R11_summary_ci.csv, R11_per_recording.csv.")
