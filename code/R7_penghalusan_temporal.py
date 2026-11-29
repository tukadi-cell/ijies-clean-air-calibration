# ============================================================
# SEL R7 — PENGHALUSAN TEMPORAL INDIKATOR & KEPUTUSAN (riset lanjutan IREA)
# Pertanyaan: apakah merata-ratakan probabilitas model dan skor detektor secara KAUSAL (hanya frame lampau,
#   dalam satu rekaman) menurunkan eskalasi, peringatan perawatan, dan alarm palsu pada kondisi sehat,
#   tanpa menambah kebocoran terlewat — dan berapa tambahan waktu deteksinya?
# Cara: P = predict_all(...) dihitung sekali per gangguan × tingkat; lalu setiap kunci P (probabilitas CO/SO/fusi
#   dan skor cam/sen/cons) dirata-ratakan dengan jendela bergerak W frame per rekaman (urut waktu).
#   Ambang detektor dihitung ULANG dari skor validasi sehat yang dihaluskan dengan W yang sama (persentil tetap:
#   kamera p95, sensor & konsistensi = titik kerja R4d). Aturan keputusan = decide_v3f (R4d), tidak diubah.
# Catatan: gangguan "fraksi s frame" (kanal mati, kamera mati, oklusi) mengenai frame acak, bukan blok berurutan,
#   sehingga untuk 0 < s < 1 penghalusan bisa terlihat terlalu menguntungkan. Untuk naskah, pakai hasil s = 0 (sehat)
#   dan s = 1 (seluruh frame terganggu), yang tidak terpengaruh masalah ini.
# Tidak ada model yang dilatih ulang.
# Syarat: jalankan SETELAH SEL R4d (SEL 1, R2, R4, R4b, R4c, R4d sudah dijalankan di kernel yang sama).
# Keluaran -> OUT_DIR\riset_lanjutan_R7 (CSV + PNG)
# ============================================================
import os, re, time, numpy as np, pandas as pd, matplotlib.pyplot as plt
from datetime import datetime

need = ['decide_v3f', 'SEL_D', 'THR', 'CAM_PCT', 'COMBOS_C', 'predict_all', 'apply_norm', 'nrm_p', 'FAULTS', 'FAULT_ORDER',
        'LEVELS', 'RAW', 'SEED_TEST', 'LOFO_M', 'lofo_key', 'FUSION', 'pol_metrics', 'CM_COST', 'HAZARD', 'class_names',
        'background_ref', 'sensor_bg', 'EXT', 'FRAME_H', 'FRAME_W', 'split_dfs', 'ext_df', 'GROUPS', 'p_gas', 'OUT_DIR']
miss = [k for k in need if k not in globals()]
assert not miss, f"Jalankan dulu SEL 1, R2, R4, R4b, R4c, dan R4d di kernel ini. Belum ada: {miss}"

# ---------- KONFIGURASI R7 ----------
W_LIST = [1, 3, 5, 10]                 # panjang jendela (frame); W = 1 = tanpa penghalusan (sama dengan R4d)
C_ESC = 1.0                            # biaya satu frame yang dieskalasi (sama dengan naskah)
R7_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R7'); os.makedirs(R7_DIR, exist_ok=True)
t0 = time.time()

# ---------- urutan waktu dan rekaman per frame ----------
def frame_time(df):
    """Detik sejak epoch per frame: kolom image_timestamp bila ada, jika tidak dari nama file .npy."""
    if 'image_timestamp' in df.columns:
        t = pd.to_datetime(df['image_timestamp'], errors='coerce')
        if t.notna().mean() > 0.9: return (t - pd.Timestamp('2000-01-01')).dt.total_seconds().to_numpy()   # detik, tidak bergantung resolusi datetime
    col = 'npy_path' if 'npy_path' in df.columns else ('npy_file' if 'npy_file' in df.columns else None)
    if col is not None:
        def ft(p):
            m = re.search(r'_(\d{8})_(\d{6})_(\d+)\.npy$', os.path.basename(str(p)))
            return datetime.strptime(m.group(1) + m.group(2) + m.group(3).ljust(6, '0')[:6], '%Y%m%d%H%M%S%f').timestamp() if m else np.nan
        t = np.array([ft(p) for p in df[col]])
        if np.isfinite(t).mean() > 0.9: return t
    print('  ! waktu frame tidak ditemukan -> urutan baris dipakai sebagai urutan waktu')
    return np.arange(len(df), dtype=float)

def order_and_groups(df, groups, n, name):
    if len(df) != n:
        print(f'  ! {name}: jumlah baris df ({len(df)}) ≠ jumlah frame array ({n}) -> urutan baris array dipakai')
        return np.arange(n, dtype=float), np.asarray(groups)
    return frame_time(df.reset_index(drop=True)), np.asarray(groups)

G_EXT = (globals().get('GROUPS_REC') or GROUPS)['external']           # rekaman fisik (R4d) bila ada
ORD = {'internal': order_and_groups(split_dfs['test'], GROUPS['internal'], len(RAW['test'][2]), 'internal'),
       'external': order_and_groups(ext_df, G_EXT, len(RAW['ext'][2]), 'holdout'),
       'val': order_and_groups(split_dfs['val'], split_dfs['val']['session_id'].astype(str).to_numpy(), len(RAW['val'][2]), 'val')}
dt = np.diff(np.sort(ORD['external'][0])); FPS = 1.0 / np.median(dt[(dt > 0) & (dt < 5)])
print(f"Laju frame (holdout) ≈ {FPS:.2f} frame/s -> W = {', '.join(f'{w} ({w / FPS:.1f} s)' for w in W_LIST)}")

def causal_mean(X, order, groups, W):
    """Rata-rata bergerak kausal (frame sekarang + W-1 frame sebelumnya) dalam setiap rekaman."""
    X = np.asarray(X, dtype=float)
    if W <= 1: return X
    flat = X.reshape(len(X), -1); out = np.empty_like(flat)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]; idx = idx[np.argsort(order[idx], kind='stable')]
        out[idx] = pd.DataFrame(flat[idx]).rolling(W, min_periods=1).mean().to_numpy()
    return out.reshape(X.shape)

def smooth_P(P, order, groups, W):
    return {k: causal_mean(v, order, groups, W) for k, v in P.items()}

# ---------- ambang dari skor validasi sehat yang dihaluskan ----------
P_val = predict_all(*apply_norm(nrm_p, RAW['val'][0], RAW['val'][1]), FUSION)
SEN_P, CONS_P = SEL_D['sen'], SEL_D['cons']
THR_W = {}
for W in W_LIST:
    Ps = smooth_P({k: P_val[k] for k in ('cam', 'sen', 'cons')}, *ORD['val'], W)
    T = dict(THR)
    T[('cam', CAM_PCT)] = float(np.percentile(Ps['cam'], CAM_PCT))
    T[('sen', SEN_P)] = float(np.percentile(Ps['sen'], SEN_P))
    T[('cons', CONS_P)] = float(np.percentile(Ps['cons'], CONS_P))
    THR_W[W] = T
pd.DataFrame({W: {f'{k[0]} p{k[1]}': THR_W[W][k] for k in [('cam', CAM_PCT), ('sen', SEN_P), ('cons', CONS_P)]} for W in W_LIST}
             ).T.rename_axis('W').to_csv(os.path.join(R7_DIR, 'R7_thresholds_by_window.csv'))
print(f"Ambang per W (persentil kamera p{CAM_PCT}, sensor p{SEN_P}, konsistensi p{CONS_P}) disimpan.")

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

GAS_CLS = np.array([HAZARD[c] != 'none' for c in class_names])
def detection_delay(y, yp, esc, order, groups):
    """Rata-rata waktu (s) dari frame pertama rekaman gas sampai keputusan gas pertama (tanpa eskalasi)."""
    d = []
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if not GAS_CLS[y[idx[0]]]: continue
        idx = idx[np.argsort(order[idx], kind='stable')]
        hit = np.where(GAS_CLS[yp[idx]] & ~esc[idx])[0]
        d.append((order[idx[hit[0]]] - order[idx[0]]) if len(hit) else np.nan)
    d = np.array(d, float); return np.nanmean(d) if np.isfinite(d).any() else np.nan, int(np.isnan(d).sum())

# ---------- evaluasi ----------
def run_r7(img0, sen0, y0, bg_ref, s_bg, dname, order, groups):
    global bg, ZERO_PPM
    old = (bg, ZERO_PPM); bg = bg_ref.reshape(FRAME_H, FRAME_W).astype(np.float32); ZERO_PPM = -s_bg; out = []
    try:
        for fname, f in FAULTS.items():
            h = lofo_key(fname); lk = f'LOFO {h}'; fm = {**FUSION}
            if h in LOFO_M: fm[lk] = (LOFO_M[h], 'r2')
            for s in LEVELS:
                img, sen = f(img0.copy(), sen0.copy(), s, np.random.RandomState(SEED_TEST))
                P0 = predict_all(*apply_norm(nrm_p, img, sen), fm)
                for W in W_LIST:
                    P = smooth_P(P0, order, groups, W); thr = THR_W[W]
                    pol = {'IF+MD+FA': (P['IF+MD+FA'].argmax(1), None),
                           'DM v3 (IF paper)': decide_with(P, 'IF paper', thr),
                           'DM v3 (IF+MD+FA)': decide_with(P, 'IF+MD+FA', thr)}
                    if lk in P:
                        pol['IF+MD+FA unseen'] = (P[lk].argmax(1), None)
                        pol['DM v3 (IF+MD+FA unseen)'] = decide_with(P, lk, thr)
                    for nm, v in pol.items():
                        if v[1] is None: yp, esc = v[0], np.zeros(len(y0), bool); alert = esc.copy()
                        else: yp, esc, alert = v
                        r = {'data': dname, 'W': W, 'fault': fname, 'severity': s, 'policy': nm,
                             **pol_metrics(y0, yp, esc, alert), **hazard_err(y0, yp, esc),
                             'Cost of decided frames (per frame)': np.where(esc, 0.0, CM_COST[y0, yp]).mean(),
                             'Escalation fraction': esc.mean()}
                        if s == 0:
                            r['Detection delay (s)'], r['Gas recordings never detected'] = detection_delay(y0, yp, esc, order, groups)
                        out.append(r)
            print(f"   {dname:8s} | {fname:28s} selesai")
    finally:
        bg, ZERO_PPM = old
    return out

rows = run_r7(*RAW['test'], background_ref, sensor_bg, 'internal', *ORD['internal'])
i0, s0, bref, sref = EXT['none']; rows += run_r7(i0, s0, RAW['ext'][2], bref, sref, 'external', *ORD['external'])
R7 = pd.DataFrame(rows); R7.to_csv(os.path.join(R7_DIR, 'R7_policy_all.csv'), index=False)

# kontrol: W = 1 harus sama dengan R4d (tanpa kalibrasi)
if 'FIN' in globals():
    chk = FIN[FIN.calibration == 'none'].merge(R7[R7.W == 1], on=['data', 'fault', 'severity', 'policy'], suffixes=('_d', '_7'))
    dmax = (chk['Missed leaks_d'] - chk['Missed leaks_7']).abs().max() if len(chk) else np.nan
    print(f"\nKontrol W = 1 vs R4d ({len(chk)} baris): selisih maksimum missed leaks = {dmax} -> {'OK' if dmax == 0 else 'periksa!'}")

# ---------- ringkasan siap paper ----------
_trapz = getattr(np, 'trapezoid', None) or np.trapz
def area(g):
    g = g.sort_values('severity')
    return _trapz((g['Cost of decided frames (per frame)'] + C_ESC * g['Escalation fraction']).to_numpy(), g['severity'].to_numpy())
ORDER = ['IF+MD+FA', 'DM v3 (IF paper)', 'DM v3 (IF+MD+FA)', 'IF+MD+FA unseen', 'DM v3 (IF+MD+FA unseen)']
summ = []
for (dname, W), q in R7.groupby(['data', 'W']):
    n = len(RAW['test'][2]) if dname == 'internal' else len(RAW['ext'][2])
    for pol in [p for p in ORDER if p in q.policy.unique()]:
        qq = q[q.policy == pol]; top = qq[qq.severity == 1.0]; h0 = qq[(qq.severity == 0) & (qq.fault == FAULT_ORDER[0])]
        cd = top[top.fault == 'Camera: dead']
        summ.append({'data': 'holdout' if dname == 'external' else dname, 'W (frames)': W, 'W (s)': round(W / FPS, 1), 'policy': pol,
                     'Healthy accuracy (%)': h0['Accuracy (escalated = wrong)'].iloc[0] * 100,
                     'Healthy coverage (%)': h0['Coverage'].iloc[0] * 100,
                     'Healthy alerts (%)': h0['Maintenance alerts'].iloc[0] / n * 100,
                     'Healthy false alarms': int(h0['False alarms'].iloc[0]),
                     'Detection delay (s)': h0['Detection delay (s)'].iloc[0],
                     'Gas recordings never detected': h0['Gas recordings never detected'].iloc[0],
                     'Missed leaks s=1, camera dead': int(cd['Missed leaks'].iloc[0]) if len(cd) else np.nan,
                     'Missed leaks s=1, all faults (sum)': int(top['Missed leaks'].sum()),
                     'Escalations s=1 (mean %)': top['Escalation fraction'].mean() * 100,
                     'Flam→nonflam s=1 (sum)': int(top['Flam→nonflam'].sum()),
                     'Mean cost area, C_esc=1': np.mean([area(g) for _, g in qq.groupby('fault')])})
S7 = pd.DataFrame(summ); S7.round(3).to_csv(os.path.join(R7_DIR, 'R7_summary_for_paper.csv'), index=False)
pd.set_option('display.width', 250)
print(f"\n{'='*130}\nR7. RINGKASAN (DM v3 & model robust, per panjang jendela W)\n{'='*130}\n{S7.round(2).to_string(index=False)}")

# ---------- gambar (teks bahasa Inggris) ----------
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 9})
mets = [('Healthy alerts (%)', 'Maintenance alerts, healthy (%)'), ('Escalations s=1 (mean %)', 'Escalations at s = 1 (%)'),
        ('Mean cost area, C_esc=1', 'Mean cost area'), ('Detection delay (s)', 'Detection delay, healthy (s)')]
sty = {'DM v3 (IF+MD+FA)': ('#2ca02c', '^', '-'), 'DM v3 (IF+MD+FA unseen)': ('#98df8a', 'v', ':'), 'IF+MD+FA': ('#d62728', 'D', '-')}
fig, axes = plt.subplots(2, len(mets), figsize=(13, 5.6), sharex=True)
for r, dname in enumerate(['internal', 'holdout']):
    for c, (col, lab) in enumerate(mets):
        ax = axes[r, c]
        for pol, (colr, mk, ls) in sty.items():
            d = S7[(S7.data == dname) & (S7.policy == pol)].sort_values('W (s)')
            if len(d) and d[col].notna().any(): ax.plot(d['W (s)'], d[col], marker=mk, color=colr, ls=ls, label=pol)
        ax.set_title(f'{dname}: {lab}', fontsize=9); ax.grid(alpha=0.3)
        if r == 1: ax.set_xlabel('Smoothing window (s)')
axes[0, 0].legend(fontsize=7)
plt.tight_layout(); p = os.path.join(R7_DIR, 'R7_temporal_smoothing.png'); fig.savefig(p, dpi=300, bbox_inches='tight'); plt.show()
print(f"⏱ R7: {(time.time() - t0) / 60:.1f} menit | gambar -> {p}")
print("✅ SEL R7 selesai. Kirim R7_summary_for_paper.csv, R7_thresholds_by_window.csv, dan R7_temporal_smoothing.png.")
