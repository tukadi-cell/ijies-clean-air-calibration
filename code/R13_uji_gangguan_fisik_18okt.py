# ============================================================
# SEL R13 — UJI INDEPENDEN: GANGGUAN FISIK NYATA, SESI 18 OKTOBER 2026 (2026-10-18_S1)
# Sesi ini direkam SESUDAH model, ambang, dan aturan keputusan selesai (17 Okt 2026, R4d 20:29 WIB)
# dan tidak dipakai dalam pengembangan. Pipeline beku dipakai apa adanya: tidak ada pelatihan ulang,
# tidak ada pemilihan ulang titik kerja (SEL_D), persentil sama dengan naskah.
# Konfigurasi (sama dengan R78):
#   A   = W 1, ambang latih, baseline latih
#   S+B = W 5, ambang dari rekaman udara bersih sesi ini (dihaluskan), baseline latih   <- konfigurasi utama naskah
#   S+D = W 5, ambang udara bersih sesi ini, baseline kamera & sensor dirujuk ulang ke rekaman udara bersih sesi ini
# Rekaman udara bersih sesi = subfolder 'background' (13:51-13:55 WIB, 240 s, sebelum rekaman gas pertama 14:07).
# Kode gangguan dari fault_log.csv: SEHAT, C1, C2, C4, N1 (lihat CODE_DESC).
# Syarat: jalankan SETELAH SEL R78 di kernel yang sama.
# Keluaran -> OUT_DIR\riset_lanjutan_R13 (CSV)
# ============================================================
import os, re, glob, numpy as np, pandas as pd
from datetime import datetime, timedelta

need = ['predict_all', 'apply_norm', 'nrm_p', 'FUSION', 'raw_arrays_cal', 'thr_from_scores', 'smooth_P', 'decide_c', 'pol_metrics',
        'hz_err', 'THR', 'SEL_D', 'CAM_PCT', 'W_FINAL', 'background_ref', 'sensor_bg', 'SENSOR_COLS', 'FRAME_H', 'FRAME_W', 'encoder',
        'class_names', 'HAZARD', 'p_gas', 'OUT_DIR', 'MAX_AGE_SEC']
miss = [k for k in need if k not in globals()]
assert not miss, f"Jalankan dulu SEL R78 (dan prasyaratnya) di kernel ini. Belum ada: {miss}"
SES_DIR = globals().get('SES_DIR', r'C:\1. Tukadi_ITS\3. FUSI DATA\1. Data_R6_GangguanFisik\2026-10-18_S1')
R13_DIR = os.path.join(OUT_DIR, globals().get('R13_SUB', 'riset_lanjutan_R13')); os.makedirs(R13_DIR, exist_ok=True)
CODE_DESC = {'SEHAT': 'healthy', 'C1': 'lens half covered (cardboard, left half)', 'C2': 'lens fully covered',
             'C4': 'thin plastic film on the lens', 'N1': 'fan blowing on sensor board',
             'C3': 'camera USB unplugged', 'S2': 'MQ-2 cable unplugged', 'S3': 'sensor module power removed'}

def npy_time(p):
    m = re.search(r'_(\d{8})_(\d{6})_(\d+)\.npy$', os.path.basename(p))
    return datetime.strptime(m.group(1) + m.group(2) + m.group(3).ljust(6, '0')[:6], '%Y%m%d%H%M%S%f') if m else None

# ---------- 1) rekaman dari fault_log.csv ----------
fl = pd.read_csv(os.path.join(SES_DIR, 'fault_log.csv')); fl['ts'] = pd.to_datetime(fl['timestamp'])
REC = (fl[fl.event.isin(['R', 'E'])].pivot_table(index=['no_urut', 'kelas', 'kode_gangguan'], columns='event', values='ts', aggfunc='first')
       .reset_index().rename(columns={'R': 'start', 'E': 'end'}))
REC = REC[REC.kelas != 'background'].sort_values('start').reset_index(drop=True)

# ---------- 2) frame per rekaman (format sama dengan holdout: fused_dataset.csv, umur bacaan <= MAX_AGE_SEC) ----------
dfs = []
for lab in sorted(REC.kelas.unique()):
    d = os.path.join(SES_DIR, lab); df = pd.read_csv(os.path.join(d, 'fused_dataset.csv'))
    df['label'] = lab; df['npy_path'] = df['npy_file'].apply(lambda f: os.path.join(d, 'images', f))
    df['ts'] = pd.to_datetime(df['image_timestamp'])
    for c in SENSOR_COLS + ['reading_age_sec']: df[c] = pd.to_numeric(df[c], errors='coerce')
    n0 = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=SENSOR_COLS + ['reading_age_sec'])
    df = df[(df['reading_age_sec'] <= MAX_AGE_SEC) & df['npy_path'].apply(os.path.exists)]
    print(f"  {lab}: {n0} baris -> {len(df)} frame lolos filter")
    dfs.append(df)
S = pd.concat(dfs, ignore_index=True)
S['rec'] = -1
for _, r in REC.iterrows():
    m = (S.label == r.kelas) & (S.ts >= r.start - timedelta(seconds=1)) & (S.ts <= r.end + timedelta(seconds=1))
    S.loc[m, 'rec'] = r.no_urut
unassigned = int((S.rec < 0).sum())
S = S[S.rec >= 0].sort_values('ts').reset_index(drop=True)
S = S.merge(REC[['no_urut', 'kode_gangguan']], left_on='rec', right_on='no_urut', how='left')
y = encoder.transform(S['label']); order = (S.ts - S.ts.min()).dt.total_seconds().to_numpy(); groups = S.rec.to_numpy()
print(f"Sesi 18 Okt: {len(S)} frame dalam {S.rec.nunique()} rekaman (frame di luar jendela rekaman: {unassigned})")

# ---------- 3) rekaman udara bersih sesi (kalibrasi) ----------
bdir = os.path.join(SES_DIR, 'background'); bfiles = sorted(glob.glob(os.path.join(bdir, 'images', '*.npy')))
bgS = pd.DataFrame({'npy_path': bfiles, 'ts': [npy_time(p) for p in bfiles]}).dropna().sort_values('ts')
lg = pd.read_csv(os.path.join(bdir, 'gas_raw_log.csv')); lg['ts'] = pd.to_datetime(lg['timestamp'], errors='coerce')
for c in SENSOR_COLS: lg[c] = pd.to_numeric(lg[c], errors='coerce')
lg = lg.dropna(subset=['ts'] + SENSOR_COLS).sort_values('ts')
bgS = pd.merge_asof(bgS, lg[['ts'] + SENSOR_COLS], on='ts', direction='nearest', tolerance=pd.Timedelta(seconds=2)).dropna(subset=SENSOR_COLS)
assert bgS.ts.max() < S.ts.min(), "Rekaman udara bersih harus selesai sebelum rekaman gas pertama."
bref_S = np.stack([np.load(p).reshape(FRAME_H, FRAME_W) for p in bgS.npy_path]).astype(np.float32).mean(0)
sref_S = bgS[SENSOR_COLS].mean().to_numpy(np.float32)
print(f"Udara bersih sesi: {len(bgS)} frame, {bgS.ts.min()} - {bgS.ts.max()}")

def scores(img, sen):
    P = predict_all(*apply_norm(nrm_p, img, sen), FUSION); return {k: P[k] for k in ('cam', 'sen', 'cons')}
SC_S = {'train': scores(*raw_arrays_cal(bgS, background_ref, sensor_bg)), 'reref': scores(*raw_arrays_cal(bgS, bref_S, sref_S))}
T_S = {'train': thr_from_scores(SC_S['train'], W_FINAL), 'reref': thr_from_scores(SC_S['reref'], W_FINAL)}
CFG = [('A', 1, dict(THR), 'train'), ('S+B', W_FINAL, T_S['train'], 'train'), ('S+D', W_FINAL, T_S['reref'], 'reref')]
KEYS3 = [('cam', CAM_PCT), ('sen', SEL_D['sen']), ('cons', SEL_D['cons'])]
pd.DataFrame({nm: {f'{k} p{p}': T[(k, p)] for k, p in KEYS3} for nm, _, T, _ in CFG}).T.to_csv(os.path.join(R13_DIR, 'R13_thresholds.csv'))

# pergeseran baseline sesi terhadap pelatihan
drift = pd.DataFrame({'training (4 Oct)': list(sensor_bg) + [float(background_ref.mean())],
                      'session clean air (18 Oct)': list(sref_S) + [float(bref_S.mean())]},
                     index=[f'{c} baseline (ppm)' for c in SENSOR_COLS] + ['camera background mean (°C)'])
drift['ratio session / training'] = drift.iloc[:, 1] / drift.iloc[:, 0]
drift.to_csv(os.path.join(R13_DIR, 'R13_baseline_shift.csv')); print(drift.round(3))

# ---------- 4) prediksi sekali per baseline, keputusan per konfigurasi ----------
ARR = {'train': raw_arrays_cal(S, background_ref, sensor_bg), 'reref': raw_arrays_cal(S, bref_S, sref_S)}
P0 = {b: predict_all(*apply_norm(nrm_p, *ARR[b]), FUSION) for b in ARR}
HZ = np.array([HAZARD[c] for c in class_names])
rows = []
for cname, W, thr, b in CFG:
    P = smooth_P(P0[b], order, groups, W)
    fc = P['cam'] > thr[('cam', CAM_PCT)]; fs = P['sen'] > thr[('sen', SEL_D['sen'])]; con = P['cons'] > thr[('cons', SEL_D['cons'])]
    for key in ['IF paper', 'IF+MD+FA']:
        yp, esc, alert = decide_c(P, key, SEL_D, thr); yraw = P0[b][key].argmax(1)
        for (rec, code, lab), ix in S.groupby(['rec', 'kode_gangguan', 'label']).groups.items():
            ix = np.asarray(ix); m = pol_metrics(y[ix], yp[ix], esc[ix], alert[ix]); n = len(ix)
            gas = HZ[y[ix]] != 'none'
            rows.append({'config': cname, 'policy': f'DM v3 ({key})', 'recording': int(rec), 'class': lab, 'fault code': code,
                         'fault': CODE_DESC.get(code, code), 'frames': n,
                         'Fusion argmax accuracy (%)': (yraw[ix] == y[ix]).mean() * 100,
                         'Fusion argmax missed leaks': int((gas & (HZ[yraw[ix]] == 'none')).sum()),
                         'Accuracy, escalated = wrong (%)': m['Accuracy (escalated = wrong)'] * 100,
                         'Missed leaks': m['Missed leaks'], 'False alarms': m['False alarms'],
                         **{k: v for k, v in hz_err(y[ix], yp[ix], esc[ix]).items()},
                         'Escalated (%)': esc[ix].mean() * 100, 'Maintenance alerts (%)': alert[ix].mean() * 100,
                         'Hazard alarm or escalation (%)': ((HZ[yp[ix]] != 'none') | esc[ix]).mean() * 100,
                         'Camera flag (%)': fc[ix].mean() * 100, 'Sensor flag (%)': fs[ix].mean() * 100,
                         'Consistency flag (%)': con[ix].mean() * 100})
R13 = pd.DataFrame(rows)
R13.round(2).to_csv(os.path.join(R13_DIR, 'R13_per_recording.csv'), index=False)

# ringkasan per konfigurasi × kebijakan × kode gangguan
agg = {'frames': 'sum', 'Missed leaks': 'sum', 'False alarms': 'sum', 'Flam→nonflam': 'sum', 'Nonflam→flam': 'sum',
       'Fusion argmax missed leaks': 'sum'}
def wmean(g, c): return np.average(g[c], weights=g['frames'])
SUM = []
for k, g in R13.groupby(['config', 'policy', 'fault code'], sort=False):
    SUM.append({'config': k[0], 'policy': k[1], 'fault code': k[2], 'recordings': len(g),
                **{c: g[c].sum() for c in agg},
                **{c: wmean(g, c) for c in ['Fusion argmax accuracy (%)', 'Accuracy, escalated = wrong (%)', 'Escalated (%)',
                                            'Maintenance alerts (%)', 'Camera flag (%)', 'Sensor flag (%)', 'Consistency flag (%)']},
                'gas frames': int(g.loc[g['class'] != 'Clean air', 'frames'].sum())})
SUM = pd.DataFrame(SUM); SUM.round(2).to_csv(os.path.join(R13_DIR, 'R13_summary.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(SUM.round(1).to_string(index=False))
print("✅ SEL R13 selesai. File: R13_per_recording.csv, R13_summary.csv, R13_thresholds.csv, R13_baseline_shift.csv")
