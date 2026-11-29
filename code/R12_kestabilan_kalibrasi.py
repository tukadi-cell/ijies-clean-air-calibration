# ============================================================
# SEL R12 — KESTABILAN KALIBRASI AMBANG DENGAN REKAMAN UDARA BERSIH
# Menjawab ulasan supervisor isu 3: apakah ambang hasil kalibrasi (dan manfaat S+B) stabil bila rekaman kalibrasi
#   diambil pada waktu, durasi, atau hari yang berbeda, dan seberapa besar ketidakpastian persentil dari frame berkorelasi?
# Sumber kalibrasi:
#   (1) rekaman udara bersih sebelum holdout (4 Okt, 350 frame): penuh, separuh awal/akhir, jendela 1 menit (awal/tengah/akhir),
#       2 menit pertama;
#   (2) rekaman latar internal (4 Okt, lebih awal pada hari yang sama) bila ada di BASE_DIR\background;
#   (3) rekaman udara bersih hari lain: 18 Okt S1, 19 Okt S1, 19 Okt S2 (folder Data_R6_GangguanFisik).
# Untuk tiap sumber: ambang = persentil yang sama (kamera p95, sensor & konsistensi = titik kerja R4d) dari skor yang
#   dihitung dengan baseline LATIH (seperti B / S+B), lalu holdout dievaluasi dengan B (W 1) dan S+B (W 5).
# Ketidakpastian persentil: block bootstrap (blok BLOCK frame) pada rekaman 4 Okt penuh -> CI95 ambang, lalu S+B dievaluasi
#   juga pada batas bawah dan batas atas CI.
# Tidak ada model yang dilatih ulang.  Syarat: jalankan SETELAH SEL R8 dan R78 (kernel yang sama).
# Keluaran -> OUT_DIR\riset_lanjutan_R12 (CSV)
# ============================================================
import os, re, glob, time, numpy as np, pandas as pd
from datetime import datetime, timedelta

need = ['SC', 'bgdf', 'raw_arrays_cal', 'thr_from_scores', 'causal_mean', 'run_block', 'summarise', 'predict_all', 'apply_norm',
        'nrm_p', 'FUSION', 'THR', 'SEL_D', 'CAM_PCT', 'W_FINAL', 'EXT', 'RAW', 'ORD', 'background_ref', 'sensor_bg', 'SENSOR_COLS',
        'FRAME_H', 'FRAME_W', 'BASE_DIR', 'BACKGROUND_LABEL', 'OUT_DIR']
miss = [k for k in need if k not in globals()]
assert not miss, f"Jalankan dulu SEL R8 dan R78 (dan prasyaratnya) di kernel ini. Belum ada: {miss}"
R12_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R12'); os.makedirs(R12_DIR, exist_ok=True)
R6_ROOT = r'C:\1. Tukadi_ITS\3. FUSI DATA\1. Data_R6_GangguanFisik'          # sesuaikan bila folder berbeda
OTHER_DAYS = ['2026-10-18_S1', '2026-10-19_S1', '2026-10-19_S2']
BLOCK, N_BOOT, MIN_FRAMES = 20, 1000, 30
rng = np.random.RandomState(2026); t0 = time.time()
KEYS = [('cam', CAM_PCT), ('sen', SEL_D['sen']), ('cons', SEL_D['cons'])]

def npy_time(p):
    m = re.search(r'_(\d{8})_(\d{6})_(\d+)\.npy$', os.path.basename(p))
    return datetime.strptime(m.group(1) + m.group(2) + m.group(3).ljust(6, '0')[:6], '%Y%m%d%H%M%S%f') if m else None

def load_clean_air(folder):
    """Citra .npy + bacaan sensor terdekat (<= 2 s) dari gas_raw_log.csv di folder yang sama."""
    files = sorted(glob.glob(os.path.join(folder, 'images', '*.npy')))
    log = os.path.join(folder, 'gas_raw_log.csv')
    if not files or not os.path.exists(log): return None
    df = pd.DataFrame({'npy_path': files, 'ts': [npy_time(p) for p in files]}).dropna().sort_values('ts')
    lg = pd.read_csv(log); lg['ts'] = pd.to_datetime(lg['timestamp'], errors='coerce')
    for c in SENSOR_COLS: lg[c] = pd.to_numeric(lg[c], errors='coerce')
    lg = lg.dropna(subset=['ts'] + SENSOR_COLS).sort_values('ts')
    df = pd.merge_asof(df, lg[['ts'] + SENSOR_COLS], on='ts', direction='nearest', tolerance=pd.Timedelta(seconds=2)).dropna(subset=SENSOR_COLS)
    return df.reset_index(drop=True) if len(df) >= MIN_FRAMES else None

def scores_of(df):
    P = predict_all(*apply_norm(nrm_p, *raw_arrays_cal(df, background_ref, sensor_bg)), FUSION)
    return {k: P[k] for k in ('cam', 'sen', 'cons')}

# ---------- 1) sumber kalibrasi ----------
SRC = {}
full = {k: np.asarray(v) for k, v in SC['train'].items()}; n = len(full['cam'])
def sl(a, b): return {k: v[a:b] for k, v in full.items()}
fps = 1 / np.median(pd.to_datetime(bgdf['ts']).diff().dt.total_seconds().dropna()) if len(bgdf) > 1 else 2.0
m1 = int(round(60 * fps))
SRC['4 Oct, full (3.4 min)'] = (full, bgdf)
SRC['4 Oct, first half'] = (sl(0, n // 2), bgdf.iloc[:n // 2]); SRC['4 Oct, second half'] = (sl(n // 2, n), bgdf.iloc[n // 2:])
SRC['4 Oct, first 1 min'] = (sl(0, m1), bgdf.iloc[:m1]); SRC['4 Oct, middle 1 min'] = (sl(n // 2 - m1 // 2, n // 2 + m1 // 2), bgdf.iloc[n // 2 - m1 // 2:n // 2 + m1 // 2])
SRC['4 Oct, last 1 min'] = (sl(n - m1, n), bgdf.iloc[n - m1:]); SRC['4 Oct, first 2 min'] = (sl(0, 2 * m1), bgdf.iloc[:2 * m1])
for nm, folder in [('4 Oct, internal background (earlier)', os.path.join(BASE_DIR, BACKGROUND_LABEL))] + \
                  [(f'{d[:10]} {d[-2:]} (other day)', os.path.join(R6_ROOT, d, BACKGROUND_LABEL)) for d in OTHER_DAYS]:
    df = load_clean_air(folder)
    if df is None: print(f"  ! {nm}: tidak ditemukan / terlalu sedikit frame berpasangan ({folder})"); continue
    SRC[nm] = (scores_of(df), df); print(f"  sumber {nm}: {len(df)} frame")

rows, CFGS = [], []
for nm, (sc, df) in SRC.items():
    ts = pd.to_datetime(df['ts']); T1 = thr_from_scores(sc, 1); T5 = thr_from_scores(sc, W_FINAL)
    rows.append({'source': nm, 'frames': len(sc['cam']), 'duration (min)': (ts.max() - ts.min()).total_seconds() / 60,
                 **{f'sensor mean {c} (ppm)': float(df[c].mean()) for c in SENSOR_COLS},
                 **{f'thr W1 {k} p{p}': T1[(k, p)] for k, p in KEYS}, **{f'thr W{W_FINAL} {k} p{p}': T5[(k, p)] for k, p in KEYS}})
    CFGS += [(f'B | {nm}', 1, T1, SEL_D), (f'S+B | {nm}', W_FINAL, T5, SEL_D)]
THT = pd.DataFrame(rows)
for k, p in KEYS: THT[f'thr W1 {k} / training'] = THT[f'thr W1 {k} p{p}'] / THR[(k, p)]

# ---------- 2) block bootstrap persentil pada rekaman 4 Okt penuh ----------
def block_boot(sc, W):
    sm = {k: causal_mean(v, np.arange(len(v), dtype=float), np.zeros(len(v)), W) for k, v in sc.items()}
    nb = int(np.ceil(len(sm['cam']) / BLOCK)); out = []
    for _ in range(N_BOOT):
        st = rng.randint(0, len(sm['cam']) - BLOCK + 1, nb); idx = np.concatenate([np.arange(s, s + BLOCK) for s in st])
        out.append({(k, p): float(np.percentile(sm[k][idx], p)) for k, p in KEYS})
    return pd.DataFrame(out)
BB = block_boot(full, W_FINAL); ci = {}
for (k, p) in KEYS:
    lo, hi = np.percentile(BB[(k, p)], [2.5, 97.5]); ci[(k, p)] = (lo, hi)
    THT.loc[THT.source == '4 Oct, full (3.4 min)', f'thr W{W_FINAL} {k} CI95 (block bootstrap)'] = f'[{lo:.4g}, {hi:.4g}]'
base5 = thr_from_scores(full, W_FINAL)
for tag, j in [('CI95 lower thresholds', 0), ('CI95 upper thresholds', 1)]:
    T = dict(base5)
    for k, p in KEYS: T[(k, p)] = ci[(k, p)][j]
    CFGS.append((f'S+B | 4 Oct, full, {tag}', W_FINAL, T, SEL_D))
THT.to_csv(os.path.join(R12_DIR, 'R12_thresholds_by_source.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(f"\n{'='*130}\nR12. AMBANG PER SUMBER KALIBRASI\n{'='*130}\n{THT.round(4).to_string(index=False)}")

# ---------- 3) evaluasi holdout untuk semua sumber (satu lintasan prediksi) ----------
i0, s0, bref, sref = EXT['none']
rowsP = run_block(i0, s0, RAW['ext'][2], bref, sref, 'external', *ORD['external'], [('A', 1, dict(THR), SEL_D)] + CFGS,
                  FUSION, ['IF+MD+FA'], True)
P12 = pd.DataFrame(rowsP); P12.to_csv(os.path.join(R12_DIR, 'R12_policy_all.csv'), index=False)
S12 = summarise(P12, ['config', 'policy'])
sp = S12['config'].str.split(' | ', n=1, regex=False, expand=True).reindex(columns=[0, 1]).fillna('')
S12['variant'], S12['source'] = sp[0].to_numpy(), sp[1].to_numpy()
S12 = S12[['variant', 'source', 'policy'] + [c for c in S12.columns if c not in ('variant', 'source', 'policy', 'config')]]
S12.round(3).to_csv(os.path.join(R12_DIR, 'R12_holdout_by_source.csv'), index=False)
show = ['variant', 'source', 'policy', 'Missed leaks s=1, camera dead', 'Missed leaks s=1, all faults (sum)', 'Flam→nonflam s=1 (sum)',
        'Healthy coverage (%)', 'Healthy alerts (%)', 'Escalations s=1 (mean %)', 'Mean cost area, C_esc=1']
print(f"\n{'='*130}\nR12. HOLDOUT PER SUMBER KALIBRASI\n{'='*130}\n{S12[show].round(2).to_string(index=False)}")
# ringkasan sebaran untuk naskah (model seen, S+B)
q = S12[(S12.variant == 'S+B') & (S12.policy == 'DM v3 (IF+MD+FA)')]
rng_tab = pd.DataFrame({c: [q[c].min(), q[c].median(), q[c].max()] for c in show[3:]}, index=['min', 'median', 'max'])
rng_tab.round(3).to_csv(os.path.join(R12_DIR, 'R12_SB_range_over_sources.csv'))
print(f"\nS+B, sebaran atas {len(q)} sumber kalibrasi:\n{rng_tab.round(3).to_string()}")
print(f"\n⏱ R12: {(time.time() - t0) / 60:.1f} menit")
print("✅ SEL R12 selesai. File: R12_thresholds_by_source.csv, R12_holdout_by_source.csv, R12_SB_range_over_sources.csv.")
