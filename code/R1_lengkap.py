# %% [SEL 1/2] SETUP R1 ==========================================================================
# ============================================================
# SEL 1/2 — SETUP R1 (MANDIRI, tidak perlu menjalankan SEL A)
# Hanya memuat data, parameter normalisasi, dan model paper. TIDAK melatih model.
# Memakai cache array mentah yang sama dengan SEL A (analisis_tambahan\cache\raw_*.npz) bila ada.
# Jalankan ulang sel ini setiap kali kernel di-restart.
# ============================================================
import os, time, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib, tensorflow as tf
from scipy.ndimage import gaussian_filter
from sklearn.metrics import accuracy_score, f1_score
warnings.filterwarnings('ignore')

# ---------- KONFIGURASI (sama dengan notebook --3-Fusion / SEL A) ----------
BASE_DIR     = r"C:\1. Tukadi_ITS\3. FUSI DATA\1. Data0410"
OUT_DIR      = os.path.join(BASE_DIR, 'hasil_bg_global_pseudo_perrekaman')
EXTERNAL_DIR = r"C:\1. Tukadi_ITS\3. FUSI DATA\1. Data0410_Eksternal"
BACKGROUND_LABEL = 'background'
MAX_AGE_SEC, GAP_SEC = 5, 2
FORCE = False                                  # True = bangun ulang cache array mentah

HAZARD = {'Clean air': 'none', 'HFC': 'non-flammable', 'Isobutane': 'flammable', 'LPG': 'flammable'}
MODEL_NAMES = ['Intermediate Fusion', 'Early Fusion', 'Camera Only', 'Sensor Only']
MODEL_FILES = {'Intermediate Fusion': 'model_Intermediate_Fusion.keras', 'Early Fusion': 'model_Early_Fusion.keras',
               'Camera Only': 'model_Kamera_Saja.keras', 'Sensor Only': 'model_Sensor_Saja.keras'}
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)

CACHE = os.path.join(OUT_DIR, 'analisis_tambahan', 'cache'); os.makedirs(CACHE, exist_ok=True)

# ---------- cek file keluaran notebook --3-Fusion ----------
need = ['master_dataset.csv', 'split_train.csv', 'split_val.csv', 'split_test.csv',
        'preprocessing_meta.pkl', 'label_encoder.pkl', 'sensor_scaler.pkl'] + list(MODEL_FILES.values())
miss = [f for f in need if not os.path.exists(os.path.join(OUT_DIR, f))]
if miss: raise FileNotFoundError(f"File berikut tidak ada di {OUT_DIR}: {miss}. Jalankan notebook --3-Fusion dulu.")

# ---------- parameter praproses ----------
meta    = joblib.load(os.path.join(OUT_DIR, 'preprocessing_meta.pkl'))
encoder = joblib.load(os.path.join(OUT_DIR, 'label_encoder.pkl'))
class_names = list(encoder.classes_); n_classes = len(class_names)
SENSOR_COLS = meta['sensor_cols']; FRAME_H, FRAME_W = meta['frame']
SUBTRACT_BG, USE_PSEUDO = meta['subtract_bg'], meta['use_pseudo']
background_ref = None if meta['background_ref'] is None else np.array(meta['background_ref'], dtype=np.float32)
sensor_bg      = None if meta['sensor_bg'] is None else np.array(meta['sensor_bg'], dtype=np.float32)

assert SUBTRACT_BG and background_ref is not None, "R1 mengasumsikan citra ΔT (subtract_bg=True dengan background_ref)."
assert 'lpg_ppm' in SENSOR_COLS, f"Kolom 'lpg_ppm' tidak ada di SENSOR_COLS: {SENSOR_COLS}"
missing_h = [c for c in class_names if c not in HAZARD]
assert not missing_h, f"Kelas tanpa kategori bahaya di HAZARD: {missing_h}"
print(f"Kelas: {class_names} | sensor: {SENSOR_COLS} | frame {FRAME_H}x{FRAME_W} | pseudo={USE_PSEUDO}")

# ---------- data internal (split paper) & eksternal ----------
master_df = pd.read_csv(os.path.join(OUT_DIR, 'master_dataset.csv'))
split_dfs = {k: pd.read_csv(os.path.join(OUT_DIR, f'split_{k}.csv')) for k in ['train', 'val', 'test']}

def load_external(root):
    dfs = []
    for label in sorted(os.listdir(root)):
        d = os.path.join(root, label); csvp = os.path.join(d, 'fused_dataset.csv')
        if label == BACKGROUND_LABEL or label not in class_names or not os.path.isfile(csvp): continue
        df = pd.read_csv(csvp)
        if not len(df): continue
        df['label'] = label
        df['npy_path'] = df['npy_file'].apply(lambda f: os.path.join(d, 'images', f))
        if 'session_id' not in df.columns or df['session_id'].isna().any():
            df = df.sort_values('image_timestamp').reset_index(drop=True)
            df['session_id'] = label + '_' + pd.to_datetime(df['image_timestamp']).diff().dt.total_seconds().gt(GAP_SEC).cumsum().astype(str)
        for c in SENSOR_COLS + ['reading_age_sec']: df[c] = pd.to_numeric(df[c], errors='coerce')
        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=SENSOR_COLS + ['reading_age_sec'])
        df = df[df['reading_age_sec'] <= MAX_AGE_SEC]
        df = df[df['npy_path'].apply(os.path.exists)]
        if len(df): dfs.append(df)
    out = pd.concat(dfs, ignore_index=True)
    return out[~out['npy_file'].isin(set(master_df['npy_file']))].reset_index(drop=True)

ext_df = load_external(EXTERNAL_DIR)
print(f"Internal: {len(master_df)} sampel / {master_df['session_id'].nunique()} rekaman | "
      f"Eksternal: {len(ext_df)} sampel / {ext_df['session_id'].nunique()} rekaman")
print(f"Uji internal: {len(split_dfs['test'])} sampel / {split_dfs['test']['session_id'].nunique()} rekaman")

# ---------- array mentah (ΔT, pseudo-absorbance, Δsensor), belum dinormalisasi ----------
def pseudo_abs(img, bg, eps=1e-3):
    return -np.log(np.clip((img + 273.15) / (bg + 273.15 + eps), eps, None)).astype(np.float32)

def raw_arrays(df):
    raw = np.stack([np.load(p).reshape(FRAME_H, FRAME_W) for p in df['npy_path']]).astype(np.float32)
    sens = df[SENSOR_COLS].to_numpy(np.float32)
    ch = [raw - background_ref]
    if USE_PSEUDO: ch.append(np.stack([pseudo_abs(r, background_ref) for r in raw]))
    if sensor_bg is not None: sens = sens - sensor_bg
    return np.stack(ch, axis=-1).astype(np.float32), sens.astype(np.float32)

def cached_arrays(df, tag):
    p = os.path.join(CACHE, f'raw_{tag}.npz')
    if os.path.exists(p) and not FORCE:
        z = np.load(p)
        if len(z['y']) == len(df): return z['img'], z['sen'], z['y']
    img, sen = raw_arrays(df); y = encoder.transform(df['label'])
    np.savez_compressed(p, img=img, sen=sen, y=y); return img, sen, y

RAW = {'train': cached_arrays(split_dfs['train'], 'train'),
       'test':  cached_arrays(split_dfs['test'], 'test'),
       'ext':   cached_arrays(ext_df, 'ext')}
GROUPS = {'internal': split_dfs['test']['session_id'].astype(str).to_numpy(),
          'external': ext_df['session_id'].astype(str).to_numpy()}
print("Array mentah siap:", {k: v[0].shape for k, v in RAW.items()})

# ---------- normalisasi & input model (identik dengan paper) ----------
def apply_norm(nrm, img, sen):
    out = np.clip((img - nrm['min']) / (nrm['max'] - nrm['min'] + 1e-8), 0, 1).astype(np.float32)
    return out, nrm['scaler'].transform(sen).astype(np.float32)

def early_input(Xi, Xs):
    n, h, w, _ = Xi.shape
    return np.concatenate([Xi, np.broadcast_to(Xs[:, None, None, :], (n, h, w, Xs.shape[1])).astype(np.float32)], axis=-1)

def inputs_for(name, Xi, Xs):
    return {'Intermediate Fusion': [Xi, Xs], 'Early Fusion': early_input(Xi, Xs), 'Camera Only': Xi, 'Sensor Only': Xs}[name]

nrm_p = {'min': np.array(meta['ch_min'], np.float32), 'max': np.array(meta['ch_max'], np.float32),
         'scaler': joblib.load(os.path.join(OUT_DIR, 'sensor_scaler.pkl'))}
MODELS_P = {nm: tf.keras.models.load_model(os.path.join(OUT_DIR, f)) for nm, f in MODEL_FILES.items()}

# kontrol: akurasi tanpa gangguan harus sama dengan hasil paper
for k in ['test', 'ext']:
    Xi, Xs = apply_norm(nrm_p, RAW[k][0], RAW[k][1])
    acc = {nm: round(accuracy_score(RAW[k][2], MODELS_P[nm].predict(inputs_for(nm, Xi, Xs), verbose=0).argmax(1)) * 100, 2)
           for nm in MODEL_NAMES}
    print(f"Kontrol akurasi tanpa gangguan ({k}): {acc}")
print("\n✅ SEL 1/2 selesai. Lanjut jalankan SEL 2/2.")


# %% [SEL 2/2] R1 SIMULASI GANGGUAN ==============================================================
# ============================================================
# SEL 2/2 — R1: SIMULASI GANGGUAN SENSOR & KAMERA + KURVA DEGRADASI + AUDC
# Model paper diuji pada data uji internal & eksternal yang diberi gangguan buatan (Tabel 1 draf).
# Keluaran -> OUT_DIR\riset_lanjutan_R1 (CSV + PNG)
# ============================================================
R1_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R1'); os.makedirs(R1_DIR, exist_ok=True)
SEED_R1 = 0
LEVELS  = [0, 0.25, 0.5, 0.75, 1.0]           # tingkat keparahan (0 = tanpa gangguan)

bg = background_ref.reshape(FRAME_H, FRAME_W).astype(np.float32)
sd_sen = RAW['train'][1].std(0) + 1e-6        # SD tiap kanal sensor di data latih (Δppm)
J_LPG = SENSOR_COLS.index('lpg_ppm')
ZERO_PPM = -sensor_bg if sensor_bg is not None else np.zeros(len(SENSOR_COLS), np.float32)   # bacaan 0 ppm setelah dikurangi background

def pseudo_from_dT(dT):
    return (-np.log(np.clip((bg + dT + 273.15) / (bg + 273.15 + 1e-3), 1e-3, None))).astype(np.float32)

def rebuild(dT):                               # susun ulang kanal citra dari ΔT (pseudo-absorbance dihitung ulang)
    return np.stack([dT, pseudo_from_dT(dT)], -1) if USE_PSEUDO else dT[..., None]

# ---------- definisi gangguan: f(img_raw, sen_raw, s, rng) -> (img_raw, sen_raw) ----------
def f_sensor_dead(img, sen, s, rng):           # proporsi s frame: semua kanal membaca 0 ppm
    sen = sen.copy(); m = rng.random(len(sen)) < s; sen[m] = ZERO_PPM; return img, sen
def f_sensor_drift(img, sen, s, rng):          # offset positif s × 4 SD
    return img, sen + s * 4 * sd_sen
def f_sensor_noise(img, sen, s, rng):          # noise Gaussian s × 2 SD
    return img, sen + rng.normal(0, 1, sen.shape) * s * 2 * sd_sen
def f_lpg_channel_dead(img, sen, s, rng):      # kanal LPG (MQ-2) 0 ppm pada proporsi s frame
    sen = sen.copy(); m = rng.random(len(sen)) < s; sen[m, J_LPG] = ZERO_PPM[J_LPG]; return img, sen
def f_cam_occlusion(img, sen, s, rng):         # proporsi s lebar frame (dari kiri) = background
    dT = img[..., 0].copy(); w = int(round(s * FRAME_W))
    if w: dT[:, :, :w] = 0.0
    return rebuild(dT), sen
def f_cam_offset(img, sen, s, rng):            # pergeseran suhu global s × 2 °C
    return rebuild(img[..., 0] + s * 2.0), sen
def f_cam_blur(img, sen, s, rng):              # blur/embun lensa: sigma s × 2 piksel
    if s == 0: return img, sen
    return rebuild(np.stack([gaussian_filter(x, s * 2.0) for x in img[..., 0]])), sen
def f_cam_dead_pixels(img, sen, s, rng):       # proporsi s × 50 % piksel = background
    dT = img[..., 0].copy(); m = rng.random(dT.shape[1:]) < s * 0.5; dT[:, m] = 0.0; return rebuild(dT), sen
def f_cam_dead(img, sen, s, rng):              # proporsi s frame = background
    dT = img[..., 0].copy(); m = rng.random(len(dT)) < s; dT[m] = 0.0; return rebuild(dT), sen

FAULTS = {'Sensor: all channels dead': f_sensor_dead, 'Sensor: drift': f_sensor_drift,
          'Sensor: noise': f_sensor_noise, 'Sensor: MQ-2 (LPG) dead': f_lpg_channel_dead,
          'Camera: occlusion': f_cam_occlusion, 'Camera: global offset': f_cam_offset,
          'Camera: blur': f_cam_blur, 'Camera: dead pixels': f_cam_dead_pixels, 'Camera: dead': f_cam_dead}
SEVERITY_LABEL = {'Sensor: all channels dead': 'fraction of frames', 'Sensor: drift': '× 4 SD offset',
                  'Sensor: noise': '× 2 SD noise', 'Sensor: MQ-2 (LPG) dead': 'fraction of frames',
                  'Camera: occlusion': 'fraction of frame width', 'Camera: global offset': '× 2 °C',
                  'Camera: blur': '× 2 px sigma', 'Camera: dead pixels': '× 50 % pixels', 'Camera: dead': 'fraction of frames'}

# ---------- kategori bahaya & biaya (sama dengan paper) ----------
hz = np.array([HAZARD[c] for c in class_names])
COST = {'missed_leak': 10, 'flam_as_nonflam': 8, 'nonflam_as_flam': 2, 'false_alarm': 1, 'within_flam': 0.5}
def cost_of(t, p):
    if t == p: return 0.0
    if hz[t] != 'none' and hz[p] == 'none': return COST['missed_leak']
    if hz[t] == 'none': return COST['false_alarm']
    if hz[t] == 'flammable' and hz[p] == 'non-flammable': return COST['flam_as_nonflam']
    if hz[t] == 'non-flammable' and hz[p] == 'flammable': return COST['nonflam_as_flam']
    return COST['within_flam']
CM_COST = np.array([[cost_of(t, p) for p in range(n_classes)] for t in range(n_classes)])

def recording_acc(y, prob, groups):            # voting rata-rata probabilitas per rekaman
    g = pd.DataFrame(prob).assign(g=groups, y=y).groupby('g')
    return float((g['y'].first().to_numpy() == g[list(range(prob.shape[1]))].mean().to_numpy().argmax(1)).mean())

def evaluate(img_raw, sen_raw, y, groups):
    Xi, Xs = apply_norm(nrm_p, img_raw, sen_raw)
    prob = {nm: MODELS_P[nm].predict(inputs_for(nm, Xi, Xs), verbose=0) for nm in MODEL_NAMES}
    prob['Late Fusion'] = (prob['Camera Only'] + prob['Sensor Only']) / 2
    out = {}
    for nm, p in prob.items():
        yp = p.argmax(1); ht, hp = hz[y], hz[yp]
        out[nm] = {'Accuracy': accuracy_score(y, yp), 'Macro F1': f1_score(y, yp, average='macro', zero_division=0),
                   'Recording acc.': recording_acc(y, p, groups),
                   'Missed leaks': int(((ht != 'none') & (hp == 'none')).sum()),
                   'False alarms': int(((ht == 'none') & (hp != 'none')).sum()),
                   'Flammable→non-flammable': int(((ht == 'flammable') & (hp == 'non-flammable')).sum()),
                   'Mean cost': CM_COST[y, yp].mean()}
    return out

# ---------- jalankan semua gangguan × tingkat × data ----------
t0 = time.time(); rows = []
DATASETS = {'internal': RAW['test'], 'external': RAW['ext']}
for dname, (img0, sen0, y0) in DATASETS.items():
    for fname, f in FAULTS.items():
        for s in LEVELS:
            rng = np.random.RandomState(SEED_R1)       # seed sama -> frame rusak bertingkat (nested) antar-keparahan
            img, sen = f(img0.copy(), sen0.copy(), s, rng)
            for nm, r in evaluate(img, sen, y0, GROUPS[dname]).items():
                rows.append({'data': dname, 'fault': fname, 'severity': s, 'model': nm, **r})
        print(f"   {dname:8s} | {fname:28s} selesai")
R1 = pd.DataFrame(rows); R1.to_csv(os.path.join(R1_DIR, 'R1_degradation_all.csv'), index=False)
print(f"⏱ {(time.time()-t0)/60:.1f} menit | hasil -> {R1_DIR}")

MODEL_ORDER = ['Intermediate Fusion', 'Early Fusion', 'Late Fusion', 'Camera Only', 'Sensor Only']
FAULT_ORDER = list(FAULTS)

# ---------- ringkasan: akurasi & biaya pada keparahan maksimum ----------
for dname in DATASETS:
    sub = R1[(R1.data == dname) & (R1.severity == 1.0)]
    worst = (sub.pivot_table(index='fault', columns='model', values='Accuracy').loc[FAULT_ORDER, MODEL_ORDER] * 100).round(2)
    rec   = (sub.pivot_table(index='fault', columns='model', values='Recording acc.').loc[FAULT_ORDER, MODEL_ORDER] * 100).round(2)
    cost  = sub.pivot_table(index='fault', columns='model', values='Mean cost').loc[FAULT_ORDER, MODEL_ORDER].round(4)
    print(f"\n{'='*100}\nR1. AKURASI FRAME (%) PADA KEPARAHAN MAKSIMUM — data {dname}\n{'='*100}\n{worst}")
    print(f"\nAkurasi tingkat rekaman (%) — keparahan maksimum — data {dname}\n{rec}")
    print(f"\nBiaya keputusan rata-rata per frame — keparahan maksimum — data {dname}\n{cost}")
    worst.to_csv(os.path.join(R1_DIR, f'R1_accuracy_max_severity_{dname}.csv'))
    rec.to_csv(os.path.join(R1_DIR, f'R1_recording_acc_max_severity_{dname}.csv'))
    cost.to_csv(os.path.join(R1_DIR, f'R1_cost_max_severity_{dname}.csv'))

# ---------- AUDC (Pers. 5): luas di bawah kurva akurasi vs keparahan, aturan trapesium ----------
_trapz = getattr(np, 'trapezoid', None) or np.trapz
audc = (R1.sort_values('severity').groupby(['data', 'fault', 'model'])
          .apply(lambda d: _trapz(d['Accuracy'].to_numpy(), d['severity'].to_numpy()) * 100).rename('AUDC').reset_index())
audc.to_csv(os.path.join(R1_DIR, 'R1_AUDC_all.csv'), index=False)
for dname in DATASETS:
    t = audc[audc.data == dname].pivot_table(index='fault', columns='model', values='AUDC').loc[FAULT_ORDER, MODEL_ORDER]
    t.loc['Mean (all faults)'] = t.mean()
    t = t.round(2)
    print(f"\n{'='*100}\nR1. AUDC (%) — data {dname}  (100 = akurasi sempurna di semua tingkat)\n{'='*100}\n{t}")
    t.to_csv(os.path.join(R1_DIR, f'R1_AUDC_{dname}.csv'))

# ---------- kurva degradasi ----------
colors = {'Intermediate Fusion': '#1f77b4', 'Early Fusion': '#ff7f0e', 'Late Fusion': '#9467bd',
          'Camera Only': '#2ca02c', 'Sensor Only': '#d62728'}
for dname in DATASETS:
    fig, axes = plt.subplots(3, 3, figsize=(13, 11), sharey=True)
    for ax, fname in zip(axes.flat, FAULT_ORDER):
        d = R1[(R1.data == dname) & (R1.fault == fname)]
        for nm in MODEL_ORDER:
            dd = d[d.model == nm].sort_values('severity')
            ax.plot(dd.severity, dd.Accuracy * 100, 'o-', ms=4, label=nm, color=colors[nm])
        ax.set_title(fname, fontsize=10); ax.set_xlabel(f'Severity ({SEVERITY_LABEL[fname]})', fontsize=8)
        ax.set_ylim(0, 102); ax.grid(alpha=0.3)
    for ax in axes[:, 0]: ax.set_ylabel('Accuracy (%)')
    axes[0, 0].legend(fontsize=8, loc='lower left')
    fig.suptitle(f'Degradation under simulated faults — {dname} data', fontsize=12)
    plt.tight_layout(); p = os.path.join(R1_DIR, f'R1_degradation_{dname}.png')
    fig.savefig(p, dpi=200, bbox_inches='tight'); plt.show(); print('   gambar ->', p)

print("\n✅ SEL 2/2 (R1) selesai. Kirim isi folder riset_lanjutan_R1: "
      "R1_degradation_all.csv, R1_AUDC_*.csv, R1_accuracy_max_severity_*.csv, "
      "R1_recording_acc_max_severity_*.csv, R1_cost_max_severity_*.csv, R1_degradation_*.png "
      "+ salinan keluaran teks SEL 1/2 (baris Kelas, Internal/Eksternal, Kontrol akurasi).")
