# ============================================================
# SEL R2 — RISET LANJUTAN: MODALITY DROPOUT + FAULT AUGMENTATION (Bagian 2.4 draf)
# Syarat: jalankan dulu SEL 1/2 dari R1 (setup) di kernel yang sama. SEL 2/2 R1 tidak perlu diulang,
#         tetapi file riset_lanjutan_R1\R1_degradation_all.csv harus sudah ada (dipakai sebagai pembanding).
# Melatih 4 varian Intermediate Fusion:
#   IF-retrained : arsitektur & pelatihan sama dengan paper (kontrol pipeline, tanpa teknik robust)
#   IF+MD        : + modality dropout pada fitur cabang (Pers. 2)
#   IF+FA        : + fault augmentation (gangguan Tabel 1 pada sebagian data latih)
#   IF+MD+FA     : keduanya (model robust utama R2)
# Uji: 9 gangguan × 5 tingkat, data internal & eksternal, dengan gangguan uji IDENTIK dengan R1 (seed 0).
# Gangguan latih/validasi memakai seed lain dan keparahan acak kontinu.
# Tahan mati laptop: bobot tiap varian/seed disimpan; jalankan ulang -> varian yang selesai dilewati.
# Keluaran -> OUT_DIR\riset_lanjutan_R2 (CSV + PNG)
# ============================================================
import os, json, time, numpy as np, pandas as pd, matplotlib.pyplot as plt, tensorflow as tf
from scipy.ndimage import gaussian_filter
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models

tf.get_logger().setLevel('ERROR')
assert 'RAW' in globals() and 'nrm_p' in globals(), "Jalankan dulu SEL 1/2 (setup) dari R1 di kernel ini."

# ---------- KONFIGURASI R2 ----------
SEEDS_R2       = [42, 1, 2, 3, 4]  # lima seed (semua sudah tersimpan di cache)
EPOCHS, BATCH_SIZE, PATIENCE, LR = 30, 16, 5, 1e-3   # = paper
AUGMENT_FACTOR = 3                 # = paper (salinan augmentasi per sampel latih)
P_MD           = 0.25              # peluang tiap modalitas di-drop (tidak pernah keduanya sekaligus)
P_FAULT        = 0.5               # proporsi salinan augmentasi yang diberi gangguan (fault augmentation)
S_MIN          = 0.1               # keparahan gangguan latih ~ U(S_MIN, 1)
SEED_TEST      = 0                 # = SEED_R1 -> gangguan uji identik dengan R1
FORCE_R2       = False             # True = latih ulang walau bobot tersimpan
QUICK_R2       = False             # True = uji kode cepat (BUKAN untuk paper)
if QUICK_R2: EPOCHS, SEEDS_R2 = 2, [42]; print("⚠ QUICK_R2=True: hanya uji kode.")

VARIANTS = {'IF-retrained': dict(p_md=0.0, fa=False), 'IF+MD': dict(p_md=P_MD, fa=False),
            'IF+FA': dict(p_md=0.0, fa=True),        'IF+MD+FA': dict(p_md=P_MD, fa=True)}
R1_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R1')
R2_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R2'); W_DIR = os.path.join(R2_DIR, 'weights')
os.makedirs(W_DIR, exist_ok=True)
assert os.path.exists(os.path.join(R1_DIR, 'R1_degradation_all.csv')), "R1_degradation_all.csv tidak ditemukan."
json.dump({'seeds': SEEDS_R2, 'epochs': EPOCHS, 'batch': BATCH_SIZE, 'patience': PATIENCE, 'lr': LR,
           'augment_factor': AUGMENT_FACTOR, 'p_md': P_MD, 'p_fault': P_FAULT, 's_min': S_MIN, 'seed_test': SEED_TEST,
           'variants': VARIANTS}, open(os.path.join(R2_DIR, 'R2_config.json'), 'w'), indent=1)

if 'val' not in RAW: RAW['val'] = cached_arrays(split_dfs['val'], 'val')
print("Data latih/val/uji:", {k: len(RAW[k][2]) for k in ['train', 'val', 'test', 'ext']})

# ---------- definisi gangguan (identik dengan R1 / Tabel 1) ----------
bg = background_ref.reshape(FRAME_H, FRAME_W).astype(np.float32)
sd_sen = RAW['train'][1].std(0) + 1e-6
J_LPG = SENSOR_COLS.index('lpg_ppm')
ZERO_PPM = -sensor_bg if sensor_bg is not None else np.zeros(len(SENSOR_COLS), np.float32)
def pseudo_from_dT(dT):
    return (-np.log(np.clip((bg + dT + 273.15) / (bg + 273.15 + 1e-3), 1e-3, None))).astype(np.float32)
def rebuild(dT): return np.stack([dT, pseudo_from_dT(dT)], -1) if USE_PSEUDO else dT[..., None]
def f_sensor_dead(img, sen, s, rng):
    sen = sen.copy(); m = rng.random(len(sen)) < s; sen[m] = ZERO_PPM; return img, sen
def f_sensor_drift(img, sen, s, rng): return img, sen + s * 4 * sd_sen
def f_sensor_noise(img, sen, s, rng): return img, sen + rng.normal(0, 1, sen.shape) * s * 2 * sd_sen
def f_lpg_channel_dead(img, sen, s, rng):
    sen = sen.copy(); m = rng.random(len(sen)) < s; sen[m, J_LPG] = ZERO_PPM[J_LPG]; return img, sen
def f_cam_occlusion(img, sen, s, rng):
    dT = img[..., 0].copy(); w = int(round(s * FRAME_W))
    if w: dT[:, :, :w] = 0.0
    return rebuild(dT), sen
def f_cam_offset(img, sen, s, rng): return rebuild(img[..., 0] + s * 2.0), sen
def f_cam_blur(img, sen, s, rng):
    if s == 0: return img, sen
    return rebuild(np.stack([gaussian_filter(x, s * 2.0) for x in img[..., 0]])), sen
def f_cam_dead_pixels(img, sen, s, rng):
    dT = img[..., 0].copy(); m = rng.random(dT.shape[1:]) < s * 0.5; dT[:, m] = 0.0; return rebuild(dT), sen
def f_cam_dead(img, sen, s, rng):
    dT = img[..., 0].copy(); m = rng.random(len(dT)) < s; dT[m] = 0.0; return rebuild(dT), sen
FAULTS = {'Sensor: all channels dead': f_sensor_dead, 'Sensor: drift': f_sensor_drift,
          'Sensor: noise': f_sensor_noise, 'Sensor: MQ-2 (LPG) dead': f_lpg_channel_dead,
          'Camera: occlusion': f_cam_occlusion, 'Camera: global offset': f_cam_offset,
          'Camera: blur': f_cam_blur, 'Camera: dead pixels': f_cam_dead_pixels, 'Camera: dead': f_cam_dead}
FRAME_LEVEL = {'Sensor: all channels dead', 'Sensor: MQ-2 (LPG) dead', 'Camera: dead'}   # gangguan per-frame: ada/tidak
LEVELS = [0, 0.25, 0.5, 0.75, 1.0]
FAULT_ORDER = list(FAULTS)

def corrupt_train(img, sen, rng):
    """Fault augmentation: proporsi P_FAULT sampel diberi 1 gangguan acak dari Tabel 1, keparahan ~ U(S_MIN, 1)."""
    img, sen = img.copy(), sen.copy()
    idx = np.where(rng.random(len(img)) < P_FAULT)[0]
    kind = rng.randint(len(FAULT_ORDER), size=len(idx)); sev = rng.uniform(S_MIN, 1.0, size=len(idx))
    for k, nm in enumerate(FAULT_ORDER):
        sel, sv = idx[kind == k], sev[kind == k]
        if not len(sel): continue
        if nm in FRAME_LEVEL:                       # frame terpilih = rusak penuh
            img[sel], sen[sel] = FAULTS[nm](img[sel], sen[sel], 1.0, rng)
        else:                                       # keparahan kontinu per sampel
            for j, s in zip(sel, sv):
                a, b = FAULTS[nm](img[j:j + 1], sen[j:j + 1], float(s), rng); img[j], sen[j] = a[0], b[0]
    return img, sen

def photometric(Xi, Xs, rng):                       # = augmentasi paper (flip, noise, skala) pada data ternormalisasi
    out = []
    for im in Xi:
        o = im[:, ::-1, :] if rng.random() < 0.5 else im.copy()
        o = np.clip(o + rng.normal(0, 0.02, o.shape), 0, 1)
        out.append(np.clip(o * rng.uniform(0.95, 1.05) + rng.uniform(-0.02, 0.02), 0, 1))
    return np.stack(out).astype(np.float32), (Xs + rng.normal(0, 0.05, Xs.shape)).astype(np.float32)

def make_train(fa, seed):
    img, sen, y = RAW['train']; rng = np.random.RandomState(1000 + seed)
    Xi0, Xs0 = apply_norm(nrm_p, img, sen); I, S, Y = [Xi0], [Xs0], [y]
    for _ in range(AUGMENT_FACTOR):
        im_c, se_c = corrupt_train(img, sen, rng) if fa else (img, sen)
        Xi, Xs = photometric(*apply_norm(nrm_p, im_c, se_c), rng)
        I.append(Xi); S.append(Xs); Y.append(y.copy())
    return np.concatenate(I), np.concatenate(S), np.concatenate(Y)

def make_val(fa, seed):                             # varian FA: val bersih + salinan val berganggu (seed lain)
    img, sen, y = RAW['val']; Xi, Xs = apply_norm(nrm_p, img, sen)
    if not fa: return Xi, Xs, y
    im_c, se_c = corrupt_train(img, sen, np.random.RandomState(2000 + seed)); Xi2, Xs2 = apply_norm(nrm_p, im_c, se_c)
    return np.concatenate([Xi, Xi2]), np.concatenate([Xs, Xs2]), np.concatenate([y, y])

# ---------- model: Intermediate Fusion (identik paper) + modality dropout opsional ----------
class ModalityDropout(layers.Layer):
    """Pers. (2): tiap modalitas di-drop dengan peluang p per sampel, tidak pernah keduanya. Aktif hanya saat training."""
    def __init__(self, p=0.25, **kw):
        super().__init__(**kw); self.p = float(p)
    def call(self, inputs, training=None):
        fi, fs = inputs
        if not training: return [fi, fs]
        r = tf.random.uniform(tf.shape(fi)[:1])
        m_img = tf.cast(r >= self.p, fi.dtype)[:, None]
        m_sen = tf.cast(tf.logical_or(r < self.p, r >= 2 * self.p), fs.dtype)[:, None]
        return [fi * m_img, fs * m_sen]
    def get_config(self): return {**super().get_config(), 'p': self.p}

def build_if(img_shape, n_sen, p_md):
    i = layers.Input(shape=img_shape); s = layers.Input(shape=(n_sen,)); x = i
    for f in (16, 32):
        x = layers.Conv2D(f, (3, 3), activation='relu', padding='same')(x); x = layers.MaxPooling2D((2, 2))(x)
    fi = layers.Dense(32, activation='relu')(layers.Flatten()(x))
    fs = layers.Dense(8, activation='relu')(layers.Dense(16, activation='relu')(s))
    if p_md > 0: fi, fs = ModalityDropout(p_md)([fi, fs])
    d = layers.Dropout(0.3)(layers.Dense(32, activation='relu')(layers.Concatenate()([fi, fs])))
    m = models.Model([i, s], layers.Dense(n_classes, activation='softmax')(d))
    m.compile(optimizer=tf.keras.optimizers.Adam(LR), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m

# ---------- latih (atau muat) semua varian × seed ----------
IMG_SHAPE, N_SEN = RAW['train'][0].shape[1:], RAW['train'][1].shape[1]
MODELS_R2, train_log = {}, []
t0 = time.time()
for seed in SEEDS_R2:
    for vname, cfg in VARIANTS.items():
        wpath = os.path.join(W_DIR, f"{vname.replace('+', '_')}_s{seed}.weights.h5")
        lpath = wpath.replace('.weights.h5', '_log.json')
        tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
        m = build_if(IMG_SHAPE, N_SEN, cfg['p_md'])
        if os.path.exists(wpath) and os.path.exists(lpath) and not FORCE_R2:
            m.load_weights(wpath); log = json.load(open(lpath)); print(f"   [{vname} s{seed}] dimuat dari cache")
        else:
            Xi_tr, Xs_tr, y_tr = make_train(cfg['fa'], seed); Xi_va, Xs_va, y_va = make_val(cfg['fa'], seed)
            cls = np.unique(y_tr); cw = dict(zip(cls.astype(int), compute_class_weight('balanced', classes=cls, y=y_tr)))
            h = m.fit([Xi_tr, Xs_tr], y_tr, validation_data=([Xi_va, Xs_va], y_va), epochs=EPOCHS, batch_size=BATCH_SIZE,
                      class_weight=cw, verbose=0, shuffle=True,
                      callbacks=[tf.keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True)])
            m.save_weights(wpath)
            log = {'variant': vname, 'seed': seed, 'n_train': int(len(y_tr)), 'n_val': int(len(y_va)),
                   'best_epoch': int(np.argmin(h.history['val_loss'])) + 1, 'epochs_run': len(h.history['val_loss']),
                   'best_val_loss': float(np.min(h.history['val_loss']))}
            json.dump(log, open(lpath, 'w'), indent=1)
            print(f"   [{vname} s{seed}] epoch terbaik {log['best_epoch']} / {log['epochs_run']} | n_train={log['n_train']}")
        MODELS_R2[(vname, seed)] = m; train_log.append(log)
pd.DataFrame(train_log).to_csv(os.path.join(R2_DIR, 'R2_training_log.csv'), index=False)
print(f"⏱ pelatihan/muat: {(time.time()-t0)/60:.1f} menit")

# ---------- evaluasi: gangguan uji identik R1 ----------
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
def recording_acc(y, prob, groups):
    g = pd.DataFrame(prob).assign(g=groups, y=y).groupby('g')
    return float((g['y'].first().to_numpy() == g[list(range(prob.shape[1]))].mean().to_numpy().argmax(1)).mean())
def metrics(y, p, groups):
    yp = p.argmax(1); ht, hp = hz[y], hz[yp]
    return {'Accuracy': accuracy_score(y, yp), 'Macro F1': f1_score(y, yp, average='macro', zero_division=0),
            'Recording acc.': recording_acc(y, p, groups),
            'Missed leaks': int(((ht != 'none') & (hp == 'none')).sum()),
            'False alarms': int(((ht == 'none') & (hp != 'none')).sum()),
            'Flammable→non-flammable': int(((ht == 'flammable') & (hp == 'non-flammable')).sum()),
            'Mean cost': CM_COST[y, yp].mean()}

t0 = time.time(); rows = []
DATASETS = {'internal': RAW['test'], 'external': RAW['ext']}
for dname, (img0, sen0, y0) in DATASETS.items():
    for fname, f in FAULTS.items():
        for s in LEVELS:
            img, sen = f(img0.copy(), sen0.copy(), s, np.random.RandomState(SEED_TEST))
            Xi, Xs = apply_norm(nrm_p, img, sen)
            for (vname, seed), m in MODELS_R2.items():
                rows.append({'data': dname, 'fault': fname, 'severity': s, 'model': vname, 'seed': seed,
                             **metrics(y0, m.predict([Xi, Xs], verbose=0), GROUPS[dname])})
        print(f"   {dname:8s} | {fname:28s} selesai")
R2 = pd.DataFrame(rows); R2.to_csv(os.path.join(R2_DIR, 'R2_degradation_all.csv'), index=False)
print(f"⏱ evaluasi: {(time.time()-t0)/60:.1f} menit")

# ---------- gabung dengan model paper dari R1 (pembanding) ----------
R1 = pd.read_csv(os.path.join(R1_DIR, 'R1_degradation_all.csv'))
R1 = R1[R1.model.isin(['Intermediate Fusion', 'Late Fusion', 'Camera Only', 'Sensor Only'])].copy()
R1['model'] = R1['model'].replace({'Intermediate Fusion': 'IF (paper)', 'Late Fusion': 'LF (paper)',
                                   'Camera Only': 'CO (paper)', 'Sensor Only': 'SO (paper)'}); R1['seed'] = 'paper'
ALL = pd.concat([R1, R2], ignore_index=True)
ORDER = ['IF (paper)', 'IF-retrained', 'IF+MD', 'IF+FA', 'IF+MD+FA', 'LF (paper)', 'CO (paper)', 'SO (paper)']
mean_seed = ALL.groupby(['data', 'fault', 'severity', 'model'], as_index=False).mean(numeric_only=True)
mean_seed.to_csv(os.path.join(R2_DIR, 'R2_degradation_mean_over_seeds.csv'), index=False)

# akurasi tanpa gangguan
c0 = mean_seed[(mean_seed.severity == 0) & (mean_seed.fault == FAULT_ORDER[0])]
clean = pd.concat({'Accuracy (%)': c0.pivot_table(index='model', columns='data', values='Accuracy') * 100,
                   'Recording acc. (%)': c0.pivot_table(index='model', columns='data', values='Recording acc.') * 100,
                   'Mean cost': c0.pivot_table(index='model', columns='data', values='Mean cost')}, axis=1).loc[ORDER]
print(f"\n{'='*100}\nR2. KONDISI TANPA GANGGUAN (rata-rata seed)\n{'='*100}\n{clean.round(2)}")
clean.round(4).to_csv(os.path.join(R2_DIR, 'R2_clean_performance.csv'))

# AUDC per seed -> rata-rata & SD antar-seed
_trapz = getattr(np, 'trapezoid', None) or np.trapz
audc = (ALL.sort_values('severity').groupby(['data', 'fault', 'model', 'seed'])
           .apply(lambda d: _trapz(d['Accuracy'].to_numpy(), d['severity'].to_numpy()) * 100).rename('AUDC').reset_index())
audc.to_csv(os.path.join(R2_DIR, 'R2_AUDC_all_seeds.csv'), index=False)
for dname in DATASETS:
    t = audc[audc.data == dname].pivot_table(index='fault', columns='model', values='AUDC', aggfunc='mean').loc[FAULT_ORDER, ORDER]
    t.loc['Mean (all faults)'] = t.mean()
    print(f"\n{'='*100}\nR2. AUDC (%) — data {dname} (rata-rata seed)\n{'='*100}\n{t.round(2)}")
    t.round(2).to_csv(os.path.join(R2_DIR, f'R2_AUDC_{dname}.csv'))
    if len(SEEDS_R2) > 1:
        sd = audc[(audc.data == dname) & (audc.seed != 'paper')].pivot_table(index='fault', columns='model', values='AUDC', aggfunc='std')
        sd.round(2).to_csv(os.path.join(R2_DIR, f'R2_AUDC_SD_{dname}.csv'))
    sub = mean_seed[(mean_seed.data == dname) & (mean_seed.severity == 1.0)]
    for val, nm in [('Accuracy', 'accuracy'), ('Missed leaks', 'missed_leaks'), ('False alarms', 'false_alarms'), ('Mean cost', 'cost')]:
        tt = sub.pivot_table(index='fault', columns='model', values=val).loc[FAULT_ORDER, ORDER]
        if val == 'Accuracy': tt = tt * 100
        tt.round(4).to_csv(os.path.join(R2_DIR, f'R2_{nm}_max_severity_{dname}.csv'))
        if val in ('Accuracy', 'Missed leaks'):
            print(f"\n{val} pada keparahan maksimum — data {dname}\n{tt.round(2)}")

# ---------- kurva degradasi: IF paper vs varian R2, dengan CO/SO sebagai acuan modalitas sehat ----------
sty = {'IF (paper)': ('#1f77b4', '-', 'o'), 'IF-retrained': ('#7f7f7f', '-', 'x'), 'IF+MD': ('#17becf', '-', 's'),
       'IF+FA': ('#bcbd22', '-', '^'), 'IF+MD+FA': ('#d62728', '-', 'D'),
       'CO (paper)': ('#2ca02c', '--', None), 'SO (paper)': ('#9467bd', '--', None)}
for dname in DATASETS:
    fig, axes = plt.subplots(3, 3, figsize=(13, 11), sharey=True)
    for ax, fname in zip(axes.flat, FAULT_ORDER):
        d = mean_seed[(mean_seed.data == dname) & (mean_seed.fault == fname)]
        for nm, (c, ls, mk) in sty.items():
            dd = d[d.model == nm].sort_values('severity')
            ax.plot(dd.severity, dd.Accuracy * 100, linestyle=ls, marker=mk, ms=4, color=c, label=nm, lw=1.4)
        ax.set_title(fname, fontsize=10); ax.set_xlabel('Severity', fontsize=8); ax.set_ylim(0, 102); ax.grid(alpha=0.3)
    for ax in axes[:, 0]: ax.set_ylabel('Accuracy (%)')
    axes[0, 0].legend(fontsize=7, loc='lower left')
    fig.suptitle(f'Robust training vs. baseline under simulated faults — {dname} data', fontsize=12)
    plt.tight_layout(); p = os.path.join(R2_DIR, f'R2_degradation_{dname}.png')
    fig.savefig(p, dpi=200, bbox_inches='tight'); plt.show(); print('   gambar ->', p)

print("\n✅ SEL R2 selesai. Kirim isi folder riset_lanjutan_R2 (semua CSV, R2_config.json, R2_degradation_*.png).")
