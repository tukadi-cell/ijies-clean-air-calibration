# ============================================================
# SEL R2b — LEAVE-ONE-FAULT-TYPE-OUT (LOFO) untuk IF+MD+FA
# Pertanyaan: apakah ketahanan IF+MD+FA juga berlaku untuk jenis gangguan yang TIDAK pernah dilihat saat latih?
# Untuk setiap jenis gangguan k: IF+MD+FA dilatih dengan fault augmentation TANPA gangguan k (latih & validasi),
# lalu diuji pada gangguan k (5 tingkat, data internal & eksternal; gangguan uji identik R1/R2).
# Tambahan 2 kelompok ketat (gangguan yang mirip ditahan bersama):
#   camera loss = occlusion + camera dead (pada s = 1 keduanya identik)
#   sensor loss = all channels dead + MQ-2 dead
# Syarat: SEL 1 (setup R1) dan SEL 3 (R2) sudah dijalankan di kernel ini (fungsi & data dipakai ulang).
# Tahan mati laptop: bobot tiap model disimpan; jalankan ulang -> model yang selesai dilewati.
# Keluaran -> OUT_DIR\riset_lanjutan_R2b (CSV + PNG)
# ============================================================
import os, json, time, numpy as np, pandas as pd, matplotlib.pyplot as plt, tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
import warnings; warnings.filterwarnings('ignore', message='.*Skipping variable loading for optimizer.*')

assert 'corrupt_train' in globals() and 'build_if' in globals() and 'MODELS_R2' in globals(), \
    "Jalankan dulu SEL 1 (setup R1) dan SEL 3 (R2) di kernel ini."

# ---------- KONFIGURASI R2b ----------
SEEDS_R2B  = [42]                  # seed yang juga ada di R2 (pembanding 'seen' memakai seed yang sama)
FORCE_R2B  = False
QUICK_R2B  = False                 # True = uji kode cepat (BUKAN untuk paper)
EPOCHS_B   = 2 if QUICK_R2B else EPOCHS
HOLDOUT = {f: [f] for f in FAULT_ORDER}
HOLDOUT['GROUP camera loss'] = ['Camera: occlusion', 'Camera: dead']
HOLDOUT['GROUP sensor loss'] = ['Sensor: all channels dead', 'Sensor: MQ-2 (LPG) dead']
if QUICK_R2B: HOLDOUT = dict(list(HOLDOUT.items())[:1] + list(HOLDOUT.items())[-1:]); print("⚠ QUICK_R2B=True: hanya uji kode.")

R2B_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R2b'); WB_DIR = os.path.join(R2B_DIR, 'weights')
os.makedirs(WB_DIR, exist_ok=True)
json.dump({'seeds': SEEDS_R2B, 'epochs': EPOCHS_B, 'p_md': P_MD, 'p_fault': P_FAULT, 's_min': S_MIN,
           'seed_test': SEED_TEST, 'holdout': HOLDOUT}, open(os.path.join(R2B_DIR, 'R2b_config.json'), 'w'), indent=1)

def corrupt_subset(img, sen, rng, names):
    """Sama dengan corrupt_train (R2), tetapi jenis gangguan dipilih hanya dari 'names'."""
    img, sen = img.copy(), sen.copy()
    idx = np.where(rng.random(len(img)) < P_FAULT)[0]
    kind = rng.randint(len(names), size=len(idx)); sev = rng.uniform(S_MIN, 1.0, size=len(idx))
    for k, nm in enumerate(names):
        sel, sv = idx[kind == k], sev[kind == k]
        if not len(sel): continue
        if nm in FRAME_LEVEL:
            img[sel], sen[sel] = FAULTS[nm](img[sel], sen[sel], 1.0, rng)
        else:
            for j, s in zip(sel, sv):
                a, b = FAULTS[nm](img[j:j + 1], sen[j:j + 1], float(s), rng); img[j], sen[j] = a[0], b[0]
    return img, sen

def make_train_sub(seed, names):
    img, sen, y = RAW['train']; rng = np.random.RandomState(1000 + seed)
    Xi0, Xs0 = apply_norm(nrm_p, img, sen); I, S, Y = [Xi0], [Xs0], [y]
    for _ in range(AUGMENT_FACTOR):
        Xi, Xs = photometric(*apply_norm(nrm_p, *corrupt_subset(img, sen, rng, names)), rng)
        I.append(Xi); S.append(Xs); Y.append(y.copy())
    return np.concatenate(I), np.concatenate(S), np.concatenate(Y)

def make_val_sub(seed, names):                       # gangguan yang ditahan juga TIDAK ada di validasi
    img, sen, y = RAW['val']; Xi, Xs = apply_norm(nrm_p, img, sen)
    Xi2, Xs2 = apply_norm(nrm_p, *corrupt_subset(img, sen, np.random.RandomState(2000 + seed), names))
    return np.concatenate([Xi, Xi2]), np.concatenate([Xs, Xs2]), np.concatenate([y, y])

# ---------- latih (atau muat) & uji ----------
DATASETS = {'internal': RAW['test'], 'external': RAW['ext']}
rows, logs, t0 = [], [], time.time()
for seed in SEEDS_R2B:
    for hname, held in HOLDOUT.items():
        train_names = [f for f in FAULT_ORDER if f not in held]
        tag = hname.replace(':', '').replace(' ', '_').replace('(', '').replace(')', '')
        wpath = os.path.join(WB_DIR, f'LOFO_{tag}_s{seed}.weights.h5'); lpath = wpath.replace('.weights.h5', '_log.json')
        tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
        m = build_if(IMG_SHAPE, N_SEN, P_MD)
        if os.path.exists(wpath) and os.path.exists(lpath) and not FORCE_R2B:
            m.load_weights(wpath); log = json.load(open(lpath)); print(f"   [{hname} s{seed}] dimuat dari cache")
        else:
            Xi_tr, Xs_tr, y_tr = make_train_sub(seed, train_names); Xi_va, Xs_va, y_va = make_val_sub(seed, train_names)
            cls = np.unique(y_tr); cw = dict(zip(cls.astype(int), compute_class_weight('balanced', classes=cls, y=y_tr)))
            h = m.fit([Xi_tr, Xs_tr], y_tr, validation_data=([Xi_va, Xs_va], y_va), epochs=EPOCHS_B, batch_size=BATCH_SIZE,
                      class_weight=cw, verbose=0, shuffle=True,
                      callbacks=[tf.keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True)])
            m.save_weights(wpath)
            log = {'holdout': hname, 'seed': seed, 'n_train': int(len(y_tr)),
                   'best_epoch': int(np.argmin(h.history['val_loss'])) + 1, 'epochs_run': len(h.history['val_loss']),
                   'best_val_loss': float(np.min(h.history['val_loss']))}
            json.dump(log, open(lpath, 'w'), indent=1)
            print(f"   [{hname} s{seed}] epoch terbaik {log['best_epoch']} / {log['epochs_run']}")
        logs.append(log)
        for dname, (img0, sen0, y0) in DATASETS.items():
            for target in held:                      # uji HANYA pada gangguan yang tidak pernah dilihat
                for s in LEVELS:
                    img, sen = FAULTS[target](img0.copy(), sen0.copy(), s, np.random.RandomState(SEED_TEST))
                    Xi, Xs = apply_norm(nrm_p, img, sen)
                    rows.append({'data': dname, 'holdout': hname, 'fault': target, 'severity': s, 'seed': seed,
                                 **metrics(y0, m.predict([Xi, Xs], verbose=0), GROUPS[dname])})
pd.DataFrame(logs).to_csv(os.path.join(R2B_DIR, 'R2b_training_log.csv'), index=False)
LO = pd.DataFrame(rows); LO.to_csv(os.path.join(R2B_DIR, 'R2b_degradation_all.csv'), index=False)
print(f"⏱ R2b: {(time.time()-t0)/60:.1f} menit")

# ---------- pembanding: IF+MD+FA 'seen' & IF-retrained (R2, seed sama), IF paper & modalitas sehat (R1) ----------
_trapz = getattr(np, 'trapezoid', None) or np.trapz
def audc_of(d): return _trapz(d.sort_values('severity')['Accuracy'].to_numpy(), d.sort_values('severity')['severity'].to_numpy()) * 100
R2all = pd.read_csv(os.path.join(R2_DIR, 'R2_degradation_all.csv')); R2all['seed'] = R2all['seed'].astype(str)
R1all = pd.read_csv(os.path.join(R1_DIR, 'R1_degradation_all.csv'))
seeds_s = [str(s) for s in SEEDS_R2B]
miss = [s for s in seeds_s if not ((R2all.model == 'IF+MD+FA') & (R2all.seed == s)).any()]
if miss: print(f"⚠ Seed {miss} belum ada di R2_degradation_all.csv; pembanding 'seen' hanya memakai seed yang tersedia.")

def ref(df, model, dname, fault, seeds=None):
    d = df[(df.model == model) & (df.data == dname) & (df.fault == fault)]
    if seeds is not None: d = d[d.seed.isin(seeds)]
    if not len(d): return np.nan, np.nan, np.nan
    per_seed = [audc_of(g) for _, g in (d.groupby('seed') if 'seed' in d else [(0, d)])]
    top = d[d.severity == 1.0]
    return float(np.mean(per_seed)), float(top['Accuracy'].mean() * 100), float(top['Missed leaks'].mean())

tab = []
for dname in DATASETS:
    for (hname, target), g in LO[LO.data == dname].groupby(['holdout', 'fault'], sort=False):
        a_un = np.mean([audc_of(gg) for _, gg in g.groupby('seed')]); top = g[g.severity == 1.0]
        a_seen, acc_seen, ml_seen = ref(R2all, 'IF+MD+FA', dname, target, seeds_s)
        a_ret, acc_ret, ml_ret = ref(R2all, 'IF-retrained', dname, target, seeds_s)
        a_pap = ref(R1all, 'Intermediate Fusion', dname, target)[0]
        healthy = 'Camera Only' if target.startswith('Sensor') else 'Sensor Only'
        a_hl = ref(R1all, healthy, dname, target)[0]
        gain_seen = a_seen - a_ret
        tab.append({'data': dname, 'holdout': hname, 'fault': target,
                    'AUDC IF-retrained': a_ret, 'AUDC IF+MD+FA seen': a_seen, 'AUDC IF+MD+FA unseen': a_un,
                    'Unseen - seen': a_un - a_seen, 'Unseen - retrained': a_un - a_ret,
                    'Gain retained (%)': (a_un - a_ret) / gain_seen * 100 if gain_seen > 1 else np.nan,
                    'AUDC IF (paper)': a_pap, f'AUDC healthy modality': a_hl, 'Healthy modality': healthy,
                    'Acc s=1 seen': acc_seen, 'Acc s=1 unseen': float(top['Accuracy'].mean() * 100),
                    'Missed leaks s=1 retrained': ml_ret, 'Missed leaks s=1 seen': ml_seen,
                    'Missed leaks s=1 unseen': float(top['Missed leaks'].mean())})
TAB = pd.DataFrame(tab)
for dname in DATASETS:
    t = TAB[TAB.data == dname].drop(columns='data').set_index(['holdout', 'fault'])
    t.round(2).to_csv(os.path.join(R2B_DIR, f'R2b_LOFO_{dname}.csv'))
    show = t[['AUDC IF-retrained', 'AUDC IF+MD+FA seen', 'AUDC IF+MD+FA unseen', 'Unseen - seen', 'Gain retained (%)',
              'AUDC healthy modality', 'Missed leaks s=1 seen', 'Missed leaks s=1 unseen']]
    print(f"\n{'='*110}\nR2b. LEAVE-ONE-FAULT-TYPE-OUT — data {dname} (AUDC %, rata-rata seed {SEEDS_R2B})\n{'='*110}\n{show.round(2)}")
    single = t.loc[[h for h in t.index.get_level_values(0) if not h.startswith('GROUP')]]
    print(f"Rata-rata 9 gangguan tunggal: seen {single['AUDC IF+MD+FA seen'].mean():.2f} | "
          f"unseen {single['AUDC IF+MD+FA unseen'].mean():.2f} | retrained {single['AUDC IF-retrained'].mean():.2f}")

# ---------- gambar: AUDC retrained vs unseen vs seen per gangguan ----------
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
for ax, dname in zip(axes, DATASETS):
    t = TAB[TAB.data == dname].reset_index(drop=True)
    lab = [(f + ('\n(group)' if h.startswith('GROUP') else '')).replace('Sensor: ', 'S: ').replace('Camera: ', 'C: ')
           for h, f in zip(t.holdout, t.fault)]
    x = np.arange(len(t)); w = 0.27
    ax.bar(x - w, t['AUDC IF-retrained'], w, label='IF-retrained (no robust training)', color='#7f7f7f')
    ax.bar(x,     t['AUDC IF+MD+FA unseen'], w, label='IF+MD+FA, fault unseen in training', color='#ff9896')
    ax.bar(x + w, t['AUDC IF+MD+FA seen'], w, label='IF+MD+FA, fault seen in training', color='#d62728')
    ax.scatter(x, t['AUDC healthy modality'], marker='_', s=300, color='k', zorder=3, label='Healthy single modality')
    ax.set_xticks(x); ax.set_xticklabels(lab, rotation=60, ha='right', fontsize=8)
    ax.set_title(f'{dname} data'); ax.set_ylim(0, 102); ax.grid(axis='y', alpha=0.3)
axes[0].set_ylabel('AUDC (%)'); axes[0].legend(fontsize=8, loc='lower left')
fig.suptitle('Leave-one-fault-type-out evaluation of IF+MD+FA', fontsize=12)
plt.tight_layout(); p = os.path.join(R2B_DIR, 'R2b_LOFO_AUDC.png'); fig.savefig(p, dpi=200, bbox_inches='tight'); plt.show()
print('   gambar ->', p)
print("\n✅ SEL R2b selesai. Kirim isi folder riset_lanjutan_R2b (CSV, R2b_config.json, R2b_LOFO_AUDC.png).")
