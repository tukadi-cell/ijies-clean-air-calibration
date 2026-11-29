# ============================================================
# SEL R4 — DETEKTOR GANGGUAN + DEGRADED MODE (Bagian 2.6 draf)
# 1) Dua autoencoder dilatih HANYA pada data latih sehat: kamera (conv AE) & sensor (dense AE).
#    Skor = galat rekonstruksi; ambang = persentil (95 & 99) skor pada validasi sehat. -> tidak bergantung jenis gangguan.
# 2) Indikator tambahan (perluasan 2.6): konsistensi antar-modalitas = |P(gas|kamera) - P(gas|sensor)| dari
#    Camera Only & Sensor Only paper; ambang dari validasi sehat. Menangkap kasus yang tidak terlihat sebagai anomali
#    (mis. kamera mati = frame background, identik dengan udara bersih).
# 3) Kebijakan keputusan per frame (degraded mode):
#    normal     : tidak ada flag -> prediksi model fusi
#    degraded   : hanya kamera ter-flag -> Sensor Only; hanya sensor ter-flag -> Camera Only (+ maintenance alert)
#    escalation : kedua modalitas ter-flag, ATAU keyakinan < tau, ATAU (opsional) inkonsistensi -> ditunda ke operator
#    tau = persentil ke-1 keyakinan model fusi pada validasi sehat.
# 4) Skenario 'unseen': model fusi = model R2b yang TIDAK melihat gangguan tsb (bila bobot R2b ada).
# Syarat: SEL 1 (setup R1) dan SEL 3 (R2) sudah dijalankan di kernel ini. Tidak perlu menjalankan R2b lagi.
# Keluaran -> OUT_DIR\riset_lanjutan_R4 (CSV + PNG)
# ============================================================
import os, json, time, numpy as np, pandas as pd, matplotlib.pyplot as plt, tensorflow as tf
from sklearn.metrics import roc_auc_score
from tensorflow.keras import layers, models
import warnings; warnings.filterwarnings('ignore', message='.*Skipping variable loading for optimizer.*')

assert 'MODELS_P' in globals() and 'MODELS_R2' in globals() and 'FAULTS' in globals(), \
    "Jalankan dulu SEL 1 (setup R1) dan SEL 3 (R2) di kernel ini."

# ---------- KONFIGURASI R4 ----------
SEED_R4   = 42                     # seed IF+MD+FA (R2) & model R2b yang dipakai
TH_PCTS   = [95, 99]               # persentil ambang detektor pada validasi sehat (95 = draf 2.6)
TAU_PCT   = 1                      # tau = persentil ke-1 keyakinan model fusi pada validasi sehat
C_ESC     = 1.0                    # biaya satu frame yang dieskalasi ke operator (= biaya false alarm)
FORCE_R4  = False
QUICK_R4  = False                  # True = uji kode cepat (BUKAN untuk paper)
AE_EPOCHS, AE_PATIENCE, AE_BATCH = (3, 2, 32) if QUICK_R4 else (100, 10, 32)
R4_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R4'); os.makedirs(R4_DIR, exist_ok=True)
R2B_W  = os.path.join(OUT_DIR, 'riset_lanjutan_R2b', 'weights')
json.dump({'seed': SEED_R4, 'th_pcts': TH_PCTS, 'tau_pct': TAU_PCT, 'c_esc': C_ESC, 'ae_epochs': AE_EPOCHS,
           'ae_patience': AE_PATIENCE, 'seed_test': SEED_TEST}, open(os.path.join(R4_DIR, 'R4_config.json'), 'w'), indent=1)
assert ('IF+MD+FA', SEED_R4) in MODELS_R2, f"Model IF+MD+FA seed {SEED_R4} tidak ada di MODELS_R2."
if 'val' not in RAW: RAW['val'] = cached_arrays(split_dfs['val'], 'val')
tf.keras.utils.set_random_seed(SEED_R4)

# ---------- 1) autoencoder (data sehat saja) ----------
def build_cam_ae(shape):
    i = layers.Input(shape=shape)
    x = layers.MaxPooling2D(2)(layers.Conv2D(16, 3, activation='relu', padding='same')(i))
    x = layers.MaxPooling2D(2)(layers.Conv2D(8, 3, activation='relu', padding='same')(x))
    x = layers.UpSampling2D(2)(layers.Conv2D(8, 3, activation='relu', padding='same')(x))
    x = layers.UpSampling2D(2)(layers.Conv2D(16, 3, activation='relu', padding='same')(x))
    m = models.Model(i, layers.Conv2D(shape[-1], 3, activation='sigmoid', padding='same')(x))
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='mse'); return m
def build_sen_ae(n):
    i = layers.Input(shape=(n,))
    x = layers.Dense(8, activation='relu')(i); x = layers.Dense(2)(x); x = layers.Dense(8, activation='relu')(x)
    m = models.Model(i, layers.Dense(n)(x)); m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='mse'); return m

Xi_tr, Xs_tr = apply_norm(nrm_p, RAW['train'][0], RAW['train'][1])
Xi_va, Xs_va = apply_norm(nrm_p, RAW['val'][0], RAW['val'][1])
AE = {}
for nm, builder, Xtr, Xva in [('cam', lambda: build_cam_ae(Xi_tr.shape[1:]), Xi_tr, Xi_va),
                              ('sen', lambda: build_sen_ae(Xs_tr.shape[1]), Xs_tr, Xs_va)]:
    m = builder(); w = os.path.join(R4_DIR, f'AE_{nm}_s{SEED_R4}.weights.h5')
    if os.path.exists(w) and not FORCE_R4: m.load_weights(w); print(f"   AE {nm}: dimuat dari cache")
    else:
        h = m.fit(Xtr, Xtr, validation_data=(Xva, Xva), epochs=AE_EPOCHS, batch_size=AE_BATCH, verbose=0, shuffle=True,
                  callbacks=[tf.keras.callbacks.EarlyStopping(patience=AE_PATIENCE, restore_best_weights=True)])
        m.save_weights(w); print(f"   AE {nm}: epoch terbaik {int(np.argmin(h.history['val_loss'])) + 1} / {len(h.history['val_loss'])}")
    AE[nm] = m
def ae_score(nm, X):
    R = AE[nm].predict(X, verbose=0, batch_size=256)
    return ((X - R) ** 2).reshape(len(X), -1).mean(1)

CLEAN = [i for i, c in enumerate(class_names) if HAZARD[c] == 'none'][0]
def p_gas(P): return 1.0 - P[:, CLEAN]
def predict_all(Xi, Xs, fusion_models):
    out = {'CO': MODELS_P['Camera Only'].predict(inputs_for('Camera Only', Xi, Xs), verbose=0),
           'SO': MODELS_P['Sensor Only'].predict(inputs_for('Sensor Only', Xi, Xs), verbose=0),
           'cam': ae_score('cam', Xi), 'sen': ae_score('sen', Xs)}
    out['cons'] = np.abs(p_gas(out['CO']) - p_gas(out['SO']))
    for k, (m, kind) in fusion_models.items():
        out[k] = m.predict(inputs_for('Intermediate Fusion', Xi, Xs) if kind == 'paper' else [Xi, Xs], verbose=0)
    return out

# ---------- model fusi yang diuji ----------
FUSION = {'IF paper': (MODELS_P['Intermediate Fusion'], 'paper'), 'IF+MD+FA': (MODELS_R2[('IF+MD+FA', SEED_R4)], 'r2')}
def lofo_key(f):
    if f in ('Camera: occlusion', 'Camera: dead'): return 'GROUP camera loss'
    if f in ('Sensor: all channels dead', 'Sensor: MQ-2 (LPG) dead'): return 'GROUP sensor loss'
    return f
LOFO_M = {}
for f in FAULT_ORDER:
    h = lofo_key(f); tag = h.replace(':', '').replace(' ', '_').replace('(', '').replace(')', '')
    w = os.path.join(R2B_W, f'LOFO_{tag}_s{SEED_R4}.weights.h5')
    if h not in LOFO_M and os.path.exists(w):
        m = build_if(IMG_SHAPE, N_SEN, P_MD); m.load_weights(w); LOFO_M[h] = m
print(f"   model R2b (unseen) dimuat: {len(LOFO_M)} -> {list(LOFO_M)}")

# ---------- ambang dari validasi sehat ----------
VAL = predict_all(Xi_va, Xs_va, {**FUSION, **{f'LOFO {h}': (m, 'r2') for h, m in LOFO_M.items()}})
TH = {p: {k: float(np.percentile(VAL[k], p)) for k in ['cam', 'sen', 'cons']} for p in TH_PCTS}
TAU = {k: float(np.percentile(VAL[k].max(1), TAU_PCT)) for k in VAL if k not in ('cam', 'sen', 'cons', 'CO', 'SO')}
json.dump({'thresholds': TH, 'tau': TAU}, open(os.path.join(R4_DIR, 'R4_thresholds.json'), 'w'), indent=1)
print("   ambang:", {p: {k: round(v, 5) for k, v in d.items()} for p, d in TH.items()})

# ---------- kebijakan keputusan ----------
hz = np.array([HAZARD[c] for c in class_names])
def decide(P, key, pct, use_cons):
    Pf = P[key]; yp = Pf.argmax(1).copy(); conf = Pf.max(1).copy()
    fc, fs = P['cam'] > TH[pct]['cam'], P['sen'] > TH[pct]['sen']
    only_c, only_s = fc & ~fs, fs & ~fc
    yp[only_c] = P['SO'][only_c].argmax(1); conf[only_c] = P['SO'][only_c].max(1)
    yp[only_s] = P['CO'][only_s].argmax(1); conf[only_s] = P['CO'][only_s].max(1)
    esc = (fc & fs) | (conf < TAU[key])
    if use_cons: esc |= (P['cons'] > TH[pct]['cons']) & ~fc & ~fs
    return yp, esc, (only_c | only_s) & ~esc
def pol_metrics(y, yp, esc, alert):
    ok = ~esc; ht, hp = hz[y], hz[yp]
    return {'Coverage': ok.mean(), 'Escalations': int(esc.sum()), 'Maintenance alerts': int(alert.sum()),
            'Accuracy (escalated = wrong)': ((yp == y) & ok).mean(),
            'Selective accuracy': (yp[ok] == y[ok]).mean() if ok.any() else np.nan,
            'Missed leaks': int(((ht != 'none') & (hp == 'none') & ok).sum()),
            'False alarms': int(((ht == 'none') & (hp != 'none') & ok).sum()),
            'Flammable→non-flammable': int(((ht == 'flammable') & (hp == 'non-flammable') & ok).sum()),
            'Mean cost': np.where(esc, C_ESC, CM_COST[y, yp]).mean()}

def policies(P, f):
    lk = f'LOFO {lofo_key(f)}'
    pol = {'IF paper': ('IF paper', None, False), 'IF+MD+FA': ('IF+MD+FA', None, False)}
    for p in TH_PCTS:
        pol[f'DM-AE p{p} (IF+MD+FA)'] = ('IF+MD+FA', p, False)
        pol[f'DM-AE+C p{p} (IF+MD+FA)'] = ('IF+MD+FA', p, True)
        pol[f'DM-AE+C p{p} (IF paper)'] = ('IF paper', p, True)
    if lk in P:
        pol['IF+MD+FA unseen'] = (lk, None, False)
        for p in TH_PCTS: pol[f'DM-AE+C p{p} (IF+MD+FA unseen)'] = (lk, p, True)
    out = {}
    for nm, (key, pct, cons) in pol.items():
        if pct is None:
            yp = P[key].argmax(1); esc = np.zeros(len(yp), bool); alert = esc.copy()
        else: yp, esc, alert = decide(P, key, pct, cons)
        out[nm] = (yp, esc, alert)
    return out

# ---------- evaluasi: 9 gangguan × 5 tingkat × 2 data ----------
t0 = time.time(); prow, drow = [], []
DATASETS = {'internal': RAW['test'], 'external': RAW['ext']}
for dname, (img0, sen0, y0) in DATASETS.items():
    base = None
    for fname, f in FAULTS.items():
        fm = {**FUSION}
        if lofo_key(fname) in LOFO_M: fm[f'LOFO {lofo_key(fname)}'] = (LOFO_M[lofo_key(fname)], 'r2')
        for s in LEVELS:
            img, sen = f(img0.copy(), sen0.copy(), s, np.random.RandomState(SEED_TEST))
            Xi, Xs = apply_norm(nrm_p, img, sen); P = predict_all(Xi, Xs, fm)
            if base is None and s == 0: base = P
            for nm, (yp, esc, alert) in policies(P, fname).items():
                prow.append({'data': dname, 'fault': fname, 'severity': s, 'policy': nm, **pol_metrics(y0, yp, esc, alert)})
            if s > 0:                                           # deteksi: frame berganggu vs frame sehat (data sama)
                for k in ['cam', 'sen', 'cons']:
                    sc = np.r_[base[k], P[k]]; lab = np.r_[np.zeros(len(y0)), np.ones(len(y0))]
                    r = {'data': dname, 'fault': fname, 'severity': s, 'indicator': k, 'AUROC': roc_auc_score(lab, sc)}
                    for p in TH_PCTS: r[f'Flag rate p{p}'] = float((P[k] > TH[p][k]).mean())
                    drow.append(r)
        print(f"   {dname:8s} | {fname:28s} selesai")
POL = pd.DataFrame(prow); POL.to_csv(os.path.join(R4_DIR, 'R4_policy_all.csv'), index=False)
DET = pd.DataFrame(drow); DET.to_csv(os.path.join(R4_DIR, 'R4_detector_all.csv'), index=False)
print(f"⏱ R4: {(time.time()-t0)/60:.1f} menit")

# ---------- ringkasan ----------
FAULT_ORDER = list(FAULTS); MAIN = ['IF paper', 'IF+MD+FA', f'DM-AE p{TH_PCTS[0]} (IF+MD+FA)', f'DM-AE+C p{TH_PCTS[0]} (IF+MD+FA)',
                                   f'DM-AE+C p{TH_PCTS[-1]} (IF+MD+FA)', 'IF+MD+FA unseen', f'DM-AE+C p{TH_PCTS[0]} (IF+MD+FA unseen)']
_trapz = getattr(np, 'trapezoid', None) or np.trapz
for dname in DATASETS:
    d = DET[DET.data == dname]
    au = d[d.severity == 1.0].pivot_table(index='fault', columns='indicator', values='AUROC').loc[FAULT_ORDER, ['cam', 'sen', 'cons']]
    fr = d[d.severity == 1.0].pivot_table(index='fault', columns='indicator', values=f'Flag rate p{TH_PCTS[0]}').loc[FAULT_ORDER, ['cam', 'sen', 'cons']]
    det = pd.concat({'AUROC (s=1)': au, f'Flag rate p{TH_PCTS[0]} (s=1)': fr}, axis=1)
    det.round(4).to_csv(os.path.join(R4_DIR, f'R4_detector_s1_{dname}.csv'))
    print(f"\n{'='*110}\nR4. DETEKSI GANGGUAN pada keparahan maksimum — data {dname} (cam = AE kamera, sen = AE sensor, cons = konsistensi)\n{'='*110}\n{det.round(3)}")
    q = POL[POL.data == dname]
    healthy = q[(q.severity == 0) & (q.fault == FAULT_ORDER[0])].set_index('policy')[
        ['Accuracy (escalated = wrong)', 'Coverage', 'Escalations', 'Maintenance alerts', 'Missed leaks', 'False alarms', 'Mean cost']]
    healthy.round(4).to_csv(os.path.join(R4_DIR, f'R4_policy_healthy_{dname}.csv'))
    print(f"\nKondisi SEHAT (beban eskalasi & alert tanpa gangguan) — data {dname}\n{healthy.round(4)}")
    pols = [p for p in MAIN if p in q.policy.unique()]
    top = q[q.severity == 1.0]
    for val, nm in [('Missed leaks', 'missed_leaks'), ('False alarms', 'false_alarms'), ('Escalations', 'escalations'), ('Mean cost', 'cost')]:
        t = top.pivot_table(index='fault', columns='policy', values=val).loc[FAULT_ORDER]
        t.round(4).to_csv(os.path.join(R4_DIR, f'R4_{nm}_max_severity_{dname}.csv'))
        if val in ('Missed leaks', 'Mean cost'):
            print(f"\n{val} pada keparahan maksimum — data {dname}\n{t[pols].round(3)}")
    area = (q.sort_values('severity').groupby(['fault', 'policy'])
              .apply(lambda g: _trapz(g['Mean cost'].to_numpy(), g['severity'].to_numpy())).unstack().loc[FAULT_ORDER])
    area.loc['Mean (all faults)'] = area.mean()
    area.round(4).to_csv(os.path.join(R4_DIR, f'R4_cost_area_{dname}.csv'))
    print(f"\nLuas di bawah kurva biaya (lebih kecil = lebih baik) — data {dname}\n{area[pols].round(3)}")

# ---------- gambar: biaya keputusan vs keparahan ----------
sty = {'IF paper': ('#1f77b4', '-', 'o'), 'IF+MD+FA': ('#d62728', '-', 'D'),
       f'DM-AE p{TH_PCTS[0]} (IF+MD+FA)': ('#ff7f0e', '--', 's'), f'DM-AE+C p{TH_PCTS[0]} (IF+MD+FA)': ('#2ca02c', '-', '^'),
       'IF+MD+FA unseen': ('#ff9896', ':', 'D'), f'DM-AE+C p{TH_PCTS[0]} (IF+MD+FA unseen)': ('#98df8a', ':', '^')}
for dname in DATASETS:
    fig, axes = plt.subplots(3, 3, figsize=(13, 11), sharey=True)
    for ax, fname in zip(axes.flat, FAULT_ORDER):
        d = POL[(POL.data == dname) & (POL.fault == fname)]
        for nm, (c, ls, mk) in sty.items():
            dd = d[d.policy == nm].sort_values('severity')
            if len(dd): ax.plot(dd.severity, dd['Mean cost'], linestyle=ls, marker=mk, ms=4, color=c, label=nm, lw=1.4)
        ax.set_title(fname, fontsize=10); ax.set_xlabel('Severity', fontsize=8); ax.grid(alpha=0.3)
    for ax in axes[:, 0]: ax.set_ylabel('Mean decision cost per frame')
    axes[0, 0].legend(fontsize=7, loc='upper left')
    fig.suptitle(f'Decision cost with fault detection and degraded mode — {dname} data', fontsize=12)
    plt.tight_layout(); p = os.path.join(R4_DIR, f'R4_cost_{dname}.png'); fig.savefig(p, dpi=200, bbox_inches='tight'); plt.show()
    print('   gambar ->', p)
print("\n✅ SEL R4 selesai. Kirim isi folder riset_lanjutan_R4 (semua CSV & JSON, R4_cost_*.png; file .weights.h5 tidak perlu).")
