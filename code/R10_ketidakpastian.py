# ============================================================
# SEL R10 — PEMBANDING BERBASIS KETIDAKPASTIAN: SOFTMAX, MC DROPOUT, DEEP ENSEMBLE
# Pertanyaan: apakah estimasi ketidakpastian model fusi (tanpa detektor terpisah) cukup untuk mengenali
#   masukan yang rusak dan mencegah kebocoran terlewat — dibandingkan detektor autoencoder + indikator konsistensi?
# Indikator per frame:
#   cam AE, sen AE, cons        = detektor naskah (R4)
#   softmax (1 − max p)         = IF+MD+FA seed 42
#   MC dropout entropy / MI     = IF+MD+FA seed 42, T = 20 lintasan dengan Dropout aktif (modality dropout DIMATIKAN)
#   ensemble entropy / MI       = rata-rata 5 model IF+MD+FA (seed 42, 1, 2, 3, 4)
# (1) Deteksi: AUROC frame berganggu (s = 1) vs frame sehat pada data yang sama (seperti Gbr. AUROC naskah).
# (2) Keputusan: "gate" ketidakpastian — prediksi dipakai bila ketidakpastian ≤ persentil ke-95 validasi sehat,
#     selain itu dieskalasi; dibandingkan dengan DM v3 (A) dan konfigurasi final IREA (internal S, holdout S+B).
# Tidak ada model yang dilatih ulang.
# Syarat: jalankan SETELAH SEL R78 (dan sebaiknya R9) di kernel yang sama.
# Keluaran -> OUT_DIR\riset_lanjutan_R10 (CSV + PNG)
# ============================================================
import os, time, numpy as np, pandas as pd, matplotlib.pyplot as plt, tensorflow as tf
from sklearn.metrics import roc_auc_score

need = ['run_block', 'summarise', 'decide_c', 'hz_err', 'smooth_P', 'T_VAL', 'T_BG', 'W_FINAL', 'MODELS_R2', 'SEEDS_R2', 'SEL_D',
        'THR', 'FAULTS', 'FAULT_ORDER', 'LEVELS', 'RAW', 'SEED_TEST', 'predict_all', 'apply_norm', 'nrm_p', 'pol_metrics',
        'CM_COST', 'ORD', 'EXT', 'background_ref', 'sensor_bg', 'FUSION', 'FRAME_H', 'FRAME_W']
miss = [k for k in need if k not in globals()]
assert not miss, f"Jalankan dulu SEL R78 (dan R7, R8 beserta prasyaratnya) di kernel ini. Belum ada: {miss}"
R10_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R10'); os.makedirs(R10_DIR, exist_ok=True)
T_MC, GATE_PCT, SEED_MC = 20, 95, 42
ENS = [s for s in SEEDS_R2 if ('IF+MD+FA', s) in MODELS_R2]
M42 = MODELS_R2[('IF+MD+FA', SEED_MC)]
MD_LAYERS = [l for l in M42.layers if l.__class__.__name__ == 'ModalityDropout']
print(f"Ensemble: {len(ENS)} model (seed {ENS}) | MC dropout: T = {T_MC}, seed {SEED_MC} | modality dropout layer: {len(MD_LAYERS)}")
t0 = time.time()

def entropy(P): return -(P * np.log(P + 1e-12)).sum(1)
def mc_predict(Xi, Xs):
    """T lintasan dengan Dropout aktif; modality dropout dimatikan (p = 0) supaya tidak menghapus modalitas."""
    old = [l.p for l in MD_LAYERS]
    for l in MD_LAYERS: l.p = 0.0
    try:
        tf.keras.utils.set_random_seed(123)
        S = np.stack([M42([tf.constant(Xi), tf.constant(Xs)], training=True).numpy() for _ in range(T_MC)])
    finally:
        for l, p in zip(MD_LAYERS, old): l.p = p
    return S                                                           # (T, n, kelas)

def uncert(Xi, Xs):
    P42 = M42.predict([Xi, Xs], verbose=0, batch_size=512)
    MC = mc_predict(Xi, Xs); Pmc = MC.mean(0)
    E = np.stack([MODELS_R2[('IF+MD+FA', s)].predict([Xi, Xs], verbose=0, batch_size=512) for s in ENS]); Pe = E.mean(0)
    return {'P_softmax': P42, 'P_mc': Pmc, 'P_ens': Pe,
            'softmax (1-max p)': 1 - P42.max(1),
            'MC dropout entropy': entropy(Pmc), 'MC dropout MI': entropy(Pmc) - np.mean([entropy(p) for p in MC], 0),
            'ensemble entropy': entropy(Pe), 'ensemble MI': entropy(Pe) - np.mean([entropy(p) for p in E], 0)}
U_KEYS = ['softmax (1-max p)', 'MC dropout entropy', 'MC dropout MI', 'ensemble entropy', 'ensemble MI']
GATES = {'Softmax gate (IF+MD+FA)': ('P_softmax', 'softmax (1-max p)'),
         'MC dropout gate': ('P_mc', 'MC dropout entropy'), 'Ensemble gate': ('P_ens', 'ensemble entropy')}

# ---------- ambang gate dari validasi sehat ----------
Uv = uncert(*apply_norm(nrm_p, RAW['val'][0], RAW['val'][1]))
G_THR = {g: float(np.percentile(Uv[u], GATE_PCT)) for g, (_, u) in GATES.items()}
print('Ambang gate (persentil ke-%d validasi sehat):' % GATE_PCT, {k: round(v, 4) for k, v in G_THR.items()})

# ---------- evaluasi ----------
drow, prow = [], []
SETS = [('internal', RAW['test'], background_ref, sensor_bg, ORD['internal'],
         [('A', 1, T_VAL[1]), ('final (S)', W_FINAL, T_VAL[W_FINAL])]),
        ('external', (EXT['none'][0], EXT['none'][1], RAW['ext'][2]), EXT['none'][2], EXT['none'][3], ORD['external'],
         [('A', 1, dict(THR)), ('final (S+B)', W_FINAL, T_BG[('train', W_FINAL)])])]
for dname, (img0, sen0, y0), bref, sref, (order, groups), dm_cfgs in SETS:
    old = (bg, ZERO_PPM); bg = bref.reshape(FRAME_H, FRAME_W).astype(np.float32); ZERO_PPM = -sref
    try:
        base = None
        for fname, f in FAULTS.items():
            for s in LEVELS:
                img, sen = f(img0.copy(), sen0.copy(), s, np.random.RandomState(SEED_TEST))
                Xi, Xs = apply_norm(nrm_p, img, sen)
                P = predict_all(Xi, Xs, FUSION); U = uncert(Xi, Xs); allk = {**{k: P[k] for k in ('cam', 'sen', 'cons')}, **U}
                if base is None and s == 0: base = allk
                if s == 1.0:                                              # (1) deteksi
                    lab = np.r_[np.zeros(len(y0)), np.ones(len(y0))]
                    for k in ['cam', 'sen', 'cons'] + U_KEYS:
                        drow.append({'data': dname, 'fault': fname, 'indicator': {'cam': 'camera AE', 'sen': 'sensor AE', 'cons': 'consistency'}.get(k, k),
                                     'AUROC': roc_auc_score(lab, np.r_[base[k], allk[k]])})
                # (2) keputusan: gate ketidakpastian
                for g, (pk, uk) in GATES.items():
                    yp = U[pk].argmax(1); esc = U[uk] > G_THR[g]; al = np.zeros(len(y0), bool)
                    prow.append({'data': dname, 'config': 'gate', 'fault': fname, 'severity': s, 'policy': g,
                                 **pol_metrics(y0, yp, esc, al), **hz_err(y0, yp, esc),
                                 'Cost of decided frames (per frame)': np.where(esc, 0.0, CM_COST[y0, yp]).mean(), 'Escalation fraction': esc.mean()})
                # DM v3 pembanding (A dan konfigurasi final IREA)
                for cname, W, thr in dm_cfgs:
                    Ps = smooth_P(P, order, groups, W); yp, esc, al = decide_c(Ps, 'IF+MD+FA', SEL_D, thr)
                    prow.append({'data': dname, 'config': cname, 'fault': fname, 'severity': s, 'policy': 'DM v3 (IF+MD+FA)',
                                 **pol_metrics(y0, yp, esc, al), **hz_err(y0, yp, esc),
                                 'Cost of decided frames (per frame)': np.where(esc, 0.0, CM_COST[y0, yp]).mean(), 'Escalation fraction': esc.mean()})
            print(f"   {dname:8s} | {fname:28s} selesai ({(time.time() - t0) / 60:.1f} menit)")
    finally:
        bg, ZERO_PPM = old

DET10 = pd.DataFrame(drow); DET10.to_csv(os.path.join(R10_DIR, 'R10_detection_auroc_all.csv'), index=False)
POL10 = pd.DataFrame(prow); POL10.to_csv(os.path.join(R10_DIR, 'R10_policy_all.csv'), index=False)

# ---------- ringkasan ----------
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
IND = ['camera AE', 'sensor AE', 'consistency'] + U_KEYS
for dname in ['internal', 'external']:
    t = DET10[DET10.data == dname].pivot_table(index='fault', columns='indicator', values='AUROC').loc[FAULT_ORDER, IND]
    t.loc['Mean (all faults)'] = t.mean()
    t.round(3).to_csv(os.path.join(R10_DIR, f"R10_auroc_{'holdout' if dname == 'external' else dname}.csv"))
    print(f"\n{'='*120}\nR10. AUROC s = 1 — {'HOLDOUT' if dname == 'external' else 'INTERNAL'}\n{'='*120}\n{t.round(2).to_string()}")
S10 = summarise(POL10, ['data', 'config', 'policy']); S10['data'] = S10['data'].replace({'external': 'holdout'})
S10.round(3).to_csv(os.path.join(R10_DIR, 'R10_decision_summary.csv'), index=False)
print(f"\n{'='*130}\nR10. KEPUTUSAN: gate ketidakpastian vs DM v3\n{'='*130}\n{S10.round(2).to_string(index=False)}")

# ---------- gambar (teks bahasa Inggris) ----------
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 8})
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for ax, dname in zip(axes, ['internal', 'external']):
    t = DET10[DET10.data == dname].pivot_table(index='fault', columns='indicator', values='AUROC').loc[FAULT_ORDER, IND]
    im = ax.imshow(t.to_numpy(), cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(IND))); ax.set_xticklabels(IND, rotation=40, ha='right'); ax.set_yticks(range(len(FAULT_ORDER))); ax.set_yticklabels(FAULT_ORDER)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]): ax.text(j, i, f'{t.iat[i, j]:.2f}', ha='center', va='center', fontsize=6.5)
    ax.set_title('Internal test set' if dname == 'internal' else 'Holdout set', fontsize=9)
fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label='AUROC (s = 1)')
p = os.path.join(R10_DIR, 'R10_auroc.png'); fig.savefig(p, dpi=300, bbox_inches='tight'); plt.show()
print(f"⏱ R10: {(time.time() - t0) / 60:.1f} menit | gambar -> {p}")
print("✅ SEL R10 selesai. File: R10_auroc_internal.csv, R10_auroc_holdout.csv, R10_decision_summary.csv, R10_auroc.png.")
