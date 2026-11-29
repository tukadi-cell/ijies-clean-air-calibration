# ============================================================
# SEL R10b — GATE KETIDAKPASTIAN PADA GANGGUAN YANG TIDAK DIANTISIPASI (model leave-one-fault-type-out)
# Latar: di R10, softmax / MC dropout / ensemble IF+MD+FA mengenali kamera mati dengan baik (AUROC ≈ 0,98–1,00),
#   tetapi model itu DILATIH dengan gangguan yang sama (fault augmentation). Pertanyaan yang adil:
#   apakah ketidakpastian model tetap mengenali gangguan yang TIDAK PERNAH dilihat model (model LOFO)?
# Untuk setiap gangguan, model LOFO yang tidak melihat gangguan itu dipakai:
#   indikator softmax (1 − max p) dan MC dropout entropy (T = 20, modality dropout dimatikan);
#   gate: prediksi dipakai bila ketidakpastian ≤ persentil ke-95 validasi sehat model LOFO itu, selain itu eskalasi.
# Pembanding: DM v3 dengan model LOFO yang sama (A, dan konfigurasi final IREA: internal S, holdout S+B).
# Tidak ada model yang dilatih ulang.
# Syarat: jalankan SETELAH SEL R10 di kernel yang sama.
# Keluaran -> OUT_DIR\riset_lanjutan_R10 (R10b_*.csv)
# ============================================================
import os, time, numpy as np, pandas as pd, tensorflow as tf
from sklearn.metrics import roc_auc_score

need = ['entropy', 'GATE_PCT', 'T_MC', 'LOFO_M', 'lofo_key', 'FAULTS', 'FAULT_ORDER', 'LEVELS', 'RAW', 'SEED_TEST', 'predict_all',
        'apply_norm', 'nrm_p', 'FUSION', 'smooth_P', 'decide_c', 'SEL_D', 'THR', 'T_VAL', 'T_BG', 'W_FINAL', 'pol_metrics',
        'hz_err', 'CM_COST', 'ORD', 'EXT', 'background_ref', 'sensor_bg', 'summarise', 'R10_DIR', 'FRAME_H', 'FRAME_W']
miss = [k for k in need if k not in globals()]
assert not miss, f"Jalankan dulu SEL R10 (dan R78) di kernel ini. Belum ada: {miss}"
t0 = time.time()

def mc_of(m, Xi, Xs):
    mdl = [l for l in m.layers if l.__class__.__name__ == 'ModalityDropout']; old = [l.p for l in mdl]
    for l in mdl: l.p = 0.0
    try:
        tf.keras.utils.set_random_seed(123)
        S = np.stack([m([tf.constant(Xi), tf.constant(Xs)], training=True).numpy() for _ in range(T_MC)])
    finally:
        for l, p in zip(mdl, old): l.p = p
    return S.mean(0)

# ambang gate per model LOFO dari validasi sehat
Xv = apply_norm(nrm_p, RAW['val'][0], RAW['val'][1]); GT = {}
for h, m in LOFO_M.items():
    Pv = m.predict(list(Xv), verbose=0, batch_size=512); Pmc = mc_of(m, *Xv)
    GT[h] = {'softmax': float(np.percentile(1 - Pv.max(1), GATE_PCT)), 'mc': float(np.percentile(entropy(Pmc), GATE_PCT))}
print('Ambang gate per model LOFO:', {k: {a: round(b, 4) for a, b in v.items()} for k, v in GT.items()})

drow, prow = [], []
SETS = [('internal', RAW['test'], background_ref, sensor_bg, ORD['internal'], [('A', 1, T_VAL[1]), ('final (S)', W_FINAL, T_VAL[W_FINAL])]),
        ('external', (EXT['none'][0], EXT['none'][1], RAW['ext'][2]), EXT['none'][2], EXT['none'][3], ORD['external'],
         [('A', 1, dict(THR)), ('final (S+B)', W_FINAL, T_BG[('train', W_FINAL)])])]
for dname, (img0, sen0, y0), bref, sref, (order, groups), dm_cfgs in SETS:
    old = (bg, ZERO_PPM); bg = bref.reshape(FRAME_H, FRAME_W).astype(np.float32); ZERO_PPM = -sref
    try:
        for fname, f in FAULTS.items():
            h = lofo_key(fname)
            if h not in LOFO_M: continue
            m = LOFO_M[h]; lk = f'LOFO {h}'; base = None
            for s in LEVELS:
                img, sen = f(img0.copy(), sen0.copy(), s, np.random.RandomState(SEED_TEST))
                Xi, Xs = apply_norm(nrm_p, img, sen)
                P = predict_all(Xi, Xs, {**FUSION, lk: (m, 'r2')})
                Psm = P[lk]; Pmc = mc_of(m, Xi, Xs)
                U = {'softmax': 1 - Psm.max(1), 'mc': entropy(Pmc)}
                if s == 0: base = U
                if s == 1.0:
                    lab = np.r_[np.zeros(len(y0)), np.ones(len(y0))]
                    for k, nm in (('softmax', 'softmax (1-max p), unseen'), ('mc', 'MC dropout entropy, unseen')):
                        drow.append({'data': dname, 'fault': fname, 'indicator': nm, 'AUROC': roc_auc_score(lab, np.r_[base[k], U[k]])})
                for k, nm, Pk in (('softmax', 'Softmax gate (unseen)', Psm), ('mc', 'MC dropout gate (unseen)', Pmc)):
                    yp = Pk.argmax(1); esc = U[k] > GT[h][k]; al = np.zeros(len(y0), bool)
                    prow.append({'data': dname, 'config': 'gate', 'fault': fname, 'severity': s, 'policy': nm, **pol_metrics(y0, yp, esc, al),
                                 **hz_err(y0, yp, esc), 'Cost of decided frames (per frame)': np.where(esc, 0.0, CM_COST[y0, yp]).mean(),
                                 'Escalation fraction': esc.mean()})
                for cname, W, thr in dm_cfgs:
                    Ps = smooth_P(P, order, groups, W); yp, esc, al = decide_c(Ps, lk, SEL_D, thr)
                    prow.append({'data': dname, 'config': cname, 'fault': fname, 'severity': s, 'policy': 'DM v3 (IF+MD+FA unseen)',
                                 **pol_metrics(y0, yp, esc, al), **hz_err(y0, yp, esc),
                                 'Cost of decided frames (per frame)': np.where(esc, 0.0, CM_COST[y0, yp]).mean(), 'Escalation fraction': esc.mean()})
            print(f"   {dname:8s} | {fname:28s} selesai ({(time.time() - t0) / 60:.1f} menit)")
    finally:
        bg, ZERO_PPM = old

D10B = pd.DataFrame(drow); P10B = pd.DataFrame(prow)
D10B.to_csv(os.path.join(R10_DIR, 'R10b_auroc_unseen_all.csv'), index=False); P10B.to_csv(os.path.join(R10_DIR, 'R10b_policy_all.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
for dname in ['internal', 'external']:
    t = D10B[D10B.data == dname].pivot_table(index='fault', columns='indicator', values='AUROC').reindex(FAULT_ORDER)
    t.loc['Mean (all faults)'] = t.mean(); tag = 'holdout' if dname == 'external' else dname
    t.round(3).to_csv(os.path.join(R10_DIR, f'R10b_auroc_unseen_{tag}.csv'))
    print(f"\n{'='*110}\nR10b. AUROC s = 1, MODEL TANPA GANGGUAN TERSEBUT — {tag.upper()}\n{'='*110}\n{t.round(2).to_string()}")
S10B = summarise(P10B, ['data', 'config', 'policy']); S10B['data'] = S10B['data'].replace({'external': 'holdout'})
S10B.round(3).to_csv(os.path.join(R10_DIR, 'R10b_decision_summary_unseen.csv'), index=False)
print(f"\n{'='*130}\nR10b. KEPUTUSAN PADA GANGGUAN YANG TIDAK DIANTISIPASI\n{'='*130}\n{S10B.round(2).to_string(index=False)}")
print(f"⏱ R10b: {(time.time() - t0) / 60:.1f} menit\n✅ SEL R10b selesai. File: R10b_auroc_unseen_*.csv, R10b_decision_summary_unseen.csv.")
