# ============================================================
# SEL R4e — SIMULASI GANGGUAN KAMERA YANG LEBIH REALISTIS (tanpa data baru, tanpa latih ulang)
# Pertanyaan: apakah kegagalan autoencoder kamera (AUROC 0,00 untuk lensa tertutup/kamera mati) hanya artefak
# simulasi, karena frame yang diganti background tidak mengandung noise sensor sama sekali?
# Varian gangguan baru (tingkat s = 0,25 … 1):
#   Occlusion + noise    : proporsi s lebar frame (dari kiri) = background + noise piksel nyata
#   Covered lens + noise : proporsi s frame = background + noise (lensa tertutup penutup bersuhu sama dengan latar)
#   Covered lens, +2 °C  : proporsi s frame = background + 2 °C + noise (penutup lebih hangat dari latar)
#   Frozen frame         : proporsi s frame diganti frame pertama rekaman yang sama (kamera macet)
# Noise piksel = simpangan baku temporal tiap piksel dari rekaman background internal (data lama).
# Dibandingkan dengan versi asli (Occlusion, Camera dead) dari R1/R4.
# Syarat: SEL 1, SEL 3 (R2), SEL R4, R4b, R4c, dan R4d sudah dijalankan di kernel ini.
# Keluaran -> OUT_DIR\riset_lanjutan_R4e (CSV)
# ============================================================
import os, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
assert all(k in globals() for k in ['decide_v3f', 'SEL_D', 'THR', 'predict_all', 'pol_metrics', 'FUSION', 'GROUPS', 'MODELS_R2']), \
    "Jalankan dulu SEL 1, SEL 3 (R2), SEL R4, R4b, R4c, dan R4d di kernel ini."
R4E_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R4e'); os.makedirs(R4E_DIR, exist_ok=True)
SEED_E = 0

# ---------- noise piksel dari rekaman background internal ----------
bgf = sorted(glob.glob(os.path.join(BASE_DIR, BACKGROUND_LABEL, 'images', '*.npy')))
assert len(bgf) >= 10, f"Frame background internal tidak ditemukan di {os.path.join(BASE_DIR, BACKGROUND_LABEL, 'images')}"
BGS = np.stack([np.load(p).reshape(FRAME_H, FRAME_W) for p in bgf]).astype(np.float32)
SIG = BGS.std(0) + 1e-3                                  # simpangan baku temporal per piksel (°C)
print(f"Noise piksel background: median {np.median(SIG):.3f} °C (min {SIG.min():.3f}, maks {SIG.max():.3f}) dari {len(bgf)} frame")
pd.Series({'frames': len(bgf), 'sigma_median_C': float(np.median(SIG)), 'sigma_min_C': float(SIG.min()), 'sigma_max_C': float(SIG.max())}).to_csv(
    os.path.join(R4E_DIR, 'R4e_noise_stats.csv'), header=['value'])

def first_frame_idx(groups):
    first = {}; idx = np.empty(len(groups), int)
    for i, g in enumerate(groups):
        if g not in first: first[g] = i
        idx[i] = first[g]
    return idx
def f_occ_noise(img, sen, s, rng, grp):
    dT = img[..., 0].copy(); w = int(round(s * FRAME_W))
    if w: dT[:, :, :w] = rng.normal(0, 1, (len(dT), FRAME_H, w)) * SIG[None, :, :w]
    return rebuild(dT), sen
def _frames(img, sen, s, rng, off):
    dT = img[..., 0].copy(); m = rng.random(len(dT)) < s
    dT[m] = off + rng.normal(0, 1, (m.sum(), FRAME_H, FRAME_W)) * SIG[None]
    return rebuild(dT), sen
def f_cover_noise(img, sen, s, rng, grp): return _frames(img, sen, s, rng, 0.0)
def f_cover_warm(img, sen, s, rng, grp):  return _frames(img, sen, s, rng, 2.0)
def f_frozen(img, sen, s, rng, grp):
    dT = img[..., 0].copy(); m = rng.random(len(dT)) < s; ff = first_frame_idx(grp)
    dT[m] = dT[ff[m]]
    return rebuild(dT), sen
NEW = {'Camera: occlusion + noise': f_occ_noise, 'Camera: covered lens + noise': f_cover_noise,
       'Camera: covered lens, +2 °C': f_cover_warm, 'Camera: frozen frame': f_frozen}
ORIG = {'Camera: occlusion': FAULTS['Camera: occlusion'], 'Camera: dead': FAULTS['Camera: dead']}

SEEDS_E = sorted({s for (v, s) in MODELS_R2 if v == 'IF+MD+FA'})
FM = {**FUSION, **{f'IF+MD+FA s{s}': (MODELS_R2[('IF+MD+FA', s)], 'r2') for s in SEEDS_E}}
rows, drows = [], []
for dname, (img0, sen0, y0) in {'internal': RAW['test'], 'external': RAW['ext']}.items():
    grp = GROUPS[dname]; base = None
    for fname, f in {**ORIG, **NEW}.items():
        for s in LEVELS:
            rng = np.random.RandomState(SEED_E)
            img, sen = (f(img0.copy(), sen0.copy(), s, rng) if fname in ORIG else f(img0.copy(), sen0.copy(), s, rng, grp))
            P = predict_all(*apply_norm(nrm_p, img, sen), FM)
            if s == 0 and base is None: base = P
            pol = {'IF paper': (P['IF paper'].argmax(1), None), 'Camera Only': (P['CO'].argmax(1), None),
                   'DM v3 (IF+MD+FA)': decide_v3f(P, 'IF+MD+FA', SEL_D)}
            for sd in SEEDS_E: pol[f'_IF+MD+FA s{sd}'] = (P[f'IF+MD+FA s{sd}'].argmax(1), None)
            for nm, v in pol.items():
                yp, esc, al = (v[0], np.zeros(len(y0), bool), np.zeros(len(y0), bool)) if v[1] is None else v
                rows.append({'data': dname, 'fault': fname, 'severity': s, 'policy': nm, **pol_metrics(y0, yp, esc, al)})
            if s > 0:
                for ind in ['cam', 'cons']:
                    sc = np.r_[base[ind], P[ind]]; lab = np.r_[np.zeros(len(y0)), np.ones(len(y0))]
                    thr = THR[('cam', CAM_PCT)] if ind == 'cam' else THR[('cons', SEL_D['cons'])]
                    drows.append({'data': dname, 'fault': fname, 'severity': s, 'indicator': ind,
                                  'AUROC': roc_auc_score(lab, sc), 'Flag rate (%)': (P[ind] > thr).mean() * 100})
        print(f"   {dname:8s} | {fname:30s} selesai")
RES = pd.DataFrame(rows); RES.to_csv(os.path.join(R4E_DIR, 'R4e_policy_all.csv'), index=False)
DT = pd.DataFrame(drows); DT.to_csv(os.path.join(R4E_DIR, 'R4e_detector_all.csv'), index=False)

ORDER = list(ORIG) + list(NEW)
det = DT[DT.severity == 1.0].pivot_table(index='fault', columns=['data', 'indicator'], values='AUROC').loc[ORDER].round(3)
det.to_csv(os.path.join(R4E_DIR, 'R4e_detector_s1.csv')); print(f"\n{'='*100}\nR4e. AUROC pada s = 1 (cam = AE kamera, cons = konsistensi)\n{'='*100}\n{det}")
_trapz = getattr(np, 'trapezoid', None) or np.trapz
def area(g, col): g = g.sort_values('severity'); return _trapz(g[col].to_numpy(), g['severity'].to_numpy())
summ = []
for (dname, fname), g in RES.groupby(['data', 'fault']):
    top = g[g.severity == 1.0]
    r = {'data': dname, 'fault': fname}
    for nm in ['IF paper', 'Camera Only', 'DM v3 (IF+MD+FA)']:
        gg = g[g.policy == nm]; r[f'AUDC {nm} (%)'] = area(gg, 'Accuracy (escalated = wrong)') * 100
        r[f'Missed s=1 {nm}'] = int(top[top.policy == nm]['Missed leaks'].iloc[0])
    sd = g[g.policy.str.startswith('_IF+MD+FA')]
    au = [area(sd[sd.policy == p], 'Accuracy (escalated = wrong)') * 100 for p in sd.policy.unique()]
    r['AUDC IF+MD+FA mean (%)'] = np.mean(au); r['AUDC IF+MD+FA SD'] = np.std(au, ddof=1) if len(au) > 1 else np.nan
    r['Missed s=1 IF+MD+FA mean'] = top[top.policy.str.startswith('_IF+MD+FA')]['Missed leaks'].mean()
    summ.append(r)
S = pd.DataFrame(summ).set_index(['data', 'fault']); S = S.loc[[(d, f) for d in ['internal', 'external'] for f in ORDER]].round(2)
S.to_csv(os.path.join(R4E_DIR, 'R4e_summary.csv')); print(f"\n{'='*100}\nR4e. Ringkasan kinerja\n{'='*100}\n{S.to_string()}")
print(f"\n✅ SEL R4e selesai. Kirim isi folder {R4E_DIR}.")
