# ============================================================
# SEL R14 — PAKET REPRODUKSI: (a) undian gangguan (hash + mask), (b) keputusan per frame (IF+MD+FA seed 42)
# Tidak ada model yang dilatih ulang. Syarat: setelah SEL R78 di kernel yang sama.
# ============================================================
import hashlib
R14_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R14'); os.makedirs(R14_DIR, exist_ok=True)
SETS = {'internal': (RAW['test'][0], RAW['test'][1], RAW['test'][2], background_ref, sensor_bg),
        'holdout':  (RAW['ext'][0], RAW['ext'][1], RAW['ext'][2], background_ref, sensor_bg)}
# ---------- (a) undian gangguan ----------
hrows, masks = [], {}
for dname, (i0, s0, y0, bref, sref) in SETS.items():
    bg = bref.reshape(FRAME_H, FRAME_W).astype(np.float32); ZERO_PPM = -sref
    for fname, f in FAULTS.items():
        for s in LEVELS:
            if s == 0: continue
            img, sen = f(i0.copy(), s0.copy(), s, np.random.RandomState(SEED_TEST))
            dimg = np.abs(img - i0) > 1e-6; dsen = np.abs(sen - s0) > 1e-9
            key = f"{dname}|{fname}|{s}"
            masks[key + '|frames'] = np.packbits(dimg.reshape(len(img), -1).any(1) | dsen.any(1))
            masks[key + '|pixels'] = np.packbits(dimg[..., 0].reshape(-1))
            hrows.append({'data': dname, 'fault': fname, 'severity': s, 'seed': SEED_TEST, 'frames': len(img),
                          'frames changed': int((dimg.reshape(len(img), -1).any(1) | dsen.any(1)).sum()),
                          'sha256 corrupted image (float32)': hashlib.sha256(img.astype(np.float32).tobytes()).hexdigest(),
                          'sha256 corrupted sensors (float32)': hashlib.sha256(sen.astype(np.float32).tobytes()).hexdigest()})
pd.DataFrame(hrows).to_csv(os.path.join(R14_DIR, 'R14_fault_draws.csv'), index=False)
np.savez_compressed(os.path.join(R14_DIR, 'R14_fault_masks.npz'), **{k.replace('|', '__').replace(' ', '_').replace(':', ''): v for k, v in masks.items()})
print('undian gangguan:', len(hrows))
# ---------- (b) keputusan per frame ----------
G_INT = GROUPS['internal']; G_HO = G_EXT
CFGS = {'internal': [('A', 1, T_VAL[1], 'none'), ('S', W_FINAL, T_VAL[W_FINAL], 'none')],
        'holdout': [('A', 1, dict(THR), 'none'), ('S', W_FINAL, T_VAL[W_FINAL], 'none'),
                    ('S+B', W_FINAL, T_BG[('train', W_FINAL)], 'none'), ('S+D', W_FINAL, T_BG[('reref', W_FINAL)], 'camera+sensor')]}
out = []
for dname in ['internal', 'holdout']:
    y0 = SETS[dname][2]; order, groups = ORD['internal' if dname == 'internal' else 'external']
    recs = G_INT if dname == 'internal' else G_HO
    for calib in sorted({c[3] for c in CFGS[dname]}):
        if dname == 'internal': i0, s0, bref, sref = RAW['test'][0], RAW['test'][1], background_ref, sensor_bg
        else: i0, s0, bref, sref = EXT[calib]
        bg = bref.reshape(FRAME_H, FRAME_W).astype(np.float32); ZERO_PPM = -sref
        for fname, f in [('healthy', None)] + list(FAULTS.items()):
            img, sen = (i0, s0) if f is None else f(i0.copy(), s0.copy(), 1.0, np.random.RandomState(SEED_TEST))
            P0 = predict_all(*apply_norm(nrm_p, img, sen), {'IF+MD+FA': FUSION['IF+MD+FA']})
            for cname, W, thr, cb in CFGS[dname]:
                if cb != calib: continue
                P = smooth_P(P0, order, groups, W); yp, esc, alert = decide_c(P, 'IF+MD+FA', SEL_D, thr)
                dec = np.where(esc, 'ESCALATE', np.array(class_names)[yp])
                out.append(pd.DataFrame({'data': dname, 'config': cname, 'fault': fname, 'severity': 0.0 if f is None else 1.0,
                    'recording': recs, 'frame order (s)': np.round(order, 3), 'true class': np.array(class_names)[y0],
                    'decision': dec, 'maintenance alert': alert.astype(int),
                    'camera flag': (P['cam'] > thr[('cam', CAM_PCT)]).astype(int), 'sensor flag': (P['sen'] > thr[('sen', SEL_D['sen'])]).astype(int),
                    'consistency flag': (P['cons'] > thr[('cons', SEL_D['cons'])]).astype(int)}))
PF = pd.concat(out, ignore_index=True)
PF.to_csv(os.path.join(R14_DIR, 'R14_per_frame_decisions.csv.gz'), index=False, compression='gzip')
# kontrol terhadap R78 (missed leaks s=1 per konfigurasi)
HZn = dict(zip(class_names, [HAZARD[c] for c in class_names]))
chk = PF[PF.severity == 1].assign(miss=lambda d: (d['true class'].map(HZn) != 'none') & (d.decision.map(HZn.get).fillna('esc') == 'none'))
print(chk.groupby(['data', 'config']).miss.sum())
print('per-frame rows', len(PF))
