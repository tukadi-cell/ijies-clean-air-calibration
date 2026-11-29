# ============================================================
# SEL R4c — DEGRADED MODE v3 (aturan asimetris konservatif) + KALIBRASI ULANG BASELINE SESI EKSTERNAL
# A) Aturan v3: bila kedua modalitas bertentangan soal ada/tidaknya gas, sistem TIDAK PERNAH memutuskan
#    "tidak ada bahaya". Modalitas yang tidak ter-flag & menunjukkan gas -> diikuti (alarm, tanpa eskalasi);
#    modalitas yang tidak ter-flag menunjukkan udara bersih sementara yang lain menunjukkan gas -> eskalasi.
#    Tanpa flag & bertentangan: fusi menunjukkan gas -> alarm; fusi menunjukkan udara bersih -> eskalasi.
#    Titik kerja v3 dipilih pada validasi berganggu (seperti R4b), bukan pada data uji.
# B) Kalibrasi ulang: background kamera & sensor sesi eksternal dihitung dari subfolder 'background' di folder
#    eksternal (rekaman udara bersih, bukan data uji), lalu array eksternal disusun ulang dengan baseline itu.
#    Varian: none (seperti paper) | sensor (baseline sensor saja) | camera+sensor. Normalisasi, model, dan
#    ambang detektor TETAP dari data latih/validasi internal.
# Syarat: SEL 1, SEL 3 (R2), SEL R4, dan SEL R4b sudah dijalankan di kernel ini.
# Keluaran -> OUT_DIR\riset_lanjutan_R4c (CSV + PNG)
# ============================================================
import os, re, glob, json, time, itertools, numpy as np, pandas as pd, matplotlib.pyplot as plt
from datetime import datetime, timedelta
from sklearn.metrics import accuracy_score

assert all(k in globals() for k in ['decide_v2', 'SEL', 'THR', 'predict_all', 'pol_metrics', 'LOFO_M', 'ext_df']), \
    "Jalankan dulu SEL 1, SEL 3 (R2), SEL R4, dan SEL R4b di kernel ini."

# ---------- KONFIGURASI R4c ----------
SEN_PCTS_C, CONS_PCTS_C = [95, 99, 99.5], [95, 99]
GAS_P = 0.5                                   # P(gas) > 0.5 -> modalitas "menunjukkan gas"
CALIBS = ['none', 'sensor', 'camera+sensor']
R4C_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R4c'); os.makedirs(R4C_DIR, exist_ok=True)
for p in SEN_PCTS_C:  THR.setdefault(('sen', p), float(np.percentile(VAL['sen'], p)))
for p in CONS_PCTS_C: THR.setdefault(('cons', p), float(np.percentile(VAL['cons'], p)))
COMBOS_C = [dict(sen=s, cons=c) for s, c in itertools.product(SEN_PCTS_C, CONS_PCTS_C)]
def cname_c(c): return f"sen p{c['sen']} / cons p{c['cons']}"

# ---------- A) aturan v3 ----------
def decide_v3(P, key, c):
    Pf = P[key]; yp = Pf.argmax(1).copy()
    fc = P['cam'] > THR[('cam', CAM_PCT)]; fs = P['sen'] > THR[('sen', c['sen'])]; con = P['cons'] > THR[('cons', c['cons'])]
    gc, gs, gf = p_gas(P['CO']) > GAS_P, p_gas(P['SO']) > GAS_P, p_gas(Pf) > GAS_P
    yc, ys = P['CO'].argmax(1), P['SO'].argmax(1)
    esc = fc & fs; alert = np.zeros(len(yp), bool)
    oc, os_ = fc & ~fs, fs & ~fc
    # hanya kamera ter-flag -> sensor dipakai, kecuali sensor 'bersih' & kamera 'gas' (bertentangan) -> eskalasi
    use_s = oc & (~con | gs); esc |= oc & con & ~gs; yp[use_s] = ys[use_s]; alert |= oc
    # hanya sensor ter-flag -> kamera dipakai, kecuali kamera 'bersih' & sensor 'gas' (bertentangan) -> eskalasi
    use_c = os_ & (~con | gc); esc |= os_ & con & ~gc; yp[use_c] = yc[use_c]; alert |= os_
    # tanpa flag tetapi bertentangan -> fusi 'gas' diikuti (alarm), fusi 'bersih' -> eskalasi
    nf = ~fc & ~fs & con; esc |= nf & ~gf
    return yp, esc, alert & ~esc

# pilih titik kerja v3 pada validasi berganggu (seed SEED_VALSEL, sama dengan R4b)
img_v, sen_v, y_v = RAW['val']; vrows = []
for fname, f in FAULTS.items():
    for s in LEVELS:
        if s == 0 and fname != FAULT_ORDER[0]: continue
        img, sen = f(img_v.copy(), sen_v.copy(), s, np.random.RandomState(SEED_VALSEL))
        P = predict_all(*apply_norm(nrm_p, img, sen), FUSION)
        for c in COMBOS_C:
            vrows.append({'fault': 'healthy' if s == 0 else fname, 'severity': s, 'combo': cname_c(c),
                          **pol_metrics(y_v, *decide_v3(P, 'IF+MD+FA', c))})
VS = pd.DataFrame(vrows)
rank_c = (VS.groupby('combo').agg(**{'Mean cost (val, all faults)': ('Mean cost', 'mean'), 'Escalations (val, all faults)': ('Escalations', 'mean')})
          .join(VS[VS.fault == 'healthy'].set_index('combo')[['Coverage', 'Maintenance alerts', 'Mean cost']].rename(columns=lambda k: f'{k} (val, healthy)'))
          .sort_values(['Mean cost (val, all faults)', 'Escalations (val, all faults)']))
rank_c.round(4).to_csv(os.path.join(R4C_DIR, 'R4c_selection_validation.csv'))
SEL_C = [c for c in COMBOS_C if cname_c(c) == rank_c.index[0]][0]
print(f"{'='*100}\nR4c. PEMILIHAN TITIK KERJA v3 (validasi berganggu)\n{'='*100}\n{rank_c.round(4)}\n→ v3 terpilih: {cname_c(SEL_C)} | v2 (R4b): {SEL_NAME}")

# ---------- B) baseline sesi eksternal dari subfolder 'background' ----------
def npy_time(p):
    m = re.search(r'_(\d{8})_(\d{6})_(\d+)\.npy$', os.path.basename(p))
    return datetime.strptime(m.group(1) + m.group(2) + m.group(3).ljust(6, '0')[:6], '%Y%m%d%H%M%S%f') if m else None
ebg_dir = os.path.join(EXTERNAL_DIR, BACKGROUND_LABEL)
ebg_files = sorted(glob.glob(os.path.join(ebg_dir, 'images', '*.npy')))
assert ebg_files, f"Tidak ada .npy di {ebg_dir}\\images"
ebg_stack = np.stack([np.load(p).reshape(FRAME_H, FRAME_W) for p in ebg_files]).astype(np.float32)
bg_ext = ebg_stack.mean(0); t_bg = [t for t in map(npy_time, ebg_files) if t]
sbg_ext = None; lp = os.path.join(ebg_dir, 'gas_raw_log.csv')
if os.path.exists(lp) and t_bg:
    lg = pd.read_csv(lp); lg['ts'] = pd.to_datetime(lg['timestamp'], errors='coerce')
    for c in SENSOR_COLS: lg[c] = pd.to_numeric(lg[c], errors='coerce')
    lg = lg[(lg.ts >= min(t_bg) - timedelta(seconds=2)) & (lg.ts <= max(t_bg) + timedelta(seconds=2))].dropna(subset=SENSOR_COLS)
    if len(lg) >= 5: sbg_ext = lg[SENSOR_COLS].mean().to_numpy(np.float32)
assert sbg_ext is not None, "Baseline sensor eksternal tidak dapat dihitung (gas_raw_log.csv hilang / di luar jendela waktu)."
# pemeriksaan waktu: background harus direkam terpisah dari rekaman gas
ts_ext = pd.to_datetime(ext_df['image_timestamp'], errors='coerce')
sess = ext_df.assign(ts=ts_ext).groupby(['label', 'session_id']).ts.agg(['min', 'max']).reset_index()
chk = {'background frames': len(ebg_files), 'background start': str(min(t_bg)), 'background end': str(max(t_bg)),
       'external recordings start': str(ts_ext.min()), 'external recordings end': str(ts_ext.max()),
       'recordings starting before background ends': int((sess['min'] < max(t_bg)).sum()), 'recordings total': len(sess),
       'camera background internal (°C, mean)': float(background_ref.mean()), 'camera background external (°C, mean)': float(bg_ext.mean()),
       **{f'sensor bg internal {c}': float(v) for c, v in zip(SENSOR_COLS, sensor_bg)},
       **{f'sensor bg external {c}': float(v) for c, v in zip(SENSOR_COLS, sbg_ext)}}
pd.Series(chk).to_csv(os.path.join(R4C_DIR, 'R4c_recalibration_check.csv'), header=['value'])
sess.to_csv(os.path.join(R4C_DIR, 'R4c_external_session_times.csv'), index=False)
print(f"\n{'='*100}\nR4c. PEMERIKSAAN BASELINE EKSTERNAL\n{'='*100}\n{pd.Series(chk).to_string()}")
if chk['recordings starting before background ends']:
    print("⚠ Sebagian rekaman gas dimulai sebelum background selesai direkam — periksa R4c_external_session_times.csv.")

def raw_arrays_cal(df, bg_ref, s_bg):
    raw = np.stack([np.load(p).reshape(FRAME_H, FRAME_W) for p in df['npy_path']]).astype(np.float32)
    ch = [raw - bg_ref]
    if USE_PSEUDO: ch.append(np.stack([pseudo_abs(r, bg_ref) for r in raw]))
    return np.stack(ch, -1).astype(np.float32), (df[SENSOR_COLS].to_numpy(np.float32) - s_bg).astype(np.float32)
pcache = os.path.join(CACHE, 'raw_ext_recal_both.npz')
if os.path.exists(pcache): z = np.load(pcache); img_both, sen_recal = z['img'], z['sen']
else: img_both, sen_recal = raw_arrays_cal(ext_df, bg_ext, sbg_ext); np.savez_compressed(pcache, img=img_both, sen=sen_recal)
EXT = {'none': (RAW['ext'][0], RAW['ext'][1], background_ref, sensor_bg),
       'sensor': (RAW['ext'][0], sen_recal, background_ref, sbg_ext),
       'camera+sensor': (img_both, sen_recal, bg_ext, sbg_ext)}

# ---------- evaluasi ----------
def run_set(img0, sen0, y0, groups, bg_ref, s_bg, dname, calib):
    """Evaluasi semua gangguan × tingkat; gangguan dihitung relatif terhadap baseline yang dipakai."""
    global bg, ZERO_PPM
    old = (bg, ZERO_PPM); bg = bg_ref.reshape(FRAME_H, FRAME_W).astype(np.float32); ZERO_PPM = -s_bg
    out, clean = [], None
    try:
        for fname, f in FAULTS.items():
            lk = f'LOFO {lofo_key(fname)}'; fm = {**FUSION}
            if lofo_key(fname) in LOFO_M: fm[lk] = (LOFO_M[lofo_key(fname)], 'r2')
            for s in LEVELS:
                img, sen = f(img0.copy(), sen0.copy(), s, np.random.RandomState(SEED_TEST))
                Xi, Xs = apply_norm(nrm_p, img, sen); P = predict_all(Xi, Xs, fm)
                if s == 0 and clean is None:
                    clean = {'IF paper': P['IF paper'], 'IF+MD+FA': P['IF+MD+FA'], 'CO': P['CO'], 'SO': P['SO'],
                             'LF': (P['CO'] + P['SO']) / 2, 'cam': P['cam'], 'sen': P['sen'], 'cons': P['cons']}
                pol = {'IF paper': (P['IF paper'].argmax(1), None), 'IF+MD+FA': (P['IF+MD+FA'].argmax(1), None),
                       'DM v2 (IF+MD+FA)': decide_v2(P, 'IF+MD+FA', SEL), 'DM v3 (IF+MD+FA)': decide_v3(P, 'IF+MD+FA', SEL_C),
                       'DM v3 (IF paper)': decide_v3(P, 'IF paper', SEL_C)}
                if lk in P:
                    pol['IF+MD+FA unseen'] = (P[lk].argmax(1), None)
                    pol['DM v2 (IF+MD+FA unseen)'] = decide_v2(P, lk, SEL); pol['DM v3 (IF+MD+FA unseen)'] = decide_v3(P, lk, SEL_C)
                for nm, v in pol.items():
                    if v[1] is None: yp, esc = v[0], np.zeros(len(y0), bool); alert = esc.copy()
                    else: yp, esc, alert = v
                    out.append({'data': dname, 'calibration': calib, 'fault': fname, 'severity': s, 'policy': nm,
                                **pol_metrics(y0, yp, esc, alert)})
    finally:
        bg, ZERO_PPM = old
    return out, clean

t0 = time.time(); rows, cleans = [], {}
r, cl = run_set(*RAW['test'][:3], GROUPS['internal'], background_ref, sensor_bg, 'internal', 'none'); rows += r; cleans[('internal', 'none')] = cl
print("   internal | selesai")
for calib in CALIBS:
    i0, s0, bref, sref = EXT[calib]
    r, cl = run_set(i0, s0, RAW['ext'][2], GROUPS['external'], bref, sref, 'external', calib); rows += r; cleans[('external', calib)] = cl
    print(f"   external | kalibrasi {calib:14s} selesai")
POLC = pd.DataFrame(rows); POLC.to_csv(os.path.join(R4C_DIR, 'R4c_policy_all.csv'), index=False)
print(f"⏱ R4c: {(time.time()-t0)/60:.1f} menit")

# ---------- ringkasan ----------
diag = []
for (dname, calib), cl in cleans.items():
    y = RAW['test'][2] if dname == 'internal' else RAW['ext'][2]
    diag.append({'data': dname, 'calibration': calib,
                 **{f'Acc {k} (%)': accuracy_score(y, cl[k].argmax(1)) * 100 for k in ['IF paper', 'IF+MD+FA', 'CO', 'SO', 'LF']},
                 'Flag rate cam (%)': (cl['cam'] > THR[('cam', CAM_PCT)]).mean() * 100,
                 f'Flag rate sen p{SEL_C["sen"]} (%)': (cl['sen'] > THR[('sen', SEL_C['sen'])]).mean() * 100,
                 f'Flag rate cons p{SEL_C["cons"]} (%)': (cl['cons'] > THR[('cons', SEL_C['cons'])]).mean() * 100})
DIAG = pd.DataFrame(diag); DIAG.round(2).to_csv(os.path.join(R4C_DIR, 'R4c_clean_by_calibration.csv'), index=False)
print(f"\n{'='*110}\nR4c. KONDISI SEHAT per kalibrasi (akurasi model & laju flag detektor)\n{'='*110}\n{DIAG.round(2).to_string(index=False)}")

ORDER = ['IF paper', 'IF+MD+FA', 'DM v2 (IF+MD+FA)', 'DM v3 (IF+MD+FA)', 'DM v3 (IF paper)',
         'IF+MD+FA unseen', 'DM v2 (IF+MD+FA unseen)', 'DM v3 (IF+MD+FA unseen)']
_trapz = getattr(np, 'trapezoid', None) or np.trapz
for (dname, calib), q in POLC.groupby(['data', 'calibration'], sort=False):
    tag = f'{dname}_{calib.replace("+", "_")}'; order = [p for p in ORDER if p in q.policy.unique()]
    h = q[(q.severity == 0) & (q.fault == FAULT_ORDER[0])].set_index('policy').loc[order][
        ['Accuracy (escalated = wrong)', 'Coverage', 'Escalations', 'Maintenance alerts', 'Missed leaks', 'False alarms', 'Mean cost']]
    h.round(4).to_csv(os.path.join(R4C_DIR, f'R4c_healthy_{tag}.csv'))
    top = q[q.severity == 1.0]
    for val, nm in [('Missed leaks', 'missed_leaks'), ('Escalations', 'escalations'), ('False alarms', 'false_alarms'), ('Mean cost', 'cost')]:
        top.pivot_table(index='fault', columns='policy', values=val).loc[FAULT_ORDER, order].round(4).to_csv(
            os.path.join(R4C_DIR, f'R4c_{nm}_max_severity_{tag}.csv'))
    area = (q.sort_values('severity').groupby(['fault', 'policy'])
              .apply(lambda g: _trapz(g['Mean cost'].to_numpy(), g['severity'].to_numpy())).unstack().loc[FAULT_ORDER, order])
    area.loc['Mean (all faults)'] = area.mean(); area.round(4).to_csv(os.path.join(R4C_DIR, f'R4c_cost_area_{tag}.csv'))
    print(f"\n{'='*110}\n{dname.upper()} | kalibrasi: {calib}\n{'='*110}\nKondisi sehat:\n{h.round(4)}")
    print(f"\nMissed leaks pada s = 1:\n{top.pivot_table(index='fault', columns='policy', values='Missed leaks').loc[FAULT_ORDER, order]}")
    print(f"\nLuas di bawah kurva biaya (lebih kecil = lebih baik):\n{area.round(3)}")

# ---------- gambar: data eksternal, tanpa vs dengan kalibrasi ----------
sty = {'IF+MD+FA': ('#d62728', 'D'), 'DM v2 (IF+MD+FA)': ('#ff7f0e', 's'), 'DM v3 (IF+MD+FA)': ('#2ca02c', '^'),
       'DM v3 (IF+MD+FA unseen)': ('#98df8a', 'v')}
fig, axes = plt.subplots(3, 3, figsize=(13, 11), sharey=True)
for ax, fname in zip(axes.flat, FAULT_ORDER):
    for calib, ls in [('none', ':'), ('camera+sensor', '-')]:
        d = POLC[(POLC.data == 'external') & (POLC.calibration == calib) & (POLC.fault == fname)]
        for nm, (c, mk) in sty.items():
            dd = d[d.policy == nm].sort_values('severity')
            if len(dd): ax.plot(dd.severity, dd['Mean cost'], linestyle=ls, marker=mk, ms=4, color=c, lw=1.3,
                                label=f'{nm}, {"recalibrated" if calib != "none" else "no recalibration"}')
    ax.set_title(fname, fontsize=10); ax.set_xlabel('Severity', fontsize=8); ax.grid(alpha=0.3)
for ax in axes[:, 0]: ax.set_ylabel('Mean decision cost per frame')
axes[0, 0].legend(fontsize=6, loc='upper left')
fig.suptitle('External data: degraded mode v2/v3 with and without session baseline recalibration', fontsize=12)
plt.tight_layout(); p = os.path.join(R4C_DIR, 'R4c_cost_external.png'); fig.savefig(p, dpi=200, bbox_inches='tight'); plt.show()
print('   gambar ->', p)
json.dump({'v3_selected': cname_c(SEL_C), 'v2_selected': SEL_NAME, 'gas_p': GAS_P, 'calibs': CALIBS},
          open(os.path.join(R4C_DIR, 'R4c_config.json'), 'w'), indent=1)
print("\n✅ SEL R4c selesai. Kirim isi folder riset_lanjutan_R4c (semua CSV & JSON, R4c_cost_external.png).")
