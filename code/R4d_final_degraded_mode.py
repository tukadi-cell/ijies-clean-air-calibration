# ============================================================
# SEL R4d — FINAL: DEGRADED MODE v3 (diperbaiki) + SENSITIVITAS BIAYA ESKALASI + TABEL SIAP PAPER
# Perbaikan v3: bila aturan memutuskan mengikuti indikasi gas (alarm), kelas keluaran = kelas GAS dengan
#   probabilitas tertinggi (sebelumnya argmax semua kelas, yang bisa tetap 'udara bersih' bila P(gas) terbagi).
# Sensitivitas: biaya satu frame yang dieskalasi C_ESC ∈ {0.25, 0.5, 1, 2} (dihitung tanpa evaluasi ulang).
# Rekaman eksternal: potongan rekaman yang terpecah oleh jeda pendek (label sama, jeda < 5 s, total ≤ 65 s)
#   digabung -> 12 rekaman fisik; akurasi tingkat rekaman R1 (model paper, s = 1) dihitung ulang.
# Konfigurasi data: internal | eksternal tanpa kalibrasi | eksternal dengan kalibrasi baseline kamera+sensor.
# Syarat: SEL 1, SEL 3 (R2), SEL R4, SEL R4b, dan SEL R4c sudah dijalankan di kernel ini.
# Keluaran -> OUT_DIR\riset_lanjutan_R4d (CSV + PNG)
# ============================================================
import os, json, time, itertools, numpy as np, pandas as pd, matplotlib.pyplot as plt

assert all(k in globals() for k in ['decide_v3', 'EXT', 'COMBOS_C', 'predict_all', 'LOFO_M', 'MODELS_P']), \
    "Jalankan dulu SEL 1, SEL 3 (R2), SEL R4, SEL R4b, dan SEL R4c di kernel ini."
C_ESCS = [0.25, 0.5, 1.0, 2.0]
R4D_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R4d'); os.makedirs(R4D_DIR, exist_ok=True)
GAS_IDX = np.array([i for i, c in enumerate(class_names) if HAZARD[c] != 'none'])
def gas_argmax(P): return GAS_IDX[P[:, GAS_IDX].argmax(1)]

# ---------- v3 (diperbaiki) ----------
def decide_v3f(P, key, c):
    Pf = P[key]; yp = Pf.argmax(1).copy()
    fc = P['cam'] > THR[('cam', CAM_PCT)]; fs = P['sen'] > THR[('sen', c['sen'])]; con = P['cons'] > THR[('cons', c['cons'])]
    gc, gs, gf = p_gas(P['CO']) > GAS_P, p_gas(P['SO']) > GAS_P, p_gas(Pf) > GAS_P
    yc, ys = P['CO'].argmax(1), P['SO'].argmax(1)
    esc = fc & fs; alert = np.zeros(len(yp), bool); oc, os_ = fc & ~fs, fs & ~fc
    a = oc & ~con; yp[a] = ys[a]                                   # hanya kamera ter-flag, tidak bertentangan
    a = oc & con & gs; yp[a] = gas_argmax(P['SO'])[a]             # bertentangan, sensor 'gas' -> alarm
    esc |= oc & con & ~gs; alert |= oc
    a = os_ & ~con; yp[a] = yc[a]                                  # hanya sensor ter-flag, tidak bertentangan
    a = os_ & con & gc; yp[a] = gas_argmax(P['CO'])[a]            # bertentangan, kamera 'gas' -> alarm
    esc |= os_ & con & ~gc; alert |= os_
    nf = ~fc & ~fs & con
    a = nf & gf; yp[a] = gas_argmax(Pf)[a]                         # tanpa flag, bertentangan, fusi 'gas' -> alarm
    esc |= nf & ~gf
    return yp, esc, alert & ~esc

# titik kerja dipilih ulang pada validasi berganggu (prosedur sama dengan R4b/R4c)
img_v, sen_v, y_v = RAW['val']; vrows = []
for fname, f in FAULTS.items():
    for s in LEVELS:
        if s == 0 and fname != FAULT_ORDER[0]: continue
        img, sen = f(img_v.copy(), sen_v.copy(), s, np.random.RandomState(SEED_VALSEL))
        P = predict_all(*apply_norm(nrm_p, img, sen), FUSION)
        for c in COMBOS_C: vrows.append({'combo': cname_c(c), 'healthy': s == 0, **pol_metrics(y_v, *decide_v3f(P, 'IF+MD+FA', c))})
VS = pd.DataFrame(vrows)
rk = VS.groupby('combo').agg(**{'Mean cost (val)': ('Mean cost', 'mean'), 'Escalations (val)': ('Escalations', 'mean')}).sort_values(['Mean cost (val)', 'Escalations (val)'])
rk.round(4).to_csv(os.path.join(R4D_DIR, 'R4d_selection_validation.csv'))
SEL_D = [c for c in COMBOS_C if cname_c(c) == rk.index[0]][0]
print(f"v3 (diperbaiki) titik kerja terpilih pada validasi: {cname_c(SEL_D)}\n{rk.round(4)}")

# ---------- rekaman fisik eksternal (gabung potongan) ----------
ts = pd.to_datetime(ext_df['image_timestamp'], errors='coerce')
ss = ext_df.assign(ts=ts).groupby(['label', 'session_id']).ts.agg(['min', 'max']).reset_index().sort_values('min')
rec_map, prev = {}, None
for _, r in ss.iterrows():
    if (prev is not None and r.label == prev.label and (r['min'] - prev['max']).total_seconds() < 5
            and (r['max'] - rec_start).total_seconds() <= 65):
        rec_map[r.session_id] = rec_map[prev.session_id]
    else:
        rec_map[r.session_id] = r.session_id; rec_start = r['min']
    prev = r
GROUPS_REC = {'internal': GROUPS['internal'], 'external': ext_df['session_id'].astype(str).map(rec_map).to_numpy()}
merged = {k: v for k, v in rec_map.items() if k != v}
print(f"\nRekaman eksternal: {ss.session_id.nunique()} potongan -> {len(set(rec_map.values()))} rekaman fisik | digabung: {merged}")
pd.Series(rec_map, name='physical_recording').to_csv(os.path.join(R4D_DIR, 'R4d_external_recording_map.csv'))

# akurasi tingkat rekaman model paper (R1) pada s = 1 dengan rekaman fisik
hz_ = np.array([HAZARD[c] for c in class_names]); rrows = []
for dname, (img0, sen0, y0) in {'internal': RAW['test'], 'external': RAW['ext']}.items():
    for fname, f in FAULTS.items():
        for s in [0, 1.0]:
            if s == 0 and fname != FAULT_ORDER[0]: continue
            img, sen = f(img0.copy(), sen0.copy(), s, np.random.RandomState(SEED_TEST)); Xi, Xs = apply_norm(nrm_p, img, sen)
            prob = {nm: MODELS_P[nm].predict(inputs_for(nm, Xi, Xs), verbose=0) for nm in MODEL_NAMES}
            prob['Late Fusion'] = (prob['Camera Only'] + prob['Sensor Only']) / 2
            for nm, p in prob.items():
                rrows.append({'data': dname, 'fault': 'none' if s == 0 else fname, 'model': nm,
                              'Recording acc. (%)': recording_acc(y0, p, GROUPS_REC[dname]) * 100,
                              'n recordings': len(np.unique(GROUPS_REC[dname]))})
REC = pd.DataFrame(rrows); REC.round(2).to_csv(os.path.join(R4D_DIR, 'R4d_R1_recording_acc_physical.csv'), index=False)
print(f"\nAkurasi tingkat rekaman (model paper, s = 1, rekaman fisik)\n"
      f"{REC.pivot_table(index=['data', 'fault'], columns='model', values='Recording acc. (%)').round(2)}")

# ---------- evaluasi kebijakan final ----------
def run_final(img0, sen0, y0, bg_ref, s_bg, dname, calib):
    global bg, ZERO_PPM
    old = (bg, ZERO_PPM); bg = bg_ref.reshape(FRAME_H, FRAME_W).astype(np.float32); ZERO_PPM = -s_bg; out = []
    try:
        for fname, f in FAULTS.items():
            lk = f'LOFO {lofo_key(fname)}'; fm = {**FUSION}
            if lofo_key(fname) in LOFO_M: fm[lk] = (LOFO_M[lofo_key(fname)], 'r2')
            for s in LEVELS:
                img, sen = f(img0.copy(), sen0.copy(), s, np.random.RandomState(SEED_TEST))
                P = predict_all(*apply_norm(nrm_p, img, sen), fm)
                pol = {'IF paper': (P['IF paper'].argmax(1), None), 'IF+MD+FA': (P['IF+MD+FA'].argmax(1), None),
                       'DM v3 (IF paper)': decide_v3f(P, 'IF paper', SEL_D), 'DM v3 (IF+MD+FA)': decide_v3f(P, 'IF+MD+FA', SEL_D)}
                if lk in P: pol['IF+MD+FA unseen'] = (P[lk].argmax(1), None); pol['DM v3 (IF+MD+FA unseen)'] = decide_v3f(P, lk, SEL_D)
                for nm, v in pol.items():
                    if v[1] is None: yp, esc = v[0], np.zeros(len(y0), bool); alert = esc.copy()
                    else: yp, esc, alert = v
                    out.append({'data': dname, 'calibration': calib, 'fault': fname, 'severity': s, 'policy': nm,
                                **pol_metrics(y0, yp, esc, alert),
                                'Cost of decided frames (per frame)': np.where(esc, 0.0, CM_COST[y0, yp]).mean(),
                                'Escalation fraction': esc.mean()})
    finally:
        bg, ZERO_PPM = old
    return out
t0 = time.time(); rows = run_final(*RAW['test'], background_ref, sensor_bg, 'internal', 'none')
for calib in ['none', 'camera+sensor']:
    i0, s0, bref, sref = EXT[calib]; rows += run_final(i0, s0, RAW['ext'][2], bref, sref, 'external', calib)
FIN = pd.DataFrame(rows); FIN.to_csv(os.path.join(R4D_DIR, 'R4d_policy_all.csv'), index=False)
print(f"⏱ R4d: {(time.time()-t0)/60:.1f} menit")

# ---------- tabel siap paper ----------
ORDER = ['IF paper', 'IF+MD+FA', 'DM v3 (IF paper)', 'DM v3 (IF+MD+FA)', 'IF+MD+FA unseen', 'DM v3 (IF+MD+FA unseen)']
_trapz = getattr(np, 'trapezoid', None) or np.trapz
CFG = [('internal', 'none'), ('external', 'none'), ('external', 'camera+sensor')]
def area(d, col): return _trapz(d.sort_values('severity')[col].to_numpy(), d.sort_values('severity')['severity'].to_numpy())
summ = []
for dname, calib in CFG:
    q = FIN[(FIN.data == dname) & (FIN.calibration == calib)]
    for pol in [p for p in ORDER if p in q.policy.unique()]:
        qq = q[q.policy == pol]; top = qq[qq.severity == 1.0]
        h = qq[qq.severity == 0].sort_values('fault', key=lambda c: c.map({f: i for i, f in enumerate(FAULT_ORDER)})).iloc[0]
        r = {'data': dname, 'calibration': calib, 'policy': pol,
             'Healthy accuracy (%)': h['Accuracy (escalated = wrong)'] * 100, 'Healthy coverage (%)': h['Coverage'] * 100,
             'Missed leaks s=1, camera dead': (float(top[top.fault == 'Camera: dead']['Missed leaks'].iloc[0])
                                               if (top.fault == 'Camera: dead').any() else np.nan),
             'Missed leaks s=1, all faults (sum)': int(top['Missed leaks'].sum()), 'Faults evaluated': top.fault.nunique(),
             'Escalations s=1, all faults (mean %)': top['Escalation fraction'].mean() * 100}
        n = len(RAW['test'][2]) if dname == 'internal' else len(RAW['ext'][2])
        r['Healthy maintenance alerts (%)'] = h['Maintenance alerts'] / n * 100
        for ce in C_ESCS:
            r[f'Mean cost area, C_esc={ce}'] = np.mean([area(g.assign(c=g['Cost of decided frames (per frame)'] + ce * g['Escalation fraction']), 'c')
                                                        for _, g in qq.groupby('fault')])
        summ.append(r)
SUM = pd.DataFrame(summ); SUM.round(3).to_csv(os.path.join(R4D_DIR, 'R4d_summary_for_paper.csv'), index=False)
print(f"\n{'='*120}\nR4d. RINGKASAN SIAP PAPER\n{'='*120}\n{SUM.round(3).to_string(index=False)}")
for dname, calib in CFG:
    q = FIN[(FIN.data == dname) & (FIN.calibration == calib)]; tag = f'{dname}_{calib.replace("+", "_")}'
    order = [p for p in ORDER if p in q.policy.unique()]
    a = (q.groupby(['fault', 'policy']).apply(lambda g: area(g, 'Mean cost')).unstack().loc[FAULT_ORDER, order])
    a.loc['Mean (all faults)'] = a.mean(); a.round(4).to_csv(os.path.join(R4D_DIR, f'R4d_cost_area_{tag}.csv'))
    for val, nm in [('Missed leaks', 'missed_leaks'), ('Escalations', 'escalations'), ('False alarms', 'false_alarms')]:
        q[q.severity == 1.0].pivot_table(index='fault', columns='policy', values=val).loc[FAULT_ORDER, order].to_csv(
            os.path.join(R4D_DIR, f'R4d_{nm}_max_severity_{tag}.csv'))

# ---------- gambar: sensitivitas biaya eskalasi ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
mk = {'IF paper': ('#1f77b4', 'o'), 'IF+MD+FA': ('#d62728', 'D'), 'DM v3 (IF+MD+FA)': ('#2ca02c', '^'),
      'IF+MD+FA unseen': ('#ff9896', 'D'), 'DM v3 (IF+MD+FA unseen)': ('#98df8a', 'v')}
for ax, (dname, calib) in zip(axes, CFG):
    d = SUM[(SUM.data == dname) & (SUM.calibration == calib)]
    for pol, (c, m) in mk.items():
        r = d[d.policy == pol]
        if len(r): ax.plot(C_ESCS, [r[f'Mean cost area, C_esc={ce}'].iloc[0] for ce in C_ESCS], marker=m, color=c, label=pol,
                           linestyle=':' if 'unseen' in pol else '-')
    ax.set_xscale('log', base=2); ax.set_xticks(C_ESCS); ax.set_xticklabels([str(x) for x in C_ESCS])
    ax.set_title(f'{dname}' + (' (recalibrated)' if calib != 'none' else '')); ax.set_xlabel('Cost of one escalated frame'); ax.grid(alpha=0.3)
axes[0].set_ylabel('Mean cost area over all faults'); axes[0].legend(fontsize=8)
plt.tight_layout(); p = os.path.join(R4D_DIR, 'R4d_escalation_cost_sensitivity.png'); fig.savefig(p, dpi=200, bbox_inches='tight'); plt.show()
json.dump({'v3_selected': cname_c(SEL_D), 'c_escs': C_ESCS, 'merged_recordings': merged}, open(os.path.join(R4D_DIR, 'R4d_config.json'), 'w'), indent=1)
print('   gambar ->', p, "\n✅ SEL R4d selesai. Kirim isi folder riset_lanjutan_R4d (semua CSV & JSON, PNG).")
