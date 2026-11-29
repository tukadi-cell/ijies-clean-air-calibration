# ============================================================
# SEL R4b — DEGRADED MODE v2 (perbaikan logika keputusan R4)
# Perubahan terhadap R4 (detektor & model TIDAK dilatih ulang):
#  1) Konsistensi antar-modalitas SELALU diperiksa: jika kamera & sensor bertentangan soal ada/tidaknya gas
#     -> eskalasi, apa pun status flag autoencoder. (R4: hanya diperiksa bila tidak ada flag.)
#  2) Beralih ke satu modalitas (degraded) HANYA bila tidak ada pertentangan.
#  3) Ambang AE sensor & konsistensi dipilih dari grid; tau hanya untuk model yang terkalibrasi (tidak untuk IF paper).
#  4) Titik kerja dipilih pada data VALIDASI yang diberi gangguan simulasi (seed lain dari uji), BUKAN pada data uji.
# AE kamera tetap memakai ambang persentil 95; deteksi "frame terlalu datar" sengaja TIDAK dipakai
# karena merupakan artefak simulasi (frame background tanpa noise).
# Syarat: SEL 1, SEL 3 (R2), dan SEL R4 sudah dijalankan di kernel ini.
# Keluaran -> OUT_DIR\riset_lanjutan_R4b (CSV + PNG)
# ============================================================
import os, json, time, itertools, numpy as np, pandas as pd, matplotlib.pyplot as plt

assert all(k in globals() for k in ['AE', 'VAL', 'decide', 'predict_all', 'pol_metrics', 'FUSION', 'LOFO_M', 'TAU']), \
    "Jalankan dulu SEL 1, SEL 3 (R2), dan SEL R4 di kernel ini."

# ---------- KONFIGURASI R4b ----------
CAM_PCT   = 95                     # = draf 2.6
SEN_PCTS  = [95, 99, 99.5]
CONS_PCTS = [95, 99]
TAU_OPTS  = [True, False]
SEED_VALSEL = 7                    # seed gangguan pada validasi untuk memilih titik kerja (≠ SEED_TEST)
R4B_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R4b'); os.makedirs(R4B_DIR, exist_ok=True)

THR = {('cam', CAM_PCT): float(np.percentile(VAL['cam'], CAM_PCT))}
for p in SEN_PCTS:  THR[('sen', p)]  = float(np.percentile(VAL['sen'], p))
for p in CONS_PCTS: THR[('cons', p)] = float(np.percentile(VAL['cons'], p))
COMBOS = [dict(sen=s, cons=c, tau=t) for s, c, t in itertools.product(SEN_PCTS, CONS_PCTS, TAU_OPTS)]
def cname(c): return f"sen p{c['sen']} / cons p{c['cons']} / {'tau' if c['tau'] else 'no tau'}"
json.dump({'cam_pct': CAM_PCT, 'sen_pcts': SEN_PCTS, 'cons_pcts': CONS_PCTS, 'tau_opts': TAU_OPTS,
           'seed_valsel': SEED_VALSEL, 'thresholds': {f'{k}_p{p}': v for (k, p), v in THR.items()}},
          open(os.path.join(R4B_DIR, 'R4b_config.json'), 'w'), indent=1)

def decide_v2(P, key, c):
    Pf = P[key]; yp = Pf.argmax(1).copy(); conf = Pf.max(1).copy()
    fc = P['cam'] > THR[('cam', CAM_PCT)]; fs = P['sen'] > THR[('sen', c['sen'])]; con = P['cons'] > THR[('cons', c['cons'])]
    esc = (fc & fs) | con                                   # pertentangan -> selalu eskalasi
    oc, os_ = fc & ~fs & ~con, fs & ~fc & ~con              # degraded hanya bila tidak bertentangan
    yp[oc] = P['SO'][oc].argmax(1); conf[oc] = P['SO'][oc].max(1)
    yp[os_] = P['CO'][os_].argmax(1); conf[os_] = P['CO'][os_].max(1)
    if c['tau'] and key != 'IF paper': esc |= conf < TAU[key]
    return yp, esc, (oc | os_) & ~esc

# ---------- 1) pilih titik kerja pada VALIDASI berganggu (bukan data uji) ----------
t0 = time.time(); img_v, sen_v, y_v = RAW['val']; vrows = []
for fname, f in FAULTS.items():
    for s in LEVELS:
        if s == 0 and fname != FAULT_ORDER[0]: continue      # kondisi sehat cukup sekali
        img, sen = f(img_v.copy(), sen_v.copy(), s, np.random.RandomState(SEED_VALSEL))
        P = predict_all(*apply_norm(nrm_p, img, sen), FUSION)
        for c in COMBOS:
            yp, esc, alert = decide_v2(P, 'IF+MD+FA', c)
            vrows.append({'fault': 'healthy' if s == 0 else fname, 'severity': s, 'combo': cname(c), **pol_metrics(y_v, yp, esc, alert)})
VSEL = pd.DataFrame(vrows)
rank = (VSEL.groupby('combo').agg(**{'Mean cost (val, all faults)': ('Mean cost', 'mean'),
                                     'Escalations (val, all faults)': ('Escalations', 'mean')})
        .join(VSEL[VSEL.fault == 'healthy'].set_index('combo')[['Coverage', 'Maintenance alerts', 'Mean cost']]
              .rename(columns=lambda k: f'{k} (val, healthy)'))
        .sort_values(['Mean cost (val, all faults)', 'Escalations (val, all faults)']))
rank.round(4).to_csv(os.path.join(R4B_DIR, 'R4b_selection_validation.csv'))
SEL_NAME = rank.index[0]; SEL = [c for c in COMBOS if cname(c) == SEL_NAME][0]
print(f"{'='*100}\nR4b. PEMILIHAN TITIK KERJA pada validasi berganggu (IF+MD+FA)\n{'='*100}\n{rank.round(4)}")
print(f"\n→ titik kerja terpilih: {SEL_NAME}")

# ---------- 2) evaluasi pada data uji (gangguan identik R1–R4) ----------
rows = []
DATASETS = {'internal': RAW['test'], 'external': RAW['ext']}
for dname, (img0, sen0, y0) in DATASETS.items():
    for fname, f in FAULTS.items():
        lk = f'LOFO {lofo_key(fname)}'; fm = {**FUSION}
        if lofo_key(fname) in LOFO_M: fm[lk] = (LOFO_M[lofo_key(fname)], 'r2')
        for s in LEVELS:
            img, sen = f(img0.copy(), sen0.copy(), s, np.random.RandomState(SEED_TEST))
            P = predict_all(*apply_norm(nrm_p, img, sen), fm)
            pol = {'IF paper': (P['IF paper'].argmax(1), None), 'IF+MD+FA': (P['IF+MD+FA'].argmax(1), None),
                   'DM v1 (IF+MD+FA)': decide(P, 'IF+MD+FA', 95, True)}
            if lk in P: pol['IF+MD+FA unseen'] = (P[lk].argmax(1), None)
            for c in COMBOS:
                tag = cname(c)
                pol[f'DM v2 [{tag}] (IF+MD+FA)'] = decide_v2(P, 'IF+MD+FA', c)
                pol[f'DM v2 [{tag}] (IF paper)'] = decide_v2(P, 'IF paper', c)
                if lk in P: pol[f'DM v2 [{tag}] (IF+MD+FA unseen)'] = decide_v2(P, lk, c)
            for nm, v in pol.items():
                if v[1] is None: yp, esc = v[0], np.zeros(len(y0), bool); alert = esc.copy()
                else: yp, esc, alert = v
                rows.append({'data': dname, 'fault': fname, 'severity': s, 'policy': nm, **pol_metrics(y0, yp, esc, alert)})
        print(f"   {dname:8s} | {fname:28s} selesai")
POLB = pd.DataFrame(rows); POLB.to_csv(os.path.join(R4B_DIR, 'R4b_policy_all.csv'), index=False)
print(f"⏱ R4b: {(time.time()-t0)/60:.1f} menit")

# ---------- 3) ringkasan untuk titik kerja terpilih ----------
S = f'[{SEL_NAME}]'
MAIN = ['IF paper', 'IF+MD+FA', 'DM v1 (IF+MD+FA)', f'DM v2 {S} (IF+MD+FA)', f'DM v2 {S} (IF paper)',
        'IF+MD+FA unseen', f'DM v2 {S} (IF+MD+FA unseen)']
SHORT = {f'DM v2 {S} (IF+MD+FA)': 'DM v2 (IF+MD+FA)', f'DM v2 {S} (IF paper)': 'DM v2 (IF paper)',
         f'DM v2 {S} (IF+MD+FA unseen)': 'DM v2 (IF+MD+FA unseen)'}
_trapz = getattr(np, 'trapezoid', None) or np.trapz
for dname in DATASETS:
    q = POLB[(POLB.data == dname) & POLB.policy.isin(MAIN)].copy(); q['policy'] = q['policy'].replace(SHORT)
    order = [SHORT.get(p, p) for p in MAIN if SHORT.get(p, p) in q.policy.unique()]
    h = q[(q.severity == 0) & (q.fault == FAULT_ORDER[0])].set_index('policy').loc[order][
        ['Accuracy (escalated = wrong)', 'Coverage', 'Escalations', 'Maintenance alerts', 'Missed leaks', 'False alarms', 'Mean cost']]
    h.round(4).to_csv(os.path.join(R4B_DIR, f'R4b_healthy_{dname}.csv'))
    print(f"\n{'='*110}\nR4b. KONDISI SEHAT — data {dname}\n{'='*110}\n{h.round(4)}")
    top = q[q.severity == 1.0]
    for val, nm in [('Missed leaks', 'missed_leaks'), ('False alarms', 'false_alarms'), ('Escalations', 'escalations'),
                    ('Maintenance alerts', 'alerts'), ('Mean cost', 'cost')]:
        t = top.pivot_table(index='fault', columns='policy', values=val).loc[FAULT_ORDER, order]
        t.round(4).to_csv(os.path.join(R4B_DIR, f'R4b_{nm}_max_severity_{dname}.csv'))
        if val in ('Missed leaks', 'Escalations', 'Mean cost'): print(f"\n{val} pada keparahan maksimum — data {dname}\n{t.round(3)}")
    area = (q.sort_values('severity').groupby(['fault', 'policy'])
              .apply(lambda g: _trapz(g['Mean cost'].to_numpy(), g['severity'].to_numpy())).unstack().loc[FAULT_ORDER, order])
    area.loc['Mean (all faults)'] = area.mean()
    area.round(4).to_csv(os.path.join(R4B_DIR, f'R4b_cost_area_{dname}.csv'))
    print(f"\nLuas di bawah kurva biaya (lebih kecil = lebih baik) — data {dname}\n{area.round(3)}")

# sensitivitas: semua kombinasi ambang (IF+MD+FA) — beban sehat vs biaya rata-rata gangguan
sens = []
for dname in DATASETS:
    for c in COMBOS:
        nm = f'DM v2 [{cname(c)}] (IF+MD+FA)'; q = POLB[(POLB.data == dname) & (POLB.policy == nm)]
        hh = q[(q.severity == 0) & (q.fault == FAULT_ORDER[0])].iloc[0]
        sens.append({'data': dname, 'combo': cname(c), 'Healthy coverage': hh['Coverage'], 'Healthy alerts': hh['Maintenance alerts'],
                     'Healthy cost': hh['Mean cost'], 'Mean cost (faults, s>0)': q[q.severity > 0]['Mean cost'].mean(),
                     'Missed leaks (faults, s=1, sum)': q[q.severity == 1.0]['Missed leaks'].sum(), 'Selected': cname(c) == SEL_NAME})
SENS = pd.DataFrame(sens); SENS.round(4).to_csv(os.path.join(R4B_DIR, 'R4b_threshold_sensitivity.csv'), index=False)
print(f"\nSensitivitas ambang (IF+MD+FA)\n{SENS.round(3).to_string(index=False)}")

# ---------- 4) gambar ----------
sty = {'IF paper': ('#1f77b4', '-', 'o'), 'IF+MD+FA': ('#d62728', '-', 'D'), 'DM v1 (IF+MD+FA)': ('#ff7f0e', '--', 's'),
       f'DM v2 {S} (IF+MD+FA)': ('#2ca02c', '-', '^'), 'IF+MD+FA unseen': ('#ff9896', ':', 'D'),
       f'DM v2 {S} (IF+MD+FA unseen)': ('#98df8a', ':', '^')}
for dname in DATASETS:
    fig, axes = plt.subplots(3, 3, figsize=(13, 11), sharey=True)
    for ax, fname in zip(axes.flat, FAULT_ORDER):
        d = POLB[(POLB.data == dname) & (POLB.fault == fname)]
        for nm, (c, ls, mk) in sty.items():
            dd = d[d.policy == nm].sort_values('severity')
            if len(dd): ax.plot(dd.severity, dd['Mean cost'], linestyle=ls, marker=mk, ms=4, color=c, lw=1.4, label=SHORT.get(nm, nm))
        ax.set_title(fname, fontsize=10); ax.set_xlabel('Severity', fontsize=8); ax.grid(alpha=0.3)
    for ax in axes[:, 0]: ax.set_ylabel('Mean decision cost per frame')
    axes[0, 0].legend(fontsize=7, loc='upper left')
    fig.suptitle(f'Decision cost: degraded mode v1 vs v2 — {dname} data', fontsize=12)
    plt.tight_layout(); p = os.path.join(R4B_DIR, f'R4b_cost_{dname}.png'); fig.savefig(p, dpi=200, bbox_inches='tight'); plt.show()
    print('   gambar ->', p)
print("\n✅ SEL R4b selesai. Kirim isi folder riset_lanjutan_R4b (semua CSV & JSON, R4b_cost_*.png).")
