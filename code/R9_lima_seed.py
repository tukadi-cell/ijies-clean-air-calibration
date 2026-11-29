# ============================================================
# SEL R9 — LAPISAN KEPUTUSAN DENGAN LIMA SEED MODEL FUSI (IF+MD+FA seed 42, 1, 2, 3, 4)
# Tujuan: menghapus keterbatasan "hasil lapisan keputusan hanya satu seed" di naskah BTS/IREA.
# Untuk setiap seed: (1) titik kerja (persentil sensor & konsistensi) dipilih ULANG pada validasi berganggu,
#   dengan prosedur yang sama dengan R4d; (2) lapisan keputusan dievaluasi pada data internal dan holdout untuk
#   dua konfigurasi:  A     = aturan final naskah (W 1, ambang latih/validasi, baseline latih)
#                     FINAL = konfigurasi IREA: internal S (W 5); holdout S+D (W 5, ambang dari rekaman udara bersih
#                             yang dihaluskan, baseline re-referenced) — lihat SEL R78.
# Catatan: detektor (autoencoder), Camera Only, dan Sensor Only sama untuk semua seed (dilatih sekali);
#   yang berganti hanya model fusi IF+MD+FA. Model LOFO hanya ada untuk seed 42, jadi baris 'unseen' tidak dihitung di sini.
# Tidak ada model yang dilatih ulang.
# Syarat: jalankan SETELAH SEL R78 di kernel yang sama.
# Keluaran -> OUT_DIR\riset_lanjutan_R9 (CSV + PNG)
# ============================================================
import os, time, numpy as np, pandas as pd, matplotlib.pyplot as plt

need = ['run_block', 'summarise', 'thr_from_scores', 'decide_c', 'T_BG', 'SC_VAL', 'W_FINAL', 'MODELS_R2', 'SEEDS_R2', 'COMBOS_C',
        'cname_c', 'THR', 'SEL_D', 'FAULTS', 'FAULT_ORDER', 'LEVELS', 'RAW', 'SEED_VALSEL', 'predict_all', 'apply_norm', 'nrm_p',
        'pol_metrics', 'ORD', 'EXT', 'background_ref', 'sensor_bg', 'SC']
miss = [k for k in need if k not in globals()]
assert not miss, f"Jalankan dulu SEL R78 (dan R7, R8 beserta prasyaratnya) di kernel ini. Belum ada: {miss}"
R9_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R9'); os.makedirs(R9_DIR, exist_ok=True)
SEEDS9 = [s for s in SEEDS_R2 if ('IF+MD+FA', s) in MODELS_R2]
print(f"Seed IF+MD+FA yang tersedia: {SEEDS9}")
assert len(SEEDS9) >= 2, "Model IF+MD+FA multi-seed tidak ditemukan di MODELS_R2 (periksa SEEDS_R2 di SEL R2)."
t0 = time.time()

# ---------- 1) pilih titik kerja per seed pada validasi berganggu (prosedur R4d) ----------
img_v, sen_v, y_v = RAW['val']
def select_combo(model):
    rows = []
    for fname, f in FAULTS.items():
        for s in LEVELS:
            if s == 0 and fname != FAULT_ORDER[0]: continue
            img, sen = f(img_v.copy(), sen_v.copy(), s, np.random.RandomState(SEED_VALSEL))
            P = predict_all(*apply_norm(nrm_p, img, sen), {'M': (model, 'r2')})
            for c in COMBOS_C:
                m = pol_metrics(y_v, *decide_c(P, 'M', c, THR))
                rows.append({'combo': cname_c(c), 'cost': m['Mean cost'], 'esc': m['Escalations']})
    rk = pd.DataFrame(rows).groupby('combo').agg(cost=('cost', 'mean'), esc=('esc', 'mean')).sort_values(['cost', 'esc'])
    return [c for c in COMBOS_C if cname_c(c) == rk.index[0]][0], rk

SELS, srows = {}, []
for seed in SEEDS9:
    c, rk = select_combo(MODELS_R2[('IF+MD+FA', seed)]); SELS[seed] = c
    srows.append({'seed': seed, 'selected': cname_c(c), 'val mean cost': round(rk.iloc[0]['cost'], 4),
                  'same as R4d (seed 42)': cname_c(c) == cname_c(SEL_D)})
    print(f"   seed {seed:2d}: titik kerja {cname_c(c)}")
SELT9 = pd.DataFrame(srows); SELT9.to_csv(os.path.join(R9_DIR, 'R9_selection_per_seed.csv'), index=False)

# ---------- 2) evaluasi per seed ----------
T_VAL_ALL = {W: thr_from_scores(SC_VAL, W, *ORD['val']) for W in (1, W_FINAL)}
rows = []
for seed in SEEDS9:
    fm = {'IF+MD+FA': (MODELS_R2[('IF+MD+FA', seed)], 'r2')}; c = SELS[seed]; ex = {'seed': seed}
    rows += run_block(*RAW['test'], background_ref, sensor_bg, 'internal', *ORD['internal'],
                      [('A', 1, T_VAL_ALL[1], c), ('FINAL', W_FINAL, T_VAL_ALL[W_FINAL], c)], fm, ['IF+MD+FA'], False, ex)
    i0, s0, bref, sref = EXT['none']
    rows += run_block(i0, s0, RAW['ext'][2], bref, sref, 'external', *ORD['external'],
                      [('A', 1, dict(THR), c)], fm, ['IF+MD+FA'], False, ex)
    i0, s0, bref, sref = EXT['camera+sensor']
    rows += run_block(i0, s0, RAW['ext'][2], bref, sref, 'external', *ORD['external'],
                      [('FINAL', W_FINAL, T_BG[('reref', W_FINAL)], c)], fm, ['IF+MD+FA'], False, ex)
    print(f"   seed {seed:2d} selesai ({(time.time() - t0) / 60:.1f} menit)")
R9 = pd.DataFrame(rows); R9.to_csv(os.path.join(R9_DIR, 'R9_policy_all.csv'), index=False)

# kontrol: seed 42, konfigurasi A harus sama dengan R4d (bila titik kerja sama)
if 'FIN' in globals() and 42 in SEEDS9:
    q = R9[(R9.seed == 42) & (R9.config == 'A')].merge(FIN[(FIN.calibration == 'none') & (FIN.policy == 'DM v3 (IF+MD+FA)')],
                                                     on=['data', 'fault', 'severity', 'policy'], suffixes=('_9', '_d'))
    print(f"Kontrol seed 42 / A vs R4d ({len(q)} baris): selisih maks missed leaks = {(q['Missed leaks_9'] - q['Missed leaks_d']).abs().max()}")

# ---------- 3) ringkasan: per seed dan rata-rata ± SD ----------
S9 = summarise(R9, ['data', 'config', 'seed'])
S9['data'] = S9['data'].replace({'external': 'holdout'})
S9.round(3).to_csv(os.path.join(R9_DIR, 'R9_per_seed.csv'), index=False)
num = [c for c in S9.columns if c not in ('data', 'config', 'seed')]
agg = S9.groupby(['data', 'config'], sort=False)[num].agg(['mean', 'std'])
M9 = pd.DataFrame({col: [f"{m:.2f} ± {s:.2f}" for m, s in zip(agg[(col, 'mean')], agg[(col, 'std')])] for col in num}, index=agg.index).reset_index()
M9.to_csv(os.path.join(R9_DIR, 'R9_mean_sd_for_paper.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(f"\n{'='*130}\nR9. PER SEED\n{'='*130}\n{S9.round(2).to_string(index=False)}")
print(f"\n{'='*130}\nR9. RATA-RATA ± SD ATAS {len(SEEDS9)} SEED\n{'='*130}\n{M9.to_string(index=False)}")

# ---------- 4) gambar (teks bahasa Inggris) ----------
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 9})
mets = [('Missed leaks s=1, camera dead', 'Missed leaks, camera dead (s = 1)'), ('Flam→nonflam s=1 (sum)', 'Flammable→non-flammable (s = 1)'),
        ('Healthy alerts (%)', 'Maintenance alerts, healthy (%)'), ('Mean cost area, C_esc=1', 'Mean cost area')]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.3))
grp = [('internal', 'A'), ('internal', 'FINAL'), ('holdout', 'A'), ('holdout', 'FINAL')]
for ax, (col, t) in zip(axes, mets):
    m = [S9[(S9.data == d) & (S9.config == c)][col].mean() for d, c in grp]
    s = [S9[(S9.data == d) & (S9.config == c)][col].std() for d, c in grp]
    ax.bar(range(4), m, yerr=s, capsize=3, color=['#bbbbbb', '#2ca02c', '#7f7f7f', '#1b7a1b'])
    ax.set_xticks(range(4)); ax.set_xticklabels(['Int. A', 'Int. final', 'Hold. A', 'Hold. final'], fontsize=8)
    ax.set_title(t, fontsize=9); ax.grid(axis='y', alpha=0.3)
fig.suptitle(f'Decision layer over {len(SEEDS9)} fusion-model seeds (mean ± SD): A = rule of the conference paper; final = smoothing + clean-air calibration', fontsize=9)
plt.tight_layout(); p = os.path.join(R9_DIR, 'R9_seeds.png'); fig.savefig(p, dpi=300, bbox_inches='tight'); plt.show()
print(f"⏱ R9: {(time.time() - t0) / 60:.1f} menit | gambar -> {p}")
print("✅ SEL R9 selesai. Kirim R9_mean_sd_for_paper.csv, R9_per_seed.csv, R9_selection_per_seed.csv, dan R9_seeds.png.")
