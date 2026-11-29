# ============================================================
# SEL R9b — LIMA SEED UNTUK KONFIGURASI S+B (penghalusan 5 frame + ambang dari rekaman udara bersih, BASELINE LATIH)
# Alasan: di R78, S+B adalah satu-satunya konfigurasi dengan kesalahan berbahaya hampir nol pada holdout
#   (kebocoran terlewat 1, mudah terbakar -> tidak mudah terbakar 0), sedangkan S+D (FINAL di R9) masih
#   memiliki 80 kesalahan mudah terbakar -> tidak mudah terbakar. R9b menguji kestabilan S+B atas 5 seed.
# Memakai titik kerja per seed (SELS) dan hasil R9; tidak ada model yang dilatih ulang.
# Syarat: jalankan SETELAH SEL R9 di kernel yang sama.
# Keluaran -> OUT_DIR\riset_lanjutan_R9 (R9b_*.csv)
# ============================================================
import os, time, numpy as np, pandas as pd

need = ['run_block', 'summarise', 'T_BG', 'W_FINAL', 'SELS', 'SEEDS9', 'S9', 'MODELS_R2', 'EXT', 'RAW', 'ORD', 'R9_DIR']
miss = [k for k in need if k not in globals()]
assert not miss, f"Jalankan dulu SEL R9 (dan R78) di kernel ini. Belum ada: {miss}"
t0 = time.time(); rows = []
i0, s0, bref, sref = EXT['none']                                    # baseline latih (tanpa re-referencing)
for seed in SEEDS9:
    fm = {'IF+MD+FA': (MODELS_R2[('IF+MD+FA', seed)], 'r2')}
    rows += run_block(i0, s0, RAW['ext'][2], bref, sref, 'external', *ORD['external'],
                      [('FINAL S+B', W_FINAL, T_BG[('train', W_FINAL)], SELS[seed])], fm, ['IF+MD+FA'], False, {'seed': seed})
    print(f"   seed {seed:2d} selesai ({(time.time() - t0) / 60:.1f} menit)")
R9B = pd.DataFrame(rows); R9B.to_csv(os.path.join(R9_DIR, 'R9b_policy_all.csv'), index=False)

S9B = summarise(R9B, ['data', 'config', 'seed']); S9B['data'] = S9B['data'].replace({'external': 'holdout'})
ALL = pd.concat([S9, S9B], ignore_index=True)
ALL['config'] = ALL['config'].replace({'FINAL': 'FINAL S+D (int.: S)'})
ALL.round(3).to_csv(os.path.join(R9_DIR, 'R9b_per_seed_all.csv'), index=False)
num = [c for c in ALL.columns if c not in ('data', 'config', 'seed')]
agg = ALL.groupby(['data', 'config'], sort=False)[num].agg(['mean', 'std'])
M = pd.DataFrame({c: [f"{m:.2f} ± {s:.2f}" for m, s in zip(agg[(c, 'mean')], agg[(c, 'std')])] for c in num}, index=agg.index).reset_index()
M.to_csv(os.path.join(R9_DIR, 'R9b_mean_sd_for_paper.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(f"\n{'='*130}\nR9 + R9b. RATA-RATA ± SD ATAS {len(SEEDS9)} SEED\n{'='*130}\n{M.to_string(index=False)}")
print(f"⏱ R9b: {(time.time() - t0) / 60:.1f} menit\n✅ SEL R9b selesai. File: R9b_mean_sd_for_paper.csv, R9b_per_seed_all.csv.")
