# ============================================================
# SEL R17 — INTERVAL BERPASANGAN PER REKAMAN DAN SENSITIVITAS BIAYA (R2-5)
# (a) Bootstrap berpasangan atas rekaman (10.000 kali, seed 0): selisih S+B - A (dan S+B - S pada holdout, S+B - S+D pada sesi)
#     untuk bocor terlewat, F->NF, eskalasi frame sehat/udara bersih (%), dan biaya rata-rata per frame (bobot naskah).
#     Holdout: 12 rekaman, kondisi = sehat + sembilan gangguan pada s = 1 (rekaman yang sama dipakai di semua kondisi).
#     Sesi: rekaman sesi sebagai unit.
# (b) Sensitivitas biaya: biaya bocor terlewat {5, 10, 20}, F->NF {4, 8, 16}, NF->F {1, 2, 4}, alarm palsu 1, gas dalam kelas mudah terbakar 0.5,
#     eskalasi {0.25, 0.5, 1, 2} -> 108 kombinasi; peringkat konfigurasi menurut biaya rata-rata per frame.
# Syarat: setelah SEL R78 dan R13 di kernel yang sama (SES_LIST, R13_CELL).
# ============================================================
import os, itertools, numpy as np, pandas as pd
R17_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R17'); os.makedirs(R17_DIR, exist_ok=True)
K17 = 'IF+MD+FA'; HZ17 = np.array([HAZARD[c] for c in class_names])
FR = []          # potongan per frame
def collect(data, cond, cfg, y, yp, esc, rec):
    FR.append(pd.DataFrame({'data': data, 'condition': cond, 'config': cfg, 'recording': rec, 'y': y, 'yp': yp, 'esc': esc}))

y_ho = RAW['ext'][2]; o_ho, g_ho = ORD['external']
CFG17 = [('A', 1, dict(THR), 'none'), ('S', W_FINAL, T_VAL[W_FINAL], 'none'),
         ('S+B', W_FINAL, T_BG[('train', W_FINAL)], 'none'), ('S+D', W_FINAL, T_BG[('reref', W_FINAL)], 'camera+sensor')]
for calib in ['none', 'camera+sensor']:
    i0, s0, bref, sref = EXT[calib]; bg = bref.reshape(FRAME_H, FRAME_W).astype(np.float32); ZERO_PPM = -sref
    for fname, f in [('healthy', None)] + list(FAULTS.items()):
        img, sen = (i0, s0) if f is None else f(i0.copy(), s0.copy(), 1.0, np.random.RandomState(SEED_TEST))
        P1 = predict_all(*apply_norm(nrm_p, img, sen), {K17: FUSION[K17]})
        for cname, W, thr, cb in CFG17:
            if cb == calib:
                yp, esc, _ = decide_c(smooth_P(P1, o_ho, g_ho, W), K17, SEL_D, thr); collect('holdout', fname, cname, y_ho, yp, esc, g_ho)
for ses_name, ses_dir, sub in SES_LIST:
    globals()['SES_DIR'] = ses_dir; globals()['R13_SUB'] = sub
    exec(open(R13_CELL).read(), globals())
    for cname, W, thr, b in CFG:
        yp, esc, _ = decide_c(smooth_P(P0[b], order, groups, W), K17, SEL_D, thr); collect(ses_name, 'physical faults', cname, y, yp, esc, groups)
D = pd.concat(FR, ignore_index=True)
ht, hp, ok = HZ17[D.y.values], HZ17[D.yp.values], ~D.esc.values
D['leak'] = ht != 'none'; D['missed'] = D.leak & (hp == 'none') & ok
D['f2nf'] = (ht == 'flammable') & (hp == 'non-flammable') & ok; D['nf2f'] = (ht == 'non-flammable') & (hp == 'flammable') & ok
D['fa'] = (ht == 'none') & (hp != 'none') & ok; D['within'] = (ht == 'flammable') & (hp == 'flammable') & (D.y != D.yp) & ok
D['ca_esc'] = (ht == 'none') & D.esc
def cost_cols(df, w):
    return (w['miss'] * df.missed + w['f2nf'] * df.f2nf + w['nf2f'] * df.nf2f + w['fa'] * df.fa + w['within'] * df.within + w['esc'] * df.esc)
W0 = {'miss': 10, 'f2nf': 8, 'nf2f': 2, 'fa': 1, 'within': 0.5, 'esc': 1}
D['cost'] = cost_cols(D, W0)
D['is_healthy'] = D.condition == 'healthy'

# ---------- (a) bootstrap berpasangan ----------
def per_rec(df):
    g = df.groupby(['config', 'recording'])
    out = pd.DataFrame({'missed': g.missed.sum(), 'f2nf': g.f2nf.sum(), 'frames': g.size(), 'cost': g.cost.sum(), 'leak': g.leak.sum()})
    return out
rng = np.random.default_rng(0); B = 10000; BOOT = []
for data, pairs, ref in [('holdout', [('S+B', 'A'), ('S+B', 'S')], None), ('session 18 Oct', [('S+B', 'A'), ('S+B', 'S+D')], None),
                         ('session 12 Dec', [('S+B', 'A'), ('S+B', 'S+D')], None)]:
    Dd = D[D.data == data]
    allc = per_rec(Dd)
    if data == 'holdout':
        hh = Dd[Dd.is_healthy]; hesc = hh.groupby(['config', 'recording']).esc.sum(); hn = hh.groupby(['config', 'recording']).size()
        fl = per_rec(Dd[~Dd.is_healthy])
    else:
        ca = Dd[~Dd.leak]; hesc = ca.groupby(['config', 'recording']).esc.sum(); hn = ca.groupby(['config', 'recording']).size(); fl = allc
    recs = sorted(Dd.recording.unique()); n = len(recs)
    for a, b in pairs:
        stats = {}
        for name, num, den in [('missed leaks (faults)', fl.missed, None), ('flam->nonflam (faults)', fl.f2nf, None),
                               ('escalated healthy/clean-air frames (%)', hesc, hn), ('mean cost per frame', allc.cost, allc.frames)]:
            na = num.loc[a].reindex(recs).fillna(0).values; nb = num.loc[b].reindex(recs).fillna(0).values
            if den is None: da = db = np.ones(n); scale = 1.0; agg = 'sum'
            else: da = den.loc[a].reindex(recs).fillna(0).values; db = den.loc[b].reindex(recs).fillna(0).values; scale = 100.0 if '%' in name else 1.0; agg = 'ratio'
            def stat(ix):
                if agg == 'sum': return na[ix].sum() - nb[ix].sum()
                return scale * (na[ix].sum() / max(da[ix].sum(), 1) - nb[ix].sum() / max(db[ix].sum(), 1))
            obs = stat(np.arange(n)); bs = np.array([stat(rng.integers(0, n, n)) for _ in range(B)])
            BOOT.append({'data': data, 'comparison': f'{a} - {b}', 'quantity': name, 'recordings': n, 'difference': obs,
                         'CI low': np.percentile(bs, 2.5), 'CI high': np.percentile(bs, 97.5)})
BT = pd.DataFrame(BOOT); BT.round(3).to_csv(os.path.join(R17_DIR, 'R17_paired_bootstrap.csv'), index=False)
pd.set_option('display.width', 250); print(BT.round(3).to_string(index=False))

# ---------- (b) sensitivitas biaya ----------
grid = list(itertools.product([5, 10, 20], [4, 8, 16], [1, 2, 4], [0.25, 0.5, 1, 2]))
RK = []
for data in ['holdout', 'session 18 Oct', 'session 12 Dec']:
    Dd = D[D.data == data]
    for miss, f2nf, nf2f, esc in grid:
        w = {'miss': miss, 'f2nf': f2nf, 'nf2f': nf2f, 'fa': 1, 'within': 0.5, 'esc': esc}
        c = Dd.assign(c=cost_cols(Dd, w)).groupby('config').c.mean()
        RK.append({'data': data, 'miss': miss, 'f2nf': f2nf, 'nf2f': nf2f, 'esc': esc, **{f'cost {k}': v for k, v in c.items()}, 'best': c.idxmin()})
RK = pd.DataFrame(RK); RK.round(4).to_csv(os.path.join(R17_DIR, 'R17_cost_sensitivity_grid.csv'), index=False)
WIN = RK.groupby(['data', 'best']).size().unstack(fill_value=0); WIN['combinations'] = WIN.sum(1)
WIN.to_csv(os.path.join(R17_DIR, 'R17_cost_sensitivity_wins.csv')); print(WIN)
print("✅ SEL R17 selesai.")
