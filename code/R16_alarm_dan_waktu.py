# ============================================================
# SEL R16 — METRIK KEJADIAN: ALARM OTOMATIS DIPISAH DARI ESKALASI, DAN WAKTU (R2-0, R2-1)
# Satu kejadian = satu rekaman gas (holdout: 9 rekaman gas x [sehat + 9 gangguan pada s = 1]; sesi: semua rekaman gas).
# Untuk tiap kejadian dan konfigurasi (A, S, S+B, S+D) dihitung:
#   - terdeteksi (alarm atau eskalasi)   : >= 3 frame berturut-turut diputuskan gas atau dieskalasi (kriteria naskah)
#   - terdeteksi oleh alarm otomatis     : >= 3 frame berturut-turut diputuskan gas (tanpa eskalasi)
#   - terdeteksi oleh alarm gas yang benar: >= 3 frame berturut-turut diputuskan sebagai gas yang benar
#   - waktu ke peringatan pertama / alarm pertama (s dari awal rekaman; awal deretan 3 frame)
#   - jeda terlama tanpa peringatan (s): deretan terpanjang frame bukan gas dan bukan eskalasi
#   - jeda alarm terlama setelah alarm pertama (s): deretan terpanjang frame tanpa alarm setelah alarm pertama (pemulihan alarm)
# Keputusan per frame dihitung ulang persis seperti R14/R13 (IF+MD+FA seed 42). Syarat: setelah SEL R78 dan R13 di kernel yang sama.
# ============================================================
import os, numpy as np, pandas as pd
R16_DIR = os.path.join(OUT_DIR, 'riset_lanjutan_R16'); os.makedirs(R16_DIR, exist_ok=True)
KEY16 = 'IF+MD+FA'; HZ16 = np.array([HAZARD[c] for c in class_names])

def runs(mask):
    """daftar (awal, akhir) indeks deretan True."""
    m = np.r_[False, mask, False].astype(int); d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))

def event_metrics(t, y, yp, esc):
    t = t - t[0]; gas = (HZ16[yp] != 'none') & ~esc; warn = gas | esc; corr = (yp == y) & ~esc
    def first(mask):
        for a, b in runs(mask):
            if b - a + 1 >= 3: return float(t[a])
        return np.nan
    def longest(mask):
        best = 0.0
        for a, b in runs(mask):
            dur = (t[b + 1] if b + 1 < len(t) else t[b]) - t[a]; best = max(best, float(dur))
        return best
    fa = first(gas)
    after = (~gas) & (t > fa) if not np.isnan(fa) else np.zeros_like(gas)
    return {'detected (alarm or escalation)': not np.isnan(first(warn)), 'detected by automatic alarm': not np.isnan(fa),
            'detected by correct-gas alarm': not np.isnan(first(corr)), 'time to first warning (s)': first(warn),
            'time to first alarm (s)': fa, 'longest time without warning (s)': longest(~warn),
            'longest alarm interruption after first alarm (s)': longest(after) if not np.isnan(fa) else np.nan,
            'duration (s)': float(t[-1])}

ROWS16 = []
def add_events(data, cond, cfg, t, y, rec, yp, esc):
    for r in np.unique(rec):
        ix = np.where(rec == r)[0]
        if HZ16[y[ix[0]]] == 'none': continue
        ix = ix[np.argsort(t[ix])]
        ROWS16.append({'data': data, 'condition': cond, 'config': cfg, 'recording': r, 'class': class_names[y[ix[0]]],
                       **event_metrics(t[ix], y[ix], yp[ix], esc[ix])})

# ---------- 1) holdout ----------
y_ho = RAW['ext'][2]; order_ho, groups_ho = ORD['external']
CFG_HO = [('A', 1, dict(THR), 'none'), ('S', W_FINAL, T_VAL[W_FINAL], 'none'),
          ('S+B', W_FINAL, T_BG[('train', W_FINAL)], 'none'), ('S+D', W_FINAL, T_BG[('reref', W_FINAL)], 'camera+sensor')]
for calib in ['none', 'camera+sensor']:
    i0, s0, bref, sref = EXT[calib]; bg = bref.reshape(FRAME_H, FRAME_W).astype(np.float32); ZERO_PPM = -sref
    for fname, f in [('healthy', None)] + list(FAULTS.items()):
        img, sen = (i0, s0) if f is None else f(i0.copy(), s0.copy(), 1.0, np.random.RandomState(SEED_TEST))
        P1 = predict_all(*apply_norm(nrm_p, img, sen), {KEY16: FUSION[KEY16]})
        for cname, W, thr, cb in CFG_HO:
            if cb != calib: continue
            Pw = smooth_P(P1, order_ho, groups_ho, W); yp, esc, _ = decide_c(Pw, KEY16, SEL_D, thr)
            add_events('holdout', fname, cname, order_ho, y_ho, groups_ho, yp, esc)

# ---------- 2) sesi independen ----------
for ses_name, ses_dir, sub in SES_LIST:
    globals()['SES_DIR'] = ses_dir; globals()['R13_SUB'] = sub
    exec(open(R13_CELL).read(), globals())
    for cname, W, thr, b in CFG:
        Pw = smooth_P(P0[b], order, groups, W); yp, esc, _ = decide_c(Pw, KEY16, SEL_D, thr)
        add_events(ses_name, 'physical faults', cname, order, y, groups, yp, esc)

EV = pd.DataFrame(ROWS16); EV.round(2).to_csv(os.path.join(R16_DIR, 'R16_events_per_recording.csv'), index=False)
def summ(g):
    return pd.Series({'events': len(g), 'detected (alarm or escalation)': int(g['detected (alarm or escalation)'].sum()),
                      'detected by automatic alarm': int(g['detected by automatic alarm'].sum()),
                      'detected by correct-gas alarm': int(g['detected by correct-gas alarm'].sum()),
                      'median time to first warning (s)': g['time to first warning (s)'].median(),
                      'max time to first warning (s)': g['time to first warning (s)'].max(),
                      'median time to first alarm (s)': g['time to first alarm (s)'].median(),
                      'max time to first alarm (s)': g['time to first alarm (s)'].max(),
                      'max longest time without warning (s)': g['longest time without warning (s)'].max(),
                      'median longest alarm interruption (s)': g['longest alarm interruption after first alarm (s)'].median()})
EV['group'] = np.where(EV['condition'] == 'healthy', 'holdout, healthy', np.where(EV['data'] == 'holdout', 'holdout, nine faults', EV['data']))
SUM16 = EV.groupby(['group', 'config'], sort=False).apply(summ).reset_index()
SUM16.round(2).to_csv(os.path.join(R16_DIR, 'R16_summary.csv'), index=False)
pd.set_option('display.width', 260); print(SUM16.round(1).to_string(index=False))
print("✅ SEL R16 selesai.")
