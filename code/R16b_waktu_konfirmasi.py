# R16b — waktu konfirmasi peringatan (frame ketiga dari tiga frame berturut-turut), dari keputusan per frame R14.
# Holdout, sembilan gangguan pada s = 1, rekaman gas saja. Waktu = timestamp frame aktual relatif terhadap frame pertama rekaman.
# onset = frame pertama dari tiga frame peringatan berturut-turut (diketahui retrospektif);
# confirmed = frame ketiga (saat konfirmasi tersedia secara real time).
import pandas as pd, numpy as np, os, sys
src = sys.argv[1] if len(sys.argv) > 1 else 'results/R14/R14_per_frame_decisions.csv.gz'
f = pd.read_csv(src)
h = f[(f.data == 'holdout') & (f.severity == 1.0) & (f['fault'] != 'healthy') & (f['true class'] != 'Clean air')]
def first3(m, t):
    c = 0
    for i, v in enumerate(m):
        c = c + 1 if v else 0
        if c == 3: return t[i - 2], t[i]
    return np.nan, np.nan
rows = []
for (cfg, fault, rec), g in h.groupby(['config', 'fault', 'recording']):
    g = g.sort_values('frame order (s)'); t = g['frame order (s)'].values; t = t - t[0]
    warn = (g.decision != 'Clean air').values; alarm = warn & (g.decision != 'ESCALATE').values
    wo, wc = first3(warn, t); ao, ac = first3(alarm, t)
    rows.append(dict(config=cfg, fault=fault, recording=rec, warning_onset_s=wo, warning_confirmed_s=wc,
                     alarm_onset_s=ao, alarm_confirmed_s=ac))
r = pd.DataFrame(rows)
os.makedirs('results/R16b', exist_ok=True)
r.round(3).to_csv('results/R16b/R16b_confirmation_times_holdout.csv', index=False)
s = r.groupby('config')[['warning_onset_s', 'warning_confirmed_s', 'alarm_onset_s', 'alarm_confirmed_s']].agg(['count', 'median', 'max']).round(2)
s.to_csv('results/R16b/R16b_summary.csv'); print(s.to_string())
