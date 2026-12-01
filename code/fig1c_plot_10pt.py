# Figure 1(c): normalized MOS responses (digitized from the original image) redrawn at print size, all text 10 pt
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
SRC = sys.argv[1] if len(sys.argv) > 1 else 'results/Fig1c/fig1c_digitized.csv'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'figures/Figure1c_sensor_response.png'
WIN, HIN = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (2.46, 1.42)
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 10, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
d = pd.read_csv(SRC)
C = {'TGS2610': '#1f4e79', 'TGS2630': '#c55a11', 'MQ-2': '#548235'}
fig = plt.figure(figsize=(WIN, HIN))
BOT, TOP = 0.37, 0.25                                   # inches for tick labels + x label, and for the legend
ax = fig.add_axes([0.225, BOT / HIN, 0.755, (HIN - BOT - TOP) / HIN])
for n, c in C.items():
    f = d[n + '_found'].to_numpy().astype(bool); i0, i1 = np.argmax(f), len(f) - 1 - np.argmax(f[::-1])
    ax.plot(d.t_s[i0:i1 + 1], d[n][i0:i1 + 1], color=c, lw=0.9, label=n)
ax.axvline(0, color='0.35', lw=0.6, ls=(0, (3, 2)))
ax.set_xlim(-42, 142); ax.set_ylim(-0.04, 1.06)
ax.set_xticks([0, 50, 100]); ax.set_yticks([0, 0.5, 1.0]); ax.set_yticklabels(['0', '0.5', '1'])
ax.set_xlabel('Time since gas release (s)', labelpad=1); ax.set_ylabel('Normalized\nresponse', labelpad=2, linespacing=0.95)
ax.grid(axis='y', color='0.88', lw=0.4); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.legend(loc='lower center', bbox_to_anchor=(0.43, 1.0), ncol=3, frameon=False, handlelength=0.9, handletextpad=0.3,
          columnspacing=0.6, borderaxespad=0.1)
fig.savefig(OUT, dpi=600); print(OUT)
