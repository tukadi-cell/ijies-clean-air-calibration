# Figure 3 (single-column 2027 version): four panels drawn at print size (3.15 in wide), all text 10 pt
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, pandas as pd, numpy as np, sys
from decimal import Decimal, ROUND_HALF_UP
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 10, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6})
src = sys.argv[1] if len(sys.argv) > 1 else 'results/R78/R78_summary_for_paper.csv'
out = sys.argv[2] if len(sys.argv) > 2 else 'figures'
d = pd.read_csv(src); d = d[(d.data == 'holdout') & (d.policy == 'DM v3 (IF+MD+FA)')].set_index('config')
C = ['A', 'S', 'B', 'S+B', 'C', 'D', 'S+D']
hu = lambda v, n: str(Decimal(str(float(v))).quantize(Decimal(1).scaleb(-n), ROUND_HALF_UP))
P = [('a', 'Missed leaks s=1, camera dead', 'Missed leak frames', 0),
     ('b', 'Flam→nonflam s=1 (sum)', 'Errors (frames)', 0),
     ('c', 'Healthy alerts (%)', 'Alerts (%)', 2),
     ('d', 'Mean cost area, C_esc=1', 'Mean cost area', 3)]
for k, col, ylab, nd in P:
    v = d.loc[C, col].to_numpy(float); x = np.arange(len(C))
    fig = plt.figure(figsize=(3.15, 2.05)); ax = fig.add_axes([0.19, 0.13, 0.79, 0.84])
    ax.bar(x, v, 0.7, color=['black' if c == 'S+B' else '0.65' for c in C], edgecolor='black', lw=0.5)
    rot = 90 if nd else 0
    top = v.max() * (1.45 if nd else 1.18)
    for xi, vi, c in zip(x, v, C):
        ax.text(xi, vi + top * 0.02, hu(vi, nd), ha='center', va='bottom', fontsize=10, rotation=rot,
                weight='bold' if c == 'S+B' else 'normal')
    ax.set_ylim(0, top); ax.set_xticks(x); ax.set_xticklabels(C)
    ax.tick_params(axis='y', length=2); ax.tick_params(axis='x', length=0)
    ax.set_ylabel(ylab); ax.grid(axis='y', color='0.88', lw=0.4); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    fig.savefig(f'{out}/Figure3{k}_configurations.png', dpi=600)
    plt.close(fig)
print('ok')
