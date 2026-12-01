# Figure 1(c): digitize the three MOS response curves from the original image (colour tracing per pixel column)
# so that the plot can be redrawn at print size with 10-pt text. Output: results/Fig1c/fig1c_digitized.csv
import sys, numpy as np, pandas as pd
from PIL import Image
SRC = sys.argv[1] if len(sys.argv) > 1 else 'figures/source/sensor_response_original.png'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'results/Fig1c/fig1c_digitized.csv'
im = np.array(Image.open(SRC).convert('RGB')).astype(float)
# axis calibration from the tick marks of the original image (pixels)
XT = {-25: 515.0, 0: 752.0, 25: 989.0, 50: 1227.0, 75: 1464.0, 100: 1701.0, 125: 1938.0}
YT = {1.00: 256.0, 0.75: 419.0, 0.50: 581.0, 0.25: 744.0, 0.00: 907.0}
ax, bx = np.polyfit(list(XT.values()), list(XT.keys()), 1)
ay, by = np.polyfit(list(YT.values()), list(YT.keys()), 1)
COL = {'TGS2610': (31, 78, 121), 'TGS2630': (197, 90, 17), 'MQ-2': (84, 130, 53)}
X0, X1, Y0, Y1 = 362, im.shape[1] - 4, 200, 935          # plot area (left spine at x = 355-359)
rows = np.arange(Y0, Y1)
data = {'t_s': (np.arange(X0, X1) * ax + bx)}
for name, c in COL.items():
    d = np.sqrt(((im[Y0:Y1, X0:X1, :] - np.array(c)) ** 2).sum(2))
    yv = []
    for j in range(d.shape[1]):
        hit = rows[d[:, j] < 45]
        yv.append(np.median(hit) * ay + by if len(hit) else np.nan)
    yv = pd.Series(yv)
    data[name + '_found'] = yv.notna().astype(int)
    data[name] = yv.interpolate(limit_direction='both').to_numpy()
df = pd.DataFrame(data); df.to_csv(OUT, index=False, float_format='%.4f')
print(OUT, len(df), 'columns; coverage', {k: round(df[k + '_found'].mean(), 3) for k in COL})
