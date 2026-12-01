# Figure 1(a): redraw the in-photo labels at 10 pt for a given print width (labels only; photo pixels unchanged
# except under the label boxes, which were already covered by the earlier labels)
import sys
from PIL import Image, ImageDraw, ImageFont
SRC = sys.argv[1]; OUT = sys.argv[2]; WIN = float(sys.argv[3])  # print width in inches
im = Image.open(SRC).convert('RGB'); W, H = im.size
em = round(10 / 72 * W / WIN)                    # 10 pt in pixels at the print width
F = ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf', em)
dr = ImageDraw.Draw(im)
# (lines, old box x0,y0,x1,y1, centre x, bottom y)
L = [(['Computer'], (270, 278, 535, 352), 402, 356),
     (['Thermal camera', 'MLX90640'], (640, 332, 1078, 466), 860, 470),
     (['MOS sensors', 'TGS2610,', 'TGS2630, MQ-2'], (885, 82, 1322, 278), 1103, 282),
     (['Nozzle'], (1200, 333, 1386, 405), 1293, 409),
     (['Gas valve'], (1275, 445, 1530, 520), None, 524)]
pad, gap = round(0.25 * em), round(0.12 * em)
boxes = []
for lines, old, cx, bot in L:
    ws = [dr.textlength(t, font=F) for t in lines]; lh = em + gap
    w = max(ws) + 2 * pad; h = lh * len(lines) - gap + 2 * pad
    if cx is None: x0 = old[0]; x1 = max(old[2], x0 + w)
    else: x0 = min(old[0], cx - w / 2); x1 = max(old[2], cx + w / 2)
    y1 = max(old[3], bot); y0 = min(old[1], y1 - h)
    x1 = min(x1, W - 2)
    dr.rectangle([x0, y0, x1, y1], fill=(46, 110, 46))
    cy = (y0 + y1) / 2 - (lh * len(lines) - gap) / 2
    for k, (t, tw) in enumerate(zip(lines, ws)):
        dr.text(((x0 + x1) / 2 - tw / 2, cy + k * lh - 0.1 * em), t, font=F, fill='white')
    boxes.append((round(x0), round(y0), round(x1), round(y1)))
im.save(OUT); print('em px', em, boxes)
