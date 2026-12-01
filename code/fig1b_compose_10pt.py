# Figure 1(b): heatmaps with the in-image titles cropped off (top 33 px of the original = first three
# thermal pixel rows) and the titles set above the images at 10 pt for a given print width
import sys
from PIL import Image, ImageDraw, ImageFont
SRC, OUT, WIN = sys.argv[1], sys.argv[2], float(sys.argv[3])
im = Image.open(SRC).convert('RGB'); f = 4
im = im.crop((0, 33, im.size[0], im.size[1]))
im = im.resize((im.size[0] * f, im.size[1] * f), Image.NEAREST); W, H = im.size
em = round(10 / 72 * W / WIN); strip = round(1.45 * em)
F = ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf', em)
out = Image.new('RGB', (W, H + strip), 'white'); out.paste(im, (0, strip)); dr = ImageDraw.Draw(out)
half = 371 * f
for t, x0, x1 in (('Raw temperature', 0, half), ('Pseudo-absorbance', half, W)):
    tw = dr.textlength(t, font=F); dr.text(((x0 + x1) / 2 - tw / 2, (strip - em) / 2 - 0.05 * em), t, font=F, fill='black')
out.save(OUT); print('em', em, out.size)
