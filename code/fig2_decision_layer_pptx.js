// Figure 2: hazard-conservative decision layer as an editable PowerPoint slide (16.5 cm wide, all text 10 pt)
const pptxgen = require('pptxgenjs');
const pres = new pptxgen();
const W = 6.5, H = 2.4;                                  // 16.5 cm: fits the 17.2-cm IJIES single-column text width
pres.defineLayout({ name: 'WIDE_FLAT', width: W, height: H }); pres.layout = 'WIDE_FLAT';
pres.theme = { headFontFace: 'Times New Roman', bodyFontFace: 'Times New Roman' };
pres.title = 'Hazard-conservative decision layer (wide)';
const s = pres.addSlide();
const t = (x, o = {}) => ({ text: x, options: o }), br = { breakLine: true };
function box(x, y, w, h, text, o = {}) {
  s.addText(text, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.05, x, y, w, h,
    fill: { color: o.dashed ? 'D9D9D9' : 'FFFFFF' },
    line: { color: '000000', width: o.dashed ? 1.25 : 0.75, dashType: o.dashed ? 'dash' : 'solid' },
    fontFace: 'Times New Roman', fontSize: 10, color: '000000', bold: false,
    align: 'center', valign: 'middle', margin: 2, objectName: o.name });
  return { x, y, w, h, r: x + w, b: y + h, cx: x + w / 2, cy: y + h / 2 };
}
function arr(x1, y1, x2, y2) {
  s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    flipH: x2 < x1, flipV: y2 < y1, line: { color: '000000', width: 0.75, endArrowType: 'triangle' } });
}
const B = { bold: true };
const g = 0.14, top = 0.03, bot = H - 0.03;
const c1 = 0.02, w1 = 1.08, c2 = c1 + w1 + g, w2 = 1.3, c3 = c2 + w2 + g, w3 = 0.95, c4 = c3 + w3 + g, w4 = 1.45, c5 = c4 + w4 + g, w5 = W - 0.02 - c5;
const cam = box(c1, top, w1, 0.42, [t('Thermal camera', Object.assign({}, B, br)), t('32 × 24 frame', B)], { name: 'Thermal camera' });
const mos = box(c1, bot - 0.58, w1, 0.58, [t('MOS sensors', Object.assign({}, B, br)), t('TGS2610, TGS2630, MQ-2', B)], { name: 'MOS sensors' });
const cae = box(c2, top, w2, 0.42, [t('Camera autoencoder score')], { name: 'Camera AE' });
const sae = box(c2, bot - 0.42, w2, 0.42, [t('Sensor autoencoder score')], { name: 'Sensor AE' });
const fus = box(c2, cae.b + 0.12, w2, sae.y - cae.b - 0.24, [t('Fusion model IF+MD+FA: class probabilities;', br),
  t('Camera Only vs. Sensor Only: consistency |Δ'), t('p', { italic: true }), t('gas', { subscript: true }), t('|')], { name: 'Fusion model' });
const smo = box(c3, top, w3, bot - top, [t('Causal temporal smoothing of probabilities and indicators (moving average over the last W = 5 frames, about 2.5 s)')], { dashed: true, name: 'Temporal smoothing' });
const cal = box(c4, top, w4, 0.74, [t('Clean-air recording of the same session (1–10 min, unlabeled) → detector thresholds')], { dashed: true, name: 'Clean-air calibration' });
const rul = box(c4, cal.b + 0.2, w4, bot - cal.b - 0.2, [t('Hazard-conservative decision rule', br),
  t('flag: score or consistency > threshold; never “no hazard” while a modality indicates gas')], { name: 'Decision rule' });
const hh = 0.5;
const nor = box(c5, top, w5, hh, [t('Normal mode:', br), t('fused gas class')], { name: 'Normal mode' });
const esc = box(c5, bot - hh, w5, hh, [t('Escalation to operator')], { name: 'Escalation' });
const deg = box(c5, nor.b + 0.14, w5, esc.y - nor.b - 0.28, [t('Degraded mode:', br), t('remaining modality + maintenance alert')], { name: 'Degraded mode' });
arr(cam.r, cam.cy, cae.x, cae.cy); arr(mos.r, sae.cy, sae.x, sae.cy);
arr(cam.r - 0.25, cam.b, fus.x, fus.y + 0.25); arr(mos.r - 0.25, mos.y, fus.x, fus.b - 0.25);
for (const b of [cae, fus, sae]) arr(b.r, b.cy, smo.x, b.cy);
arr(smo.r, rul.cy, rul.x, rul.cy); arr(cal.cx, cal.b, cal.cx, rul.y);
arr(rul.r, rul.y + 0.12, nor.x, nor.cy); arr(rul.r, deg.cy, deg.x, deg.cy); arr(rul.r, rul.b - 0.12, esc.x, esc.cy);
pres.writeFile({ fileName: 'Figure2_decision_layer.pptx' }).then(f => console.log('saved', f));
