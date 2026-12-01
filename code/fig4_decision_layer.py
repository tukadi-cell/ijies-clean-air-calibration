# Diagram lapisan keputusan (hitam-putih), satu kolom IREA (8,15 cm)
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'Liberation Serif','font.size':7,'mathtext.fontset':'stix'})
W,H=8.15/2.54,7.4/2.54
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,92); ax.axis('off')
def box(x,y,w,h,t,new=False,bold=False,fs=7):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.4,rounding_size=1.2',lw=1.2 if new else 0.8,
                 ec='black',fc='0.85' if new else 'white',ls='--' if new else '-'))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,weight='bold' if bold else 'normal',linespacing=1.2)
def arr(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=7,lw=0.7,color='black',shrinkA=0,shrinkB=0))
# kolom kiri, tengah, kanan
box(1,79,27,11,'Thermal camera\n32 × 24 frame',bold=True)
box(72,79,27,11,'MOS sensors\nTGS2610, TGS2630,\nMQ-2',bold=True)
box(1,62,27,10,'Camera\nautoencoder score')
box(72,62,27,10,'Sensor\nautoencoder score')
box(33,62,34,28,'Fusion model\nIF+MD+FA:\nclass probabilities\n\nCamera Only vs.\nSensor Only:\nconsistency $|\\Delta p_{\\mathrm{gas}}|$',fs=6.8)
arr(28.8,84.5,32.2,84.5); arr(71.2,84.5,67.8,84.5)
arr(14.5,78.2,14.5,72.8); arr(85.5,78.2,85.5,72.8)
# smoothing (baru)
box(1,45,98,9,'Causal temporal smoothing of probabilities and indicators\n(moving average over the last W = 5 frames, about 2.5 s)',new=True)
for x in (14.5,50,85.5): arr(x,61.2,x,54.8)
# kalibrasi (baru) + aturan
box(1,24,29,15,'Clean-air recording\nof the same session\n(1–10 min, unlabeled)\n→ detector thresholds',new=True,fs=6.6)
box(37,25,62,13,'Hazard-conservative decision rule\nflag: score or consistency > threshold;\nnever “no hazard” while a modality indicates gas',fs=6.6)
arr(30.8,31.5,36.2,31.5)
arr(68,44.2,68,38.8)
# keluaran
box(1,3,29,12,'Normal mode:\nfused gas class')
box(35.5,3,29,12,'Degraded mode:\nremaining modality\n+ maintenance alert')
box(70,3,29,12,'Escalation\nto operator')
arr(52,24.2,16,15.8); arr(68,24.2,50,15.8); arr(84,24.2,84.5,15.8)
fig.savefig('fig_decision_layer.png',dpi=600)
