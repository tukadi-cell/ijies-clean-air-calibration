# ringkasan R13 untuk naskah (IF+MD+FA seed 42 dan IF paper)
rows=[]
gas = HZ[y] != 'none'; ca = ~gas; flam = HZ[y]=='flammable'
def line(name, yp, esc, alert):
    ok=~esc; hp=HZ[yp]
    return {'config': name, 'leak frames': int(gas.sum()), 'missed leaks': int((gas & (hp=='none') & ok).sum()),
            'correct gas alarms (% of leak frames)': ((yp==y) & ok & gas).sum()/gas.sum()*100,
            'any gas alarm (% of leak frames)': (gas & (hp!='none') & ok).sum()/gas.sum()*100,
            'escalated (% of leak frames)': (esc & gas).sum()/gas.sum()*100,
            'flam->nonflam': int((flam & (hp=='non-flammable') & ok).sum()),
            'clean-air frames': int(ca.sum()), 'gas false alarms': int((ca & (hp!='none') & ok).sum()),
            'clean air correct (%)': ((yp==y) & ok & ca).sum()/ca.sum()*100,
            'escalated (% of clean-air frames)': (esc & ca).sum()/ca.sum()*100,
            'maintenance alerts (% of all frames)': alert.mean()*100}
for key in ['IF+MD+FA','IF paper']:
    yr=P0['train'][key].argmax(1); rows.append({'model':key, **line('fusion only (no decision layer)', yr, np.zeros(len(yr),bool), np.zeros(len(yr),bool))})
    for cname, W, thr, b in CFG:
        P = smooth_P(P0[b], order, groups, W); rows.append({'model':key, **line(cname, *decide_c(P, key, SEL_D, thr))})
T13=pd.DataFrame(rows); T13.round(2).to_csv(os.path.join(R13_DIR,'R13_table_for_paper.csv'),index=False)
print(T13.round(1).to_string(index=False))
# model kamera saja / sensor saja
for k in ['CO','SO']:
    yr=P0['train'][k].argmax(1); print(k, 'acc', (yr==y).mean()*100, 'missed', int((gas&(HZ[yr]=='none')).sum()))
yr=P0['reref']['IF+MD+FA'].argmax(1); print('IF+MD+FA reref argmax acc',(yr==y).mean()*100,'missed',int((gas&(HZ[yr]=='none')).sum()))
