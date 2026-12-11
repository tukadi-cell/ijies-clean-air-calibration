rows=[]
for dname,(i0,s0,y0),bref,sref in [('internal',RAW['test'],background_ref,sensor_bg),('holdout',RAW['ext'],background_ref,sensor_bg)]:
    bg=bref.reshape(FRAME_H,FRAME_W).astype(np.float32); ZERO_PPM=-sref
    for fname,f in FAULTS.items():
        for s in ([0,1.0] if fname==FAULT_ORDER[0] else [1.0]):
            img,sen=f(i0.copy(),s0.copy(),s,np.random.RandomState(SEED_TEST))
            P=predict_all(*apply_norm(nrm_p,img,sen),{})
            rows.append({'data':dname,'fault':'healthy' if s==0 else fname,
              'camera AE p95 (%)':(P['cam']>THR[('cam',CAM_PCT)]).mean()*100,
              'sensor AE p99.5 (%)':(P['sen']>THR[('sen',SEL_D['sen'])]).mean()*100,
              'consistency p95 (%)':(P['cons']>THR[('cons',SEL_D['cons'])]).mean()*100})
SENS=pd.DataFrame(rows); SENS.round(2).to_csv(os.path.join(OUT_DIR,'riset_lanjutan_R13','R13_indicator_sensitivity_selected_thresholds.csv'),index=False)
print(SENS.round(1).to_string(index=False))
# hitung data
import glob
raw_rows=0; kept=0
for label in sorted(os.listdir(EXTERNAL_DIR)):
    p=os.path.join(EXTERNAL_DIR,label,'fused_dataset.csv')
    if label in class_names and os.path.isfile(p): raw_rows+=len(pd.read_csv(p))
print('holdout csv rows',raw_rows,'final',len(ext_df))
print('master',len(master_df), {k:len(v) for k,v in split_dfs.items()})
