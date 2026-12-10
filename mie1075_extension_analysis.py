"""Summarize real experiment CSVs; no synthetic results or invented metrics."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def boolean(series):
    vals=series.astype(str).str.lower().str.strip()
    return vals.map({'true':True,'false':False,'1':True,'0':False})


def wilson(k,n):
    if n==0:return np.nan,np.nan
    p=k/n; z=1.95996398454; denom=1+z*z/n
    middle=(p+z*z/(2*n))/denom; half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return max(0.,middle-half),min(1.,middle+half)


def summarize(df,groups):
    rows=[]
    for key,g in df.groupby(groups,dropna=False,sort=False):
        key=(key,) if len(groups)==1 else key
        s=boolean(g.success)
        if s.isna().any():raise ValueError('Missing or invalid success status')
        ok=g[s];k=len(ok);n=len(g);lo,hi=wilson(k,n)
        row=dict(zip(groups,key));row.update(trials=n,successes=k,success_rate=k/n,wilson_low=lo,wilson_high=hi)
        if 'clean_success' in g and boolean(g.clean_success).notna().any():
            clean=boolean(g.clean_success).dropna();row.update(clean_successes=int(clean.sum()),clean_success_rate=float(clean.mean()))
        for c in ('localization_xy_error_m','grasp_xy_error_m','transport_xy_error_m','placement_xy_error_m','final_xy_error_m','box_yaw_error_deg'):
            if c in g:
                src=ok if c=='final_xy_error_m' else g
                vals=pd.to_numeric(src[c],errors='coerce').dropna()
                units=1 if c.endswith('_deg') else 100
                label=c if units==1 else c.removesuffix('_m')+'_cm'
                row.update({label+'_n':len(vals),label+'_mean':vals.mean()*units,label+'_median':vals.median()*units,label+'_std':vals.std()*units})
        rows.append(row)
    return pd.DataFrame(rows)


def paired(df):
    """Only compare variants of the same seed, class, trial AND actual pose."""
    keys=['seed','object','trial','camera_seed','start_x','start_y','yaw_rad']
    if not all(k in df for k in keys+['variant','success']):return pd.DataFrame()
    rows=[]
    for (ex,obj),g in df.groupby(['experiment','object']):
        pivot=g.assign(_ok=boolean(g.success)).pivot(index=keys,columns='variant',values='_ok')
        variants=list(pivot.columns)
        for i,a in enumerate(variants):
            for b in variants[i+1:]:
                v=pivot[[a,b]].dropna(); aa=v[a].astype(bool);bb=v[b].astype(bool)
                rows.append(dict(experiment=ex,object=obj,variant_a=a,variant_b=b,paired_n=len(v),both_success=int((aa&bb).sum()),a_only=int((aa&~bb).sum()),b_only=int((~aa&bb).sum()),both_fail=int((~aa&~bb).sum())))
    return pd.DataFrame(rows)


def analyze(paths,out):
    out.mkdir(parents=True,exist_ok=True); runs=[]; perception=[]
    for path in paths:
        d=pd.read_csv(path);d['source']=str(path)
        if 'correct_target' in d:perception.append(d);continue
        if 'success' not in d:raise ValueError(f'No success column in {path}')
        if 'experiment' not in d:d['experiment']='recorded_original' if path.name=='mie1075_final_results.csv' else 'push' if 'displacement_x_m' in d else 'original_batch'
        if 'variant' not in d:d['variant']='original' if d.experiment.iloc[0]!='push' else 'push'
        if 'seed' not in d:d['seed']=2026 if path.name=='mie1075_final_results.csv' else path.stem
        runs.append(d)
    if runs:
        d=pd.concat(runs,ignore_index=True); groups=['experiment','variant','object']
        s=summarize(d,groups);s.to_csv(out/'success_summary.csv',index=False)
        summarize(d,groups+['seed']).to_csv(out/'by_seed.csv',index=False)
        failures=d[~boolean(d.success).astype(bool)].copy();failures['stage']=failures.stage.fillna('unknown').replace({'complete':'final_verification'})
        failures.groupby(groups+['stage'],dropna=False).size().rename('count').reset_index().to_csv(out/'failure_stages.csv',index=False)
        ext=d[d.experiment.isin(['ablation','clutter','side','rrt'])]
        if len(ext):paired(ext).to_csv(out/'paired_comparisons.csv',index=False)
        labels=s.apply(lambda r:f'{r.experiment}\n{r.variant}\n{r.object}',axis=1)
        fig,ax=plt.subplots(figsize=(max(7,.55*len(s)),4.5));ax.bar(range(len(s)),100*s.success_rate);ax.set_xticks(range(len(s)),labels,rotation=50,ha='right',fontsize=8);ax.set_ylim(0,108);ax.set_ylabel('Success rate (%)');ax.set_title('Observed success rates (grouped by experiment)');fig.tight_layout();fig.savefig(out/'success_rates.png',dpi=180);plt.close(fig)
        for metric,label,success_only in [('final_xy_error_m','Final XY error (cm)',True),('localization_xy_error_m','Localization XY error (cm)',False)]:
            if metric not in d:continue
            q=d[boolean(d.success).astype(bool)].copy() if success_only else d.copy()
            q['cm']=pd.to_numeric(q[metric],errors='coerce')*100
            valid=[(f'{ex}\n{v}\n{o}',g.cm.dropna().to_numpy()) for (ex,v,o),g in q.groupby(groups) if g.cm.notna().any()]
            if valid:
                fig,ax=plt.subplots(figsize=(max(7,.55*len(valid)),4.5));ax.boxplot([v for _,v in valid]);ax.set_xticklabels([k for k,_ in valid],rotation=50,ha='right',fontsize=8)
                if success_only:ax.axhline(4,linestyle='--',label='4 cm tolerance');ax.legend()
                ax.set_ylabel(label);ax.set_title('Successful trials only' if success_only else 'All trials with measured localization');fig.tight_layout();fig.savefig(out/(metric+'.png'),dpi=180);plt.close(fig)
        print(s.to_string(index=False))
    if perception:
        d=pd.concat(perception,ignore_index=True);rows=[]
        for (scene,t),g in d.groupby(['scene','threshold']):
            valid=g[g.error.fillna('').eq('')]; key='false_accept' if scene in ('unknown','empty') else 'correct_target';v=boolean(valid[key]).dropna();rows.append(dict(scene=scene,threshold=t,attempts=len(g),valid=len(v),errors=len(g)-len(valid),metric=key,count=int(v.sum()),rate=float(v.mean()) if len(v) else np.nan))
        pd.DataFrame(rows).to_csv(out/'perception_summary.csv',index=False)
    print('Analysis saved to',out)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('csv',type=Path,nargs='+');ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();analyze(a.csv,a.out)
