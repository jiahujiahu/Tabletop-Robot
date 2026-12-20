"""Summarize V3 experiment CSVs, preserving matched controls and incomplete runs."""
from pathlib import Path
import argparse
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BOOL=['success','target_correct','fallback_used','push_success','redetected','distractor_contact','table_contact','lifted','transported','released']
KEY=['seed','trial','object','start_x','start_y','yaw_rad','camera_seed']
GRASP=['single_top','single_side','single_auto','multi_top','multi_auto']
ADAPTIVE=['adaptive_clear','blocked_direct_only','adaptive_blocked']


def summarize(root):
    root=Path(root);out=root/'analysis';out.mkdir(exist_ok=True)
    manifest=json.loads((root/'experiment_plan.json').read_text())
    frames=[];checks=[]
    for job in manifest:
        path=root/job['file'];expected=job['expected_rows']
        if not path.exists() or path.stat().st_size==0:
            checks.append(dict(file=job['file'],expected_rows=expected,observed_rows=0,valid_rows=0,status='missing'));continue
        try:d=pd.read_csv(path,keep_default_na=False)
        except pd.errors.EmptyDataError:
            checks.append(dict(file=job['file'],expected_rows=expected,observed_rows=0,valid_rows=0,status='empty'));continue
        for col in BOOL:
            s=d[col].astype(str).str.lower();assert s.isin(['true','false']).all(),f'Unexpected {col} in {path}'
            d[col]=s.eq('true')
        variants=GRASP if job['experiment']=='grasp' else ADAPTIVE
        objects=['cup','bottle','box'] if job['experiment']=='grasp' else ['box']
        expected_keys={(o,t,v) for o in objects for t in range(1,job['trials']+1) for v in variants}
        seen=list(zip(d.object,d.trial,d.variant));valid=(d.seed.eq(job['seed']) & d.experiment.eq(job['experiment']) & d.algorithm_version.eq('adaptive_v3') & pd.Series([k in expected_keys for k in seen],index=d.index))
        unique=~d.duplicated(['object','trial','variant'],keep=False);d2=d.loc[valid & unique].copy()
        complete=len(d)==expected and len(d2)==expected and set(seen)==expected_keys
        checks.append(dict(file=job['file'],expected_rows=expected,observed_rows=len(d),valid_rows=len(d2),status='complete' if complete else 'incomplete_or_invalid'))
        d2['cohort']=job['cohort'];d2['source_file']=job['file'];d2['job_complete']=complete;frames.append(d2)
    coverage=pd.DataFrame(checks);coverage.to_csv(out/'run_coverage.csv',index=False)
    if not frames or not any(len(f) for f in frames):return coverage,None
    data=pd.concat(frames,ignore_index=True)
    data['error_cm_success']=pd.to_numeric(data['final_xy_error_m'],errors='coerce').where(data.success)*100
    data['push_selected']=data.decision.eq('push');data['side_selected']=data.grasp_mode.eq('side')
    data['fallback_success']=data.fallback_used & data.success
    data.to_csv(out/'all_observed.csv',index=False)
    # Exclude incomplete jobs from headline summaries; all observed rows remain in audit table.
    full=data[data.job_complete].copy()
    metrics=dict(trials=('success','size'),successes=('success','sum'),correct_targets=('target_correct','sum'),side_selected=('side_selected','sum'),fallbacks=('fallback_used','sum'),fallback_successes=('fallback_success','sum'),push_selected=('push_selected','sum'),push_successes=('push_success','sum'),redetections=('redetected','sum'),distractor_contacts=('distractor_contact','sum'),table_contacts=('table_contact','sum'),mean_success_error_cm=('error_cm_success','mean'))
    for group,name in [(['cohort','experiment','variant'],'summary'),(['cohort','experiment','variant','object'],'by_object'),(['cohort','experiment','variant','seed'],'by_seed')]:
        s=full.groupby(group).agg(**metrics).reset_index();s['success_rate']=s.successes/s.trials;s.to_csv(out/(name+'.csv'),index=False)
    full[~full.success].to_csv(out/'failures.csv',index=False)
    pairs=[]
    for cohort,g in full[full.experiment.eq('grasp')].groupby('cohort'):
        for baseline,auto in [('single_top','single_auto'),('multi_top','multi_auto')]:
            a=g[g.variant.eq(baseline)];b=g[g.variant.eq(auto)]
            paired=a[KEY+['success','stage','error']].merge(b[KEY+['success','stage','error','grasp_mode','fallback_used']],on=KEY,how='inner',suffixes=('_top','_auto'),validate='one_to_one')
            paired['cohort']=cohort;paired['comparison']=baseline+' vs '+auto;pairs.append(paired)
    if pairs:
        paired=pd.concat(pairs,ignore_index=True);paired['rescued']=~paired.success_top & paired.success_auto;paired['regressed']=paired.success_top & ~paired.success_auto
        paired.to_csv(out/'matched_top_vs_auto.csv',index=False)
        paired.groupby(['cohort','comparison']).agg(pairs=('success_top','size'),top_success=('success_top','sum'),auto_success=('success_auto','sum'),rescued=('rescued','sum'),regressed=('regressed','sum')).reset_index().to_csv(out/'paired_summary.csv',index=False)
    summary=pd.read_csv(out/'summary.csv');ex=summary[summary.cohort.eq('expanded')]
    for experiment,variants in [('grasp',GRASP),('adaptive',ADAPTIVE)]:
        df=ex[ex.experiment.eq(experiment)].set_index('variant').reindex(variants).dropna(subset=['trials'])
        if df.empty:continue
        fig,ax=plt.subplots(figsize=(8,4.5));bars=ax.bar(range(len(df)),100*df.success_rate)
        ax.set_xticks(range(len(df)),[v.replace('_','\n') for v in df.index]);ax.set_ylim(0,115);ax.set_ylabel('Full task success (%)');ax.set_title(f'V3 expanded {experiment} evaluation (completed jobs only)')
        for bar,(_,row) in zip(bars,df.iterrows()):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+3,f'{int(row.successes)}/{int(row.trials)}',ha='center')
        fig.tight_layout();fig.savefig(out/(experiment+'_success.png'),dpi=180);plt.close(fig)
    return coverage,summary

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path);a=ap.parse_args();coverage,summary=summarize(a.directory);print(coverage.to_string(index=False));print(summary.to_string(index=False) if summary is not None else 'No observed results')
