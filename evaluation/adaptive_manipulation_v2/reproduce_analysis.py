"""Rebuild tables and figures from preserved V2 results. No simulator needed.
Optional --restore-dir reconstructs the original three CSVs byte-for-byte.
"""
import argparse,csv,hashlib,io,json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parent

def load(restore=None):
    manifest=json.loads((ROOT/'provenance/source_manifest.json').read_text())
    def read(name):
        with (ROOT/'data'/name).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
    payload={r['result_id']:r for r in read('trials.csv')}; rows=[]
    for m in read('experiment_membership.csv'):
        r={**payload[m['result_id']],**m};rows.append({c:r[c] for c in manifest['source_csv_columns']})
    for name in ['adaptive.csv','side.csv','multi.csv']:
        out=io.StringIO(newline='');w=csv.DictWriter(out,fieldnames=manifest['source_csv_columns']);w.writeheader();w.writerows(r for r in rows if r['experiment']==name[:-4]); b=out.getvalue().encode()
        assert hashlib.sha256(b).hexdigest()==manifest['source_files_sha256'][name],name
        if restore:restore.mkdir(parents=True,exist_ok=True);(restore/name).write_bytes(b)
    d=pd.read_csv(io.StringIO(pd.DataFrame(rows).to_csv(index=False)))
    assert len(d)==21 and len(payload)==18
    return d

def main():
    p=argparse.ArgumentParser();p.add_argument('--restore-dir',type=Path);args=p.parse_args();d=load(args.restore_dir)
    v1=pd.read_csv(ROOT/'data/v1_matched_reference.csv');legacy=pd.read_csv(ROOT/'data/legacy_side_matched_reference.csv');T=ROOT/'tables';F=ROOT/'figures';T.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
    key=['experiment','variant','seed','trial','object','camera_seed']; pair=d.merge(v1,on=key,suffixes=('_v2','_v1'),validate='one_to_one');assert len(pair)==21
    for c in ['start_x','start_y','yaw_rad']:assert np.allclose(pair[c+'_v2'],pair[c+'_v1'],atol=1e-10,rtol=0)
    def save(name,df):df.to_csv(T/(name+'.csv'),index=False)
    summary=[]
    for (ex,var),g in d.groupby(['experiment','variant']):
        ok=g[g.success];summary.append(dict(experiment=ex,variant=var,trials=len(g),successes=int(g.success.sum()),success_rate=g.success.mean(),correct_targets=int(g.target_correct.sum()),push_successes=int(g.push_success.sum()),redetections=int(g.redetected.sum()),distractor_contacts=int(g.distractor_contact.sum()),mean_success_final_xy_cm=100*ok.final_xy_error_m.mean()))
    save('experiment_summary',pd.DataFrame(summary))
    save('matched_v1_v2',pair[key+['stage_v1','stage_v2','error_v1','error_v2','success_v1','success_v2','final_xy_error_m_v1','final_xy_error_m_v2','distractor_contact_v1','distractor_contact_v2']])
    blocked=d[d.variant=='adaptive_blocked'].copy(); sides=d[d.variant=='side_fixed'].copy();
    save('push_to_grasp',blocked[['seed','trial','camera_seed','clearance_before_m','clearance_after_m','push_displacement_m','push_final_error_m','visual_push_projection_m','push_direction_deg','push_wrist_deg','push_candidate_count','push_success','redetected','distractor_contact','success','final_xy_error_m']]);
    save('side_grasp_details',sides[['object','seed','trial','camera_seed','candidate_count','azimuth_deg','grasp_axial_offset_m','grasp_height_offset_m','actual_finger_contacts','grasp_contacts','lifted','success','final_xy_error_m']]);
    failures=d[~d.success].copy();failures['classification']=np.where(failures.variant=='blocked_direct_only','intentional control rejection','unresolved top-grasp feasibility');save('failure_details',failures[key+['stage','error','classification','candidate_count','grasp_plan_rejections','contact_detail']]);save('failure_counts',failures.groupby(['classification','stage','error']).size().reset_index(name='condition_records'))
    side_rows=[]
    for obj in ['cup','bottle','box']:
        a=legacy[legacy.object==obj].iloc[0];b=v1[(v1.variant=='side_fixed')&(v1.object==obj)].iloc[0];c=sides[sides.object==obj].iloc[0];assert a.camera_seed==b.camera_seed==c.camera_seed
        for x in (a,b):assert np.allclose([x.start_x,x.start_y,x.yaw_rad],[c.start_x,c.start_y,c.yaw_rad],atol=1e-6,rtol=0)
        side_rows.append(dict(object=obj,camera_seed=c.camera_seed,legacy_success=a.success,v1_success=b.success,v2_success=c.success,legacy_stage=a.stage,v1_stage=b.stage,v2_stage=c.stage,final_xy_error_cm_v2=c.final_xy_error_m*100))
    save('matched_side_versions',pd.DataFrame(side_rows));
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
    def done(name):plt.tight_layout();plt.savefig(F/(name+'.png'),dpi=200,bbox_inches='tight');plt.close()
    def bars(labels,series,title,ylabel,name,ylim=None):
        fig,ax=plt.subplots(figsize=(7.4,4.3));x=np.arange(len(labels));w=.76/len(series)
        for i,(lab,vals) in enumerate(series):
            b=ax.bar(x+(i-(len(series)-1)/2)*w,vals,w,label=lab);ax.bar_label(b,fmt='%.0f' if ylabel.startswith('Successful') else '%.1f',padding=3,fontsize=9)
        ax.set_xticks(x,labels);ax.set_title(title,loc='left',weight='bold');ax.set_ylabel(ylabel);ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        if ylim:ax.set_ylim(*ylim)
        done(name)
    v1b=v1[v1.variant=='adaptive_blocked'];bars(['Push','Re-detection','Full task'],[('V1',[v1b.push_success.sum(),v1b.redetected.sum(),v1b.success.sum()]),('V2',[blocked.push_success.sum(),blocked.redetected.sum(),blocked.success.sum()])],'Closed-loop box manipulation (3 matched scenes)','Successful cases (out of 3)','push_to_grasp_before_after',(0,3.8))
    bars(['Cup','Bottle','Box'],[(lab,[int(row[k]) for row in side_rows]) for lab,k in [('Legacy','legacy_success'),('V1','v1_success'),('V2','v2_success')]],'Side grasp: one matched scene per object','Successful cases (out of 1)','side_grasp_versions',(0,1.35))
    fig,ax=plt.subplots(figsize=(7.4,4.3));x=np.arange(3);ax.bar(x-.18,blocked.clearance_before_m*1000,.36,label='Before push');ax.bar(x+.18,blocked.clearance_after_m*1000,.36,label='After push');ax.axhline(18,ls='--',color='0.35',label='18 mm threshold');ax.set_xticks(x,['Box 1','Box 2','Box 3']);ax.set_ylabel('Estimated clearance (mm)');ax.set_title('Clearance before and after pushing',loc='left',weight='bold');ax.legend(frameon=False);done('push_clearance')
    bars(['Cup','Bottle','Box'],[('Single-object',[int(d[(d.variant=='single')&(d.object==o)].success.iloc[0]) for o in ['cup','bottle','box']]),('Multi-object',[int(d[(d.variant=='multi')&(d.object==o)].success.iloc[0]) for o in ['cup','bottle','box']])],'V2 top-grasp control vs. multi-object fetching','Successful cases (out of 1)','multi_object_outcomes',(0,1.35))
    print(f'{len(d)} condition records; 18 distinct payloads; original CSV hashes verified.')
    print(pd.DataFrame(summary).to_string(index=False));print('Push mean clearance mm:',blocked.clearance_before_m.mean()*1000,blocked.clearance_after_m.mean()*1000,'placement cm:',blocked.final_xy_error_m.mean()*100);print('Side mean placement cm:',sides.final_xy_error_m.mean()*100)
if __name__=='__main__':main()
