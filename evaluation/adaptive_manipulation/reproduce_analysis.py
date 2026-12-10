"""Regenerate adaptive summaries and figures; no robot simulation or model loading.
Run from any working directory; earlier evaluation/side_grasp/paired_trials.csv must exist.
"""
from pathlib import Path
import hashlib, json, csv, io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
T=ROOT/'tables'; F=ROOT/'figures'; T.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
manifest=json.loads((ROOT/'provenance/source_manifest.json').read_text())
# Restore each source row losslessly, then verify its archived hash.
with (ROOT/'data/trials.csv').open(newline='') as f: records={r['record_id']:r for r in csv.DictReader(f)}
with (ROOT/'data/experiment_membership.csv').open(newline='') as f: membership=list(csv.DictReader(f))
assert len(records)==18 and len(membership)==21
frames=[]
for fn in ('multi.csv','side.csv','adaptive.csv'):
    buf=io.StringIO(newline=''); w=csv.DictWriter(buf,fieldnames=manifest['source_csv_columns'],lineterminator='\r\n');w.writeheader()
    for m in sorted((m for m in membership if m['source_file']==fn),key=lambda m:int(m['source_row'])):
        row={**records[m['record_id']],**m};w.writerow({k:row[k] for k in w.fieldnames})
    assert hashlib.sha256(buf.getvalue().encode()).hexdigest()==manifest['source_files_sha256'][fn],f'Source hash mismatch: {fn}'
    frames.append(pd.read_csv(io.StringIO(buf.getvalue())))
d=pd.concat(frames,ignore_index=True)
old_path=ROOT.parent/'side_grasp/paired_trials.csv'
assert hashlib.sha256(old_path.read_bytes()).hexdigest()==manifest['prior_side_source']['sha256'],'Historical source hash mismatch'
old=pd.read_csv(old_path);legacy=old[old.variant=='side'].copy()
assert len(legacy)==90 and (legacy.stage=='approach').all() and not legacy.success.any() and legacy.error.str.startswith('IK target not reached').all()
m=d[d.experiment=='multi'];s=d[d.experiment=='side'];a=d[d.experiment=='adaptive'];side=s[s.variant=='side_fixed']
# Match physical scene and camera exactly (float serialization tolerance only).
keys=['seed','trial','object','camera_seed']; matched=side.merge(legacy,on=keys,suffixes=('_revised','_legacy'),validate='one_to_one')
assert len(matched)==len(side)==3
for k in ('start_x','start_y','yaw_rad'): assert np.allclose(matched[k+'_revised'],matched[k+'_legacy'],rtol=0,atol=1e-12)
matched['legacy_approach_pass']=matched.stage_legacy.ne('approach')
# revised grasp-stage contact failures occur after approach, as implemented by grasp_and_place.
assert set(matched.stage_revised)<= {'grasp','complete'}
matched['revised_approach_pass']=True
cols=keys+['stage_legacy','error_legacy','legacy_approach_pass','success_legacy','stage_revised','error_revised','revised_approach_pass','grasp_contacts_revised','success_revised','final_xy_error_m_revised']
matched[cols].to_csv(T/'matched_side_comparison.csv',index=False)
summary=d.groupby(['experiment','variant'],sort=False).agg(records=('success','size'),successes=('success','sum'),target_correct=('target_correct','sum'),mean_target_iou=('target_iou','mean'),mean_localization_error_m=('localization_error_m','mean'),distractor_contacts=('distractor_contact','sum'),push_successes=('push_success','sum'),redetections=('redetected','sum')).reset_index()
summary['success_rate']=summary.successes/summary.records
summary['mean_successful_placement_error_cm']=[100*d[(d.experiment==r.experiment)&(d.variant==r.variant)&d.success].final_xy_error_m.mean() for r in summary.itertuples()]
summary.to_csv(T/'experiment_summary.csv',index=False)
by_obj=d.groupby(['experiment','variant','object'],sort=False).agg(records=('success','size'),successes=('success','sum'),target_correct=('target_correct','sum'),mean_iou=('target_iou','mean'),distractor_contacts=('distractor_contact','sum')).reset_index();by_obj.to_csv(T/'by_object.csv',index=False)
# Keep experiment-specific failures for diagnosis; separate membership labels are not independent runs.
fails=d[~d.success];fails[['experiment','variant','seed','trial','object','stage','error','decision','grasp_contacts','distractor_contact','push_contact','redetected']].to_csv(T/'failure_details.csv',index=False)
fails.groupby(['experiment','variant','stage','error'],dropna=False).size().rename('count').reset_index().to_csv(T/'failure_counts.csv',index=False)
a[['variant','seed','trial','object','decision','decision_trace','clearance_before_m','push_contact','push_success','redetected','distractor_contact','success','stage','error']].to_csv(T/'adaptive_decisions.csv',index=False)
m[['variant','object','seed','trial','target_correct','target_iou','detected_count','localization_error_m','distractor_contact','success','final_xy_error_m']].to_csv(T/'multi_object_pairs.csv',index=False)
# Publication-ready descriptive plots (not statistical inference).
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.bbox':'tight','axes.titleweight':'bold'})
blue='#32679a'; orange='#b76b37'; green='#347f68'; gray='#81909b'
def save(fig,name):fig.savefig(F/(name+'.png'),dpi=200,facecolor='white');plt.close(fig)
def countbars(ax,labels,counts,denoms,colors):
    bars=ax.bar(labels,[100*c/n for c,n in zip(counts,denoms)],color=colors,width=.62)
    ax.set_ylim(0,118);ax.set_ylabel('Percent of trials');ax.set_yticks([0,25,50,75,100]);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    for bar,c,n in zip(bars,counts,denoms):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+3,f'{c}/{n}',ha='center',fontweight='bold')
fig,ax=plt.subplots(figsize=(7.3,4));x=np.arange(2);w=.3
for j,(lab,vals,col) in enumerate([('Legacy (matched scenes)',[int(matched.legacy_approach_pass.sum()),int(matched.success_legacy.sum())],gray),('Revised (matched scenes)',[int(matched.revised_approach_pass.sum()),int(matched.success_revised.sum())],blue)]):
    bars=ax.bar(x+(j-.5)*w,np.array(vals)/3*100,w,label=lab,color=col)
    for b,n in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,b.get_height()+3,f'{n}/3',ha='center',fontweight='bold')
ax.set_xticks(x,['Approach completed','Full task success']);ax.set_ylim(0,130);ax.set_yticks([0,25,50,75,100]);ax.set_ylabel('Percent of matched trials');ax.set_title('Side grasp: before and after revision',loc='left');ax.legend(loc='upper right',frameon=False,fontsize=9);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);fig.text(.10,-.01,'Same three scenes; historical full-set side results: 0/90. Multiple implementation changes.',fontsize=9);save(fig,'side_grasp_before_after')
fig,ax=plt.subplots(figsize=(7.3,4));countbars(ax,['Single: target ID','Multi: target ID','Single: full task','Multi: full task'],[int(m[m.variant==v][k].sum()) for k in ['target_correct','success'] for v in ['single','multi']],[3]*4,[gray,blue,gray,blue]);ax.set_title('Multi-object fetching: paired conditions',loc='left');ax.tick_params(axis='x',labelsize=9);fig.text(.1,-.01,'One matched scene per object; zero recorded distractor contacts in multi-object trials.',fontsize=9);save(fig,'multi_object_comparison')
fig,ax=plt.subplots(figsize=(7.3,4)); x=np.arange(3);w=.32
for j,(v,col) in enumerate([('single',gray),('multi',blue)]):
    vals=m[m.variant==v].set_index('object').loc[['cup','bottle','box']].target_iou*100
    bars=ax.bar(x+(j-.5)*w,vals,w,label=v.capitalize(),color=col)
    for b,n in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,b.get_height()+1,f'{n:.1f}',ha='center',fontsize=9)
ax.set_xticks(x,['Cup','Bottle','Box']);ax.set_ylim(0,120);ax.set_ylabel('Target bounding-box IoU (%)');ax.set_title('Target localization in image space',loc='left');ax.legend(frameon=False,loc='upper right',fontsize=9);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);save(fig,'target_iou_comparison')
fig,ax=plt.subplots(figsize=(7.3,4));labels=['Clear: adaptive','Blocked: direct-only','Blocked: adaptive']; counts=np.array([[int(g.success.sum()),int(g.error.eq('Direct-only control rejected by feasibility guard').sum()),int((g.stage.eq('push') & g.distractor_contact).sum())] for v in ['adaptive_clear','blocked_direct_only','adaptive_blocked'] for g in [a[a.variant==v]]]);assert (counts.sum(axis=1)==3).all()
for i,(lab,col) in enumerate([('Task completed',green),('Guard rejected',gray),('Push contact abort',orange)]):ax.bar(labels,counts[:,i],bottom=counts[:,:i].sum(axis=1),label=lab,color=col,width=.62)
ax.set_ylim(0,4.3);ax.set_yticks(range(4));ax.set_ylabel('Trials');ax.set_title('Adaptive policy: observed outcomes',loc='left');ax.legend(frameon=False,loc='upper center',ncol=3,fontsize=9);ax.tick_params(axis='x',labelsize=9)
for i,row in enumerate(counts):
    bottom=0
    for c in row:
        if c:ax.text(i,bottom+c/2,f'{c}/3',ha='center',va='center',color='white',fontweight='bold')
        bottom+=c
fig.text(.10,-.01,'Blocked direct-only rejects without a physical grasp; blocked adaptive never reached re-detection.',fontsize=9);save(fig,'adaptive_policy_outcomes')
fig,ax=plt.subplots(figsize=(7.3,4));x=np.arange(3);w=.32
for j,(v,col,lab) in enumerate([('adaptive_clear',green,'Clear'),('adaptive_blocked',orange,'Blocked')]):
    vals=a[a.variant==v].sort_values('trial').clearance_before_m*1000;bars=ax.bar(x+(j-.5)*w,vals,w,label=lab,color=col)
    for b,n in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,b.get_height()+2,f'{n:.1f}',ha='center',fontsize=9)
ax.axhline(18,color='#333333',ls='--',lw=1,label='18 mm guard');ax.set_xticks(x,['Box 1','Box 2','Box 3']);ax.set_ylim(0,135);ax.set_ylabel('Estimated clearance (mm)');ax.set_title('Clearance drives manipulation selection',loc='left');ax.legend(frameon=False,ncol=3,fontsize=9);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);save(fig,'adaptive_clearance')
print('Verified source CSV hashes; 21 condition records / 18 distinct payloads; matched side scenes:',len(matched));print(summary.to_string(index=False))
