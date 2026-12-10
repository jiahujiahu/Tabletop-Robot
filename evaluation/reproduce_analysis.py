"""Rebuild descriptive tables and figures from recorded CSVs; no robot simulation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse

E=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--original',type=Path,default=E.parent/'mie1075_final_results.csv')
args=parser.parse_args()
T=E/'tables'; F=E/'figures'; T.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
objects=['cup','bottle','box']; seeds=[2026,1076,1077,1078]
def read(path): return pd.read_csv(E/path)
def save(df,name): df.to_csv(T/(name+'.csv'),index=False,float_format='%.8g')
def stats(d):
 s=d[d.success];return {'trials':len(d),'successes':int(d.success.sum()),'success_rate_pct':100*d.success.mean(),'mean_localization_cm':100*d.localization_xy_error_m.mean() if 'localization_xy_error_m' in d else np.nan,'mean_final_xy_cm_success_only':100*s.final_xy_error_m.mean()}
def table(d,keys): return pd.DataFrame([dict(zip(keys, k if isinstance(k,tuple) else (k,)),**stats(g)) for k,g in d.groupby(keys,sort=False)])
def fig(name): plt.tight_layout();plt.savefig(F/(name+'.png'),dpi=180,bbox_inches='tight');plt.close()
def label_bars(ax, bars,fmt='%.1f'):
 ax.bar_label(bars,fmt=fmt,padding=3,fontsize=9)
orig=pd.read_csv(args.original).assign(seed=2026)
new=pd.concat([read(f'robustness/seed_{s}.csv').assign(seed=s) for s in seeds[1:]],ignore_index=True)
main=pd.concat([orig,new],ignore_index=True)
assert len(main)==120 and not main.duplicated(['seed','object','trial']).any() and not main.duplicated(['object','camera_seed','start_x','start_y','yaw_rad']).any()
assert len(orig)==30 and len(new)==90
save(table(main,['seed','object']),'robustness_by_seed_object');save(table(main,['seed']),'robustness_by_seed');save(table(main,['object']),'robustness_by_object')
summary=pd.DataFrame([{'cohort':n,**stats(d)} for n,d in [('original',orig),('additional',new),('combined',main)]]);save(summary,'main_summary')
fail=main[~main.success]; save(fail[['seed','object','trial','camera_seed','stage','error','confidence','localization_xy_error_m','grasp_contacts']],'main_failures');save(fail.groupby(['object','stage','error']).size().reset_index(name='count'),'main_failure_counts')
# Paired ablation: each object / camera configuration is an independent scene; variants are not independent.
a=read('ablation/trials.csv');assert len(a)==18
ab=table(a,['object','variant']); ab['mean_clearance_mm']=ab.apply(lambda r:1000*a[(a.object==r.object)&(a.variant==r.variant)].pre_release_bottom_clearance_m.mean(),axis=1);ab['clearance_n']=ab.apply(lambda r:a[(a.object==r.object)&(a.variant==r.variant)].pre_release_bottom_clearance_m.count(),axis=1);save(ab,'ablation_summary')
box=a[a.object=='box']; loc=box.groupby(['camera_seed','top_face']).localization_xy_error_m.mean().unstack()*100;loc.columns=['bbox_center_cm','top_face_cm'];loc=loc.reset_index();save(loc,'box_localization_pairs')
yaw=box.groupby(['camera_seed']).box_yaw_error_deg.first().reset_index();save(yaw,'box_yaw_scenes')
paired=[]
for obj,base,alt in [('box','top0_adaptive0','top1_adaptive0'),('box','top0_adaptive1','top1_adaptive1'),('box','top1_adaptive0','top1_adaptive1'),('box','top0_adaptive0','top0_adaptive1'),('bottle','top0_adaptive0','top0_adaptive1')]:
 p=a[(a.object==obj)&(a.variant==base)].merge(a[(a.object==obj)&(a.variant==alt)],on=['seed','object','camera_seed'],suffixes=('_base','_alt'),validate='one_to_one');u,v=p.success_base,p.success_alt;paired.append(dict(object=obj,baseline=base,alternative=alt,scenes=len(p),both_success=int((u&v).sum()),baseline_only=int((u&~v).sum()),alternative_only=int((~u&v).sum()),both_fail=int((~u&~v).sum())))
save(pd.DataFrame(paired),'ablation_paired_outcomes')
push=read('pushing/trials.csv');rrt=read('rrt/trials.csv');side=read('side_grasp/paired_trials.csv');pilot=read('side_grasp/pilot.csv');smoke=read('validation/smoke.csv');assert len(side)==180 and len(rrt)==6
save(table(rrt,['variant','object']),'rrt_summary');save(table(side,['variant','object']),'side_grasp_summary');save(side[~side.success].groupby(['variant','object','stage']).size().reset_index(name='count'),'side_failure_counts')
# Inspect actual scene identity, not trial numbers (the RNG depends on --trials).
key=['seed','object','camera_seed','start_x','start_y','yaw_rad','variant'];overlap=pilot.merge(side,on=key);save(overlap[key],'side_pilot_overlap');
# Full paired set is the single source for headline side comparison; pilot retained separately.
learn=json.loads((E/'grasp_learning/metrics.json').read_text());
records=[{'experiment':'smoke (separate)',**stats(smoke)},{'experiment':'pushing',**stats(push)},*[{ 'experiment':f'rrt_{v}',**stats(g)} for v,g in rrt.groupby('variant')],*[{ 'experiment':f'grasp_{v}',**stats(g)} for v,g in side.groupby('variant')]];save(pd.DataFrame(records),'extension_summary')
# Publication figures; every plotted value comes from the CSVs, not from a mockup.
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.figsize':(7.2,4.2)})
fig0,ax=plt.subplots();counts=main.groupby('seed').success.agg(['sum','count']).reindex(seeds);bars=ax.bar([str(s) for s in seeds],counts['sum']/counts['count']*100,color='#386b91');ax.bar_label(bars,labels=[f'{s}/{n}' for s,n in zip(counts['sum'],counts['count'])],padding=3);ax.set(ylim=(0,112),ylabel='Success rate (%)',xlabel='Random seed',title='Pick-and-place success across four seeds');fig('robustness_by_seed')
fig0,ax=plt.subplots();counts=main.groupby('object').success.agg(['sum','count']).reindex(objects);bars=ax.bar(objects,counts['sum']/counts['count']*100,color='#386b91');ax.bar_label(bars,labels=[f'{s}/{n}' for s,n in zip(counts['sum'],counts['count'])],padding=3);ax.set(ylim=(0,112),ylabel='Success rate (%)',title='Combined evaluation: 112 / 120 successful');fig('robustness_by_object')
fig0,ax=plt.subplots();ax.boxplot([main.loc[(main.object==o)&main.success,'final_xy_error_m']*100 for o in objects],tick_labels=objects);ax.axhline(4,color='#b76b47',ls='--',label='4 cm tolerance');ax.set(ylabel='Final XY error (cm)',title='Placement error in successful trials only');ax.legend();fig('placement_error')
fig0,ax=plt.subplots();for_plot=fail.groupby('stage').size().reindex(['grasp','lift'],fill_value=0);bars=ax.bar(for_plot.index,for_plot,color='#b76b47');label_bars(ax,bars,'%d');ax.set(ylim=(0,max(for_plot)+2),ylabel='Failure count',title='Failure stages across 120 main trials');fig('failure_stages')
fig0,ax=plt.subplots();x=[0,1];
for _,r in loc.iterrows():ax.plot(x,[r.bbox_center_cm,r.top_face_cm],marker='o',color='#91a4b2',alpha=.85)
ax.plot(x,[loc.bbox_center_cm.mean(),loc.top_face_cm.mean()],marker='D',lw=3,color='#386b91',label='Mean');ax.set(xticks=x,xticklabels=['BBox center','Top-face depth'],ylabel='XY localization error (cm)',title='Box localization: three matched scenes');ax.legend();fig('ablation_localization')
fig0,ax=plt.subplots();x=np.arange(2); fixed=[];adapt=[]
for o in ['bottle','box']:
 g=a[(a.object==o)&((a.top_face) if o=='box' else (~a.top_face))];fixed.append(g[~g.adaptive].pre_release_bottom_clearance_m.mean()*1000);adapt.append(g[g.adaptive].pre_release_bottom_clearance_m.mean()*1000)
label_bars(ax,ax.bar(x-.18,fixed,.36,label='Fixed',color='#a2aeb8'));label_bars(ax,ax.bar(x+.18,adapt,.36,label='Adaptive',color='#386b91'));ax.axhline(12,ls='--',color='#b76b47',label='12 mm target');ax.set(xticks=x,xticklabels=['Bottle','Box (top-face)'],ylim=(0,19),ylabel='Mean bottom clearance (mm)',title='Release clearance: two measured scenes per condition');ax.legend();fig('ablation_release')
fig0,ax=plt.subplots();x=np.arange(len(push));label_bars(ax,ax.bar(x,push.displacement_x_m*100,color='#386b91'));ax.axhline(8,ls='--',color='#b76b47',label='Nominal 8 cm command');ax.set(xticks=x,xticklabels=[f'Trial {t}' for t in push.trial],ylim=(0,11),ylabel='Measured X displacement (cm)',title='Box pushing: three successful trials');ax.legend();fig('pushing_displacement')
fig0,ax=plt.subplots();x=np.arange(3);
for i,v in enumerate(['ik','rrt']):
 vals=rrt[rrt.variant==v].set_index('object').reindex(objects).final_xy_error_m*100;label_bars(ax,ax.bar(x+(-.18 if i==0 else .18),vals,.36,label=v.upper(),color=['#a2aeb8','#386b91'][i]),'%.2f')
ax.set(xticks=x,xticklabels=objects,ylim=(0,2.2),ylabel='Final XY error (cm)',title='IK versus executed RRT: three matched scenes');ax.legend();fig('rrt_comparison')
fig0,ax=plt.subplots();x=np.arange(3);
for i,v in enumerate(['top','side']):
 g=side[side.variant==v].groupby('object').success.agg(['sum','count']).reindex(objects);bars=ax.bar(x+(-.18 if i==0 else .18),g['sum']/g['count']*100,.36,label=v.title(),color=['#386b91','#b76b47'][i]);ax.bar_label(bars,labels=[f'{s}/{n}' for s,n in zip(g['sum'],g['count'])],padding=3)
ax.set(xticks=x,xticklabels=objects,ylim=(0,112),ylabel='Success rate (%)',title='Top versus side grasp: 90 matched scenes');ax.legend();fig('side_grasp_comparison')
print(summary.to_string(index=False));print('Side pilot overlapping rows:',len(overlap));print('Generated',len(list(T.glob('*.csv'))),'tables and',len(list(F.glob('*.png'))),'figures')
