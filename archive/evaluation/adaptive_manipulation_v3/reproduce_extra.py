"""Rebuild additional V3 figures and compact failure/clearance tables from the raw CSVs."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"analysis"
OUT.mkdir(exist_ok=True)
d=pd.concat([pd.read_csv(p) for p in sorted(ROOT.glob("expanded_*.csv"))],ignore_index=True)
assert len(d)==162 and not d.duplicated(["experiment","seed","trial","object","variant"]).any()
assert d.success.isin([True,False]).all()
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":160})
colors=["#8094a6","#187a75"]
def finish(fig,name):
    fig.tight_layout();fig.savefig(OUT/name,dpi=200,bbox_inches="tight");plt.close(fig)
objects=["cup","bottle","box"]
fig,axes=plt.subplots(1,2,figsize=(10,4.4),sharey=True)
for ax,prefix,title in zip(axes,["single","multi"],["Single object","Three-object scene"]):
    x=np.arange(3)
    for i,mode in enumerate(["top","auto"]):
        g=d[d.variant.eq(prefix+"_"+mode)].groupby("object").success.agg(["sum","count"]).reindex(objects)
        bars=ax.bar(x+(i-.5)*.35,100*g["sum"]/g["count"],.35,color=colors[i],label=["Fixed top","Automatic"][i])
        for bar,(_,row) in zip(bars,g.iterrows()):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+2,f'{row["sum"]}/{row["count"]}',ha="center",fontsize=9)
    ax.set_xticks(x,[v.title() for v in objects]);ax.set_ylim(0,118);ax.set_title(title);ax.grid(axis="y",alpha=.2)
axes[0].set_ylabel("Full-task success (%)");axes[1].legend(loc="lower right",frameon=False);fig.suptitle("Automatic grasp selection — expanded evaluation",fontweight="bold")
finish(fig,"grasp_by_object.png")
b=d[d.variant.eq("adaptive_blocked")].sort_values(["seed","trial"]).copy()
b["before_mm"]=1000*b.clearance_before_m;b["after_mm"]=1000*b.clearance_after_m
b["placement_error_cm"]=100*b.final_xy_error_m;b["push_error_cm"]=100*b.push_final_error_m
b[["seed","trial","before_mm","after_mm","push_direction_deg","push_wrist_deg","push_error_cm","placement_error_cm","success"]].to_csv(OUT/"push_clearance_trials.csv",index=False)
fig,ax=plt.subplots(figsize=(8.5,4.5));x=np.arange(len(b));ax.bar(x-.18,b.before_mm,.36,label="Before push",color=colors[0]);ax.bar(x+.18,b.after_mm,.36,label="After push",color=colors[1]);ax.axhline(18,color="#a66428",linestyle="--",label="18 mm guard");ax.set_xticks(x,[f"{s}\n{t}" for s,t in zip(b.seed,b.trial)]);ax.set_xlabel("Seed / trial");ax.set_ylabel("Estimated clearance (mm)");ax.set_title("Closed-loop pushing increases grasp clearance");ax.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.5,-.2));ax.set_ylim(0,50);ax.grid(axis="y",alpha=.2);finish(fig,"push_clearance.png")
f=d[d.variant.isin(["single_auto","multi_auto"]) & ~d.success].copy();f[["seed","trial","object","variant","stage","error","target_iou","distractor_contact"]].to_csv(OUT/"automatic_failures.csv",index=False)
fig,ax=plt.subplots(figsize=(7,3.2));counts=f.stage.value_counts().sort_values();ax.barh(counts.index,counts.values,color="#a66428");ax.set_xticks(range(4));ax.set_xlabel("Failed executions");ax.set_title("Remaining automatic-grasp failures (5 of 54)");ax.grid(axis="x",alpha=.2);finish(fig,"automatic_failures.png")
