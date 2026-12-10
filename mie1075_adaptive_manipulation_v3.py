"""V3: automatic top/side grasp selection and expanded matched evaluation.
Uses unchanged V2 physical planning and execution helpers. Simulation only.
A fallback is a planning fallback, not a retry after executing a failed grasp.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np

CLASSES = ('cup', 'bottle', 'box')
VARIANTS = {
    'grasp': ('single_top', 'single_side', 'single_auto', 'multi_top', 'multi_auto'),
    'adaptive': ('adaptive_clear', 'blocked_direct_only', 'adaptive_blocked'),
}


def grasp_modes(variant):
    if variant == 'single_side':
        return ('side',)
    if variant in ('single_auto', 'multi_auto', 'adaptive_clear', 'adaptive_blocked'):
        return ('top', 'side')
    if variant in ('single_top', 'multi_top', 'blocked_direct_only'):
        return ('top',)
    raise ValueError(f'Unknown variant: {variant}')


def select_grasp(planner, args, modes, rec, phase):
    """Call V2 planner only; it restores simulator state after each candidate.
    No execution occurs here. Keep all per-mode diagnostics, including rejected plans.
    """
    for mode in modes:
        diagnostics = {}
        plan, count = planner(*args, side=(mode == 'side'), rec=diagnostics)
        rec['candidate_count'] += count
        rec[f'{mode}_candidate_count'] += count
        rec['planning_attempts'].append(dict(phase=phase, mode=mode, candidates=count,
            feasible=plan is not None, diagnostics=diagnostics))
        if plan is not None:
            rec['grasp_mode'] = mode
            rec['grasp_plan_rejections'] = diagnostics.get('grasp_plan_rejections', '')
            rec['preview_finger_distances_m'] = diagnostics.get('preview_finger_distances_m', '')
            if mode == 'side' and 'top' in modes:
                rec['fallback_used'] = True
            return plan
    return None


def plan_if_clear(planner, args, modes, rec, phase, adaptive, gap):
    # Preserve the verified V2 18 mm clearance policy, including after a push.
    if adaptive and gap < .018:
        rec['planning_attempts'].append(dict(phase=phase, mode='none', candidates=0,
            feasible=False, diagnostics={'guard':'clearance below 18 mm'}))
        return None
    return select_grasp(planner, args, modes, rec, phase)


def scene_cases(scene_source, seed, trials, objects, experiment):
    # Fixed ten draws per class, even for smoke and filtered object runs.
    for name,i,x,y,yaw,cs in scene_source(seed,10):
        if i > trials or name not in objects or (experiment=='adaptive' and name!='box'):
            continue
        for variant in VARIANTS[experiment]:
            yield name,i,x,y,yaw,cs,variant

def run_trial(model,name,x,y,yaw,cs,variant,output_dir=None):
    import mie1075_adaptive_manipulation_v2 as v2
    from mie1075_adaptive_manipulation_v2 import (p, base, CLASSES, create_target, add_distractors,
        observe, joint_positions, grasp_clearance, choose_action, monitored_push, grasp_and_place, Image, render)
    modes=grasp_modes(variant)
    rec=dict(grasp_policy='+'.join(modes),grasp_mode='',fallback_used=False,top_candidate_count=0,
        side_candidate_count=0,planning_attempts=[],stage='scene',error='',decision='',decision_trace='',candidate_count=0,azimuth_deg=None,wrist_roll_deg=None,
        detected_count=None,missing_distractors='',target_iou=None,target_correct=False,confidence=None,localization_error_m=None,clearance_before_m=None,clearance_after_m=None,
        redetected=False,visual_push_dx_m=None,push_contact=False,push_success=False,push_displacement_m=None,push_final_error_m=None,
        distractor_contact=False,table_contact=False,contact_detail='',grasp_plan_rejections='',preview_finger_distances_m='',actual_finger_openings_m='',actual_finger_contacts='',actual_finger_distances_m='',grasp_axial_offset_m=None,grasp_height_offset_m=None,push_candidate_count=0,push_plan_rejections='',push_direction_deg=None,push_wrist_deg=None,push_dx_m=None,push_dy_m=None,visual_push_projection_m=None,grasp_contacts=None,lifted=False,transported=False,release_clearance_m=None,final_xy_error_m=None,on_table=False,released=False,placement_success=False,success=False)
    original_steps=base.steps;robot=table=body=None;obstacles=[];trace=[];rng=np.random.default_rng(cs+19)
    def image(tag):return output_dir/f'{tag}.png' if output_dir else None
    def monitor():
        if rec['stage']=='push':
            contacts=p.getContactPoints(robot,body)
            rec['push_contact']=bool(rec['push_contact'] or contacts)
            unexpected=[c for c in contacts if c[3] not in (8,9,10)]
            if unexpected:
                c=unexpected[0];rec['contact_detail']=json.dumps(dict(stage='push',source='robot',source_link=int(c[3]),target_link=int(c[4]),position=list(c[5]),distance=float(c[8])))
                raise RuntimeError('Unexpected arm link contact during push')
        for o in obstacles:
            for source,label in ((robot,'robot'),(body,'target')):
                contacts=p.getContactPoints(source,o)
                if contacts:
                    c=contacts[0];rec['distractor_contact']=True
                    rec['contact_detail']=json.dumps(dict(stage=rec['stage'],source=label,source_link=int(c[3]),obstacle_id=int(o),obstacle_link=int(c[4]),position=list(c[5]),distance=float(c[8])))
                    raise RuntimeError('Distractor contact detected')
        contacts=[c for c in p.getContactPoints(robot,table) if c[3]>=3]
        if contacts:
            c=contacts[0];rec['table_contact']=True;rec['contact_detail']=json.dumps(dict(stage=rec['stage'],source='robot',source_link=int(c[3]),position=list(c[5]),distance=float(c[8])))
            raise RuntimeError('Robot/table contact detected')
    def monitored_steps(n):
        for _ in range(n):original_steps(1);monitor()
    try:
        if output_dir:output_dir.mkdir(parents=True,exist_ok=True)
        adaptive=variant.startswith('adaptive_') or variant=='blocked_direct_only'
        # Matched blocked/direct-only scenes are upright boxes; no scene reload on push.
        if adaptive:yaw=0.;x=min(x,.55);y=min(y,.02)
        table,robot,body=base.scene(name,x,y,yaw)
        other_names=[]
        if variant.startswith('multi_'):
            obstacles=add_distractors(name,x,y,2,cs);other_names=[n for n in CLASSES if n!=name]
        elif adaptive:
            offset=.18 if variant=='adaptive_clear' else .078
            obstacles=[create_target('bottle',x,y+offset,0.)];other_names=['bottle']
        base.steps=monitored_steps
        rec['stage']='detect';xy,others,conf,score,n,missing=observe(model,name,body,cs,other_names,image('before'))
        rec.update(detected_count=n,missing_distractors=','.join(missing),target_iou=score,target_correct=score>=.5,confidence=conf,localization_error_m=float(np.linalg.norm(xy-[x,y])))
        if missing:raise RuntimeError('Expected distractor not detected: '+','.join(missing))
        # Hold the loaded arm configuration before stepping physics to open the gripper.
        for j,a in enumerate(joint_positions(robot)):p.setJointMotorControl2(robot,j,p.POSITION_CONTROL,targetPosition=float(a),force=200)
        base.fingers(robot,.04,240)
        rec['stage']='plan'
        gap=grasp_clearance(name,xy,others);rec['clearance_before_m']=gap if np.isfinite(gap) else None
        # In adaptive scenes the conservative visual clearance guard avoids a known tight approach.
        plan=plan_if_clear(v2.plan_approach,(robot,table,body,obstacles,xy,name,rng),modes,rec,'initial',adaptive,gap)
        action=choose_action(name,xy,others,plan is not None) if adaptive else ('grasp' if plan is not None else 'stop')
        rec['decision']=action;trace.append(action)
        if action=='push':
            if variant=='blocked_direct_only':raise RuntimeError('Direct-only control rejected by feasibility guard')
            old=xy.copy();direction=monitored_push(robot,table,body,obstacles,xy,others,rng,monitor,rec)
            rec['stage']='redetect';xy,others,_,post_iou,_,missing=observe(model,name,body,cs,other_names,image('after_push'))
            if missing:raise RuntimeError('Distractor missing after push: '+','.join(missing))
            rec['redetected']=True;rec['target_correct']=bool(rec['target_correct'] and post_iou>=.5);rec['visual_push_dx_m']=float(xy[0]-old[0]);rec['clearance_after_m']=grasp_clearance(name,xy,others)
            rec['visual_push_projection_m']=float(np.dot(xy-old,direction))
            if rec['visual_push_projection_m']<.035:raise RuntimeError('Fresh perception did not confirm sufficient movement')
            rec['stage']='replan';plan=plan_if_clear(v2.plan_approach,(robot,table,body,obstacles,xy,name,rng),modes,rec,'post_push',True,rec['clearance_after_m'])
            action=choose_action(name,xy,others,plan is not None);trace.append(action)
            if action!='grasp':raise RuntimeError('No safe direct grasp after one push; stop')
        if action!='grasp' or plan is None:raise RuntimeError('No feasible grasp candidate')
        rec['grasp_axial_offset_m']=plan['axial_offset_m'];rec['grasp_height_offset_m']=plan['height_offset_m']
        if rec['grasp_mode']=='side':rec['azimuth_deg']=math.degrees(plan['azimuth']);rec['wrist_roll_deg']=math.degrees(plan['roll'])
        grasp_and_place(robot,table,body,obstacles,name,xy,plan,rng,monitor,rec)
        rec['stage']='complete';rec['success']=bool(rec['placement_success'] and rec['target_correct'] and not rec['distractor_contact'] and not rec['table_contact'] and (rec['decision']!='push' or rec['push_success']))
        if not rec['success']:rec['error']='Final task verification failed'
    except Exception as exc:rec['error']=str(exc)
    finally:
        rec['decision_trace']=' -> '.join(trace)
        rec['planning_attempts']=json.dumps(rec['planning_attempts'],sort_keys=True)
        base.steps=original_steps
        if p.isConnected():
            try:
                if output_dir:Image.fromarray(render(np.random.default_rng(cs))[0]).save(image('final'))
            except Exception:pass
            p.disconnect()
    return rec



def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--experiment',choices=VARIANTS,required=True)
    ap.add_argument('--seeds',type=int,nargs='+',default=[1077,1078,1079])
    ap.add_argument('--trials',type=int,default=3)
    ap.add_argument('--objects',nargs='+',choices=CLASSES,default=list(CLASSES))
    ap.add_argument('--weights',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--images',action='store_true')
    a=ap.parse_args()
    if not 1<=a.trials<=10: ap.error('Use 1–10 trials per class')
    if len(set(a.seeds))!=len(a.seeds): ap.error('Seeds must be unique')
    if len(set(a.objects))!=len(a.objects): ap.error('Objects must be unique')
    if a.experiment=='adaptive' and 'box' not in a.objects: ap.error('Adaptive pushing is box-only')
    if a.out.exists(): ap.error('Output already exists; choose a new path')
    import mie1075_adaptive_manipulation_v2 as v2
    a.out.parent.mkdir(parents=True,exist_ok=True)
    model=v2.YOLO(str(v2.base.find_weights(a.weights)))
    with a.out.open('x',newline='') as f:
        writer=None
        for seed in a.seeds:
            for name,i,x,y,yaw,cs,variant in scene_cases(v2.scenes,seed,a.trials,a.objects,a.experiment):
                d=a.out.parent/(a.out.stem+'_images')/f'{seed}_{name}_{i}_{variant}' if a.images else None
                adaptive=a.experiment=='adaptive'
                r=dict(algorithm_version='adaptive_v3',experiment=a.experiment,seed=seed,trial=i,object=name,variant=variant,
                    start_x=min(x,.55) if adaptive else x,start_y=min(y,.02) if adaptive else y,
                    yaw_rad=0. if adaptive else yaw,camera_seed=cs,**run_trial(model,name,x,y,yaw,cs,variant,d))
                if writer is None:writer=csv.DictWriter(f,fieldnames=list(r));writer.writeheader()
                writer.writerow(r);f.flush()
                print(seed,name,i,variant,'PASS' if r['success'] else 'FAIL',r['stage'],r['decision_trace'],r['grasp_mode'],r['error'],flush=True)
    print('Saved',a.out)

if __name__=='__main__':main()
