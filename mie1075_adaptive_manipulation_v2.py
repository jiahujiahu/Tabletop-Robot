"""MIE1075 adaptive manipulation V2: swept-path pushing and contact-aware grasp candidates.
Simulation only. Reuses the group's detector, scene, physics and grasp helpers.
The policy is geometric (YOLO + rules), not a learned action selector.
All results are recorded even on failure. No existing source/results overwritten.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import pybullet as p
from ultralytics import YOLO
import mie1075_batch_trials as base
from mie1075_make_dataset import CLASSES, SPECS, TABLE_Z, W, H, create_target, render, unproject, box_from_mask
from mie1075_extended_trials import scenes, add_distractors, joint_positions, tcp
from mie1075_perception_push import detect, iou

POS_TOL = .018
ROT_TOL = .22
PUSH_DISTANCE = .08


def radius(name):
    return SPECS[name][1] * (math.sqrt(2) if name == 'box' else 1.)


def segment_distance(a, b, c):
    a,b,c = map(lambda v: np.asarray(v, dtype=float), (a,b,c))
    d=b-a
    t=float(np.clip(np.dot(c-a,d)/max(np.dot(d,d),1e-12),0,1))
    return float(np.linalg.norm(c-(a+t*d)))


def grasp_clearance(name, xy, others):
    return min((float(np.linalg.norm(np.asarray(xy)-o['xy']))-radius(name)-radius(o['name']) for o in others), default=float('inf'))


def push_is_clear(name, xy, goal, others):
    # A conservative centerline check, not a proof that the tool path is safe.
    return bool(.39 <= goal[0] <= .74 and -.23 <= goal[1] <= .20 and all(
        segment_distance(xy,goal,o['xy']) >= radius(name)+radius(o['name'])+.002 for o in others))


def push_directions(name, xy, others):
    """Rank candidate 8 cm strokes using visible geometry, before robot-path checks."""
    xy=np.asarray(xy,dtype=float)
    candidates=[]
    for deg in (0,-20,20,-40,40,-60,60,-90,90,180):
        a=math.radians(deg);d=np.array([math.cos(a),math.sin(a)])
        goal=xy+PUSH_DISTANCE*d
        if push_is_clear(name,xy,goal,others) and grasp_clearance(name,goal,others)>=.018:
            # Prefer the original +X direction when it opens sufficient space.
            score=abs(deg)*.001-max(0.,min(grasp_clearance(name,goal,others),.15))
            candidates.append((score,deg,d))
    return [(deg,d) for _,deg,d in sorted(candidates,key=lambda v:(v[1]!=0,v[0]))]


def choose_action(name, xy, others, feasible):
    if grasp_clearance(name,xy,others)>=.018 and feasible:
        return 'grasp'
    if name=='box' and push_directions(name,xy,others):
        return 'push'
    return 'stop'


def orientation_error(a,b):
    return 2*math.acos(float(np.clip(abs(np.dot(a,b)),0,1)))


def side_candidates(xy, name):
    """Cylinder candidates put the TCP nearer the object centre, not always 25 mm outside.
    The signed axial offset is measured from the centre opposite the approach direction.
    Each cylinder candidate must subsequently pass a simulator finger-contact preview.
    """
    center=np.array([*xy,TABLE_Z+SPECS[name][2]/2+.004])
    phi=math.atan2(center[1],center[0])
    # Keep the successful box's old candidate first. For cylinders, test central TCP first.
    offsets=(.025,.010,0.,-.008) if name=='box' else (0.,.010,-.008,.018,.025)
    heights=(.014,.006,-.004) if name=='box' else (0.,.010,.018)
    for offset in offsets:
        for dz in heights:
            for delta in (0,math.pi/4,-math.pi/4,math.pi/2,-math.pi/2,math.pi):
                a=phi+delta;d=np.array([math.cos(a),math.sin(a),0.])
                for roll in (0.,math.pi):
                    q=p.getQuaternionFromEuler((0,math.pi/2,a))
                    q=p.multiplyTransforms([0,0,0],q,[0,0,0],p.getQuaternionFromEuler((0,0,roll)))[1]
                    g=center+[0,0,dz]-offset*d;pre=g-.065*d;initial=pre-.025*d+[0,0,.075]
                    yield dict(azimuth=a,roll=roll,direction=d,orientation=q,orientations=[q]*3,
                               axial_offset_m=offset,height_offset_m=dz,poses=[initial,pre,g])


def top_candidates(xy,name):
    h=SPECS[name][2]
    # Original fixed candidate first, then lower approach and alternate wrist yaw.
    settings=[(0.,.025,.14,.07,False)]
    for high,mid,free in ((.10,.05,True),(.09,.045,False),(.13,.055,True)):
        for yaw in (0.,math.pi/2,-math.pi/2,math.pi):
            for off in (.025,.012):settings.append((yaw,off,high,mid,free))
    for yaw,off,high,mid,free in settings:
        q=p.getQuaternionFromEuler((math.pi,0,yaw));g=np.array([*xy,TABLE_Z+h/2+off])
        yield dict(azimuth=None,roll=yaw,direction=np.array([0.,0.,-1.]),orientation=q,
                   orientations=[None if free else q,q,q],axial_offset_m=off,height_offset_m=off,
                   poses=[g+[0,0,high],g+[0,0,mid],g])


def contact_preview(robot,body,q):
    """Kinematic finger sweep in a saved simulator state, no execution or success scoring.
    Finger travel is independent. Require both links to approach the rigid target.
    The known simulation collision geometry is used; this is not camera-only inference.
    """
    state=p.saveState();best={9:float('inf'),10:float('inf')}
    try:
        reset_arm(robot,q)
        for opening in np.linspace(.04,0,17):
            for j in (9,10):p.resetJointState(robot,j,float(opening))
            p.performCollisionDetection()
            for j in (9,10):
                pts=p.getClosestPoints(robot,body,.012,linkIndexA=j)
                if pts:best[j]=min(best[j],min(float(c[8]) for c in pts))
        return all(v<=.0015 for v in best.values()),[None if not np.isfinite(best[j]) else best[j] for j in (9,10)]
    finally:p.restoreState(state);p.removeState(state)


def limits(robot):
    a=np.asarray([p.getJointInfo(robot,j)[8:10] for j in range(7)])
    return a[:,0],a[:,1]


def reset_arm(robot,q):
    for j,a in enumerate(q):p.resetJointState(robot,j,float(a))


def blocked(robot,table,obstacles,body=None,allow_fingers=False):
    p.performCollisionDetection()
    if any(c[3]>=3 for c in p.getClosestPoints(robot,table,0.001)):return True
    if any(p.getClosestPoints(robot,o,.001) for o in obstacles):return True
    if body is not None:
        if any(not allow_fingers or c[3] not in (9,10) for c in p.getClosestPoints(robot,body,0.)):return True
    return False


def solve_waypoint(robot,position,orientation,start,table,obstacles,body=None,allow_fingers=False,rng=None,attempts=5):
    """Search IK branches in a saved state, validate FK and interpolated joint path.
    No state reset is used for actual execution. Self-collision is not exhaustive.
    """
    rng=np.random.default_rng(0) if rng is None else rng
    lo,hi=limits(robot);start=np.asarray(start)
    state=p.saveState();fingers=[p.getJointState(robot,j)[0] for j in (9,10)]
    lower=[*lo,0.,0.];upper=[*hi,.04,.04]
    best=None;cost=float('inf')
    try:
        seeds=[start,np.asarray(base.HOME_Q)] + [rng.uniform(lo,hi) for _ in range(max(0,attempts-2))]
        for seed in seeds[:attempts]:
            reset_arm(robot,seed)
            kwargs=dict(maxNumIterations=1000,residualThreshold=1e-6)
            if orientation is not None:kwargs['targetOrientation']=orientation
            for use_limits in (True,False):
                reset_arm(robot,seed)
                extra=dict(lowerLimits=lower,upperLimits=upper,jointRanges=(np.asarray(upper)-lower).tolist(),restPoses=[*seed,*fingers]) if use_limits else {}
                try:angles=p.calculateInverseKinematics(robot,11,list(position),**kwargs,**extra)
                except Exception:continue
                q=np.asarray(angles[:7]);
                if len(q)!=7 or not np.all(np.isfinite(q)) or np.any(q<lo) or np.any(q>hi):continue
                reset_arm(robot,q);pos,ori=tcp(robot)
                pe=np.linalg.norm(np.asarray(pos)-position);re=orientation_error(ori,orientation) if orientation is not None else 0.
                if pe>POS_TOL or re>ROT_TOL:continue
                n=max(2,int(np.ceil(np.max(np.abs(q-start))/.045)))
                ok=True
                for t in np.linspace(0,1,n+1):
                    reset_arm(robot,start+t*(q-start))
                    if blocked(robot,table,obstacles,body,allow_fingers):ok=False;break
                if ok:
                    c=float(np.linalg.norm(q-start))+5*float(pe)+float(re)
                    if c<cost:best=q.copy();cost=c
                    if np.linalg.norm(q-start)<.9:break
            if best is not None and np.linalg.norm(best-start)<.9:break
        return best
    finally:
        p.restoreState(state);p.removeState(state)


def plan_approach(robot,table,body,obstacles,xy,name,rng,side=False,rec=None):
    candidates=side_candidates(xy,name) if side else top_candidates(xy,name)
    count=0;rejected={};last_preview=None
    def save_diag():
        if rec is not None:
            rec['grasp_plan_rejections']=json.dumps(rejected,sort_keys=True)
            if last_preview is not None:rec['preview_finger_distances_m']=json.dumps(last_preview)
    for c in candidates:
        count+=1;prev=joint_positions(robot);route=[]
        for i,pose in enumerate(c['poses']):
            q=solve_waypoint(robot,pose,c['orientations'][i],prev,table,obstacles,body,allow_fingers=(i==2),rng=rng,attempts=3 if side else 5)
            if q is None:
                key=f'waypoint_{i}_ik_or_collision';rejected[key]=rejected.get(key,0)+1;break
            route.append(q);prev=q
        if len(route)!=3:continue
        if name in ('cup','bottle') and (side or name=='bottle'):
            ok,last_preview=contact_preview(robot,body,route[-1])
            if not ok:
                rejected['finger_preview']=rejected.get('finger_preview',0)+1;continue
        c['route']=route;save_diag();return c,count
    save_diag();return None,count


def run_joint(robot,q,*,force=120,duration=120,monitor=None):
    for j,a in enumerate(q):p.setJointMotorControl2(robot,j,p.POSITION_CONTROL,targetPosition=float(a),force=force)
    for _ in range(duration//10):
        base.steps(10)
        if monitor is not None:monitor()


def execute_q(robot,q,*,force=120,monitor=None):
    start=joint_positions(robot);n=max(1,int(np.ceil(np.max(np.abs(q-start))/.05)))
    for t in np.linspace(0,1,n+1)[1:]:
        run_joint(robot,start+t*(q-start),force=force,monitor=monitor)
    run_joint(robot,q,force=force,duration=480,monitor=monitor)
    if np.max(np.abs(joint_positions(robot)-q))>.12:raise RuntimeError('Joint waypoint tracking failed')


def move_checked(robot,table,obstacles,pos,ori,rng,monitor=None):
    # Carried object collision is monitored during actual motion, not proven by planning.
    q=solve_waypoint(robot,np.asarray(pos),ori,joint_positions(robot),table,obstacles,rng=rng)
    if q is None:raise RuntimeError('No feasible IK branch for motion waypoint')
    execute_q(robot,q,monitor=monitor)
    actual,actual_ori=tcp(robot)
    if np.linalg.norm(np.asarray(actual)-pos)>POS_TOL or orientation_error(actual_ori,ori)>ROT_TOL:
        raise RuntimeError('Executed TCP pose outside tolerance')


def xy_from_depth(name,bounds,depth,view,proj):
    """Use visible near-top surface points for known shapes; fallback to center depth."""
    if name=='box':
        xy=base.box_top_center(bounds,depth,view,proj)
        if xy is not None:return np.asarray(xy)
    # Center of visible horizontal top face can improve side-grasp positioning.
    x1,y1,x2,y2=bounds;z=TABLE_Z+SPECS[name][2]+.004;pts=[]
    for v in range(max(0,int(y1)+1),min(H,int(y2)),2):
        for u in range(max(0,int(x1)+1),min(W,int(x2)),2):
            if 0<depth[v,u]<1:
                pt=unproject(u,v,depth[v,u],view,proj)
                if abs(pt[2]-z)<.012:pts.append(pt[:2])
    if len(pts)>=10:
        pts=np.asarray(pts);span=np.ptp(pts,axis=0);r=radius(name)
        if np.all(span>.7*r) and np.all(span<2.6*r):
            low,high=np.percentile(pts,[5,95],axis=0);return (low+high)/2
    u=int(np.clip((x1+x2)/2,0,W-1));v=int(np.clip((y1+y2)/2,0,H-1))
    if not 0<depth[v,u]<1:raise RuntimeError('Invalid center depth')
    return unproject(u,v,depth[v,u],view,proj)[:2]


def observe(model,name,body,cs,expected_other_names,image=None):
    rgb,mask,depth,view,proj=render(np.random.default_rng(cs),return_camera=True)
    ds=detect(model,rgb,.25);selected={}
    for label,conf,bounds in ds:
        if label not in CLASSES:continue
        if label not in selected or conf>selected[label][0]:selected[label]=(conf,bounds)
    if image:
        im=Image.fromarray(rgb);draw=ImageDraw.Draw(im)
        for label,conf,bounds in ds:
            draw.rectangle(tuple(map(float,bounds)),outline='red',width=2);draw.text((float(bounds[0]),float(bounds[1])),f'{label} {conf:.2f}',fill='red')
        im.save(image)
    if name not in selected:raise RuntimeError('Requested class not detected')
    # These controlled scenes contain exactly one instance of each expected class.
    missing=set(expected_other_names)-set(selected)
    conf,bounds=selected[name];xy=xy_from_depth(name,bounds,depth,view,proj)
    others=[dict(name=o,xy=xy_from_depth(o,selected[o][1],depth,view,proj)) for o in expected_other_names if o in selected]
    # GT segmentation is used for scoring, not selection.
    target_iou=iou(bounds,box_from_mask(mask,body))
    return xy,others,conf,target_iou,len(ds),sorted(missing)


def checked_joint_edge(robot,table,obstacles,a,b,body=None):
    """Check actual robot collision shapes along a joint edge without moving physics."""
    state=p.saveState()
    try:
        n=max(2,int(np.ceil(np.max(np.abs(np.asarray(b)-a))/.035)))
        for t in np.linspace(0,1,n+1):
            reset_arm(robot,np.asarray(a)+t*(np.asarray(b)-a))
            if blocked(robot,table,obstacles,body):return False
        return True
    finally:p.restoreState(state);p.removeState(state)


def stroke_proxy_clear(robot,table,body,obstacles,a,b,xy,d,s0,s1,orn):
    """Swept robot + predicted box proxy; permits deliberate contact with hand/fingers only.
    Proxy displacement is an approximation, not dynamics simulation. Always restores state.
    """
    state=p.saveState()
    try:
        n=max(3,int(np.ceil(np.max(np.abs(np.asarray(b)-a))/.025)))
        z=TABLE_Z+SPECS['box'][2]/2+.004
        for t in np.linspace(0,1,n+1):
            reset_arm(robot,np.asarray(a)+t*(np.asarray(b)-a))
            shift=max(0.,(1-t)*s0+t*s1-.05)
            p.resetBasePositionAndOrientation(body,[*(xy+shift*d),z],orn)
            p.performCollisionDetection()
            if blocked(robot,table,obstacles):return False
            if any(p.getClosestPoints(body,o,.001) for o in obstacles):return False
            if any(c[3] not in (8,9,10) for c in p.getClosestPoints(robot,body,0.)):return False
        return True
    finally:p.restoreState(state);p.removeState(state)


def plan_push(robot,table,body,obstacles,xy,others,rng,rec):
    """Try bounded directions and wrist orientations with a CLOSED gripper geometry.
    Plan each candidate before any real stroke. Actual object pose is not used to pick the direction.
    """
    z=TABLE_Z+SPECS['box'][2]/2+.025;initial=joint_positions(robot)
    rejected={};count=0;xy=np.asarray(xy,dtype=float)
    def reject(k):rejected[k]=rejected.get(k,0)+1
    for deg,d in push_directions('box',xy,others):
        # Test a narrow-hand alignment and the original orientation before other wrist rotations.
        for wrist in (math.pi/2,0.,-math.pi/2,math.pi):
            count+=1;ori=p.getQuaternionFromEuler((math.pi,0,math.radians(deg)+wrist))
            start=np.array([*(xy-.10*d),z]);high=start+[0,0,.13]
            # At far-back approach, the actual target must not be touched.
            a=solve_waypoint(robot,high,ori,initial,table,obstacles,body,rng=rng,attempts=3)
            if a is None:reject('high_approach');continue
            b=solve_waypoint(robot,start,ori,a,table,obstacles,body,rng=rng,attempts=3)
            if b is None:reject('low_approach');continue
            route=[];prev=b;s0=0.;proxy_orn=p.getQuaternionFromEuler((0,0,0))
            for distance in np.linspace(.01,.05+PUSH_DISTANCE,13):
                pos=start+np.array([*(distance*d),0.])
                q=solve_waypoint(robot,pos,ori,prev,table,obstacles,rng=rng,attempts=2)
                if q is None:reject('stroke_ik_or_robot_sweep');break
                if not stroke_proxy_clear(robot,table,body,obstacles,prev,q,xy,d,s0,distance,proxy_orn):
                    reject('stroke_proxy_collision');break
                route.append(q);prev=q;s0=distance
            if len(route)!=13:continue
            rec['push_candidate_count']=count;rec['push_plan_rejections']=json.dumps(rejected,sort_keys=True)
            return dict(approach=[a,b],stroke=route,direction=d,angle=deg,wrist=wrist,orientation=ori,goal=xy+PUSH_DISTANCE*d)
    rec['push_candidate_count']=count;rec['push_plan_rejections']=json.dumps(rejected,sort_keys=True)
    return None


def monitored_push(robot,table,body,obstacles,xy,others,rng,monitor,rec):
    """Plan with closed fingers; execute actual dynamics once, then return to camera pose."""
    rec['stage']='push_plan';base.fingers(robot,0.,240)
    plan=plan_push(robot,table,body,obstacles,xy,others,rng,rec)
    if plan is None:raise RuntimeError('No collision-screened push candidate')
    d=plan['direction'];ori=plan['orientation'];goal=plan['goal']
    rec['push_direction_deg']=plan['angle'];rec['push_wrist_deg']=math.degrees(plan['wrist'])
    rec['stage']='push_approach'
    for q in plan['approach']:execute_q(robot,q,monitor=monitor)
    p.changeDynamics(body,-1,mass=.1);base.steps(240)
    before=np.asarray(p.getBasePositionAndOrientation(body)[0]);rec['stage']='push'
    for q in plan['stroke']:
        run_joint(robot,q,force=40,duration=120,monitor=monitor)
        if np.max(np.abs(joint_positions(robot)-q))>.12:raise RuntimeError('Push waypoint tracking failed')
    rec['stage']='push_retreat';cur=np.asarray(tcp(robot)[0]);move_checked(robot,table,obstacles,cur+[0,0,.12],ori,rng,monitor)
    base.fingers(robot,.04,240)
    if not checked_joint_edge(robot,table,obstacles,joint_positions(robot),np.asarray(base.HOME_Q),body):
        raise RuntimeError('Camera return path blocked')
    execute_q(robot,np.asarray(base.HOME_Q),monitor=monitor);base.steps(240)
    final=np.asarray(p.getBasePositionAndOrientation(body)[0]);delta=final[:2]-before[:2]
    rec['push_displacement_m']=float(np.dot(delta,d));rec['push_dx_m']=float(delta[0]);rec['push_dy_m']=float(delta[1]);rec['push_final_error_m']=float(np.linalg.norm(final[:2]-goal))
    rec['push_success']=bool(rec['push_contact'] and rec['push_displacement_m']>=.04 and rec['push_final_error_m']<.04 and p.getContactPoints(body,table) and not p.getContactPoints(robot,body))
    if not rec['push_success']:raise RuntimeError('Physical push verification failed')
    return d


def grasp_and_place(robot,table,body,obstacles,name,xy,plan,rng,monitor,rec):
    ori=plan['orientation'];grasp=np.asarray(plan['poses'][-1]);h=SPECS[name][2];cz=TABLE_Z+h/2
    rec['stage']='approach'
    for i,q in enumerate(plan['route']):
        if i==2:rec['stage']='grasp'
        execute_q(robot,q,monitor=monitor)
        pos,rot=tcp(robot)
        if np.linalg.norm(np.asarray(pos)-plan['poses'][i])>POS_TOL or (plan['orientations'][i] is not None and orientation_error(rot,plan['orientations'][i])>ROT_TOL):
            raise RuntimeError('Executed approach pose outside tolerance')
    p.changeDynamics(body,-1,mass=.1);base.fingers(robot,0.,240)
    rec['grasp_contacts']=len(base.finger_contacts(robot,body))
    rec['actual_finger_openings_m']=json.dumps([float(p.getJointState(robot,j)[0]) for j in (9,10)])
    rec['actual_finger_contacts']=json.dumps(sorted(base.finger_contacts(robot,body)))
    rec['actual_finger_distances_m']=json.dumps([min([float(c[8]) for c in p.getClosestPoints(robot,body,.03,linkIndexA=j)],default=None) for j in (9,10)])
    if rec['grasp_contacts']!=2:raise RuntimeError('Both fingers did not contact object')
    rec['stage']='lift';lift=grasp+[0,0,.075];move_checked(robot,table,obstacles,lift,ori,rng,monitor)
    def held():
        return bool(p.getBasePositionAndOrientation(body)[0][2]>cz+.025 and base.finger_contacts(robot,body)=={9,10})
    rec['lifted']=held()
    if not rec['lifted']:raise RuntimeError('Object slipped during lifting')
    rec['stage']='transport';pos=np.asarray(tcp(robot)[0]);held_pos=np.asarray(p.getBasePositionAndOrientation(body)[0]);off=pos-held_pos
    # Simulator-assisted held-object offset, as in the original adaptive release.
    goal=np.array([*base.DEST_XY,pos[2]])+np.array([*off[:2],0])
    def carry_monitor():
        monitor()
        if not held():raise RuntimeError('Grip lost during carry')
    move_checked(robot,table,obstacles,goal,ori,rng,carry_monitor);rec['transported']=held()
    if not rec['transported']:raise RuntimeError('Grip lost during transport')
    rec['stage']='placement';off=np.asarray(tcp(robot)[0])-np.asarray(p.getBasePositionAndOrientation(body)[0]);placement=np.array([*base.DEST_XY,cz+.012])+off
    move_checked(robot,table,obstacles,placement,ori,rng,monitor)
    clearance=float(p.getAABB(body)[0][2]-TABLE_Z);rec['release_clearance_m']=clearance
    if not .003<=clearance<=.035:raise RuntimeError(f'Unsafe release clearance: {clearance:.3f} m')
    if base.finger_contacts(robot,body)!={9,10}:raise RuntimeError('Grip lost before release')
    rec['stage']='release';base.fingers(robot,.04,600)
    rec['stage']='retreat';pos=np.asarray(tcp(robot)[0]);retreat=pos+.09*(-plan['direction'])
    if abs(plan['direction'][2])<.1:retreat[2]+=.04
    move_checked(robot,table,obstacles,retreat,ori,rng,monitor);base.steps(240)
    final=np.asarray(p.getBasePositionAndOrientation(body)[0]);rec['final_xy_error_m']=float(np.linalg.norm(final[:2]-base.DEST_XY));rec['on_table']=bool(p.getContactPoints(body,table));rec['released']=not bool(p.getContactPoints(robot,body));rec['placement_success']=bool(rec['final_xy_error_m']<base.SUCCESS_TOLERANCE and rec['on_table'] and rec['released'])


def run_trial(model,name,x,y,yaw,cs,variant,output_dir=None):
    rec=dict(stage='scene',error='',decision='',decision_trace='',candidate_count=0,azimuth_deg=None,wrist_roll_deg=None,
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
        if variant=='multi':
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
        rec['stage']='plan';side=variant=='side_fixed'
        gap=grasp_clearance(name,xy,others);rec['clearance_before_m']=gap if np.isfinite(gap) else None
        # In adaptive scenes the conservative visual clearance guard avoids a known tight approach.
        plan,count=(None,0) if adaptive and gap<.018 else plan_approach(robot,table,body,obstacles,xy,name,rng,side,rec)
        rec['candidate_count']=count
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
            rec['stage']='replan';plan,count=plan_approach(robot,table,body,obstacles,xy,name,rng,False,rec);rec['candidate_count']+=count
            action=choose_action(name,xy,others,plan is not None);trace.append(action)
            if action!='grasp':raise RuntimeError('No safe direct grasp after one push; stop')
        if action!='grasp' or plan is None:raise RuntimeError('No feasible grasp candidate')
        rec['grasp_axial_offset_m']=plan['axial_offset_m'];rec['grasp_height_offset_m']=plan['height_offset_m']
        if side:rec['azimuth_deg']=math.degrees(plan['azimuth']);rec['wrist_roll_deg']=math.degrees(plan['roll'])
        grasp_and_place(robot,table,body,obstacles,name,xy,plan,rng,monitor,rec)
        rec['stage']='complete';rec['success']=bool(rec['placement_success'] and rec['target_correct'] and not rec['distractor_contact'] and not rec['table_contact'] and (rec['decision']!='push' or rec['push_success']))
        if not rec['success']:rec['error']='Final task verification failed'
    except Exception as exc:rec['error']=str(exc)
    finally:
        rec['decision_trace']=' -> '.join(trace)
        base.steps=original_steps
        if p.isConnected():
            try:
                if output_dir:Image.fromarray(render(np.random.default_rng(cs))[0]).save(image('final'))
            except Exception:pass
            p.disconnect()
    return rec


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--experiment',choices=['multi','side','adaptive'],required=True);ap.add_argument('--seeds',type=int,nargs='+',default=[1076]);ap.add_argument('--trials',type=int,default=1);ap.add_argument('--objects',nargs='+',choices=CLASSES,default=CLASSES);ap.add_argument('--weights',type=Path);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--images',action='store_true');a=ap.parse_args()
    if not 1<=a.trials<=10:ap.error('Use 1–10 trials per class; fixed ten-scene draw order matches the earlier learning trials.')
    if len(set(a.seeds))!=len(a.seeds):ap.error('Seeds must be unique')
    if a.out.exists():ap.error('Output already exists; choose a new path')
    if a.experiment=='adaptive' and 'box' not in a.objects:ap.error('Adaptive pushing is box-only')
    a.out.parent.mkdir(parents=True,exist_ok=True);model=YOLO(str(base.find_weights(a.weights)))
    with a.out.open('x',newline='') as f:
        writer=None
        for seed in a.seeds:
            for name,i,x,y,yaw,cs in scenes(seed,10):
                if i>a.trials or name not in a.objects or (a.experiment=='adaptive' and name!='box'):continue
                variants={'multi':['single','multi'],'side':['top_control','side_fixed'],'adaptive':['adaptive_clear','blocked_direct_only','adaptive_blocked']}[a.experiment]
                for variant in variants:
                    d=a.out.parent/(a.out.stem+'_images')/f'{seed}_{name}_{i}_{variant}' if a.images else None
                    # Explicitly record the controlled scene adjustment for reproducibility.
                    actual_x=min(x,.55) if a.experiment=='adaptive' else x;actual_y=min(y,.02) if a.experiment=='adaptive' else y;actual_yaw=0. if a.experiment=='adaptive' else yaw
                    r=dict(algorithm_version="adaptive_v2",experiment=a.experiment,seed=seed,trial=i,object=name,variant=variant,start_x=actual_x,start_y=actual_y,yaw_rad=actual_yaw,camera_seed=cs,**run_trial(model,name,x,y,yaw,cs,variant,d))
                    if writer is None:writer=csv.DictWriter(f,fieldnames=list(r));writer.writeheader()
                    writer.writerow(r);f.flush();print(seed,name,i,variant,'PASS' if r['success'] else 'FAIL',r['stage'],r['decision_trace'],r['error'],flush=True)
    print('Saved',a.out)

if __name__=='__main__':main()
