"""Independent extension of the team's MIE1075 batch pipeline.

The original batch implementation remains unchanged. This module adapts its
trial sequence for controlled ablation, distractors and experimental motion.
Use only in simulation. No experiment is successful until the output says so.
"""
from __future__ import annotations
import argparse
import csv
import itertools
import math
from pathlib import Path
import numpy as np
from PIL import Image
import pybullet as p
from ultralytics import YOLO
import mie1075_batch_trials as base
from mie1075_make_dataset import CLASSES, SPECS, TABLE_Z, W, H, create_target, render, unproject


def scenes(seed, n):
    """Same draw order as original batch; mode comparisons reuse exact scenes."""
    rng = np.random.default_rng(seed)
    for name in CLASSES:
        for i in range(1, n + 1):
            yield name, i, float(rng.uniform(.44,.62)), float(rng.uniform(-.12,.08)), float(rng.uniform(-math.pi, math.pi)), int(rng.integers(0, 2**31-1))


def add_distractors(name, x, y, count, seed):
    """Non-overlapping static distractors; same placements across paired modes."""
    rng = np.random.default_rng(seed)
    candidates = [(a,b) for a in (.42,.53,.64) for b in (-.25,-.12,.02,.19)]
    rng.shuffle(candidates)
    occupied = [(x,y), tuple(base.DEST_XY)]
    ids = []
    others = [k for k in CLASSES if k != name]
    for a,b in candidates:
        if any(math.hypot(a-u,b-v) < .125 for u,v in occupied):
            continue
        ids.append(create_target(others[len(ids)%len(others)], a,b,float(rng.uniform(-math.pi,math.pi))))
        occupied.append((a,b))
        if len(ids) == count:
            break
    if len(ids) != count:
        raise RuntimeError('Could not place requested distractors')
    return ids


def joint_positions(robot):
    return np.array([p.getJointState(robot,j)[0] for j in range(7)])


def tcp(robot):
    state = p.getLinkState(robot,11,computeForwardKinematics=True)
    return state[4],state[5]


def planned_route(robot, table, obstacles, position, orientation, rng, held=None, max_nodes=500):
    """Sampled RRT with table/distractor checks and rigid held-object proxy.

    Intended only for approach and carry phases, not descent/release. Does not
    prove continuous collision freedom or check all robot self collisions.
    Simulator state is restored before motor-driven execution.
    """
    start=joint_positions(robot)
    limits=np.array([p.getJointInfo(robot,j)[8:10] for j in range(7)])
    lo,hi=limits[:,0],limits[:,1]
    kw=dict(maxNumIterations=1000,residualThreshold=1e-6)
    if orientation is not None:
        kw['targetOrientation']=orientation
    goal=np.array(p.calculateInverseKinematics(robot,11,list(position),**kw)[:7])
    if np.any(goal<lo) or np.any(goal>hi):
        raise RuntimeError('Planned target outside joint limits')
    state=p.saveState()
    offset=None
    if held is not None:
        tpos,torn=tcp(robot)
        inv=p.invertTransform(tpos,torn)
        offset=p.multiplyTransforms(*inv,*p.getBasePositionAndOrientation(held))
    def valid(q):
        if np.any(q<lo) or np.any(q>hi): return False
        for j,a in enumerate(q): p.resetJointState(robot,j,float(a))
        if held is not None:
            pos,orn=p.multiplyTransforms(*tcp(robot),*offset)
            p.resetBasePositionAndOrientation(held,pos,orn)
        p.performCollisionDetection()
        if any(c[3]>=3 for c in p.getClosestPoints(robot,table,.002)): return False
        if any(p.getClosestPoints(robot,o,.002) for o in obstacles): return False
        if held is not None and any(p.getClosestPoints(held,o,.002) for o in [table,*obstacles]): return False
        return True
    def edge(a,b):
        n=max(2,int(np.ceil(np.max(np.abs(b-a))/.06)))
        return all(valid(a+t*(b-a)) for t in np.linspace(0,1,n+1))
    try:
        if not valid(start) or not valid(goal): raise RuntimeError('RRT start or goal blocked')
        if np.linalg.norm(np.asarray(tcp(robot)[0])-position)>.035: raise RuntimeError('RRT goal IK error')
        if orientation is not None:
            dot=abs(float(np.dot(tcp(robot)[1],orientation)))
            if 2*math.acos(np.clip(dot,0,1))>.20: raise RuntimeError('RRT goal orientation error')
        if edge(start,goal): return [start,goal]
        nodes=[start]; parents=[-1]
        for _ in range(max_nodes):
            sample=goal if rng.random()<.15 else rng.uniform(lo,hi)
            i=int(np.argmin([np.linalg.norm(q-sample) for q in nodes]))
            d=sample-nodes[i]; norm=np.linalg.norm(d)
            if norm<1e-9: continue
            new=nodes[i]+d*min(.30/norm,1.)
            if not edge(nodes[i],new): continue
            nodes.append(new); parents.append(i)
            if np.linalg.norm(goal-new)<.45 and edge(new,goal):
                route=[goal]; k=len(nodes)-1
                while k!=-1:
                    route.append(nodes[k]); k=parents[k]
                return route[::-1]
        raise RuntimeError('RRT search budget exhausted')
    finally:
        p.restoreState(state); p.removeState(state)


def execute_route(robot, table, obstacles, route, held=None, min_height=None):
    """Motor-driven waypoint execution; no teleportation in execution."""
    for a,b in zip(route,route[1:]):
        n=max(1,int(np.ceil(np.max(np.abs(b-a))/.04)))
        for t in np.linspace(0,1,n+1)[1:]:
            q=a+t*(b-a)
            for j,v in enumerate(q):
                p.setJointMotorControl2(robot,j,p.POSITION_CONTROL,targetPosition=float(v),force=80 if held is not None else 200)
            for _ in range(6):
                base.steps(20)
                if any(c[3]>=3 for c in p.getContactPoints(robot,table)) or any(p.getContactPoints(robot,o) for o in obstacles):
                    raise RuntimeError('Contact during planned motion')
                if held is not None:
                    if p.getBasePositionAndOrientation(held)[0][2]<min_height or base.finger_contacts(robot,held)!={9,10}:
                        raise RuntimeError('Grip lost during planned carry')
                    if any(p.getContactPoints(held,o) for o in [table,*obstacles]):
                        raise RuntimeError('Held-object contact during planned carry')
            if np.max(np.abs(joint_positions(robot)-q))>.12:
                raise RuntimeError('Waypoint tracking error')


def pose_yaw(bounds,depth,view,projection):
    """Upright square box yaw modulo pi/2 from top-face point geometry.
    Not general 6D pose estimation; cylindrical yaw is not observable here.
    """
    import cv2
    x1,y1,x2,y2=bounds; points=[]
    z=TABLE_Z+SPECS['box'][2]+.004
    for v in range(max(0,int(y1)+2),min(H,int(y2)-1),3):
        for u in range(max(0,int(x1)+2),min(W,int(x2)-1),3):
            if not 0<depth[v,u]<1: continue
            pt=unproject(u,v,depth[v,u],view,projection)
            if abs(pt[2]-z)<.007: points.append(pt[:2])
    if len(points)<15: return None
    pts=np.asarray(points,dtype=np.float32)
    (_, _),(w,h),angle=cv2.minAreaRect(pts)
    if not (.045<=w<=.095 and .045<=h<=.095): return None
    return math.radians(angle)%(math.pi/2)


def yaw_error(a,b):
    return abs((a-b+math.pi/4)%(math.pi/2)-math.pi/4)


def trial(model,name,x,y,yaw,camera_seed,*,top_face=True,adaptive=True,distractors=0,approach='top',planner='ik',matched_motion=False,snapshot=None):
    """Adapted from base.trial; original success and clearance checks retained.

    Fixed-release ablation uses nominal 25 mm TCP-to-center offset (derived
    from the existing grasp target); it is a defined control, not an archived
    historical version. Side/RRT modes are experimental, not default.
    """
    rec=dict(object=name,start_x=x,start_y=y,yaw_rad=yaw,camera_seed=camera_seed,
        top_face=top_face,adaptive=adaptive,distractors=distractors,approach=approach,planner=planner,
        predicted_class='',confidence=None,bbox_width=None,bbox_height=None,estimated_x=None,estimated_y=None,
        localization_method='bbox_center_depth',localization_xy_error_m=None,box_yaw_rad=None,box_yaw_error_deg=None,
        grasp_contacts=None,grasp_xy_error_m=None,lifted=False,transported=False,
        transport_xy_error_m=None,placement_xy_error_m=None,pre_release_bottom_clearance_m=None,
        final_xy_error_m=None,on_table=False,released=False,success=False,stage='scene',error='',rrt_approach_waypoints=None,rrt_carry_waypoints=None,distractor_contact_sampled=False,clean_success=False)
    original_steps=base.steps
    try:
        table,robot,body=base.scene(name,x,y,yaw)
        obstacles=add_distractors(name,x,y,distractors,camera_seed) if distractors else []
        if obstacles:
            def monitored_steps(n):
                for offset in range(0,n,20):
                    original_steps(min(20,n-offset))
                    if any(p.getContactPoints(robot,o) or p.getContactPoints(body,o) for o in obstacles):
                        rec['distractor_contact_sampled']=True
            base.steps=monitored_steps
        rec['stage']='detect'
        rgb,_,depth,view,projection=render(np.random.default_rng(camera_seed),return_camera=True)
        boxes=list(model.predict(Image.fromarray(rgb),imgsz=320,conf=.25,verbose=False,device='cpu')[0].boxes)
        matches=[b for b in boxes if model.names[int(b.cls.item())]==name]
        if not matches: raise RuntimeError('Requested class not detected')
        best=max(matches,key=lambda b:float(b.conf.item()))
        rec.update(predicted_class=name,confidence=float(best.conf.item()))
        x1,y1,x2,y2=best.xyxy[0].cpu().numpy(); rec.update(bbox_width=float(x2-x1),bbox_height=float(y2-y1))
        u=int(np.clip((x1+x2)/2,0,W-1)); v=int(np.clip((y1+y2)/2,0,H-1))
        if not 0<depth[v,u]<1: raise RuntimeError('Invalid depth')
        world=unproject(u,v,depth[v,u],view,projection)
        if name=='box':
            if top_face:
                center=base.box_top_center((x1,y1,x2,y2),depth,view,projection)
                if center is not None: world[:2]=center; rec['localization_method']='top_face_rgbd'
            angle=pose_yaw((x1,y1,x2,y2),depth,view,projection)
            if angle is not None: rec.update(box_yaw_rad=angle,box_yaw_error_deg=math.degrees(yaw_error(angle,yaw)))
        rec.update(estimated_x=float(world[0]),estimated_y=float(world[1]),localization_xy_error_m=float(np.linalg.norm(world[:2]-[x,y])))
        h=SPECS[name][2]; xx,yy=map(float,world[:2]); center_z=TABLE_Z+h/2
        orientation=base.GRASP_ORIENTATION if approach=='top' else p.getQuaternionFromEuler((0,-math.pi/2,0))
        if approach=='top':
            initial=[xx,yy,float(world[2]+.12)]; pre=[xx,yy,float(world[2]+.05)]; grasp=[xx,yy,center_z+.025]
        else:
            # Local +Z points toward -X. Approach from +X, horizontal jaws.
            initial=[xx+.16,yy,center_z+.10]; pre=[xx+SPECS[name][1]+.075,yy,center_z]; grasp=[xx+.025,yy,center_z]
        rec['stage']='approach'; rng=np.random.default_rng(camera_seed+17)
        if planner=='rrt':
            route=planned_route(robot,table,[body,*obstacles],initial,orientation,rng)
            rec['rrt_approach_waypoints']=len(route); execute_route(robot,table,[body,*obstacles],route)
        else: base.arm_to(robot,initial,None if approach=='top' and not matched_motion else orientation)
        base.arm_to(robot,pre,orientation); base.fingers(robot,.04,240)
        rec['stage']='grasp'; base.arm_to(robot,grasp,orientation)
        p.changeDynamics(body,-1,mass=.1); base.fingers(robot,0.,240)
        rec['grasp_contacts']=len(base.finger_contacts(robot,body))
        rec['grasp_xy_error_m']=float(np.linalg.norm(np.asarray(p.getBasePositionAndOrientation(body)[0][:2])-grasp[:2]))
        if base.finger_contacts(robot,body)!={9,10}: raise RuntimeError('Both fingers did not contact object')
        rec['stage']='lift'; lift=[grasp[0],grasp[1],grasp[2]+.05]; base.arm_to(robot,lift,orientation)
        rec['lifted']=bool(p.getBasePositionAndOrientation(body)[0][2]>center_z+.025 and base.finger_contacts(robot,body)=={9,10})
        if not rec['lifted']: raise RuntimeError('Object slipped during lifting')
        rec['stage']='transport'; start=joint_positions(robot); current=np.array(tcp(robot)[0]); target=np.array([*base.DEST_XY,current[2]])
        if planner=='rrt':
            route=planned_route(robot,table,obstacles,target,orientation,rng,held=body)
            rec['rrt_carry_waypoints']=len(route); execute_route(robot,table,obstacles,route,held=body,min_height=center_z+.015)
        else:
            goal=np.array(p.calculateInverseKinematics(robot,11,target.tolist(),targetOrientation=orientation,maxNumIterations=1000,residualThreshold=1e-6)[:7])
            for f in np.linspace(.05,1.,20):
                q=(1-f)*start+f*goal
                for j,a in enumerate(q): p.setJointMotorControl2(robot,j,p.POSITION_CONTROL,targetPosition=float(a),force=80)
                base.steps(120)
                if p.getBasePositionAndOrientation(body)[0][2]<center_z+.015: raise RuntimeError('Object slipped in transport')
        held_xyz=p.getBasePositionAndOrientation(body)[0]
        rec['transport_xy_error_m']=float(np.linalg.norm(np.asarray(held_xyz[:2])-base.DEST_XY))
        rec['transported']=base.finger_contacts(robot,body)=={9,10}
        if not rec['transported']: raise RuntimeError('Grip lost during transport')
        # Use actual XYZ offset for side grasp; top control keeps original XY placement.
        offset=np.asarray(tcp(robot)[0])-np.asarray(held_xyz)
        offz=float(offset[2]) if adaptive else .025
        dest=np.array([*base.DEST_XY,center_z]); placement=dest+np.array([0,0,offz+.012])
        if approach=='side': placement[:2]+=offset[:2]
        rec['stage']='placement'; base.arm_to(robot,placement,orientation)
        xyz=np.asarray(p.getBasePositionAndOrientation(body)[0]); rec['placement_xy_error_m']=float(np.linalg.norm(xyz[:2]-base.DEST_XY))
        clearance=float(xyz[2]-h/2-TABLE_Z) if approach=='top' else float(p.getAABB(body)[0][2]-TABLE_Z)
        rec['pre_release_bottom_clearance_m']=clearance
        if not .003<=clearance<=.035: raise RuntimeError(f'Unsafe release clearance: {clearance:.3f} m')
        rec['stage']='release'; base.fingers(robot,.04,600)
        retreat=np.array(tcp(robot)[0])+ (np.array([0,0,.10]) if approach=='top' else np.array([.10,0,.05]))
        base.arm_to(robot,retreat,orientation)
        rec['final_xy_error_m']=float(np.linalg.norm(np.asarray(p.getBasePositionAndOrientation(body)[0][:2])-base.DEST_XY))
        rec['on_table']=bool(p.getContactPoints(bodyA=body,bodyB=table)); rec['released']=not bool(p.getContactPoints(bodyA=robot,bodyB=body))
        rec['success']=bool(rec['final_xy_error_m']<base.SUCCESS_TOLERANCE and rec['on_table'] and rec['released']); rec['stage']='complete'
        rec['clean_success']=bool(rec['success'] and not rec['distractor_contact_sampled'])
        if snapshot is not None: Image.fromarray(render(np.random.default_rng(camera_seed))[0]).save(snapshot)
    except Exception as exc: rec['error']=str(exc)
    finally:
        base.steps=original_steps
        if p.isConnected(): p.disconnect()
    return rec


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--experiment',choices=['robustness','ablation','clutter','side','rrt'],required=True)
    ap.add_argument('--seeds',nargs='+',type=int,default=[1076]); ap.add_argument('--trials',type=int,default=3)
    ap.add_argument('--objects',nargs='+',choices=CLASSES,default=CLASSES)
    ap.add_argument('--weights',type=Path); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--images',action='store_true'); args=ap.parse_args()
    if args.trials<1 or len(set(args.seeds))!=len(args.seeds): ap.error('positive trials and unique seeds required')
    if args.out.exists(): ap.error('Output already exists; choose a new path')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    model=YOLO(str(base.find_weights(args.weights)))
    with args.out.open('x',newline='') as f:
        writer=None
        for seed in args.seeds:
            for name,i,x,y,yaw,cs in scenes(seed,args.trials):
                if name not in args.objects: continue
                if args.experiment=='robustness': configs=[('full',{})]
                elif args.experiment=='ablation':
                    configs=[(f'top{int(t)}_adaptive{int(a)}',dict(top_face=t,adaptive=a)) for t,a in itertools.product((False,True),repeat=2) if name=='box' or not t]
                elif args.experiment=='clutter': configs=[(f'clutter{d}',dict(distractors=d)) for d in (0,2)]
                elif args.experiment=='side': configs=[(a,dict(approach=a)) for a in ('top','side')]
                else: configs=[(a,dict(planner=a,matched_motion=True)) for a in ('ik','rrt')]
                for label,opts in configs:
                    snap=None
                    if args.images:
                        image_dir=args.out.parent/(args.out.stem+'_images'); image_dir.mkdir(exist_ok=True)
                        snap=image_dir/f'{seed}_{name}_{i}_{label}.png'
                    row={'experiment':args.experiment,'seed':seed,'trial':i,'variant':label,**trial(model,name,x,y,yaw,cs,snapshot=snap,**opts)}
                    if writer is None: writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader()
                    writer.writerow(row); f.flush()
                    print(seed,name,i,label,'PASS' if row['success'] else 'FAIL',row['stage'],row['error'],flush=True)
    print('Saved',args.out)

if __name__=='__main__': main()
