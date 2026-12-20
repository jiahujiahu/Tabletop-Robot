"""Extra perception evaluation and experimental non-prehensile box pushing.
Unknown means an out-of-distribution sphere or empty scene, not open-vocabulary
recognition. Simulation truth is used for scoring, never for choosing push XY.
"""
from __future__ import annotations
import argparse,csv,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import pybullet as p
from ultralytics import YOLO
import mie1075_batch_trials as base
from mie1075_make_dataset import CLASSES,SPECS,TABLE_Z,W,H,render,unproject,box_from_mask
from mie1075_extended_trials import scenes,add_distractors,tcp,pose_yaw,yaw_error


def detect(model,rgb,threshold):
    result=model.predict(Image.fromarray(rgb),imgsz=320,conf=threshold,device='cpu',verbose=False)[0]
    return [(model.names[int(b.cls.item())],float(b.conf.item()),b.xyxy[0].cpu().numpy()) for b in result.boxes]


def iou(a,b):
    if a is None or b is None:return 0.
    left=max(a[0],b[0]); right=min(a[2],b[2]); top=max(a[1],b[1]); bottom=min(a[3],b[3])
    inter=max(0,right-left)*max(0,bottom-top)
    union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-inter
    return float(inter/union) if union>0 else 0.


def perceive(model,name,x,y,yaw,cs,kind,threshold,image_path=None):
    rec=dict(scene=kind,requested_class=name,threshold=threshold,selected_class='',confidence=None,accepted=False,correct_target=None,gt_visible=None,iou=None,box_yaw_error_deg=None,false_accept=None,error='')
    try:
        _,_,body=base.scene(name,x,y,yaw)
        if kind=='multi':add_distractors(name,x,y,2,cs)
        elif kind in ('unknown','empty'):
            p.removeBody(body); body=None
            if kind=='unknown':
                col=p.createCollisionShape(p.GEOM_SPHERE,radius=.038)
                vis=p.createVisualShape(p.GEOM_SPHERE,radius=.038,rgbaColor=(.7,.1,.8,1))
                p.createMultiBody(0,col,vis,basePosition=[x,y,TABLE_Z+.042])
        rgb,mask,depth,view,proj=render(np.random.default_rng(cs),return_camera=True)
        detections=detect(model,rgb,threshold)
        known=[d for d in detections if d[0] in CLASSES]
        eligible=known if kind in ('unknown','empty') else [d for d in known if d[0]==name]
        rec['accepted']=bool(eligible)
        if kind in ('unknown','empty'): rec['false_accept']=bool(eligible)
        gt=box_from_mask(mask,body) if body is not None else None
        if body is not None: rec['gt_visible']=gt is not None; rec['correct_target']=False
        if eligible:
            label,conf,bounds=max(eligible,key=lambda d:d[1]); rec.update(selected_class=label,confidence=conf)
            if body is not None:
                rec['iou']=iou(bounds,gt); rec['correct_target']=bool(label==name and rec['iou']>=.5)
                if name=='box' and rec['correct_target']:
                    angle=pose_yaw(bounds,depth,view,proj)
                    if angle is not None:rec['box_yaw_error_deg']=math.degrees(yaw_error(angle,yaw))
        if image_path:
            im=Image.fromarray(rgb); draw=ImageDraw.Draw(im)
            for label,conf,bounds in detections:
                draw.rectangle(tuple(map(float,bounds)),outline='red',width=2);draw.text((float(bounds[0]),float(bounds[1])),f'{label} {conf:.2f}',fill='red')
            im.save(image_path)
    except Exception as exc:rec['error']=str(exc)
    finally:
        if p.isConnected():p.disconnect()
    return rec


def push(model,x,y,yaw,cs,distance=.08,snapshot=None):
    """Closed-jaw straight push prototype; no grasp or attachment constraint.

    A short +X push is tested on a box only; no global push planning or clutter.
    Desired displacement is relative to the estimated box center. Ground truth
    checks contact, physical displacement and endpoint error afterwards.
    """
    rec=dict(scene='push',contact=False,start_x=x,start_y=y,estimated_x=None,estimated_y=None,target_x=None,target_y=None,displacement_x_m=None,final_xy_error_m=None,on_table=False,released=False,success=False,stage='scene',error='')
    try:
        table,robot,body=base.scene('box',x,y,yaw)
        rec['stage']='detect'; rgb,_,depth,view,proj=render(np.random.default_rng(cs),return_camera=True)
        ds=[d for d in detect(model,rgb,.25) if d[0]=='box']
        if not ds:raise RuntimeError('Box not detected')
        _,_,bounds=max(ds,key=lambda d:d[1]); center=base.box_top_center(bounds,depth,view,proj)
        if center is None:
            x1,y1,x2,y2=bounds;u=int(np.clip((x1+x2)/2,0,W-1));v=int(np.clip((y1+y2)/2,0,H-1))
            if not 0<depth[v,u]<1:raise RuntimeError('Invalid depth')
            center=unproject(u,v,depth[v,u],view,proj)[:2]
        xx,yy=map(float,center); goal=np.array([xx+distance,yy]);rec.update(estimated_x=xx,estimated_y=yy,target_x=float(goal[0]),target_y=float(goal[1]))
        # Bound the requested push to the known tabletop work area.
        if not (.40<=xx<=.65 and -.20<=yy<=.15 and goal[0]<=.75):raise RuntimeError('Push target out of allowed workspace')
        p.changeDynamics(body,-1,mass=.1);base.steps(240)
        initial=np.array(p.getBasePositionAndOrientation(body)[0]);ori=base.GRASP_ORIENTATION
        rec['stage']='approach'; z=TABLE_Z+SPECS['box'][2]/2+.025
        base.arm_to(robot,[xx-.10,yy,z+.13],ori);base.fingers(robot,0.,240);base.arm_to(robot,[xx-.10,yy,z],ori)
        rec['stage']='push'
        # The tool traverses the box's left side toward the desired endpoint.
        # A conservative 50 mm contact offset is a heuristic for this gripper.
        for px in np.linspace(xx-.10,float(goal[0])-.05,18):
            q=p.calculateInverseKinematics(robot,11,[float(px),yy,z],targetOrientation=ori,maxNumIterations=1000,residualThreshold=1e-6)
            for j,a in enumerate(q[:7]):p.setJointMotorControl2(robot,j,p.POSITION_CONTROL,targetPosition=float(a),force=40)
            for _ in range(12):
                base.steps(10)
                rec['contact']=bool(rec['contact'] or p.getContactPoints(robot,body))
                if any(c[3]>=3 for c in p.getContactPoints(robot,table)):raise RuntimeError('Tool touched tabletop')
        rec['stage']='retreat';cur=np.array(tcp(robot)[0]);base.arm_to(robot,cur+[0,0,.12],ori);base.steps(240)
        final=np.array(p.getBasePositionAndOrientation(body)[0]);rec['displacement_x_m']=float(final[0]-initial[0]);rec['final_xy_error_m']=float(np.linalg.norm(final[:2]-goal))
        rec['on_table']=bool(p.getContactPoints(body,table));rec['released']=not bool(p.getContactPoints(robot,body))
        rec['success']=bool(rec['contact'] and rec['displacement_x_m']>=distance*.5 and rec['final_xy_error_m']<.04 and rec['on_table'] and rec['released']);rec['stage']='complete'
        if snapshot:Image.fromarray(render(np.random.default_rng(cs))[0]).save(snapshot)
    except Exception as exc:rec['error']=str(exc)
    finally:
        if p.isConnected():p.disconnect()
    return rec


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--experiment',choices=['perception','push'],required=True);ap.add_argument('--trials',type=int,default=3);ap.add_argument('--seed',type=int,default=1076);ap.add_argument('--thresholds',type=float,nargs='+',default=[.25,.5,.75]);ap.add_argument('--weights',type=Path);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--images',action='store_true');a=ap.parse_args()
    if a.trials<1 or any(not 0<t<1 for t in a.thresholds):ap.error('Positive trials and thresholds between zero and one required')
    if a.out.exists():ap.error('Choose a new output file')
    a.out.parent.mkdir(parents=True,exist_ok=True);model=YOLO(str(base.find_weights(a.weights)))
    with a.out.open('x',newline='') as f:
        writer=None
        for name,i,x,y,yaw,cs in scenes(a.seed,a.trials):
            if a.experiment=='push' and name!='box':continue
            modes=[('push',.25)] if a.experiment=='push' else [(kind,t) for kind in ('single','multi','unknown','empty') for t in a.thresholds if kind not in ('unknown','empty') or name=='box']
            for kind,t in modes:
                snap=None
                if a.images:
                    d=a.out.parent/(a.out.stem+'_images');d.mkdir(exist_ok=True);snap=d/f'{name}_{i}_{kind}_{t}.png'
                result=push(model,x,y,yaw,cs,snapshot=snap) if kind=='push' else perceive(model,name,x,y,yaw,cs,kind,t,snap)
                row=dict(seed=a.seed,trial=i,object=name,**result)
                if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                writer.writerow(row);f.flush();print(name,i,kind,t,result,flush=True)
    print('Saved',a.out)

if __name__=='__main__':main()
