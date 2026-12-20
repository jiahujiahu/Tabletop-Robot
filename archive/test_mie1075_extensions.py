"""Unit checks for experimental design and metrics. No physics success claims.
Run beside original four modules. If PyBullet/Ultralytics unavailable, use
lightweight import stubs only for pure/mocked tests (explicit message).
"""
import csv,importlib.util,math,sys,types,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

for name in ('pybullet','pybullet_data','ultralytics'):
    if importlib.util.find_spec(name) is None:
        m=types.ModuleType(name)
        if name=='pybullet':m.getQuaternionFromEuler=lambda xyz:(0,0,0,1)
        if name=='ultralytics':m.YOLO=object
        sys.modules[name]=m
        print('Import stub for pure unit tests:',name)
import mie1075_extended_trials as e
from mie1075_perception_push import iou
from mie1075_extension_analysis import summarize,paired,wilson

class Checks(unittest.TestCase):
    def test_original_scene_sequence(self):
        rows=list(e.scenes(2026,10));self.assertEqual(len(rows),30)
        with Path(__file__).with_name('mie1075_final_results.csv').open() as f:
            old=list(csv.DictReader(f))
        self.assertEqual(len(old),len(rows))
        for row,(name,i,x,y,yaw,cs) in zip(old,rows):
            self.assertEqual((row['object'],int(row['trial']),int(row['camera_seed'])),(name,i,cs))
            for a,b in [(float(row['start_x']),x),(float(row['start_y']),y),(float(row['yaw_rad']),yaw)]:self.assertAlmostEqual(a,b,places=4)
    def test_distractors_separated(self):
        for name,_,x,y,_,cs in e.scenes(1076,10):
            with patch.object(e,'create_target',side_effect=[11,12]) as create:
                self.assertEqual(e.add_distractors(name,x,y,2,cs),[11,12]);calls=[c.args for c in create.call_args_list]
                self.assertEqual(len({c[0] for c in calls}),2);self.assertTrue(all(c[0]!=name for c in calls))
                pts=[(x,y),tuple(e.base.DEST_XY)]+[(c[1],c[2]) for c in calls]
                for i in (2,3):self.assertTrue(all(math.dist(pts[i],p)>=.125-1e-10 for p in pts[:i]))
    def test_square_symmetry(self):
        self.assertAlmostEqual(e.yaw_error(.2,.2+math.pi/2),0);self.assertAlmostEqual(e.yaw_error(0,math.pi/4),math.pi/4)
    def test_iou(self):
        self.assertEqual(iou([0,0,10,10],[0,0,10,10]),1);self.assertEqual(iou([0,0,10,10],[10,0,20,10]),0);self.assertAlmostEqual(iou([0,0,10,10],[5,0,15,10]),1/3)
    def test_original_metrics(self):
        df=pd.read_csv(Path(__file__).with_name('mie1075_final_results.csv')); df['experiment']='original'; df['variant']='base'
        s=summarize(df,['experiment','variant','object']).set_index('object')
        self.assertEqual(s.successes.to_dict(),{'cup':9,'bottle':10,'box':10});self.assertAlmostEqual(s.loc['cup','final_xy_error_cm_mean'],.5644444444)
        lo,hi=wilson(10,10);self.assertTrue(0<lo<1 and hi<=1)
    def test_pairs(self):
        d=pd.DataFrame([dict(experiment='ablation',object='box',seed=1,trial=1,camera_seed=123,start_x=.5,start_y=.1,yaw_rad=.1,variant=v,success=s) for v,s in [('a',False),('b',True)]])
        result=paired(d).iloc[0];self.assertEqual(result.paired_n,1);self.assertEqual(result.b_only,1)

if __name__=='__main__':unittest.main(verbosity=2)
