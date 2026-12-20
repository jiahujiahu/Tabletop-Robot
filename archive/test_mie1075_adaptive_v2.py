"""Pure and mocked geometry/control-flow tests. No real physics success claim."""
import math
import unittest
from unittest.mock import patch
import numpy as np
import pybullet as p
import mie1075_adaptive_manipulation_v2 as v2

class RepairTests(unittest.TestCase):
    def test_push_directions(self):
        xy=np.array([.52,-.08]);others=[dict(name='bottle',xy=xy+[0,.078])]
        self.assertLess(v2.grasp_clearance('box',xy,others),.018)
        ds=v2.push_directions('box',xy,others)
        self.assertGreater(len(ds),1);self.assertEqual(ds[0][0],0)
        for angle,d in ds:
            self.assertAlmostEqual(np.linalg.norm(d),1.)
            self.assertTrue(v2.push_is_clear('box',xy,xy+.08*d,others))
            self.assertGreaterEqual(v2.grasp_clearance('box',xy+.08*d,others),.018)
        self.assertEqual(v2.choose_action('box',xy,others,False),'push')
        self.assertEqual(v2.choose_action('box',xy+.08*ds[0][1],others,True),'grasp')
    def test_push_stop(self):
        xy=np.array([.52,0.]);others=[dict(name='bottle',xy=xy)]
        self.assertEqual(v2.push_directions('box',xy,others),[])
        self.assertEqual(v2.choose_action('box',xy,others,False),'stop')
        self.assertEqual(v2.choose_action('bottle',xy,[],False),'stop')
    def test_side_cylinder_offsets(self):
        for name in ('cup','bottle'):
            cs=list(v2.side_candidates([.5,-.08],name))
            self.assertEqual(len(cs),180)
            self.assertEqual(cs[0]['axial_offset_m'],0.)
            self.assertIn(-.008,{c['axial_offset_m'] for c in cs})
            for c in cs:
                R=np.asarray(p.getMatrixFromQuaternion(c['orientation'])).reshape(3,3)
                np.testing.assert_allclose(R[:,2],c['direction'],atol=1e-6)
                self.assertAlmostEqual(R[2,1],0.,places=6)
                np.testing.assert_allclose(c['poses'][2]-c['poses'][1],.065*c['direction'])
    def test_box_first_candidate_unchanged(self):
        c=next(v2.side_candidates([.5,-.08],'box'))
        self.assertAlmostEqual(c['poses'][-1][2],v2.TABLE_Z+v2.SPECS['box'][2]/2+.018)
        self.assertEqual(c['axial_offset_m'],.025)
    def test_top_alternatives(self):
        cs=list(v2.top_candidates([.58,-.012],'bottle'))
        self.assertEqual(len(cs),25)
        self.assertEqual(cs[0]['axial_offset_m'],.025)
        self.assertTrue(any(c['orientations'][0] is None for c in cs))
        self.assertTrue(any(c['axial_offset_m']==.012 for c in cs))
    def test_contact_preview_restores(self):
        hit=[None]*9;hit[8]=.0005
        with patch.object(v2,'p') as sim:
            sim.saveState.return_value=42;sim.getClosestPoints.return_value=[hit]
            ok,dist=v2.contact_preview(1,2,np.zeros(7))
            self.assertTrue(ok);self.assertEqual(dist,[.0005,.0005])
            sim.restoreState.assert_called_once_with(42);sim.removeState.assert_called_once_with(42)
    def test_contact_preview_rejects_missing_finger(self):
        hit=[None]*9;hit[8]=.0005
        with patch.object(v2,'p') as sim:
            sim.saveState.return_value=7
            sim.getClosestPoints.side_effect=lambda *a,**kw:[hit] if kw['linkIndexA']==9 else []
            ok,dist=v2.contact_preview(1,2,np.zeros(7))
            self.assertFalse(ok);self.assertIsNone(dist[1]);sim.restoreState.assert_called_once_with(7)
    def test_proxy_rejection_restores_state(self):
        with patch.object(v2,'p') as sim,patch.object(v2,'blocked',return_value=True):
            sim.saveState.return_value=99
            self.assertFalse(v2.stroke_proxy_clear(1,2,3,[4],np.zeros(7),np.ones(7)*.01,np.array([.5,0]),np.array([1,0]),0,.01,[0,0,0,1]))
            sim.restoreState.assert_called_once_with(99);sim.removeState.assert_called_once_with(99)
    def test_planner_tries_next_candidate(self):
        rec={}
        with patch.object(v2,'joint_positions',return_value=np.zeros(7)),patch.object(v2,'solve_waypoint',return_value=np.zeros(7)),patch.object(v2,'contact_preview',side_effect=[(False,[None,.002]),(True,[0.,0.])]):
            c,n=v2.plan_approach(1,2,3,[],[.58,-.01],'bottle',np.random.default_rng(1),False,rec)
            self.assertIsNotNone(c);self.assertEqual(n,2);self.assertIn('finger_preview',rec['grasp_plan_rejections'])
    def test_scene_order(self):
        scene=[s for s in v2.scenes(1076,10) if s[1]==1]
        self.assertEqual([s[0] for s in scene],['cup','bottle','box'])
        self.assertAlmostEqual(scene[1][2],.5805107413274482,places=10)

if __name__=='__main__':unittest.main(verbosity=2)
