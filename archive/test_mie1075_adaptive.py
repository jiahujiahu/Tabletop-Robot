"""Geometry and decision tests (no physics stepping or YOLO inference)."""
import math
import unittest
import numpy as np
import pybullet as p
from mie1075_adaptive_manipulation import (choose_action,grasp_clearance,push_is_clear,segment_distance,side_candidates,orientation_error,radius)
from mie1075_extended_trials import scenes

class Tests(unittest.TestCase):
    def test_clear_grasp(self):
        self.assertEqual(choose_action('box',[.50,-.10],[],True),'grasp')
    def test_blocked_push_then_grasp(self):
        xy=np.array([.50,-.10]);others=[dict(name='bottle',xy=np.array([.50,-.022]))]
        self.assertLess(grasp_clearance('box',xy,others),.018)
        self.assertEqual(choose_action('box',xy,others,False),'push')
        self.assertEqual(choose_action('box',xy+[.08,0],others,True),'grasp')
    def test_blocked_push_path(self):
        others=[dict(name='bottle',xy=np.array([.58,-.10]))]
        self.assertFalse(push_is_clear('box',[.50,-.10],[.58,-.10],others))
        self.assertEqual(choose_action('box',[.50,-.10],others,False),'stop')
    def test_workspace_and_unsupported(self):
        self.assertEqual(choose_action('box',[.70,0],[],False),'stop')
        self.assertEqual(choose_action('cup',[.50,0],[],False),'stop')
    def test_segment(self):
        self.assertAlmostEqual(segment_distance([0,0],[2,0],[1,1]),1)
        self.assertAlmostEqual(segment_distance([0,0],[2,0],[3,0]),1)
        self.assertAlmostEqual(segment_distance([0,0],[0,0],[3,4]),5)
    def test_candidates(self):
        candidates=list(side_candidates([.50,-.08],'bottle'))
        self.assertEqual(len(candidates),36)
        for c in candidates:
            R=np.array(p.getMatrixFromQuaternion(c['orientation'])).reshape(3,3)
            self.assertTrue(np.allclose(R[:,2],c['direction'],atol=1e-6))
            self.assertAlmostEqual(R[2,1],0.,places=6)
            self.assertTrue(np.allclose(c['poses'][2]-c['poses'][1],.065*c['direction']))
    def test_quaternion_sign(self):
        self.assertAlmostEqual(orientation_error([0,0,0,1],[0,0,0,-1]),0)
        self.assertAlmostEqual(orientation_error([0,0,0,1],[0,0,1,0]),math.pi)
    def test_scene_selection(self):
        # Fixed 10/class draw order, then select trial 1; not scenes(seed,1).
        selected=[s for s in scenes(1076,10) if s[1]==1]
        self.assertEqual([s[0] for s in selected],['cup','bottle','box'])
        self.assertAlmostEqual(selected[0][2],.5065523474115488)

if __name__=='__main__':unittest.main(verbosity=2)
