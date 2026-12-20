"""Tests for V3 decision and run orchestration; all physics calls are mocked."""
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
import sys
import json
import numpy as np
import mie1075_adaptive_manipulation_v3 as v3


def record():
    return dict(candidate_count=0,top_candidate_count=0,side_candidate_count=0,planning_attempts=[],grasp_mode='',fallback_used=False)


class PolicyTests(unittest.TestCase):
    def test_top_first(self):
        r=record();plan={'route':[]};planner=Mock(return_value=(plan,2))
        self.assertIs(v3.select_grasp(planner,(),('top','side'),r,'initial'),plan)
        self.assertEqual(planner.call_count,1);self.assertFalse(r['fallback_used']);self.assertEqual(r['grasp_mode'],'top')
    def test_side_fallback(self):
        r=record();plan={'route':[]};planner=Mock(side_effect=[(None,25),(plan,1)])
        self.assertIs(v3.select_grasp(planner,(),('top','side'),r,'initial'),plan)
        self.assertEqual([c.kwargs['side'] for c in planner.call_args_list],[False,True])
        self.assertEqual(r['candidate_count'],26);self.assertEqual(r['top_candidate_count'],25);self.assertTrue(r['fallback_used'])
    def test_both_rejected(self):
        r=record();planner=Mock(return_value=(None,3))
        self.assertIsNone(v3.select_grasp(planner,(),('top','side'),r,'initial'))
        self.assertEqual(r['grasp_mode'],'');self.assertEqual(len(r['planning_attempts']),2)
    def test_fixed_controls(self):
        for variant,expected in [('single_top',False),('multi_top',False),('single_side',True),('blocked_direct_only',False)]:
            r=record();planner=Mock(return_value=(None,1))
            v3.select_grasp(planner,(),v3.grasp_modes(variant),r,'initial')
            self.assertEqual(planner.call_count,1);self.assertEqual(planner.call_args.kwargs['side'],expected)
    def test_diagnostics_preserved(self):
        def planner(*a,side,rec):
            rec['grasp_plan_rejections']='side' if side else 'top'
            return ({'route':[]} if side else None),1
        r=record();v3.select_grasp(planner,(),('top','side'),r,'post_push')
        self.assertEqual([x['diagnostics']['grasp_plan_rejections'] for x in r['planning_attempts']],['top','side'])
        self.assertEqual(r['planning_attempts'][1]['phase'],'post_push')
    def test_clearance_guard_initial_and_post_push(self):
        for phase in ('initial','post_push'):
            r=record();planner=Mock()
            self.assertIsNone(v3.plan_if_clear(planner,(),('top','side'),r,phase,True,.01))
            planner.assert_not_called();self.assertEqual(r['planning_attempts'][0]['mode'],'none')
    def test_scene_counts_and_pairing(self):
        def fake(seed,n):
            self.assertEqual(n,10)
            for name in v3.CLASSES:
                for i in range(1,n+1): yield name,i,.5,0.,.1,seed+i
        grasp=list(v3.scene_cases(fake,1077,3,v3.CLASSES,'grasp'))
        adaptive=list(v3.scene_cases(fake,1077,3,v3.CLASSES,'adaptive'))
        self.assertEqual(len(grasp),45);self.assertEqual(len(adaptive),9)
        self.assertEqual(len({x[:6] for x in grasp}),9);self.assertEqual(len({x[:6] for x in adaptive}),3)
        self.assertEqual(len(list(v3.scene_cases(fake,1077,1,['bottle'],'grasp'))),5)


class MockedTrialTests(unittest.TestCase):
    def make_v2(self, *, blocked=False, no_plan=False, execution_error=False, post_guard=False):
        p=Mock();p.isConnected.return_value=True
        p.getContactPoints.return_value=[]
        base=SimpleNamespace(steps=Mock(),fingers=Mock(),scene=Mock(return_value=(1,2,3)))
        top={'axial_offset_m':.025,'height_offset_m':.025}
        side={'axial_offset_m':0.,'height_offset_m':0.,'azimuth':0.,'roll':0.}
        def plan(*a,side:bool,rec):
            return (None if no_plan or not side else dict(axial_offset_m=0.,height_offset_m=0.,azimuth=0.,roll=0.)),1
        def choose(name,xy,others,feasible): return 'grasp' if feasible else ('push' if blocked else 'stop')
        def push(*a): a[-1]['push_success']=True;return np.array([1.,0.])
        def execute(*a):
            if execution_error: raise RuntimeError('mocked execution failure')
            a[-1].update(placement_success=True,lifted=True,transported=True,released=True)
        obs1=(np.array([.5,0.]),[],.9,.9,3,[]);obs2=(np.array([.58,0.]),[],.9,.9,3,[])
        v2=SimpleNamespace(p=p,base=base,CLASSES=v3.CLASSES,create_target=Mock(return_value=4),add_distractors=Mock(return_value=[4,5]),
            observe=Mock(side_effect=[obs1,obs2]),joint_positions=Mock(return_value=np.zeros(7)),
            grasp_clearance=Mock(side_effect=[.01,.01 if post_guard else .04] if blocked else [float('inf')]),
            choose_action=Mock(side_effect=choose),monitored_push=Mock(side_effect=push),grasp_and_place=Mock(side_effect=execute),
            Image=Mock(),render=Mock(),plan_approach=Mock(side_effect=plan))
        return v2
    def trial(self,v2,variant,name='bottle'):
        with patch.dict(sys.modules,{'mie1075_adaptive_manipulation_v2':v2}):
            return v3.run_trial(None,name,.5,0.,0.,17,variant)
    def test_auto_executes_only_selected_side(self):
        v2=self.make_v2();r=self.trial(v2,'multi_auto')
        self.assertTrue(r['success']);self.assertEqual(r['grasp_mode'],'side');self.assertTrue(r['fallback_used'])
        v2.grasp_and_place.assert_called_once();v2.add_distractors.assert_called_once();v2.monitored_push.assert_not_called()
    def test_top_only_failure_is_retained(self):
        v2=self.make_v2();r=self.trial(v2,'multi_top')
        self.assertFalse(r['success']);v2.grasp_and_place.assert_not_called();self.assertEqual(v2.plan_approach.call_count,1)
    def test_execution_failure_does_not_trigger_retry(self):
        v2=self.make_v2(execution_error=True);r=self.trial(v2,'single_auto')
        self.assertFalse(r['success']);self.assertEqual(r['error'],'mocked execution failure');v2.grasp_and_place.assert_called_once()
    def test_push_redetect_then_select_side(self):
        v2=self.make_v2(blocked=True);r=self.trial(v2,'adaptive_blocked','box')
        self.assertTrue(r['success']);self.assertEqual(r['decision_trace'],'push -> grasp');self.assertTrue(r['redetected'])
        self.assertEqual(v2.observe.call_count,2);v2.base.scene.assert_called_once();v2.monitored_push.assert_called_once()
        self.assertEqual([a['phase'] for a in json.loads(r['planning_attempts'])],['initial','post_push','post_push'])
    def test_blocked_direct_only_never_pushes(self):
        v2=self.make_v2(blocked=True);r=self.trial(v2,'blocked_direct_only','box')
        self.assertFalse(r['success']);v2.monitored_push.assert_not_called();v2.grasp_and_place.assert_not_called()
    def test_post_push_guard_prevents_grasp(self):
        v2=self.make_v2(blocked=True,post_guard=True);r=self.trial(v2,'adaptive_blocked','box')
        self.assertFalse(r['success']);v2.plan_approach.assert_not_called();v2.grasp_and_place.assert_not_called()

if __name__=='__main__':unittest.main(verbosity=2)
