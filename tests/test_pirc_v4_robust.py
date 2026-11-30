import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import pirc_v4_robust as r
import pirc_v2_method as m
import pirc_v3_baselines as b

ARGS=dict(release_penalty=0.,preservation_penalty=3.,coverage_bonus=0.)

class TestR51Robust(unittest.TestCase):
    def test_same_marginal_distinct_harm(self):
        for p, expected in [({"00":.05,"01":.25,"10":.05,"11":.65},"revise"),
                            ({"00":0.,"01":.30,"10":.10,"11":.60},"accept")]:
            a=r.matched_actions(p,changed=True,original_valid=True,revised_valid=True,**ARGS)
            self.assertEqual(a["joint_policy"],expected)
            self.assertEqual(a["robust_marginal_policy"],"accept")

    def test_grid_worst_case(self):
        n=20; count=0
        for a in range(n+1):
            for c in range(n-a+1):
                for h in range(n-a-c+1):
                    d=n-a-c-h; u=(h+d)/n; v=(c+d)/n
                    for l,mu,nu in [(0,0,0),(0,3,0),(1,3,0),(2,6,1),(5,10,0)]:
                        args=dict(release_penalty=l,preservation_penalty=mu,coverage_bonus=nu)
                        _, scores, worst=r.robust_marginal_action(u,v,changed=True,**args)
                        self.assertAlmostEqual(worst,min(u,1-v))
                        _, js=m.choose_action(dict(zip(m.STATES,(a/n,c/n,h/n,d/n))),**args)
                        self.assertLessEqual(scores["revise"],js["revise"]+1e-12)
                        # Worst score is attained at the upper Frechet endpoint.
                        _, end=m.choose_action(b.feasible_joint(u,v,worst),**args)
                        self.assertAlmostEqual(scores["revise"],end["revise"],places=12)
                        count+=1
        self.assertEqual(count,8855)

    def test_unchanged_and_ties(self):
        a,s,h=r.robust_marginal_action(.5,.5,changed=False,**ARGS)
        self.assertEqual((a,h),("accept",0.))
        self.assertEqual(s["accept"],s["revise"])
        self.assertEqual(r.robust_marginal_action(0.,0.,changed=False,**ARGS)[0],"abstain")
        with self.assertRaisesRegex(ValueError,"UNCHANGED_MARGINALS"):
            r.robust_marginal_action(.5,.6,changed=False,**ARGS)
        with self.assertRaisesRegex(ValueError,"UNCHANGED_TRANSITION"):
            r.matched_actions({"00":0.,"01":1.,"10":0.,"11":0.},changed=False,
                              original_valid=True,revised_valid=True,**ARGS)

    def test_invalid_guard(self):
        p={"00":0.,"01":1.,"10":0.,"11":0.}
        a=r.matched_actions(p,changed=True,original_valid=True,revised_valid=False,**ARGS)
        self.assertEqual(set(a.values()),{"abstain"})
        with self.assertRaises(ValueError):
            r.robust_marginal_action(float("nan"),.5,changed=True,**ARGS)
        with self.assertRaises(ValueError):
            r.robust_marginal_action(.5,.5,changed=True,**{**ARGS,"preservation_penalty":-1.})

    def test_calibration_preservation_and_fail_closed(self):
        ids=["synthetic-"+str(i) for i in range(500)]
        y=[True]*400+[False]*100
        z=[True]*500
        changed=[False]*400+[True]*100
        policies={"good":["accept"]*400+["revise"]*100,"drop":["abstain"]*500}
        q=r.synthetic_calibration(ids,y,z,changed,policies)
        self.assertEqual(q["selected"],"good")
        good=q["policies"]["good"]; drop=q["policies"]["drop"]
        self.assertEqual(good["original_correct_preserved"],400)
        self.assertEqual(drop["preservation_rate"],0.)
        self.assertEqual(drop["correct_abstention_rate"],1.)
        self.assertIsNone(drop["selective_risk"])
        self.assertFalse(q["execution_authorized"])
        self.assertFalse(q["clinical_safety_certified"])
        self.assertEqual(r.synthetic_calibration(ids,y,z,changed,{"drop":policies["drop"]})["status"],
                         "NO_CERTIFIED_POLICY")

    def test_calibration_rejects_bad_inputs(self):
        for ids in (["real-1"],["synthetic-1","synthetic-1"]):
            with self.assertRaisesRegex(ValueError,"SYNTHETIC_UNIQUE_IDS"):
                r.synthetic_calibration(ids,[True],[True],[False],{"a":["accept"]})
        with self.assertRaisesRegex(ValueError,"UNCHANGED_LABELS"):
            r.synthetic_calibration(["synthetic-1"],[True],[False],[False],{"a":["revise"]})
        q=r.synthetic_calibration(["synthetic-1"],[False],[True],[True],{"a":["revise"]})
        self.assertIsNone(q["policies"]["a"]["preservation_rate"])
        self.assertEqual(q["status"],"NO_CERTIFIED_POLICY")

if __name__=="__main__": unittest.main()
