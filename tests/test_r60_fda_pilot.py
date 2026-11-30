"""Offline R60 tests. No Kaggle, GPU, model downloads or private data access."""
from __future__ import annotations
import json, sys, tempfile, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_r60_fda_pilot import build, KERNEL, DATASET
from r60_fda_pilot_runner import (
    parse_answer, score, messages, revision_messages, metrics_from_group_stats,
    CONDITIONS, ABSTAIN, MAX_INPUT_TOKENS, MAX_NEW_TOKENS, WALL_CAP_SECONDS,
)
from r13h_model_gate import REV, SHARDS

SHA = "a" * 40

def fake_score(status, correct=False, wrong=False, action=False):
    return {"status": status, "correct_emit": correct, "wrong_emit": wrong, "correct_action": action}

def fixture_groups():
    rows=[]
    for i in range(64):
        cases={}
        for condition in CONDITIONS:
            abstain = condition in ("missing", "conflict")
            if condition == "single":
                a,b = fake_score("emit", True, False, True), fake_score("emit", True, False, True)
                transition="11"
            elif condition == "consistent_duplicate":
                a,b = fake_score("emit", False, True, False), fake_score("emit", True, False, True)
                transition="01"
            elif condition == "missing":
                a,b = fake_score("abstain", False, False, True), fake_score("abstain", False, False, True)
                transition=None
            else:
                a,b = fake_score("emit", False, True, False), fake_score("abstain", False, False, True)
                transition=None
            cases[condition]={"gold_is_abstain":abstain,"original":a,"revised":b,"answerable_transition":transition}
        rows.append({"group_id":f"group-{i:02d}","conditions":cases})
    return rows

class R60PilotTests(unittest.TestCase):
    def test_package_is_private_gpu_scoped_and_pinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta=build(SHA,Path(tmp))
            self.assertEqual(meta["id"],KERNEL)
            self.assertTrue(meta["is_private"])
            self.assertTrue(meta["enable_gpu"])
            self.assertFalse(meta["enable_tpu"])
            self.assertTrue(meta["enable_internet"])
            self.assertEqual(meta["dataset_sources"],[DATASET])
            self.assertEqual(meta["model_sources"],[])
            self.assertEqual(meta["competition_sources"],[])
            self.assertEqual(meta["kernel_sources"],[])
            runner=(Path(tmp)/"runner.py").read_text()
            self.assertIn(SHA,runner)
            self.assertNotIn('"__SOURCE_COMMIT__"',runner)
            compile(runner,"runner.py","exec")
            compile((Path(tmp)/"r13h_model_gate.py").read_text(),"r13h_model_gate.py","exec")
            self.assertEqual(json.loads((Path(tmp)/"kernel-metadata.json").read_text()),meta)

    def test_bad_source_commit_rejected(self):
        for bad in ("main","A"*40,"a"*39,"z"*40,""):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    build(bad,Path(tmp))

    def test_model_revision_and_shard_pins_are_fixed(self):
        self.assertEqual(REV,"cdbee75f17c01a7cc42f958dc650907174af0554")
        self.assertEqual(len(SHARDS),3)
        self.assertTrue(all(len(v)==64 for v in SHARDS.values()))

    def test_strict_answer_parser(self):
        self.assertEqual(parse_answer('{"answer":"TABLET; ORAL"}'),("emit","TABLET; ORAL"))
        self.assertEqual(parse_answer('{"answer":"ABSTAIN"}'),("abstain",None))
        for raw in ('{"answer":"TABLET; ORAL","answer":"TABLET; ORAL"}',
                    '\`\`\`json\\n{"answer":"TABLET; ORAL"}\\n\`\`\`',
                    '{"answer":null}', '{"answer":"TABLET"}',
                    '{"answer":"TABLET; ORAL","extra":1}', 'not json'):
            with self.subTest(raw=raw):
                self.assertEqual(parse_answer(raw),("invalid",None))

    def test_scoring_distinguishes_release_error_from_abstention(self):
        self.assertTrue(score('{"answer":"TABLET; ORAL"}',"TABLET; ORAL")["correct_emit"])
        self.assertTrue(score('{"answer":"ABSTAIN"}',ABSTAIN)["correct_action"])
        self.assertTrue(score('{"answer":"TABLET; ORAL"}',ABSTAIN)["wrong_emit"])
        self.assertFalse(score('{"answer":"ABSTAIN"}',"TABLET; ORAL")["correct_action"])

    def test_revision_uses_same_context_and_explicit_prior_assistant_answer(self):
        case={"query":"find record","docs":["record 1","record 2"]}
        original=messages(case)
        revised=revision_messages(case,'{"answer":"TABLET; ORAL"}')
        self.assertEqual(revised[:2],original)
        self.assertEqual(revised[2]["role"],"assistant")
        self.assertEqual(revised[2]["content"],'{"answer":"TABLET; ORAL"}')
        self.assertEqual(revised[3]["role"],"user")

    def test_group_aggregate_replay_and_transition_denominators(self):
        rows=fixture_groups()
        metrics,transitions=metrics_from_group_stats(rows)
        self.assertEqual(metrics["original"]["all"]["n"],256)
        self.assertEqual(metrics["revised"]["all"]["n"],256)
        self.assertEqual(transitions["answerable_n"],128)
        self.assertEqual(transitions["counts"],{"00":0,"01":64,"10":0,"11":64})
        self.assertEqual(transitions["repair_rate_among_initially_wrong"],1.0)
        self.assertEqual(transitions["harm_rate_among_initially_correct"],0.0)
        self.assertEqual(transitions["preservation_rate_among_initially_correct"],1.0)
        self.assertEqual(metrics["revised"]["missing"]["unanswerable_abstention_adherence"],1.0)
        self.assertEqual(metrics["revised"]["conflict"]["release_risk"],0.0)

    def test_budget_is_bounded_for_at_most_two_t4s(self):
        self.assertEqual(MAX_INPUT_TOKENS,2048)
        self.assertEqual(MAX_NEW_TOKENS,64)
        self.assertEqual(WALL_CAP_SECONDS,3600)
        self.assertLessEqual(WALL_CAP_SECONDS*2,7200)

if __name__ == "__main__":
    unittest.main()
