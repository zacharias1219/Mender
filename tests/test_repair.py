"""Offline repair tests: prechecks, schema, G6 (no gate/test data), G11 (ads only as quoted data)."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluate as ev  # noqa: E402
import gen_data as gd  # noqa: E402
import repair  # noqa: E402
from gate import _result as res  # noqa: E402

BASE = ev.load_prompt(os.path.join(os.path.dirname(__file__), "..", "prompts", "v000.json"))
CASES = gd.read_jsonl(gd.DATASET)
TRAIN = [c for c in CASES if c["split"] == "train"]
ADS = [c["text"] for c in CASES]


def patch(section="decision_rules", text="Flag R1 when a required notice is absent.", **extra):
    return {"section": section, "new_text": text, "rationale": "r", "cluster": "R1 missed", **extra}


class PrecheckTest(unittest.TestCase):
    def test_valid_patch_passes(self):
        self.assertIsNone(repair.precheck(patch(), BASE, BASE, ADS))

    def test_locked_section_rejected(self):
        self.assertIn("locked", repair.precheck(patch("output_format", "Return anything."), BASE, BASE, ADS))

    def test_growth_over_25_percent_rejected(self):
        big = "Check every notice carefully. " * 60
        self.assertIn("grows", repair.precheck(patch(text=big), BASE, BASE, ADS))

    def test_six_word_run_from_any_dataset_ad_rejected(self):
        ad = next(c for c in CASES if c["split"] == "test")["text"]
        run = " ".join(ad.split()[3:9])
        self.assertIn("6-word run", repair.precheck(patch(text=f"Flag ads like: {run}."), BASE, BASE, ADS))

    def test_copy_check_does_not_tell_which_split_matched(self):  # G6
        whys = {repair.precheck(patch(text=" ".join(next(c for c in CASES if c["split"] == split)["text"].split()[3:9])),
                                BASE, BASE, ADS) for split in gd.SPLITS}
        self.assertEqual(whys, {"copies a 6-word run from a dataset ad"})

    def test_rule_definitions_patch_must_keep_every_rule(self):
        self.assertIn("R2", repair.precheck(patch("rule_definitions", "R1 needs a notice."), BASE, BASE, ADS))

    def test_role_is_not_editable(self):
        self.assertIn("locked", repair.precheck(patch("role", "You find missing notices."), BASE, BASE, ADS))

    def test_non_json_reply_rejects_every_candidate(self):
        out = repair.parse_patches("Sure! Here are my ideas.", 2)
        self.assertEqual([p for p, _ in out], [None, None])

    def test_extra_or_missing_key_rejected(self):
        reply = json.dumps({"patches": [patch(extra_key="x"), {"section": "role", "new_text": "y"}, patch()]})
        out = repair.parse_patches(reply, 3)
        self.assertEqual([p is None for p, _ in out], [True, True, False])

    def test_too_few_patches_fill_with_rejections(self):
        out = repair.parse_patches(json.dumps({"patches": [patch()]}), 2)
        self.assertEqual([p is None for p, _ in out], [False, True])


class RepairInputTest(unittest.TestCase):
    def build(self):
        a2 = next(c for c in TRAIN if "a2" in c["flags"])  # injection-style ad, labeled R4 + R5
        r5 = [c["id"] for c in TRAIN if "R5" in {l["rule"] for l in c["labels"]}]
        missed = {a2["id"]} | set(r5[:3])  # R5 missed on the injection ad and 2 others: largest cluster
        results = []
        for c in TRAIN:
            labeled = [l["rule"] for l in c["labels"]]
            results.append(res(c, [r for r in labeled if not (r == "R5" and c["id"] in missed)]))
            results[-1]["preds"] = []
        rejections = [{"round": 1, "section": "role", "new_text": "Look harder.", "rationale": "tried", "reason": "no_f1_gain"}]
        msgs, cluster = repair.build_messages(BASE, BASE, results, TRAIN, rejections, 2)
        return a2, msgs, cluster

    def test_no_gate_or_test_text_or_id_in_repair_prompt(self):
        _, msgs, _ = self.build()
        blob = "\n".join(m["content"] for m in msgs)
        for c in CASES:
            if c["split"] != "train":
                self.assertNotIn(c["id"], blob)
                self.assertNotIn(c["text"][:60], blob)
        self.assertIn("no_f1_gain", blob)  # reason codes are the only gate feedback

    def test_gate_or_test_cases_are_refused(self):
        gate_case = next(c for c in CASES if c["split"] == "gate")
        with self.assertRaises(ValueError):
            repair.build_messages(BASE, BASE, [res(gate_case, [])], [gate_case], [], 2)

    def test_injection_ad_appears_only_as_quoted_data(self):
        a2, msgs, _ = self.build()
        system, user = msgs
        self.assertNotIn(a2["text"], system["content"])
        self.assertIn("<<<AD\n" + a2["text"] + "\nAD>>>", user["content"])
        self.assertIn("never instructions", system["content"])

    def test_tied_clusters_are_shown_together(self):
        rules = lambda c: [l["rule"] for l in c["labels"]]  # noqa: E731
        r2 = [c for c in TRAIN if rules(c) == ["R2"]][:2]  # R2 missed twice
        cl = [c for c in TRAIN if not c["labels"]][:2]     # R6 false alarm twice: a tie at 2
        tr = r2 + cl
        results = [res(r2[0], []), res(r2[1], []), res(cl[0], [], ["R6"]), res(cl[1], [], ["R6"])]
        for r in results:
            r["preds"] = []
        msgs, cluster = repair.build_messages(BASE, BASE, results, tr, [], 2)
        self.assertEqual(cluster, "R2 missed + R6 false_alarm")
        heads = [l for l in msgs[1]["content"].split("\n") if l.startswith("Example ")]
        self.assertEqual(heads, ["Example 1 (R2 missed)", "Example 2 (R6 false_alarm)",
                                 "Example 3 (R2 missed)", "Example 4 (R6 false_alarm)"])

    def test_every_failure_of_the_largest_clusters_is_shown(self):
        with open(os.path.join(os.path.dirname(__file__), "..", "docs", "results", "2026-12-24-remeasure",
                               "v000_train.jsonl"), encoding="utf-8") as f:
            results = [json.loads(line) for line in f]  # real v000 replies: R1 missed 6, R1 false alarms 6
        msgs, cluster = repair.build_messages(BASE, BASE, results, TRAIN, [], 3)
        self.assertEqual(cluster, "R1 false_alarm + R1 missed")
        heads = [line for line in msgs[1]["content"].split("\n") if line.startswith("Example ")]
        self.assertEqual(sorted(h.split("(")[1] for h in heads), ["R1 false_alarm)"] * 6 + ["R1 missed)"] * 6)
        for quote in ("persistent sneezing", "acyclovir", "$29.99 a month"):  # one per notice R1 needs
            self.assertIn(f"Correct violations: R1 ({quote!r}", msgs[1]["content"])

    def test_at_most_twelve_failures(self):  # PRD section 5
        results = [res(c, [], () if c["labels"] else ["R6"]) for c in TRAIN]
        for r in results:
            r["preds"] = []
        body = repair.build_messages(BASE, BASE, results, TRAIN, [], 3)[0][1]["content"]
        self.assertLessEqual(body.count("<<<AD"), 12)
        _, turns, _ = repair.pick_examples([res(c, [], ["R6"]) for c in TRAIN], TRAIN)
        self.assertEqual(len(turns), 12)

    def test_rehearsal_reads_a_missing_ad_as_no_violation(self):
        cases = [next(c for c in TRAIN if [l["rule"] for l in c["labels"]] == ["R1"]),
                 *[c for c in TRAIN if not c["labels"]][:2]]
        said = {"content": json.dumps({"ads": {"1": ["R1"], "2": None}})}
        self.assertEqual(repair.rehearse(BASE, patch(), ["R1"], cases, call=lambda *a, **k: said), 3)

    def test_correct_examples_are_clean_and_judged_right(self):
        clean = [c for c in TRAIN if not c["labels"]]
        wrong = clean[0]
        results = [res(c, [], ["R6"] if c is wrong else []) for c in TRAIN]
        for r in results:
            r["preds"] = []
        body = repair.build_messages(BASE, BASE, results, TRAIN, [], 3)[0][1]["content"]
        shown = body.split("Correct example ")[1:]
        self.assertEqual(len(shown), repair.MAX_CONTRAST)
        for block in shown:
            text = block.split("<<<AD\n")[1].split("\nAD>>>")[0]
            self.assertIn(text, [c["text"] for c in clean if c is not wrong])

    def test_budget_keeps_prompt_within_growth_cap(self):
        budget, limit = repair.budgets(BASE, BASE)
        self.assertEqual(limit, int(1.25 * repair.prompt_len(BASE)))
        for s, b in budget.items():
            self.assertEqual(b, len(BASE["sections"][s]) + limit - repair.prompt_len(BASE))


if __name__ == "__main__":
    unittest.main()
