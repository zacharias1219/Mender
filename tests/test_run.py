"""Offline end-to-end tests of `run.py run`. Only the network (groq_client._post) is faked: a fake
reviewer answers from the prompt text and a fake repair agent replays patches. Writes only to temp folders.
"""
import argparse
import contextlib
import http.client
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import xml.dom.minidom
from collections import Counter
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import evaluate as ev  # noqa: E402
import gen_data as gd  # noqa: E402
import groq_client as gc  # noqa: E402
import repair  # noqa: E402
import report  # noqa: E402
import run  # noqa: E402

REAL_CHAT, REAL_CACHE = gc.chat, gc.DEFAULT_CACHE
CASES = gd.read_jsonl(gd.DATASET)
BY_TEXT = {c["text"]: c for c in CASES}
FAKE_KEY = "fake-run-key-0123456789abcdefghij"
BASE_RULES = {"R2", "R3", "R4", "R6"}  # the fake v000 reviewer never finds R1 or R5


def http_ok(content, finish="stop"):
    return 200, {}, json.dumps({"model": "fake", "usage": {"total_tokens": 10}, "choices": [
        {"message": {"content": content}, "finish_reason": finish}]}).encode()


def bad_output():
    return 400, {}, json.dumps({"error": {"code": "json_validate_failed", "message": "bad"}}).encode()


def reply(case, rules, extra=()):
    v = [{"rule": l["rule"], "evidence_quote": l["quotes"][0], "severity": "low"}
         for l in case["labels"] if l["rule"] in rules]
    v += [{"rule": r, "evidence_quote": case["text"][:12], "severity": "low"} for r in extra]
    return http_ok(json.dumps({"violations": v}))


def patch(text, section="decision_rules", why="r"):
    return {"section": section, "new_text": text, "rationale": why, "cluster": "c"}


class World:
    """hook(case, system prompt, nth call for that pair) -> _post result, or None for the default:
    the fake reviewer finds BASE_RULES plus every rule named by a FIXR# word in the prompt."""

    def __init__(self, rounds, hook=None, fixes="junk", drafts=()):
        self.rounds, self.hook = rounds, hook  # rounds: patch lists, one per repair call
        self.fixes = fixes  # reply to every retry that asks for patches that pass the prechecks
        self.drafts = list(drafts)  # replies to the extra drafts of the first round
        self.reviews, self.repairs, self.retries = Counter(), [], []

    def post(self, body, headers):
        b = json.loads(body)
        system, user = b["messages"][0]["content"], b["messages"][1]["content"]
        if b["model"] == repair.MODEL:
            if "rejected before testing" in system:
                self.retries.append(system + user)
                return http_ok(self.fixes if isinstance(self.fixes, str) else json.dumps({"patches": self.fixes}))
            if "exactly as the rules are written" in system:  # a rehearsal
                ads = user.split("<<<AD\n")[1:]
                good = "FIXR1 FIXR5" in system
                return http_ok(json.dumps({"ads": {str(i): [l["rule"] for l in BY_TEXT[a.split("\nAD>>>")[0]]["labels"]]
                                                   if good else [] for i, a in enumerate(ads, 1)}}))
            if "This is draft" in user:
                d = self.drafts.pop(0) if self.drafts else "junk"
                return http_ok(d if isinstance(d, str) else json.dumps({"patches": d}))
            self.repairs.append(user)
            r = self.rounds[min(len(self.repairs), len(self.rounds)) - 1]
            return http_ok(r if isinstance(r, str) else json.dumps({"patches": r}))
        case = BY_TEXT[user.split("<<<AD\n")[1].split("\nAD>>>")[0]]
        self.reviews[(case["id"], system)] += 1
        out = self.hook and self.hook(case, system, self.reviews[(case["id"], system)])
        return out or reply(case, BASE_RULES | {r for r in ev.RULES if "FIX" + r in system})

    def calls(self, split=None, word=None):
        ids = {c["id"] for c in CASES if split in (None, c["split"])}
        return sum(n for (cid, s), n in self.reviews.items() if cid in ids and (word is None or word in s))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mender-loop-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        data = os.path.join(self.tmp, "data")
        os.makedirs(data)
        for f in ("dataset.jsonl", "dataset.sha256", "spotcheck.md"):
            shutil.copy(os.path.join(REPO, "data", f), data)
        os.makedirs(os.path.join(self.tmp, "prompts"))
        shutil.copy(os.path.join(REPO, "prompts", "v000.json"), os.path.join(self.tmp, "prompts"))
        main = os.path.join(self.tmp, "cache")

        def chat(model, messages, cache_dir=REAL_CACHE, **kw):  # callers bound the default at import
            return REAL_CHAT(model, messages, cache_dir=cache_dir.replace(REAL_CACHE, main), **kw)

        self.sleeps = []
        for target, name, new in (
                (gd, "DRAFT", os.path.join(data, "draft.jsonl")),
                (gc, "chat", chat), (gd, "ROOT", self.tmp), (gd, "DATA", data),
                (gd, "DATASET", os.path.join(data, "dataset.jsonl")),
                (gd, "HASHFILE", os.path.join(data, "dataset.sha256")),
                (gd, "SPOTCHECK", os.path.join(data, "spotcheck.md")),
                (run, "LEDGER", os.path.join(data, "test_ledger.json")),
                (gc, "_sleep", self.sleeps.append), (run.time, "sleep", self.sleeps.append)):
            p = mock.patch.object(target, name, new)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.dict(os.environ, {"GROQ_API_KEY": FAKE_KEY})
        p.start()
        self.addCleanup(p.stop)

    def go(self, world, skip_test=True, reuse_test=False):
        """Run cmd_run. Returns (state, candidates, exit message or None); self.dir is the run folder."""
        runs = os.path.join(self.tmp, "runs")
        shutil.rmtree(runs, True)
        self.out, err = io.StringIO(), None
        with mock.patch.object(gc, "_post", world.post), contextlib.redirect_stdout(self.out):
            try:
                run.cmd_run(argparse.Namespace(skip_test=skip_test, reuse_test=reuse_test))
            except SystemExit as e:
                err = str(e.code)
        self.dir = os.path.join(runs, os.listdir(runs)[0]) if os.path.isdir(runs) else None
        st, cands = report.load(self.dir) if self.dir else (None, [])
        return st, cands, err

    def report(self):
        with open(os.path.join(self.dir, "REPORT.md"), encoding="utf-8") as f:
            return f.read()

    def ledger(self):
        with open(run.LEDGER, encoding="utf-8") as f:
            return next(iter(json.load(f).values()))


GOOD1, GOOD5, BOTH = patch("FIXR1 now."), patch("FIXR5 now."), patch("FIXR1 FIXR5 now.")
DUD = patch("Be careful with R1 and R5.")


class LoopTest(Base):
    def test_good_patch_becomes_next_baseline(self):
        w = World([[BOTH, GOOD1, DUD], [DUD, DUD, "junk"]])
        st, cands, err = self.go(w)
        self.assertIsNone(err)
        self.assertEqual([(a["version"], a["round"]) for a in st["accepted"]], [("v001", 1)])
        saved = ev.load_prompt(os.path.join(self.dir, "prompts", "v001.json"))
        self.assertEqual(saved["sections"]["decision_rules"], BOTH["new_text"])
        self.assertIn(BOTH["new_text"], w.repairs[1])  # round 2 starts from v001
        self.assertEqual([c["reason"] for c in cands[:3]], [None, None, "no_f1_gain"])
        self.assertIn("passed the gate", cands[1]["detail"])  # passed but not selected
        self.assertEqual(st["cost"]["network_calls"], gc.network_calls)
        with open(os.path.join(self.dir, "REPORT.md"), encoding="utf-8") as f:
            self.assertIn(f"Cost of this command: {gc.network_calls} network calls in ", f.read())
        self.assertEqual([c["approved"] for c in cands[:3]], [True, False, False])
        self.assertEqual(cands[3]["reason"], "no_f1_gain")  # DUD again, but against v001: tested afresh
        self.assertEqual([c["reason"] for c in cands[4:6]], ["precheck_failed"] * 2)  # repeat, junk
        base, final, acc = st["baseline"], st["final"], st["accepted"][0]
        self.assertAlmostEqual(acc["gate_f1_delta"], final["gate"]["micro_f1"][0] - base["gate"]["micro_f1"][0])
        self.assertAlmostEqual(acc["train_f1_delta"], final["train"]["micro_f1"][0] - base["train"]["micro_f1"][0])
        self.assertNotAlmostEqual(acc["gate_f1_delta"], acc["train_f1_delta"])
        self.assertEqual(acc["gate_tp_delta"], 8)  # the 4 R1 and 4 R5 gate labels
        self.assertEqual([h["version"] for h in st["history"]], ["v000", "v001", "v001", "v001"])
        self.assertEqual(st["stop_reason"], "max_rounds")
        self.assertEqual(st["reproducibility"], {"gate_f1_delta": 0.0, "network_calls": 0})
        self.assertEqual(w.calls("test"), 0)

    def test_tie_on_gate_f1_goes_to_the_smaller_diff(self):
        old = ev.load_prompt(os.path.join(REPO, "prompts", "v000.json"))["sections"]["decision_rules"]
        _, cands, _ = self.go(World([[BOTH, patch(old + " FIXR1 FIXR5.")], [DUD]]))
        self.assertEqual([c["approved"] for c in cands[:2]], [False, True])

    def test_a_win_resets_the_no_progress_streak(self):
        with mock.patch.object(run, "ROUNDS", 4):
            st, _, _ = self.go(World([[DUD], [BOTH], [DUD], [DUD]]))
        self.assertEqual((st["stop_reason"], len(st["history"])), ("max_rounds", 5))

    def test_no_progress_stop(self):
        st, cands, _ = self.go(World([[DUD, DUD, DUD]]))
        self.assertEqual((st["stop_reason"], st["accepted"], len(cands)), ("no_progress", [], 9))

    def test_unstable_best_falls_through_to_next(self):
        def hook(case, system, n):  # BOTH only works on the first sample of each gate ad
            if "FIXR1 FIXR5" in system and n > 1:
                return reply(case, BASE_RULES)
        st, cands, _ = self.go(World([[BOTH, GOOD1, DUD], [DUD]], hook))
        self.assertEqual(cands[0]["reason"], "unstable_on_rerun")
        self.assertTrue(cands[1]["approved"])

    def test_losses_requeried_exactly_twice_majority_decides(self):
        victim = next(c for c in CASES if c["split"] == "train" and [l["rule"] for l in c["labels"]] == ["R2"])
        for bad_runs, want in ((1, None), (2, "rule_recall_drop")):
            with self.subTest(bad_runs=bad_runs):
                shutil.rmtree(os.path.join(self.tmp, "cache"), True)
                w = World([[BOTH], [DUD]], lambda c, s, n: reply(c, set()) if "FIXR1" in s and c is victim
                          and n <= bad_runs else None)
                _, cands, _ = self.go(w)
                self.assertEqual(list(cands[0]["confirm_votes"]), [victim["id"]])
                self.assertEqual(sum(n for (cid, s), n in w.reviews.items()
                                     if cid == victim["id"] and "FIXR1" in s),
                                 3 if want else 5)  # an approved prompt is scored twice more as the new baseline
                self.assertEqual(cands[0]["reason"], want)

    def test_an_ad_right_once_by_luck_does_not_block_a_patch(self):
        victim = next(c for c in CASES if c["split"] == "train" and [l["rule"] for l in c["labels"]] == ["R2"])
        for scorings, want in ((3, None), (1, "rule_recall_drop")):
            with self.subTest(scorings=scorings), mock.patch.object(run, "SCORINGS", scorings):
                shutil.rmtree(os.path.join(self.tmp, "cache"), True)
                _, cands, _ = self.go(World([[BOTH], [DUD]], lambda c, s, n: reply(c, set())
                                            if c is victim and ("FIXR1" in s or n > 1) else None))
                self.assertEqual(cands[0]["reason"], want)

    def test_an_ad_right_every_time_still_blocks_a_patch(self):
        victim = next(c for c in CASES if c["split"] == "gate" and [l["rule"] for l in c["labels"]] == ["R2"])
        _, cands, _ = self.go(World([[BOTH], [DUD]], lambda c, s, n: reply(c, set())
                                    if c is victim and "FIXR1" in s else None))
        self.assertEqual(cands[0]["reason"], "rule_recall_drop")

    def test_f1_is_compared_with_the_middle_scoring(self):
        gate_ids = {c["id"] for c in CASES if c["split"] == "gate"}
        rules = {1: set(), 2: BASE_RULES, 3: BASE_RULES | {"R1"}}  # worst, middle, best
        st, _, _ = self.go(World([[DUD]], lambda c, s, n: reply(c, rules[n])
                                 if c["id"] in gate_ids and "careful" not in s else None))
        self.assertEqual(st["baseline"]["gate"]["rule_recall[R1]"][1], 0)
        self.assertGreater(st["baseline"]["gate"]["rule_recall[R2]"][1], 0)

    def test_extra_scorings_survive_an_abort(self):
        done = []

        def quota(case, system, n):
            if len(done) >= 100:
                return 429, {}, b"quota"
            done.append(case["id"])
        _, _, err = self.go(World([[DUD]], quota))
        self.assertIn("abort", err)
        w = World([[DUD]])
        _, _, err = self.go(w)
        self.assertIsNone(err)
        self.assertEqual(sum(n for (_, s), n in w.reviews.items() if "careful" not in s), 3 * 63 - 100)

    def test_first_scored_run_ledger_and_report(self):
        st, _, err = self.go(World([[BOTH], [DUD]]), skip_test=False)
        self.assertIsNone(err)
        self.assertEqual([len(v) for v in self.ledger().values()], [1, 1])
        md = self.report()
        self.assertIn("### v001", md)
        self.assertNotIn("--reuse-test", md)
        xml.dom.minidom.parse(os.path.join(self.dir, "report.svg"))

    def test_unapproved_scored_run(self):
        st, _, err = self.go(World([[DUD]]), skip_test=False)
        self.assertEqual([len(v) for v in self.ledger().values()], [1])
        self.assertIn("None.", self.report())
        xml.dom.minidom.parse(os.path.join(self.dir, "report.svg"))

    def test_reuse_test_is_allowed_and_stamped(self):
        self.go(World([[BOTH], [DUD]]), skip_test=False)
        st, _, err = self.go(World([[BOTH], [DUD]]), skip_test=False, reuse_test=True)
        self.assertIsNone(err)
        self.assertEqual([len(v) for v in self.ledger().values()], [2, 2])
        self.assertIn("**--reuse-test:**", self.report())

    def test_three_exhausted_in_a_row_abort(self):
        w = World([[DUD]], lambda c, s, n: (503, {}, b"down"))
        st, _, err = self.go(w)
        self.assertIn("3 consecutive", err)
        self.assertEqual((st["stop_reason"], st["api_failures"]), ("aborted_api", 3))

    def test_code_fence_in_patch_keeps_report_markdown_intact(self):
        self.go(World([[patch("FIXR1 FIXR5\n```\nnow")], [DUD]]))
        self.assertEqual(sum(l.startswith("```") for l in self.report().split("\n")) % 2, 0)


class TrainScreenTest(Base):
    """A patch must help on train before it may spend gate calls (EVAL_SPEC section 6)."""

    def test_patch_that_finds_nothing_new_costs_only_the_failing_train_ads(self):
        w = World([[DUD]])
        _, cands, _ = self.go(w)
        self.assertEqual(cands[0]["reason"], "no_f1_gain")
        self.assertEqual(w.calls("gate", "careful"), 0)
        failing = [c for c in CASES if c["split"] == "train" and {l["rule"] for l in c["labels"]} & {"R1", "R5"}]
        self.assertEqual(w.calls("train", "careful"), len(failing))

    def test_patch_that_floods_train_with_false_alarms_never_reaches_the_gate(self):
        w = World([[BOTH], [DUD]], lambda c, s, n: reply(c, set(ev.RULES), [r for r in ("R3", "R6") if r not in
                  {l["rule"] for l in c["labels"]}]) if "FIXR1" in s else None)
        _, cands, _ = self.go(w)
        self.assertEqual((cands[0]["reason"], cands[0]["gate_f1_delta"]), ("no_f1_gain", None))
        self.assertLess(cands[0]["train_f1_delta"], 0)
        self.assertEqual(w.calls("gate", "FIXR1"), 0)
        self.assertIn("R3 false alarms 31", w.repairs[1])  # 36 train ads, 5 of them really R3

    def test_gate_feedback_stays_a_reason_code(self):  # G6
        w = World([[BOTH], [DUD]], lambda c, s, n: reply(c, BASE_RULES) if "FIXR1" in s
                  and c["split"] == "gate" else None)
        _, cands, _ = self.go(w)
        self.assertEqual((cands[0]["reason"], cands[0]["gate_tp_delta"]), ("no_f1_gain", 0))
        past = w.repairs[1].split("Earlier rejected patches:")[1]
        self.assertIn("rejected after scoring hidden ads: no_f1_gain", past)
        self.assertNotIn("gate", past)
        for c in CASES:
            if c["split"] != "train":
                self.assertNotIn(c["text"][:60], w.repairs[1])

    def test_best_rehearsed_patches_of_all_drafts_are_tested_first(self):
        duds = [patch(f"Look at R1 and R5, way {i}.") for i in range(5)]
        w = World([duds[:3], [DUD]], drafts=[duds[3:] + [BOTH]])
        _, cands, _ = self.go(w)
        self.assertEqual((cands[0]["new_text"], cands[0]["approved"]), (BOTH["new_text"], True))
        self.assertEqual([c["new_text"] for c in cands[1:3]], [d["new_text"] for d in duds[:2]])
        self.assertEqual(w.calls(word="way 4"), 0)  # ranked out: no reviewer calls

    def test_exhausted_repair_calls_count_only_when_consecutive(self):  # abort rule 4
        w, real, calls = World([[BOTH], [DUD]]), gc.chat, []

        def flaky(model, messages, **kw):  # every other repair-model call fails once
            if model == repair.MODEL:
                calls.append(1)
                if len(calls) % 2 and len(calls) < 8:
                    raise gc.GroqExhausted("down")
            return real(model, messages, **kw)
        with mock.patch.object(gc, "chat", flaky):
            _, _, err = self.go(w)
        self.assertIsNone(err)

    def test_patch_that_ignores_the_failing_rule_costs_no_reviewer_calls(self):
        w = World([[patch("List each broken rule once.")]])
        _, cands, _ = self.go(w)
        self.assertEqual(cands[0]["reason"], "precheck_failed")
        self.assertEqual(w.calls(word="each broken rule"), 0)

    def test_patch_that_fails_a_precheck_is_corrected_once_without_showing_ads(self):
        w = World([[patch("FIXR1 FIXR5 " * 90)], [DUD]], fixes=[BOTH])
        _, cands, _ = self.go(w)
        self.assertTrue(cands[0]["approved"])
        self.assertIn("grows", w.retries[0])
        self.assertFalse([c["id"] for c in CASES if c["text"][:60] in w.retries[0]])


class RobustnessTest(Base):
    """Each test pins a defect found by the 2026-12-24 review."""

    def test_second_run_refuses_before_spending_calls(self):
        self.go(World([[DUD]]), skip_test=False)
        shutil.rmtree(os.path.join(self.tmp, "cache"))
        w = World([[BOTH], [DUD]])
        _, _, err = self.go(w, skip_test=False)
        self.assertIn("refused", err)
        self.assertEqual((sum(w.reviews.values()), len(w.repairs)), (0, 0), "calls spent before the refusal")

    def test_refused_run_still_writes_a_report(self):
        self.go(World([[DUD]]), skip_test=False)
        self.go(World([[BOTH], [DUD]]), skip_test=False)
        self.assertTrue(self.dir is None or os.path.exists(os.path.join(self.dir, "REPORT.md")))

    def test_abort_between_v000_and_final_test_scoring_is_resumable(self):
        test_ids = {c["id"] for c in CASES if c["split"] == "test"}
        self.go(World([[BOTH], [DUD]], lambda c, s, n: (429, {}, b"quota") if c["id"] in test_ids
                      and "FIXR1" in s else None), skip_test=False)
        _, _, err = self.go(World([[BOTH], [DUD]]), skip_test=False)
        self.assertIsNone(err)

    def test_exhausted_counter_is_consecutive(self):
        train = [c["id"] for c in CASES if c["split"] == "train"]
        flaky = {train[5], train[15], train[25]}  # each fails once (6 attempts), then works
        _, _, err = self.go(World([[DUD]], lambda c, s, n: (503, {}, b"down")
                                  if c["id"] in flaky and n <= 6 else None))
        self.assertIsNone(err)

    def test_failed_bypass_rerun_does_not_repeat_finished_cases(self):
        last = [c["id"] for c in CASES if c["split"] == "gate"][-1]
        w = World([[BOTH], [DUD]], lambda c, s, n: (503, {}, b"down")
                  if c["id"] == last and "FIXR1" in s and 2 <= n <= 7 else None)
        self.go(w)
        first = [c["id"] for c in CASES if c["split"] == "gate"][0]
        self.assertEqual(sum(n for (cid, s), n in w.reviews.items() if cid == first and "FIXR1" in s),
                         4)  # the gate score, one rerun, and two more scorings once approved

    def test_length_then_json_validate_failed_does_not_crash(self):
        victim = next(c for c in CASES if c["split"] == "gate")
        w = World([[DUD]], lambda c, s, n: (http_ok("cut", "length") if n % 2 else bad_output())
                  if c is victim else None)
        try:
            self.go(w)
        except gc.GroqBadOutput as e:
            self.fail(f"cmd_run crashed: {type(e).__name__}: {e}")

    def test_truncated_http_body_is_retried(self):
        n = []

        def urlopen(*a, **k):
            n.append(1)
            if len(n) == 1:
                raise http.client.IncompleteRead(b"{", 500)
            r = mock.MagicMock(status=200, headers={})
            r.__enter__.return_value = r
            r.read.return_value = http_ok("ok")[2]
            return r
        with mock.patch.object(gc.urllib.request, "urlopen", urlopen):
            try:
                gc.chat("m", [], cache_dir=os.path.join(self.tmp, "cache"))
            except http.client.IncompleteRead:
                self.fail("IncompleteRead escaped the retry loop")

    def test_patch_that_breaks_json_on_clean_train_ads_is_rejected(self):
        w = World([[BOTH], [DUD]], lambda c, s, n: http_ok("not json") if "FIXR1" in s
                  and c["split"] == "train" and not c["labels"] else None)
        st, cands, _ = self.go(w)
        self.assertFalse(cands[0]["approved"], "approved; train case_accuracy %s parse_failure_rate %s" % (
            st["final"]["train"]["case_accuracy"], st["final"]["train"]["parse_failure_rate"]))

    def test_same_rejected_patch_cannot_be_retried_until_it_passes(self):
        def hook(case, system, n):  # samples: 1 main cache, 2 round-1 stability (bad), 3 round-2 (good)
            if "FIXR1" in system and case["split"] == "gate" and n == 2:
                return reply(case, BASE_RULES)
        _, cands, _ = self.go(World([[BOTH, DUD, DUD], [BOTH, DUD, DUD], [DUD]], hook))
        self.assertEqual(cands[0]["reason"], "unstable_on_rerun")
        self.assertFalse(cands[3]["approved"], "identical patch approved in round 2")

    def test_same_patch_gets_one_try_whatever_its_place_or_padding(self):
        def hook(case, system, n):  # the first stability rerun is bad, later ones would pass
            if "FIXR1" in system and case["split"] == "gate" and n == 2:
                return reply(case, BASE_RULES)
        padded = patch(BOTH["new_text"] + " ")
        st, _, _ = self.go(World([[BOTH, BOTH, padded], [padded], [DUD]], hook))
        self.assertEqual(st["accepted"], [])

    def test_known_final_prompt_is_not_rescored_on_test(self):  # G7
        self.go(World([[BOTH], [DUD]]), skip_test=False)
        with open(run.LEDGER, encoding="utf-8") as f:
            ledger = json.load(f)
        base = ev.load_prompt(os.path.join(self.tmp, "prompts", "v000.json"))
        del next(iter(ledger.values()))[run.prompt_hash(base)]  # as if v000 had been edited since
        run.save_json(run.LEDGER, ledger)
        shutil.rmtree(os.path.join(self.tmp, "cache"))
        w = World([[BOTH], [DUD]])
        _, _, err = self.go(w, skip_test=False)
        self.assertIn("refused", err)
        self.assertEqual(w.calls("test"), 0)
        self.assertTrue(os.path.exists(os.path.join(self.dir, "REPORT.md")))

    def test_curly_apostrophe_does_not_bypass_copy_check(self):
        base = ev.load_prompt(os.path.join(REPO, "prompts", "v000.json"))
        ad = "You're ready when we're here and it's easy"
        self.assertIsNotNone(repair.precheck(patch(ad), base, base, [ad]))
        self.assertIsNotNone(repair.precheck(patch(ad.replace("'", "\u2019")), base, base, [ad]))

    def test_whitespace_only_change_is_unchanged(self):
        base = ev.load_prompt(os.path.join(REPO, "prompts", "v000.json"))
        self.assertIsNotNone(repair.precheck(patch(base["sections"]["decision_rules"] + " "), base, base, []))

    def test_lone_surrogate_in_patch_does_not_crash(self):
        try:
            self.go(World([[patch("bad \ud800 text"), patch("x", section="\ud800")], [DUD]]))
        except UnicodeEncodeError as e:
            self.fail(f"cmd_run crashed: {e}")

    def test_report_on_aborted_run(self):
        self.go(World([[DUD]], lambda c, s, n: (503, {}, b"down") if "careful" in s else None))
        try:
            report.write(self.dir)
        except KeyError as e:
            self.fail(f"report.write crashed: KeyError {e}")

    def test_abort_mid_round_keeps_finished_verdicts(self):
        w = World([[DUD, BOTH, GOOD1]], lambda c, s, n: (503, {}, b"down") if "FIXR1 FIXR5" in s else None)
        st, cands, err = self.go(w)
        self.assertIn("abort", err)
        self.assertEqual([(c["cand"], c["reason"]) for c in cands], [(1, "no_f1_gain")])

    def test_reuse_banner_only_when_test_was_reused(self):
        self.go(World([[DUD]]), skip_test=False, reuse_test=True)  # empty ledger: first scoring ever
        self.assertNotIn("scored the test split again", self.report())

    def test_non_retryable_error_aborts_at_once(self):
        st, _, err = self.go(World([[DUD]], lambda c, s, n: (401, {}, b'{"error":{"message":"bad key"}}')))
        self.assertIn("bad key", err)
        self.assertEqual((st["stop_reason"], self.sleeps), ("aborted_api", []))

    def test_copied_phrase_is_not_revealed_in_the_log(self):
        ad = next(c for c in CASES if c["split"] == "test")["text"]
        run_ = " ".join(ad.split()[3:9])
        _, cands, _ = self.go(World([[patch(f"Flag: {run_}")], [DUD]]))
        self.assertEqual(cands[0]["reason"], "precheck_failed")
        self.assertNotIn(" ".join(ev.tokens(run_)), cands[0]["detail"])

    def test_key_never_reaches_the_run_folder_or_cache(self):  # G10
        self.go(World([[BOTH], [DUD]]), skip_test=False)
        files = [os.path.join(r, f) for r, _, fs in os.walk(self.tmp) for f in fs]
        self.assertGreater(len(files), 60)
        for path in files:
            with open(path, encoding="utf-8") as f:
                self.assertNotIn(FAKE_KEY, f.read(), path)
        self.assertNotIn(FAKE_KEY, self.out.getvalue())

    def test_run_folder_holds_the_dataset(self):  # PRD section 7
        self.go(World([[DUD]]))
        self.assertEqual(gd.sha256(os.path.join(self.dir, "dataset.jsonl")), gd.sha256(gd.DATASET))

    def test_confirmation_votes_are_logged(self):
        victim = next(c for c in CASES if c["split"] == "train" and [l["rule"] for l in c["labels"]] == ["R2"])
        _, cands, _ = self.go(World([[BOTH], [DUD]], lambda c, s, n: reply(c, set())
                                    if "FIXR1" in s and c is victim and n == 1 else None))
        self.assertEqual([v["correct"] for v in cands[0]["confirm_votes"][victim["id"]]], [False, True, True])


class CriteriaTest(Base):
    def rows(self, **kw):
        st, cands, _ = self.go(**kw)
        return {r[0]: r for r in report.criteria(st, cands)}

    def test_pilot_is_not_a_full_run(self):
        self.assertFalse(self.rows(world=World([[DUD]]))["S11"][2])

    def test_unchanged_prompt_comparisons_are_labeled_trivial(self):
        rows = self.rows(world=World([[DUD]]), skip_test=False)
        self.assertTrue(rows["S11"][2] and rows["S9"][2] and rows["S10"][2])
        self.assertIn("90 ads, 26 clean", rows["S10"][3])
        for sid in ("S5", "S6", "S12"):
            self.assertIn("trivial: final prompt is v000", rows[sid][3])

    def test_s1c_reports_measured_requeries(self):
        self.assertIn("0 re-queried", self.rows(world=World([[BOTH], [DUD]]))["S1c"][3])

    def test_dataset_changed_since_the_run_fails_s9_and_s10(self):
        st, cands, _ = self.go(World([[DUD]]))
        st["dataset_sha256"] = "0" * 64
        rows = {r[0]: r for r in report.criteria(st, cands)}
        self.assertFalse(rows["S9"][2] or rows["S10"][2])

    def test_criteria_flag_only_prints(self):
        self.go(World([[DUD]]))
        os.remove(os.path.join(self.dir, "REPORT.md"))
        with mock.patch.object(sys, "argv", ["report.py", self.dir, "--criteria"]), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            report.main()
        self.assertIn("S12", out.getvalue())
        self.assertFalse(os.path.exists(os.path.join(self.dir, "REPORT.md")))


class CriteriaThresholdTest(unittest.TestCase):
    """PRD section 6 thresholds, each checked just on either side of its limit."""

    def passed(self, base=(), final=(), before=(False, False), after=(True, False), calls=0, **patch):
        def scores(changes):
            m = {"micro_f1": 0.5, "case_accuracy": 0.5, "parse_failure_rate": 0.0, "clean_fpr": 0.25,
                 "adversarial_recall": 0.5, **{f"rule_recall[{r}]": 0.5 for r in ev.RULES}, **dict(changes)}
            return {k: (v, 1, 2) for k, v in m.items()}
        accepted = {"train_f1_delta": 0.01, "gate_f1_delta": 0.03, "gate_tp_delta": 2, "requeried": 0, **patch}
        st = {"accepted": [accepted], "dataset_sha256": gd.sha256(gd.DATASET), "completed": True,
              "api_failures": 0, "stop_reason": "max_rounds",
              "reproducibility": {"gate_f1_delta": 0.0, "network_calls": calls},
              "test": {"v000": {"metrics": scores(base), "correct": dict(zip("xy", before))},
                       "final": {"metrics": scores(final), "correct": dict(zip("xy", after))}}}
        return {row[0]: row[2] for row in report.criteria(st, [])}

    def test_everything_on_the_limit_passes(self):
        rows = self.passed(final={"micro_f1": 0.55, "case_accuracy": 0.55})
        self.assertEqual([k for k, ok in rows.items() if not ok], ["S2"])  # no rejected candidate here

    def test_just_past_each_limit_fails(self):
        parse = {"parse_failure_rate": 2 / 27}
        for sid, kw in (("S1a", {"train_f1_delta": 0.0}), ("S1b", {"gate_f1_delta": 0.029}),
                        ("S3", {"final": {"micro_f1": 0.549}}),
                        ("S3", {"final": {"micro_f1": 0.55}, "before": (True, False), "after": (False, True)}),
                        ("S4", {"final": {"case_accuracy": 0.549}}), ("S5", {"final": {"rule_recall[R3]": 0.25}}),
                        ("S6", {"base": parse, "final": parse}), ("S8", {"calls": 1}),
                        ("S12", {"final": {"adversarial_recall": 0.25}}), ("S12", {"final": {"clean_fpr": 0.5}})):
            with self.subTest(sid=sid, **kw):
                self.assertFalse(self.passed(**kw)[sid])

    def test_keyword_baseline_at_the_limit_fails_s10(self):
        with mock.patch.object(gd, "keyword_baseline", return_value={s: {"micro_f1": 0.70} for s in gd.SPLITS}):
            self.assertFalse(self.passed()["S10"])


class CommandErrorTest(Base):
    """A mistake on the command line gets one readable line, never a traceback."""

    def message(self, module, *argv):
        with mock.patch.object(sys, "argv", ["x", *argv]), contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaises(SystemExit) as e:
            module.main()
        self.assertIsInstance(e.exception.code, str)
        return e.exception.code

    def test_eval_with_a_missing_or_broken_prompt_file(self):
        self.assertIn("nope.json", self.message(run, "eval", "--split", "train", "--prompt", "nope.json"))
        path = os.path.join(self.tmp, "broken.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write("{")
        self.assertIn("broken.json", self.message(run, "eval", "--split", "train", "--prompt", path))
        shutil.copy(path, os.path.join(self.tmp, "prompts", "v000.json"))
        self.assertIn("v000.json", self.message(run, "run", "--skip-test"))

    def test_eval_when_the_api_fails_says_how_to_resume(self):
        v000 = os.path.join(self.tmp, "prompts", "v000.json")
        with mock.patch.dict(os.environ):
            del os.environ["GROQ_API_KEY"]
            msg = self.message(run, "eval", "--split", "train", "--prompt", v000)
        self.assertIn("GROQ_API_KEY is not set", msg)
        self.assertIn("cache", msg)

    def test_report_on_a_folder_that_is_not_a_run(self):
        self.assertIn("run.json", self.message(report, os.path.join(self.tmp, "nope")))
        with open(os.path.join(self.tmp, "run.json"), "w", encoding="utf-8") as f:
            f.write("{")
        self.assertIn("run.json", self.message(report, self.tmp))


class GenDataTest(Base):
    def test_validate_checks_the_frozen_dataset_without_calls(self):
        with mock.patch.object(gc, "_post", side_effect=AssertionError("API called")), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = run.cmd_gen_data(argparse.Namespace(sample=False, freeze=False, validate=True, seed=0))
        self.assertEqual(code, 0)
        self.assertIn("C8     PASS", out.getvalue())


if __name__ == "__main__":
    unittest.main()
