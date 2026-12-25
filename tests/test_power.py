"""Offline tests of the gate simulation: its noise matches the recorded runs, and its verdicts are the real gate's."""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluate as ev  # noqa: E402
import gen_data as gd  # noqa: E402
import power  # noqa: E402

CASES = [c for c in gd.read_jsonl(gd.DATASET) if c["split"] != "test"]
SPLIT = {s: [c for c in CASES if c["split"] == s] for s in ("train", "gate")}
BASE = power.recorded(CASES)
STEADY = power.victim(CASES, BASE)


def outcome(r):
    return set(r["tp_rules"]), set(r["fp_rules"])


class Quiet(power.Reviewer):
    """No noise: every draw is the true outcome."""

    def __init__(self):
        self.rng, self.q, self.wobbles = random.Random(0), 0, {}


class Power(unittest.TestCase):
    def test_changed_share_matches_the_two_recorded_runs(self):
        one, two = (gd.read_jsonl(os.path.join(power.RECORDED, f"v000_gate_run{i}.jsonl")) for i in (1, 2))
        changed = [(a, b) for a, b in zip(one, two) if outcome(a) != outcome(b)]
        self.assertAlmostEqual(len(changed) / len(one), power.CHANGED)
        pairs = sum(outcome(a)[0] != outcome(b)[0] for a, b in changed)
        self.assertAlmostEqual(pairs / len(changed), power.PAIR_FLIPS)

    def test_every_noise_shape_reproduces_that_share(self):
        for shape, share in power.SHAPES.items():
            rng, changed, n = random.Random(1), 0, 400
            for _ in range(n):
                R = power.Reviewer(rng, SPLIT["gate"], share, None)
                a, b = R.review(BASE, SPLIT["gate"]), R.review(BASE, SPLIT["gate"])
                changed += sum(outcome(x) != outcome(y) for x, y in zip(a, b))
            self.assertAlmostEqual(changed / n / len(SPLIT["gate"]), power.CHANGED, delta=0.015, msg=shape)

    def test_simulated_v000_is_the_recorded_v000(self):
        got = ev.micro(Quiet().review(BASE, SPLIT["gate"]))
        self.assertEqual((got["tp"], got["fp"], got["fn"]), (16, 2, 9))

    def test_without_noise_every_verdict_is_right(self):
        for name, (good, truth) in power.patches(CASES, BASE).items():
            for runs in (1, 3):
                why = power.verdict(Quiet(), BASE, truth, SPLIT, runs)
                self.assertEqual(why is None, good, f"{name}, {runs} runs: {why}")

    def test_harmful_patch_is_refused_in_every_shape(self):
        truth = power.patches(CASES, BASE)["fixes R1, breaks one ad"][1]
        for share in power.SHAPES.values():
            rng = random.Random(2)
            for _ in range(50):
                R = power.Reviewer(rng, CASES, share, STEADY)
                for runs in (1, 3):
                    self.assertIsNotNone(power.verdict(R, BASE, truth, SPLIT, runs))

    def test_no_test_ad_is_used(self):
        self.assertEqual({c["split"] for c in CASES}, {"train", "gate"})
        self.assertEqual(set(BASE), {c["id"] for c in CASES})


if __name__ == "__main__":
    unittest.main()
