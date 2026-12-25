"""How often would the gate make the right call? An offline simulation, with no key and no network.

  python power.py [--trials N]

Real runs show verdicts, never whether a verdict was right. Here the true effect of each patch is
known, because we set it, and the reviewer's run-to-run noise comes from the two recorded scorings of
v000 on the gate split. The gate and the loop's judge() are the real code; only the reviewer is simulated.

3 of 27 ads changed outcome between those two runs. That can mean every ad wobbles a little or a few
wobble a lot, and two runs cannot tell which. So each answer is a range over three noise shapes, all of
which give the same 3 in 27.

The gate scores the current prompt three times, compares F1 with the middle run, and protects only what
all three runs got right. "1 run" is how it worked before: one scoring served for both.
"""
import argparse
import os
import random
import sys

import evaluate as ev
import gate
import gen_data as gd
import run

RECORDED = os.path.join(gd.ROOT, "docs", "results", "2026-12-24-remeasure")
CHANGED = 3 / 27  # share of gate ads whose outcome differed between the two recorded runs
SHAPES = {"every ad wobbles a little": 1.0, "half the ads wobble": 0.5, "a few ads are coin flips": 2 * CHANGED}
PAIR_FLIPS = 1 / 3  # of the 3 changes, 1 was a found or missed violation and 2 were R1 false alarms


def flip_rate(share):
    """The q for which two runs differ on CHANGED of all ads, when this share of ads wobbles: 2q(1-q)share."""
    return (1 - max(0.0, 1 - 2 * CHANGED / share) ** 0.5) / 2


def recorded(cases):
    """{case id: (found rules, false alarms)} for v000, from the saved runs."""
    out = {}
    for name in ("v000_train.jsonl", "v000_gate_run1.jsonl"):
        for r in gd.read_jsonl(os.path.join(RECORDED, name)):
            out[r["case_id"]] = (set(r["tp_rules"]), set(r["fp_rules"]))
    return {c["id"]: out[c["id"]] for c in cases}


def patches(cases, base):
    """{name: (should be approved, true outcomes)}. R1 is the rule v000 misses most."""
    has_r1 = {c["id"] for c in cases if "R1" in {l["rule"] for l in c["labels"]}}
    full = {i: (tp | {"R1"} if i in has_r1 else tp, fp - {"R1"}) for i, (tp, fp) in base.items()}
    half, turn = dict(base), {}
    for c in cases:
        tp, fp = base[c["id"]]
        if c["id"] in has_r1 and "R1" not in tp:
            turn[c["split"]] = turn.get(c["split"], 0) + 1
            if turn[c["split"]] % 2:
                half[c["id"]] = (tp | {"R1"}, fp - {"R1"})
    broken = {**full, victim(cases, base): (set(), set())}
    return {"changes nothing": (False, base), "fixes half of R1": (True, half),
            "fixes all of R1": (True, full), "fixes R1, breaks one ad": (False, broken)}


def victim(cases, base):
    """The gate ad that the harmful patch breaks: one violation, found by v000."""
    return next(c["id"] for c in cases if c["split"] == "gate" and len(c["labels"]) == 1
                and base[c["id"]] == ({c["labels"][0]["rule"]}, set()))


class Reviewer:
    """Stands in for run.Run: review() returns one noisy draw per ad around the prompt's true outcomes."""

    def __init__(self, rng, cases, share, steady):
        self.rng, self.q, self.wobbles = rng, flip_rate(share), {}
        for c in cases:
            if c["id"] != steady and rng.random() < share:
                labeled = [l["rule"] for l in c["labels"]]
                pair = labeled and (rng.random() < PAIR_FLIPS or "R1" in labeled)
                self.wobbles[c["id"]] = rng.choice(labeled) if pair else "R1"

    def review(self, truth, cases, fresh=False):
        out = []
        for c in cases:
            tp, fp = truth[c["id"]]
            rule = self.wobbles.get(c["id"])
            if rule and self.rng.random() < self.q:
                if rule in {l["rule"] for l in c["labels"]}:
                    tp = tp ^ {rule}
                else:
                    fp = fp ^ {rule}
            out.append(gate._result(c, sorted(tp), sorted(fp)))
        return out


def verdict(R, base, truth, split, runs):
    """The real judge() and stability rerun for one patch. Returns a reason code, or None if approved."""
    scored = {s: [R.review(base, split[s]) for _ in range(runs)] for s in ("train", "gate")}
    cur = {"prompt": base, **{s: sorted(scored[s], key=run.f1)[runs // 2] for s in scored},
           "steady": gate.always(scored["train"]) + gate.always(scored["gate"])}
    cand, rec = {"prompt": truth}, {"reason": None, "detail": None}
    run.judge(R, cur, cand, split, rec)
    return rec["reason"] or gate.stable(cur["gate"], R.review(truth, split["gate"], fresh=True))


def simulate(trials, seed=0):
    """{(patch, shape, baseline runs): {reason or None: count}}"""
    cases = [c for c in gd.read_jsonl(gd.DATASET) if c["split"] != "test"]
    split = {s: [c for c in cases if c["split"] == s] for s in ("train", "gate")}
    base = recorded(cases)
    out = {}
    for name, (_, truth) in patches(cases, base).items():
        for shape, share in SHAPES.items():
            for runs in (1, run.SCORINGS):
                rng, tally = random.Random(f"{seed} {name} {shape}"), {}
                for _ in range(trials):
                    why = verdict(Reviewer(rng, cases, share, victim(cases, base)), base, truth, split, runs)
                    tally[why] = tally.get(why, 0) + 1
                out[name, shape, runs] = tally
    return out


def main():
    ap = argparse.ArgumentParser(description="Simulate how often the gate approves patches whose true effect is known")
    ap.add_argument("--trials", type=int, default=1000)
    a = ap.parse_args()
    if a.trials < 1:
        ap.error("--trials must be at least 1")
    res = simulate(a.trials)
    print(f"SIMULATED reviewer, real gate. Share approved, {a.trials} trials each.\n")
    print(f"{'patch':<25}{'noise shape':<28}{'1 run':>7}{'3 runs':>8}  most common refusal with 3 runs")
    for (name, shape, runs), tally in res.items():
        if runs == run.SCORINGS:
            why = max((k for k in tally if k), key=tally.get, default="none")
            share = [res[name, shape, n].get(None, 0) / a.trials for n in (1, run.SCORINGS)]
            print(f"{name:<25}{shape:<28}{share[0]:>7.3f}{share[1]:>8.3f}  {why} {tally.get(why, 0) / a.trials:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
