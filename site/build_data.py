"""Build site/data.js from the recorded runs, so the numbers on the site trace to a file.

Run `python site/build_data.py` after adding results. tests/test_site.py fails when data.js or a
number in index.html no longer matches the records.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import evaluate as ev  # noqa: E402
import gate  # noqa: E402
import repair  # noqa: E402

RESULTS = os.path.join(ROOT, "docs", "results")
DEC = os.path.join(RESULTS, "2026-12-24-remeasure")
OUT = os.path.join(ROOT, "site", "data.js")


def read(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as f:
        return f.read()


def rows(*parts):
    return [json.loads(line) for line in read(*parts).splitlines() if line.strip()]


def patches():
    """The 15 patches whose text is on record: 9 from the full run, 6 from the December pilot."""
    out = []
    for run, source in (("nov", rows(RESULTS, "candidates.jsonl")), ("dec", rows(DEC, "pilot_candidates.jsonl"))):
        for c in source:
            p = {"id": f"{run}-{c['round']}-{c['cand']}", "run": run, "round": c["round"], "cand": c["cand"],
                 "section": c["section"], "text": c["new_text"], "why": c["rationale"],
                 "reason": c["reason"], "detail": c["detail"], "f1": None, "tp": None}
            if run == "nov":
                p["f1"], p["tp"] = c["gate_f1_delta"], c["gate_tp_delta"]
            elif "gate_f1" in c:
                p["f1"] = c["gate_f1"][1] - c["gate_f1"][0]
                p["tp"] = c["gate_tp"][1] - c["gate_tp"][0]
            if p["f1"] is not None:
                p["f1"] = round(p["f1"], 6)
            out.append(p)
    return out


def build():
    run = json.loads(read(RESULTS, "run.json"))
    ads = {json.loads(line)["id"]: json.loads(line) for line in read(ROOT, "data", "dataset.jsonl").splitlines()}
    splits = {"train": run["baseline"]["train"], "gate": run["baseline"]["gate"], "test": run["test"]["v000"]["metrics"]}
    recall = {}
    for rule in ev.RULES:
        cells = [m[f"rule_recall[{rule}]"] for m in splits.values()]
        recall[rule] = [sum(c[1] for c in cells), sum(c[2] for c in cells)]

    again = [rows(DEC, f"v000_gate_run{n}.jsonl") for n in (1, 2)]
    twice = [[ev.correct(r) for r in results] for results in again]
    f1 = [ev.micro(results)["micro_f1"] for results in again]
    train = rows(DEC, "v000_train.jsonl")
    reviews = [{"id": r["case_id"], "text": ads[r["case_id"]]["text"], "labels": ads[r["case_id"]]["labels"],
                "preds": r["preds"], "hit": r["tp_rules"], "extra": r["fp_rules"], "missed": r["fn_rules"]}
               for r in train]
    criteria = [re.match(r"(\S+)\s+(PASS|FAIL)", line).groups()
                for line in read(RESULTS, "criteria.txt").splitlines() if line.strip()]

    all_patches = patches()
    judged = sum(p["reason"] is not None for p in all_patches)
    limits = read(ROOT, "LIMITS.md")

    def noted(pattern, text=limits):
        return re.search(pattern, text).group(1)

    power = noted(r"Fixes all of R1 \|[^|]*\|[^|]*\| ([\d.]+ to [\d.]+)", read(ROOT, "README.md")).split(" to ")
    pilots = int(noted(r"proposed (\d+) patches"))
    gate_m, test_m = splits["gate"], splits["test"]
    base = {"tp": gate_m["micro_f1"][1], "fp": gate_m["precision"][2] - gate_m["precision"][1],
            "fn": gate_m["recall"][2] - gate_m["recall"][1]}

    def f3(x):
        return f"{x:.3f}"

    facts = {
        "judged": judged + pilots, "approved": len(run["accepted"]), "pilot_patches": pilots,
        "recorded_judged": judged, "unscored": len(all_patches) - judged,
        "nov_recorded": sum(p["run"] == "nov" for p in all_patches),
        "dec_scored": sum(p["run"] == "dec" and p["f1"] is not None for p in all_patches),
        "ads": len(ads), "train_ads": len(train), "gate_ads": len(again[0]),
        "rounds": run["rounds"], "candidates": run["candidates"], "examples": repair.MAX_EXAMPLES,
        "r1_hit": recall["R1"][0], "r1_all": recall["R1"][1],
        "gate_f1_nov": f3(gate_m["micro_f1"][0]),
        "test_f1": f3(test_m["micro_f1"][0]), "test_acc": f"{test_m['case_accuracy'][1]} of {test_m['case_accuracy'][2]}",
        "base_tp": base["tp"], "base_fp": base["fp"], "base_labels": base["tp"] + base["fn"],
        "again_1": f3(f1[0]), "again_2": f3(f1[1]), "again_gap": f3(abs(f1[1] - f1[0])),
        "again_right_1": sum(twice[0]), "again_right_2": sum(twice[1]),
        "again_flips": sum(a != b for a, b in zip(*twice)),
        "min_f1": f3(gate.MIN_F1_GAIN), "min_tp": gate.MIN_TP_GAIN,
        "run_calls": noted(r"run is now about (\d+) calls"), "per_day": noted(r"limit-requests=(\d+)"),
        "power_low": f"{float(power[0]):.0%}", "power_high": f"{float(power[1]):.0%}",
        "one_ad": noted(r"one case moves a metric by about ([\d.]+\d)", read(ROOT, "README.md")),
        "crit_pass": sum(s == "PASS" for _, s in criteria),
        "crit_all": len(criteria), "sha": run["dataset_sha256"][:8],
    }
    return {"facts": {k: str(v) for k, v in facts.items()}, "patches": all_patches, "reviews": reviews,
            "recall": recall, "twice": twice, "base": base, "gate": {"f1": gate.MIN_F1_GAIN, "tp": gate.MIN_TP_GAIN},
            "criteria": criteria, "sections": ev.load_prompt(os.path.join(ROOT, "prompts", "v000.json"))["sections"]}


def render():
    return ("// Generated by site/build_data.py from docs/results, data and prompts. Do not edit.\n"
            "window.MENDER = " + json.dumps(build(), ensure_ascii=False, indent=1) + ";\n")


if __name__ == "__main__":
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(render())
    print(f"wrote {OUT}")
