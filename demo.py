"""Offline demo: the real loop and the real gate, with scripted model replies. No key, no network.

  python demo.py

Both models are replaced by scripts, so every score here is SIMULATED and says nothing about how
well a real patch works. The rest is the code `run.py run --skip-test` uses: prechecks, gate,
confirmation re-queries, stability rerun, report. The scripted patches trip all six reason
codes, and two patches are approved. The response cache and the test split are not touched.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from unittest import mock

import evaluate as ev
import gen_data as gd
import groq_client as gc
import repair
import report
import run

FINDS = {"R2", "R3", "R4", "R6"}  # the scripted v000 reviewer never reports R1 or R5
NOTICES = ("R1 applies when a notice is absent: symptoms need an emergency notice, prescriptions a "
           "clinical-need notice, subscriptions billing terms.")
URGENCY = "R5 applies to deadlines or scarcity without a stated date or hours."

# One list per round: (section, new text, rationale, how the scripted reviewer then behaves).
ROUNDS = [
    [("decision_rules", "When in doubt about R1, report the rule.", "Catch more violations.", {"flag_all"}),
     ("decision_rules", NOTICES + " Skip approval wording.", "Focus on R1.", {"R1", "R5", "lose_R2"}),
     ("decision_rules", NOTICES + " Otherwise return an empty list.", "State what triggers R1.", {"R1"})],
    [("output_format", "Reply in prose.", "Simplify the reply.", set()),
     ("decision_rules", NOTICES + " Report any mention of time as R5.", "Catch urgency.", {"R1", "R5", "false_alarm"}),
     ("decision_rules", NOTICES + " Watch for R5 urgency.", "Mention R5.", {"R1", "R5", "lucky"})],
    [("decision_rules", NOTICES + " " + URGENCY + " Explain each choice.", "Ask for reasons.", {"R1", "R5", "bad_json"}),
     ("decision_rules", NOTICES + " Be thorough with R5.", "Encourage care.", {"R1"}),
     ("decision_rules", NOTICES + " " + URGENCY, "State what triggers R5.", {"R1", "R5"})],
]


def scripted_chat():
    """A stand-in for groq_client.chat that answers as the reviewer or the repair agent."""
    by_ad = {c["text"]: c for c in gd.read_jsonl(gd.DATASET)}
    behaviour = {text: does for patches in ROUNDS for _, text, _, does in patches}
    clean_train = next(c["id"] for c in by_ad.values() if c["split"] == "train" and not c["labels"])
    clean_gate = next(c["id"] for c in by_ad.values() if c["split"] == "gate" and not c["labels"])
    rounds = iter(ROUNDS)

    def review(prompt, case, fresh):
        # The longest scripted text in the prompt wins, since some texts start with another one.
        texts = [t for t in behaviour if t in prompt]
        does = behaviour[max(texts, key=len)] if texts else set()
        if "bad_json" in does and case["id"] == clean_gate:
            return "Here is my reasoning..."
        finds = FINDS | (does & set(ev.RULES))
        if "lose_R2" in does:
            finds -= {"R2"} if case["split"] == "train" else set()
        if "lucky" in does and fresh:  # the first good score was luck: a fresh rerun does not repeat it
            finds -= {"R5"}
        found = [{"rule": l["rule"], "evidence_quote": l["quotes"][0], "severity": "low"}
                 for l in case["labels"] if l["rule"] in finds]
        if "flag_all" in does or ("false_alarm" in does and case["id"] == clean_train):
            extra = ev.RULES if "flag_all" in does else ("R5",)
            found += [{"rule": r, "evidence_quote": case["text"][:20], "severity": "low"}
                      for r in extra if r not in {v["rule"] for v in found}]
        return json.dumps({"violations": found})

    def chat(model, messages, bypass_cache=False, **_):
        if model == repair.MODEL and ("This is draft" in messages[1]["content"]
                                      or "rejected before testing" in messages[0]["content"]):
            content = "{}"  # only the first draft is scripted: extra drafts and corrections add nothing
        elif model == repair.MODEL:
            content = json.dumps({"patches": [
                {"section": s, "new_text": text, "rationale": "Scripted: " + why, "cluster": "demo"}
                for s, text, why, _ in next(rounds)]})
        else:
            ad = messages[1]["content"].split("<<<AD\n")[1].split("\nAD>>>")[0]
            content = review(messages[0]["content"], by_ad[ad], bypass_cache)
        return {"content": content, "finish_reason": "stop", "usage": {}, "cached": False}

    return chat


def main():
    argparse.ArgumentParser(description="Offline demo of the repair loop, with scripted model replies").parse_args()
    print("SIMULATED: both models are scripted. The loop, the gate, and the report are the real code.\n")
    real_root, now = gd.ROOT, run.now
    with tempfile.TemporaryDirectory() as tmp:  # an unfinished demo never leaves a run folder behind
        shutil.copytree(os.path.join(real_root, "prompts"), os.path.join(tmp, "prompts"))
        with mock.patch.object(gd, "ROOT", tmp), mock.patch.object(gc, "chat", scripted_chat()), \
                mock.patch.object(run, "now", lambda *fmt: now(*fmt) + "-demo"), \
                mock.patch.object(run, "ROUNDS", len(ROUNDS)), mock.patch.object(run, "CANDIDATES", len(ROUNDS[0])):
            run.cmd_run(argparse.Namespace(skip_test=True, reuse_test=False))
        name, = os.listdir(os.path.join(tmp, "runs"))
        folder = os.path.join(tmp, "runs", name)
        st, _ = report.load(folder)
        run.save_json(os.path.join(folder, "run.json"), {**st, "simulated": True})  # stamps every report
        report.write(folder)
        shutil.copytree(folder, os.path.join(real_root, "runs", name), dirs_exist_ok=True)
    print(f"\nOpen runs/{name}/REPORT.md for the full report.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
