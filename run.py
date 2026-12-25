"""CLI for the self-repairing eval harness.

  python run.py gen-data [--validate | --sample [--seed N] | --freeze]
  python run.py eval --split {train,gate,test} --prompt prompts/vNNN.json
  python run.py run [--skip-test | --reuse-test]
"""
import argparse
import datetime
import difflib
import hashlib
import json
import os
import shutil
import sys
import time

import evaluate as ev
import gate
import gen_data as gd
import groq_client as gc
import repair
import report

ROUNDS = 3        # LIMITS.md: Richard's one-proof budget (spec default 8)
CANDIDATES = 3    # LIMITS.md: spec default; raised from 2 after 4 pilots, before the full run
SCORINGS = 3      # times the current prompt is scored before patches are judged (odd, so one run is the middle)
MAX_RERUNS = 3    # stability reruns tried per round, best passer first
STOP_AFTER = 3    # consecutive all-rejected rounds
LEDGER = os.path.join(gd.DATA, "test_ledger.json")
API_RETRY_WAIT = 60


def check_dataset():
    """G9: abort before any API call unless data/dataset.jsonl matches its recorded sha256."""
    if not (os.path.exists(gd.DATASET) and os.path.exists(gd.HASHFILE)):
        sys.exit("abort: no frozen dataset (run: python run.py gen-data --freeze)")
    want, got = gd.recorded_hash(), gd.sha256(gd.DATASET)
    if want != got:
        sys.exit(f"abort: dataset hash mismatch, recorded {want[:12]}..., file {got[:12]}... "
                 "No API call was made.")
    return got


def report_validation(cases):
    print(gd.coverage(cases))
    results = gd.validate(cases)
    for name, ok, detail in results:
        print(f"{name:<6} {'PASS' if ok else 'FAIL'}  {detail}")
    return all(ok for _, ok, _ in results)


def print_baseline(cases):
    ok = True
    for split, m in gd.keyword_baseline(cases).items():
        flag = "" if split == "train" else ("  PASS (< 0.70)" if m["micro_f1"] < gd.KEYWORD_MAX else "  FAIL (>= 0.70)")
        ok &= split == "train" or m["micro_f1"] < gd.KEYWORD_MAX
        print(f"keyword baseline {split:<5} micro F1 {m['micro_f1']:.3f} "
              f"(tp {m['tp']}, fp {m['fp']}, fn {m['fn']}){flag}")
    return ok


def cmd_gen_data(a):
    if a.sample or a.freeze:
        if not os.path.exists(gd.DRAFT):
            sys.exit("no data/draft.jsonl: run python run.py gen-data --validate first")
        cases, digest = gd.read_jsonl(gd.DRAFT), gd.sha256(gd.DRAFT)
        if a.sample:
            gd.write_spotcheck(gd.sample(cases, a.seed), a.seed, digest)
            print(f"wrote data/spotcheck.md: 15 ads from draft {digest[:12]}..., seed {a.seed}")
            return 0
        if not report_validation(cases):
            sys.exit("freeze refused: a constraint fails")
        passed, why = gd.spotcheck_passed(digest)
        if not passed:
            sys.exit(f"freeze refused: {why}")
        if not print_baseline(cases):
            sys.exit("freeze refused: keyword baseline >= 0.70, regenerate harder ads")
        print(f"{why}; frozen data/dataset.jsonl sha256 {gd.freeze()}")
        return 0
    if os.path.exists(gd.DATASET) and not os.path.exists(gd.DRAFT):  # already frozen: check it, no calls
        check_dataset()
        cases, failures = gd.read_jsonl(gd.DATASET), []
    else:
        cases, failures = gd.generate()
    print(f"network calls: {gc.network_calls}")
    ok = report_validation(cases)
    print_baseline(cases)
    return 0 if ok and not failures else 1


def read_prompt(path):
    try:
        return ev.load_prompt(path)
    except (OSError, ValueError) as e:
        sys.exit(f"abort: cannot read the prompt: {e}")


def cmd_eval(a):
    digest = check_dataset()
    if a.split == "test":
        sys.exit("refused: the test split is scored only inside `python run.py run` (G7)")
    prompt = read_prompt(a.prompt)
    cases = [c for c in gd.read_jsonl(gd.DATASET) if c["split"] == a.split]
    try:
        results = ev.evaluate_split(prompt, cases)
    except gc.GroqError as e:
        sys.exit(f"abort: {e}. Finished calls are in the cache; the same command resumes from there.")
    out = os.path.join(gd.ROOT, "runs", "eval", f"{prompt['version']}_{a.split}.jsonl")
    ev.write_results(out, results)
    print(f"dataset {digest[:12]}  prompt {prompt['version']}  split {a.split}  ads {len(cases)}")
    print(ev.format_metrics(ev.metrics(results, cases)))
    top = ev.clusters(results)
    for (rule, kind), ids in top[:3]:
        print(f"cluster {rule} {kind:<11} {len(ids)} cases: {' '.join(ids)}")
    print(f"results: {os.path.relpath(out, gd.ROOT)}\nnetwork calls: {gc.network_calls}")
    return 0


def save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def prompt_hash(prompt):
    return hashlib.sha256(json.dumps(prompt["sections"], sort_keys=True).encode()).hexdigest()


def now(fmt="%Y-%m-%dT%H:%M:%SZ"):
    return datetime.datetime.now(datetime.timezone.utc).strftime(fmt)


class Run:
    """State of one `run`, saved to runs/<ts>/run.json after every step."""

    def __init__(self, digest, skip_test):
        ts = now("%Y%m%dT%H%M%SZ")
        self.dir = os.path.join(gd.ROOT, "runs", ts)
        os.makedirs(os.path.join(self.dir, "prompts"))
        shutil.copy(gd.DATASET, self.dir)
        self.rerun_cache = os.path.join(self.dir, "rerun_cache")  # bypass reruns never touch the main cache
        self.state = {"run": ts, "dataset_sha256": digest, "rounds": ROUNDS, "candidates": CANDIDATES, "scorings": SCORINGS,
                      "skip_test": skip_test, "reuse_test": False, "history": [], "accepted": [],
                      "stop_reason": None, "api_failures": 0, "completed": False}
        self.exhausted = 0
        self.open_records = []  # verdicts of the round in progress, not yet in candidates.jsonl

    def save(self):
        save_json(os.path.join(self.dir, "run.json"), self.state)

    def save_prompt(self, prompt):
        save_json(os.path.join(self.dir, "prompts", prompt["version"] + ".json"), prompt)

    def log(self, record):
        with open(os.path.join(self.dir, "candidates.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def abort(self, why):
        for rec in self.open_records:
            if rec["reason"]:  # a verdict was reached before the abort
                self.log(rec)
        self.state["stop_reason"] = "aborted_api"
        self.save()
        sys.exit(f"abort: {why} State is in {os.path.relpath(self.dir, gd.ROOT)}; "
                 "the same command resumes from cache.")

    def guarded(self, fn, *args, **kw):
        """Make one logical API call. Abort rule 4: 3 consecutive exhausted calls abort the run."""
        while True:
            try:
                out = fn(*args, **kw)
                self.exhausted = 0
                return out
            except gc.GroqExhausted as e:
                self.exhausted += 1
                self.state["api_failures"] += 1
                print(f"API call exhausted its retries ({self.exhausted}/3): {e}")
                if self.exhausted >= 3:
                    self.abort("3 consecutive API calls exhausted their retries.")
                time.sleep(API_RETRY_WAIT)
            except gc.GroqError as e:  # bad key, bad request: waiting cannot help
                self.abort(f"{e}.")

    def review(self, prompt, cases, fresh=False):
        """Reviewer results for cases, guarded per call. fresh=True bypasses the cache."""
        where = (self.rerun_cache, True) if fresh else ()
        return [self.guarded(ev.review_case, prompt, c, *where) for c in cases]


    def score(self, prompt, split):
        """The current prompt scored SCORINGS times: {prompt, train and gate (the middle run by F1), steady (what
        every run got right)}. Each scoring has its own cache folder, so an aborted run resumes them too."""
        folders = [()] + [(os.path.join(gc.DEFAULT_CACHE, f"scoring{i}"),) for i in range(2, SCORINGS + 1)]
        runs = {s: [[self.guarded(ev.review_case, prompt, c, *folder) for c in split[s]] for folder in folders]
                for s in ("train", "gate")}
        middle = {s: sorted(runs[s], key=f1)[SCORINGS // 2] for s in runs}
        return {"prompt": prompt, **middle, "steady": gate.always(runs["train"]) + gate.always(runs["gate"])}


def f1(results):
    return ev.micro(results)["micro_f1"]


def summary(results, cases):
    return {k: list(v) for k, v in ev.metrics(results, cases).items()}


def judge(R, cur, cand, split, rec):
    """Test one candidate, cheapest check first (ARCHITECTURE section 4). Fills rec with the deltas and
    the reason code. cur is from Run.score; cand is {prompt}, and gains train and gate result lists.

    Train comes first: a patch that does not help on the ads its author saw will not help on hidden
    ones, and its train mistakes can be shown to the repair agent, which gate mistakes never can."""
    failing = {r["case_id"] for r in cur["train"] if not ev.correct(r)}
    part = R.review(cand["prompt"], [c for c in split["train"] if c["id"] in failing])
    old = {r["case_id"]: r for r in cur["train"]}
    if not any(set(r["tp_rules"]) - set(old[r["case_id"]]["tp_rules"]) for r in part):
        rec["reason"], rec["detail"] = "no_f1_gain", "train: finds no violation the current prompt misses"
        return
    done = {r["case_id"]: r for r in part}
    rest = R.review(cand["prompt"], [c for c in split["train"] if c["id"] not in failing])
    done.update((r["case_id"], r) for r in rest)
    cand["train"] = [done[c["id"]] for c in split["train"]]
    rec["train_f1_delta"] = f1(cand["train"]) - f1(cur["train"])
    rec["train_outcome"] = train_outcome(cand["train"])
    if rec["train_f1_delta"] <= gate.EPS:
        rec["reason"], rec["detail"] = "no_f1_gain", "train: micro F1 does not rise"
        return
    cand["gate"] = R.review(cand["prompt"], split["gate"])
    rec["gate_f1_delta"] = f1(cand["gate"]) - f1(cur["gate"])
    rec["gate_tp_delta"] = ev.micro(cand["gate"])["tp"] - ev.micro(cur["gate"])["tp"]
    rec["reason"] = gate.gate_check(cur["gate"], cand["gate"])
    if rec["reason"]:
        return
    before, after = cur["steady"], cand["train"] + cand["gate"]
    cases = split["train"] + split["gate"]
    lost = gate.losses(before, after)
    reruns = {c["id"]: R.review(cand["prompt"], [c, c], fresh=True) for c in cases if c["id"] in lost}
    rec["confirm_votes"] = {r["case_id"]: [{"tp_rules": v["tp_rules"], "correct": ev.correct(v)}
                                           for v in [r] + reruns[r["case_id"]]]
                            for r in after if r["case_id"] in reruns}
    rec["reason"] = gate.confirm(before, after, reruns, cases)


def train_outcome(results):
    """One line of train-only feedback for the repair agent."""
    mistakes = [f"{rule} {'missed' if kind == 'missed' else 'false alarms'} {len(ids)}"
                for (rule, kind), ids in ev.clusters(results)]
    return f"training micro F1 {f1(results):.3f}, mistakes: {', '.join(mistakes) or 'none'}"


def pick_winner(R, cur, passers, gate_cases):
    """Best passer that also survives a fresh gate rerun (G5): highest gate F1, smaller diff on ties."""
    def rank(p):
        cand, rec = p
        old = cur["prompt"]["sections"][rec["section"]]
        return -f1(cand["gate"]), -difflib.SequenceMatcher(None, old, rec["new_text"], False).ratio()

    winner = None
    for tried, (cand, rec) in enumerate(sorted(passers, key=rank)):
        if winner:
            rec["detail"] = "passed the gate; a higher-ranked candidate won this round"
        elif tried < MAX_RERUNS:
            rerun = R.review(cand["prompt"], gate_cases, fresh=True)
            rec["rerun_gate_f1"] = f1(rerun)
            rec["reason"] = gate.stable(cur["gate"], rerun)
            if rec["reason"] is None:
                rec["approved"], winner = True, (cand, rec)
    return winner


def verdict_line(rec, version):
    line = f"round {rec['round']} cand {rec['cand']}: "
    line += "APPROVED " + version if rec["approved"] else rec["reason"] or "passed, not selected"
    for name in ("gate", "train"):
        if rec[f"{name}_f1_delta"] is not None:
            line += f" ({name} dF1 {rec[f'{name}_f1_delta']:+.3f})"
    if rec["reason"] and rec["detail"]:
        line += f" [{rec['detail']}]"
    return line


def cmd_run(a):
    started = time.monotonic()
    digest = check_dataset()
    cases = gd.read_jsonl(gd.DATASET)
    split = {s: [c for c in cases if c["split"] == s] for s in gd.SPLITS}
    ads = [c["text"] for c in cases]
    base = read_prompt(os.path.join(gd.ROOT, "prompts", "v000.json"))
    if not a.skip_test and not a.reuse_test and prompt_hash(base) in read_ledger().get(digest, {}):
        sys.exit("refused: v000 was already scored on test for this dataset (G7). Use --skip-test for a pilot, "
                 "or --reuse-test to score test again (the report will say so). No API call was made.")
    R = Run(digest, a.skip_test)
    st = R.state
    R.save_prompt(base)
    cur = R.score(base, split)
    st["baseline"] = {s: summary(cur[s], split[s]) for s in ("train", "gate")}
    snapshot(R, 0, cur, split)
    print(f"run {st['run']}  dataset {digest[:12]}  v000 gate F1 {f1(cur['gate']):.3f} train F1 {f1(cur['train']):.3f}")
    rejections, streak = [], 0
    for rnd in range(1, ROUNDS + 1):
        cluster, proposals = repair.propose(cur["prompt"], base, cur["train"], split["train"], rejections,
                                            CANDIDATES, ads, call=R.guarded)
        version = f"v{len(st['accepted']) + 1:03d}"
        records, passers = [], []
        R.open_records = records
        for k, (patch, why) in enumerate(proposals, 1):
            patch = patch or {"section": None, "new_text": None, "rationale": None}
            rec = {"round": rnd, "cand": k, "cluster": cluster, "section": patch["section"],
                   "new_text": patch["new_text"], "rationale": patch["rationale"], "approved": False,
                   "reason": "precheck_failed" if why else None, "detail": why,
                   "gate_f1_delta": None, "gate_tp_delta": None, "train_f1_delta": None}
            records.append(rec)
            if not why:
                cand = {"prompt": repair.apply(cur["prompt"], patch, version)}
                judge(R, cur, cand, split, rec)
                if not rec["reason"]:
                    passers.append((cand, rec))
        winner = pick_winner(R, cur, passers, split["gate"])
        for rec in records:
            R.log(rec)
            print(verdict_line(rec, version))
            if rec["reason"]:
                rejections.append({"round": rnd, "version": cur["prompt"]["version"], "section": rec["section"] or "?",
                                   "new_text": rec["new_text"], "rationale": rec["rationale"] or "(invalid reply)",
                                   "reason": rec["reason"], "train": rec.get("train_outcome") or rec["detail"],
                                   "hidden": rec["gate_f1_delta"] is not None})
        R.open_records = []
        streak = 0 if winner else streak + 1
        if winner:
            cand, rec = winner
            st["accepted"].append({"round": rnd, "version": version, "section": rec["section"],
                                   "old": cur["prompt"]["sections"][rec["section"]], "new": rec["new_text"],
                                   "requeried": len(rec["confirm_votes"]),
                                   **{k: rec[k] for k in ("gate_f1_delta", "gate_tp_delta", "train_f1_delta")}})
            R.save_prompt(cand["prompt"])
            cur = R.score(cand["prompt"], split)  # its first score was picked for being high, so score it afresh too
        snapshot(R, rnd, cur, split)
        if streak >= STOP_AFTER:
            break
    st["stop_reason"] = "no_progress" if streak >= STOP_AFTER else "max_rounds"
    calls = gc.network_calls  # S8: the final prompt re-scored from cache must match exactly with 0 calls
    replay = R.score(cur["prompt"], split)["gate"]
    st["reproducibility"] = {"gate_f1_delta": f1(replay) - f1(cur["gate"]), "network_calls": gc.network_calls - calls}
    known = not a.reuse_test and prompt_hash(cur["prompt"]) in read_ledger().get(digest, {})
    if not a.skip_test and not known:
        st["test"] = score_test(R, digest, base, cur["prompt"], split["test"])
    st["cost"] = {"network_calls": gc.network_calls, "minutes": (time.monotonic() - started) / 60}
    st["completed"] = True
    R.save()
    report.write(R.dir)
    print(f"stop reason: {st['stop_reason']}  final {st['final_version']}  "
          f"run folder {os.path.relpath(R.dir, gd.ROOT)}")
    if known and not a.skip_test:
        sys.exit(f"refused: final prompt {st['final_version']} was already scored on test for this dataset (G7). "
                 "The report has no test scores; --reuse-test would score it again and say so.")
    return 0


def snapshot(R, rnd, cur, split):
    """Record the current prompt's scores after a round, so an aborted run can still be reported."""
    st = R.state
    st["history"].append({"round": rnd, "version": cur["prompt"]["version"],
                          "gate_f1": f1(cur["gate"]), "train_f1": f1(cur["train"])})
    st["final_version"] = cur["prompt"]["version"]
    st["final"] = {s: summary(cur[s], split[s]) for s in ("train", "gate")}
    R.save()


def read_ledger():
    if not os.path.exists(LEDGER):
        return {}
    with open(LEDGER, encoding="utf-8") as f:
        return json.load(f)


def score_test(R, digest, base, final, test_cases):
    """G7: score v000 and the final prompt on test. The ledger gets both entries at once, after both are
    scored, so an abort in between leaves the run resumable. cmd_run has already refused a repeat."""
    ledger = read_ledger()
    seen = ledger.setdefault(digest, {})
    prompts = {"v000": base, "final": final}
    out = {}
    for label, prompt in prompts.items():
        res = R.review(prompt, test_cases)  # final = v000 is answered from cache
        out[label] = {"version": prompt["version"], "metrics": summary(res, test_cases),
                      "correct": {r["case_id"]: ev.correct(r) for r in res}}
    for h, prompt in {prompt_hash(p): p for p in prompts.values()}.items():
        R.state["reuse_test"] |= h in seen
        seen.setdefault(h, []).append({"version": prompt["version"], "run": R.state["run"], "date": now()})
    save_json(LEDGER, ledger)
    return out


def main():
    ap = argparse.ArgumentParser(description="Self-repairing eval harness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen-data", help="generate, validate, sample, or freeze the dataset")
    m = g.add_mutually_exclusive_group()
    m.add_argument("--validate", action="store_true", help="check C1 to C8 (generates missing ads only before the freeze)")
    m.add_argument("--sample", action="store_true", help="write 15 stratified ads to data/spotcheck.md")
    m.add_argument("--freeze", action="store_true", help="freeze the checked draft and record its hash")
    g.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("eval", help="score one prompt on one split")
    e.add_argument("--split", required=True, choices=["train", "gate", "test"])
    e.add_argument("--prompt", required=True)
    r = sub.add_parser("run", help="the repair loop, then (unless --skip-test) test scoring and the report")
    t = r.add_mutually_exclusive_group()
    t.add_argument("--skip-test", action="store_true", help="pilot: never touch the test split")
    t.add_argument("--reuse-test", action="store_true", help="allow a repeat test scoring; stamps the report")
    a = ap.parse_args()
    return {"gen-data": cmd_gen_data, "eval": cmd_eval, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
