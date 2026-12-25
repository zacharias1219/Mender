# Mender: a self-repairing eval harness

An LLM reviewer checks synthetic telehealth ads for six compliance rules. A repair agent
proposes fixes to the reviewer's prompt, and a deterministic gate admits a fix only if it
measurably improves results on ads the agent never sees, without breaking anything else.
Plain Python 3 (checked on 3.11 and 3.13), standard library only, Groq API.

**Status:** the loop and the gate work, but no real patch has been approved yet: 0 of 33 in
November, and none of the 3 scored in December.
See [Results](#results). To watch the whole loop in a second, with no key, run `python demo.py`.

## Problem

Evals tell you when an AI agent is wrong, but fixing it is still manual. Someone edits the
prompt, guesses, and hopes nothing else breaks. A fix that helps one failure class often
silently hurts another. Mender closes the loop (eval, then repair, then gate) and treats
every prompt patch as a hypothesis that must earn its way in.

## How it works

```
data/dataset.jsonl (90 ads, frozen, sha256-checked) -> train 36 | gate 27 | test 27
prompts/vNNN -> reviewer (gpt-oss-20b) -> eval (deterministic matching) -> per-case, per-rule results
     ^                                                      | train failures only
     |                                                      v
     +---- approve (best of N, after a rerun) <--- GATE <--- repair agent (gpt-oss-120b): N patches
                                     reject: reason code only
```

- **Reviewer** (`evaluate.py`): returns JSON violations, each with a verbatim evidence
  quote. A detection counts only if the rule matches and the quote is in the ad, overlaps a
  labeled span, and shares at least two words with it.
- **Repair agent** (`repair.py`): plain chat calls, with no tools. It sees up to 12 train
  failures from the largest cluster (or clusters, when tied), a few clean ads for contrast, and
  how its rejected patches did on train, and never any gate or test ads. It writes nine patches a
  round, rehearses them on those train ads, and sends the best three to the reviewer. A patch
  must raise train F1 before it may be scored on the gate split. Prechecks reject
  locked-section edits, more than 25% growth, any 6-word run copied from a dataset ad, and a
  patch already rejected against the same prompt.
- **Gate** (`gate.py`, pure code): G1 gate micro F1 +0.03 and +2 TP pairs; G4 parse
  failures do not rise; G2 no rule recall drop and G3 no previously correct case broken,
  pooled over train and gate, with every loss confirmed by 2 cache-bypassed re-queries;
  the current prompt is scored 3 times, and only what every run got right is protected;
  G5 the winner passes again on a cache-bypassed rerun.
- **Test split**: scored once per prompt, after the loop. `data/test_ledger.json` refuses
  repeats unless `--reuse-test` is passed, which stamps the report.

Specs: [PRD](docs/PRD.md), [Eval spec](docs/EVAL_SPEC.md), [Architecture](docs/ARCHITECTURE.md),
[Build steps](docs/BUILD_STEPS.md). Free-tier budget: [LIMITS.md](LIMITS.md).

## Quickstart

### Without a key

```bash
python demo.py
```

runs the real loop, gate, and report against **scripted** model replies. Its patches trip all
six rejection codes, and two are approved. The scores are simulated: the console, report, and chart
say so, and the run folder ends in `-demo`.

```bash
python report.py docs/results --criteria
```

prints S1 to S12 for the real November run from its saved numbers. The tests are offline too:

```bash
python -m unittest discover tests
```

### With a Groq key

At the account's 100 requests a day (December 2026), `eval --split train` uses 36 requests, and a
full `run` needs about 530, so 5 to 6 days ([LIMITS.md](LIMITS.md)). Finished calls are cached:
after a quota stop, the same command resumes, and repeats only the cache-bypassed reruns.

Live commands need `GROQ_API_KEY` in your shell. In a Claude Code cloud session the key is
a proxy-injected network secret, so set the variable to any placeholder.

```bash
python groq_client.py --ping
```

```bash
python run.py eval --split train --prompt prompts/v000.json
```

```bash
python run.py run --skip-test
```

```bash
python run.py run --reuse-test
```

```bash
python report.py runs/<timestamp> --criteria
```

`python run.py gen-data --validate` checks the frozen dataset offline. Every run checks its
hash before any API call. (`--sample` and `--freeze` were used once, to build it.)

v000 has already been scored on test, so `python run.py run` refuses before spending any
calls. Use `--skip-test` for a pilot, or `--reuse-test` for a full run with a stamped report.

## Reading the code

| Start with | For |
|---|---|
| `gate.py` | The idea of the project: pure functions that turn two result lists into a verdict |
| `evaluate.py` | How one reply is scored, and every metric |
| `run.py`, `cmd_run` and `judge` | One round, from proposal to verdict |
| `demo.py` | What each rejection code looks like, in one short script |
| `power.py` | How often the gate judges a patch of known effect correctly |

To try another reviewer task, replace `data/dataset.jsonl` and its hash, `prompts/v000.json`, and
the rule list in `evaluate.py`. The rule wording in `repair.py` and the constraints in `gen_data.py`
are written for telehealth ads, so they need editing too. In `gate.py` only the self-test names rules.

## Results site

[`site/`](site) explains the harness and shows every recorded patch. It is plain HTML, CSS and
JavaScript with no build step. After adding results, regenerate its data and run the tests,
which compare the numbers on the page with the run files:

```bash
python site/build_data.py
```

To preview it, run `python -m http.server -d site` and open the address it prints.

## Results

Full run `20261108T152027Z`: 3 rounds x 3 candidates, dataset sha256 `c6cc2e21…`. The
complete report is in [docs/results/REPORT.md](docs/results/REPORT.md), with the
[chart](docs/results/report.svg) and the [criteria](docs/results/criteria.txt).

**No patch was approved, so the headline claim (S1, an accepted patch) is not met.** The
final prompt is the baseline v000.

| | Baseline v000 | Final (= v000) |
|---|---|---|
| Test micro F1 | 0.809 (tp 19, fp 3, fn 6) | 0.809 |
| Test case accuracy | 0.704 (19/27) | 0.704 |
| Gate micro F1 | 0.667 | 0.667 |
| Train micro F1 | 0.769 | 0.769 |

The clearest thing left to repair is R1 (missing disclosure): in November v000 found 1 of 6 cases on
train and 0 of 4 on gate.

| Criterion | Result |
|---|---|
| S1, S1a-c accepted patch | FAIL: 0 of 9 approved (0 of 33 across 4 pilots and the full run) |
| S2 rejection with a reason code | PASS: `no_f1_gain` 4, `precheck_failed` 2, `case_regression` 1, `parse_failures` 1, `rule_recall_drop` 1 |
| S3, S4 test F1 / case accuracy +0.050 | FAIL: no change, since the final prompt is v000 |
| S5, S6, S12 no rule, parse, FPR, or adversarial regression | PASS, but trivially: v000 is compared with itself |
| S7 gate self-test, 3 bad candidates | PASS: 3/3 rejected |
| S8 re-scoring from cache | PASS: delta 0.000, 0 network calls (says nothing about fresh calls, see below) |
| S9 spot-check | PASS: 15/15 |
| S10 dataset shape and keyword audit | PASS: 90 ads, 26 clean, keyword F1 0.548 on gate, 0.407 on test |
| S11 full run on the free tier, no unrecovered API failures | PASS, though November's work used four free accounts (see Limits) |

What this shows: the gate rejects patches for real, specific reasons. The best pilot patch
lifted gate micro F1 from 0.667 to 0.808 (+5 TP pairs) but broke one case the baseline got
right, so it was refused. What it does not show: a real patch being admitted. That path is
covered only by offline tests (`tests/test_run.py`) and the scripted demo.

### How noisy is one measurement?

On 2026-12-24 the unchanged v000 prompt was scored again with fresh calls, at temperature 0
([data](docs/results/2026-12-24-remeasure)):

| Micro F1 | 2026-11-08 | 2026-12-24 | Again, minutes later |
|---|---|---|---|
| Train (36 ads) | 0.769 | 0.727 | not run |
| Gate (27 ads) | 0.667 | 0.744 | 0.773 |

Two gate runs minutes apart differ by 0.029, and 3 of 27 ads changed outcome. That is about
the size of the gate's +0.03 threshold. The larger gap to November may also include changes
on Groq's side. So a small F1 gain on 27 ads is weak evidence alone. The +2 detections rule,
the confirmed no-regression checks, and the stability rerun carry most of the weight.

### Would the gate approve a good patch?

Not reliably. `python power.py` simulates patches whose true effect is known, adds the noise measured
above, and sends them through the real gate (2,000 trials each, no key needed). Two scorings can't
show whether every ad wobbles a little or a few wobble a lot, so each figure is a range:

| Simulated patch | Should pass | Current prompt scored once (before) | Scored 3 times (now) |
|---|---|---|---|
| Changes nothing | no | 0.000 to 0.004 | 0.001 to 0.004 |
| Fixes R1 but always breaks one ad | no | 0.000 | 0.000 |
| Fixes every second missed R1 case | yes | 0.072 to 0.234 | 0.282 to 0.383 |
| Fixes all of R1 | yes | 0.097 to 0.658 | 0.522 to 0.768 |

With one scoring, an ad the current prompt got right by luck counted as a case the patch must not
break. Since 2026-12-25 the current prompt is scored three times: F1 is compared with the middle run,
and only what all three runs got right is protected. No threshold changed, but the gate does approve
more good patches, so results from before and after are not directly comparable. The rule was
chosen before any patch from the rebuilt repair agent had a gate score. The noise model rests on 3
changed ads out of 27, so read these as rough sizes, not predictions.

## Limits

- **Synthetic, small.** All 90 ads, brands, and rules are synthetic, written by
  `gpt-oss-120b`. The splits are small (36/27/27), so one case moves a metric by about 0.03.
  Results describe the loop, not real-world compliance, and none of this is legal advice.
- **S1 not met.** 33 patches, 0 approved. In the full run, 4 of 9 fell short of the F1 gain,
  2 were too long, and 3 raised F1 but broke something else. A December pilot with improved
  repair input was cut short by quota. Its patches pass the prechecks more often, but all 3
  that were scored lowered gate F1 (from 0.744 to 0.604, 0.667, and 0.667).
- **Baseline weakened on purpose.** The first v000 scored train F1 0.896, above the 0.80
  headroom bound. With Richard's approval its rule definitions were cut, which removed R1's
  list of required notices. R1 is the reviewer's weakest rule largely because of that edit.
  The original text is also longer than the 25% growth cap allows, so no patch can restore it.
- **Budget reduced.** The full run used 3 rounds x 3 candidates, not the spec's 8 x 3.
  Candidates went from 2 to 3 after the pilots and before the full run (LIMITS.md). No
  threshold changed.
- **Quota.** November's work used four Groq accounts. Groq applies limits per organization,
  so check its terms before doing that again. A paid tier is the clean way to run this.
- **The gate split was reused.** The repair agent never saw gate ads, but its input was tuned
  between runs after looking at gate outcomes. No test score was used for tuning.
- **Pilot logs were not kept.** Only the full run's 9 patches are in `docs/results/`. The pilot
  figures come from notes made at the time.
- **One model family.** The generator, repair agent, and reviewer are all gpt-oss, so they
  may share blind spots (EVAL_SPEC 7.9).
- **The test split was scored once** (v000 = final). Any further full run must pass
  `--reuse-test`, and its report says so.
- **The two-word quote rule came later.** It was added on 2026-12-25. The saved December scores are the
  same under it. The November and test replies were not saved, so those scores can't be re-checked.
- **Spot-check by chat.** The 15/15 result was given in chat and recorded in
  `data/spotcheck.md` by Claude.
