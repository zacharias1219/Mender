# AGENTS.md: Mender (Self-Repairing Eval Harness v1)

Shared instructions for every coding agent in this repo (Claude Code reads them through
`CLAUDE.md`). The specs are the source of truth: `docs/PRD.md`, `docs/EVAL_SPEC.md`,
`docs/ARCHITECTURE.md`, `docs/BUILD_STEPS.md`. If this file and a spec disagree, the spec
wins. Fix this file in the same change.

## Working rules (non-negotiable)

1. **Plain Python 3, standard library only.** No pip installs, no `requirements.txt`, and no
   `requests`, `openai`, `groq`, `pydantic`, or `pytest`. HTTP uses `urllib.request`, tests
   use `unittest`.
2. **No agentic framework.** No LangChain, LlamaIndex, DSPy, CrewAI, AutoGen, or agent
   SDKs. The repair agent makes plain chat-completion calls with no tools (G11).
3. **Make the smallest change that works.** Build only what the current build step needs.
   No speculative abstractions, config systems, plugins, or extra files. Prefer one
   function to a class, and one file to a package.
4. **Never print, log, cache, or commit a secret.** `GROQ_API_KEY` is read from the
   environment at call time and only placed in the `Authorization` header. Never echo
   it, never put it in an error message, and never write it to `runs/`, cache entries,
   or logs. Before every commit, run `git diff --cached | grep -E 'gs[k]_[A-Za-z0-9]{20,}'`. It must
   print nothing (G10). Never type the key prefix literally in a tracked file.
5. **Verify with a real run before saying anything is done.** "Done" means the step's
   acceptance commands in `docs/BUILD_STEPS.md` were run here and their output was seen.
   Unit tests alone don't count for checks that call the API. Report failures as they
   happened, with the output.
6. **Fix the code, never the check.** Never loosen a threshold after seeing a result.
   Never skip or disable a test to get green. Steps run in order 1 to 5, and a step
   starts only once the previous one passes.
7. **Never touch the test split outside the final step of `run.py run`.** No ad-hoc
   test scoring, no peeking at test text while tuning (G7).
8. **The human approves what is theirs:** `prompts/v000.json`, `LIMITS.md` values, the
   `data/spotcheck.md` verdicts, and any edit to the baseline prompt. Agents prepare these
   files, and Richard signs off on them.

## Project in brief

- Goal: a demo where an LLM proposes reviewer-prompt patches and a deterministic gate
  admits only patches that improve held-out results with no confirmed regression.
- Reviewer: `openai/gpt-oss-20b`, which reads a synthetic telehealth ad and returns
  `{"violations":[{"rule","evidence_quote","severity"}]}`. Severity is never scored.
- Repair agent and data generator: `openai/gpt-oss-120b`.
- API: Groq, OpenAI-compatible, `POST https://api.groq.com/openai/v1/chat/completions`.
- Rules R1 to R6 (closed list): missing_disclosure, regulatory_claim, absolute_safety,
  testimonial, false_urgency, cure_claim. Full definitions are in `docs/EVAL_SPEC.md` §2.
- Dataset: 90 ads (train 36, gate 27, test 27), clean ads 10/8/8. The constraints C1 to C8
  are in EVAL_SPEC §3. The frozen `data/dataset.jsonl` is committed and its sha256 is
  checked at every run start (G9).

## Key constants (from the specs, don't change silently)

| Constant | Value |
|---|---|
| Gate F1 gain / TP-pair gain | >= +0.03 / >= +2 |
| Confirmation | 2 cache-bypassed re-queries, loss counts if it fails 2 of 3 |
| Baseline scorings | 3 on train and gate; F1 against the middle run, G2/G3 protect what all 3 got right |
| Winner stability rerun | gate split, cache bypassed, up to 3 reruns per round |
| ROUNDS / CANDIDATES | spec 8 / 3; `run.py` has 3 / 3 (change only via LIMITS.md, before a full run) |
| Stop | 8 rounds, or 3 consecutive all-rejected rounds. Abort on hash mismatch or 3 consecutive exhausted API calls |
| Repair prechecks | locked `output_format` byte-identical, growth <= 25% vs baseline, no 6-word run copied from any dataset ad |
| Repair context | train only: largest cluster (all of them when tied), up to 12 failures and 4 clean ads judged correctly, train scores of rejected patches, plus reason codes |
| Repair round | 3 drafts x 3 patches, up to 2 corrections each, rehearsed by 120b on those train ads; best 3 are tested |
| Order of tests | failing train ads, rest of train (micro F1 must rise), then gate |
| Reason codes | `precheck_failed`, `no_f1_gain`, `parse_failures`, `rule_recall_drop`, `case_regression`, `unstable_on_rerun` |
| Shortcut audit | keyword-baseline micro F1 < 0.70 on gate and on test |
| Spot-check | >= 14 of 15 correct |
| Baseline headroom | train micro F1 in [0.35, 0.80], largest failure cluster >= 3 cases |
| Parse failures | <= 5% |
| Metrics | 3 decimals, with counts beside them |

Quote matching: the quote is a verbatim substring of the ad AND overlaps a labeled span
(containment, or at least half of the shorter span's tokens shared) AND shares at least 2 whole
words with it (every word of a one-word span; Richard, 2026-12-25). The keyword audit is exempt
from the word minimum. A correct rule with a bad quote counts as 1 FP plus 1 FN.

## Layout (repo root = `selfrepair/` in ARCHITECTURE §6)

`groq_client.py gen_data.py evaluate.py repair.py gate.py run.py report.py demo.py power.py` sit at the
root. `power.py` simulates how often the gate approves patches of known effect (offline). `demo.py` scripts both models for a keyless run and stamps its output SIMULATED. Then: `prompts/v000.json` (sections `role`, `rule_definitions`, `decision_rules`,
and `output_format`, which is locked), `data/` (dataset, `test_ledger.json`,
`spotcheck.md`), `tests/` (offline, no key), `LIMITS.md`, `docs/`, `runs/<timestamp>/`
(gitignored).

`site/` is the results site (static, published as an artifact). `site/build_data.py` writes
`site/data.js` from the records, `tests/test_site.py` checks that the page still matches them,
and `site/art/weave.html` renders the images in `site/img/`. GSAP and Lenis load from a CDN in
the page only; the harness stays standard library.

## Environment facts (learned in this cloud container)

- Python 3.13. Outbound HTTPS goes through an agent proxy. `SSL_CERT_FILE` is already set,
  so `urllib` works as is. Don't disable TLS verification.
- **Cloudflare blocks Python's default `User-Agent`** with `403 error code: 1010`. Every
  request must send a custom one, such as `User-Agent: mender-selfrepair/1`. With it, Groq
  answers normally (401 without a key).
- Key handling (in place since 2026-11-08): cloud sessions run on the personal "Mender"
  environment. Its network secret for `api.groq.com` is added to requests by the proxy, so
  the real key never enters the container. Run live commands with
  `GROQ_API_KEY=proxy-injected`. The value only gets the client past its check, and the
  proxy replaces the header. For G10, scan for key-shaped strings:
  `grep -rlE 'gs[k]_[A-Za-z0-9]{20,}|Bearer' runs data cache` must print nothing. On a
  local machine with a real key in the shell, also run the literal
  `grep -r "$GROQ_API_KEY"` check.
- GitHub: `gh api` (REST) works. `gh pr` and other GraphQL-backed commands are refused.
- Groq limits on 2026-12-25, per model: 100 requests/day, 200K tokens/day, 8K tokens/minute. They
  refill steadily (one request per 14.4 minutes), not at midnight. Check
  `python groq_client.py --ping` before planning a run; LIMITS.md has the arithmetic.
- The container is ephemeral. Anything worth keeping must be committed and pushed.
  `runs/` isn't committed, so copy the final `REPORT.md` and `report.svg` into
  `docs/results/` (Step 5).

## Decisions and interpretations

- **C6** (strict, Richard, 2026-11-08): two ads are near-duplicates if they share any 8-gram
  of lowercased word tokens, or have token-set Jaccard >= 0.6.
- **R1 notice (b)**: any mention of a prescription or prescribing triggers it, even with no
  named drug. This is how the frozen labels were built.
- **N1** is the single `near_miss` ad in each held-out split.
- **Typography**: ads, quotes, and copy checks are folded to ASCII (`evaluate.ASCII`) before
  matching.
- **An invalid reviewer reply is a failed case**, even on a clean ad (ARCHITECTURE §7).
- **G5 reruns G1 and G4 only.** A fresh rerun is one noisy sample, and G2/G3 are defined
  "after confirmation", so they are not re-applied to it.
- **Abort rule 4** counts single API calls in a row. A non-retryable error (such as a bad
  key) aborts at once.
- **Test ledger**: a repeat run is refused before its first call. Both entries are written
  together, after both prompts are scored, so an abort in between stays resumable.
- **No retry until it passes**: a patch already rejected against the current prompt fails the
  precheck.
- **Why early patches failed**: up to 12/2026 the agent saw 5 of 12 failures, none about price, so
  it wrote prescription-only R1 patches, which cause false alarms. R1 needs all three notices.
- **`role` is not patchable**: a reworded role cannot state a rule and only added false alarms.
- **Repair wording**: the model overshoots any length it is given, so limits are stated at
  75% of the real budget. Asking it to name notices, not list sample phrases, keeps it clear
  of the copy check. Compare wordings on train data and 120b alone, before spending gate calls.
- **Noise**: v000 re-scored fresh gave gate F1 0.744, then 0.773 minutes later (0.667 in
  November). Read any single F1 difference under about 0.05 as noise.
- **Three baseline scorings** (Richard, 2026-12-25): with one scoring, a simulated full R1 fix passed the
  gate 10% to 66% of the time; with three, 52% to 77%, and bad patches still under 1% (`power.py`).
  Extra scorings live in `cache/scoring2` and `cache/scoring3`, so they resume. Thresholds are unchanged.

## Git

- Repo `zacharias1219/Mender`. Cloud sessions develop on their assigned `claude/...`
  branch and push only there. Open a PR only when Richard asks.
- Commit messages are short and imperative. Never commit `runs/`, caches, env files, or keys.

## Status log (update at the end of every work session)

| Date | Step | State |
|---|---|---|
| 2026-11-08 | 1-3 | Done. Dataset frozen (sha256 c6cc2e21...). v000 cut to terse rule definitions, with Richard's approval, for headroom |
| 2026-11-08 | 4 | Full run 20261108T152027Z: S1, S1a-c, S3, S4 FAIL, the rest PASS. 33 patches, 0 approved. Evidence in docs/results/ |
| 2026-11-08 | 5 | README and PR 1 merged into main |
| 2026-12-24 | review | Five sub-agent reviews, including mutation tests of the fixes. Fixed the defects pinned in tests/test_run.py, improved the repair input, re-measured v000 (docs/results/2026-12-24-remeasure), corrected README and the public report page |
| 2026-12-25 | quality | Added demo.py, CI (checks.yml), one-line CLI errors, a C2 check that the held-out near-miss ad carries its notices, and tests for the 31 of 36 planted bugs the suite had missed. Regenerated docs/results/REPORT.md and criteria.txt from the saved numbers. No threshold, dataset, prompt, or scoring change |
| 2026-12-25 | site | Results site added in `site/`, built from recorded runs with no Groq calls. The older public report page is unchanged until Richard has seen this one |
| 2026-12-25 | repair | Rebuilt the repair step on train data only (all failures shown, 3 drafts, rehearsal, train before gate). One drafted patch, scored live on 10 ads v000 gets wrong in train, got 8 right (also under the two-word quote rule). No gate score yet |
| 2026-12-25 | scoring | Quotes must share 2 whole words with the labeled span (Richard's choice). PRs 3, 4 and 5 merged at Richard's request |
| 2026-12-25 | playbook | Took Mender through Richard's project playbook. Added power.py, a cost line in REPORT.md, and three baseline scorings before patches are judged (Richard's choice). No Groq calls. Thresholds, dataset, prompt, and quote scoring unchanged |

## Open items

1. **S1 is not met.** Needs a full run with the improved repair input: about 530 reviewer
   calls, so 5 to 6 days at 100/day or a paid Groq tier. v000 is in the test ledger, so use
   `--reuse-test`. A pilot on 2026-12-24/25 scored 3 patches
   before quota ran out; all 3 lowered gate F1, so the new input is not shown to help. The repair
   step was rebuilt on 2026-12-25 (see the status log); its first pilot waits for quota.
2. Scores recorded before 2026-12-25 predate the two-word quote rule. The three saved December score
   files score the same under it. The November and test replies were not saved, so those can't be re-scored.
3. EVAL_SPEC §7.9: consider a generator from another model family.
