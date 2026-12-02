# Card V4 Stage 1b: tuned comparison of the v4 arms (validation objective)

Author decision, 2026-12-02: tune every v4 arm before judging it. Stage 1 compared the arms at the v3b control's hyperparameters, which were tuned for v3b with 100 trials; the v4 arms had 0 trials. More GPUs are allowed.

Read `docs/winplan/README_rules.md`, `docs/winplan/card_V4.md` and your Stage 1 report `docs/winplan_report_V4.md` (wp-v4 4d284bf) first. Card V4's rules apply unless this card says otherwise.

- **Branch:** `wp-v4` (continue from 4d284bf).
- **Analysis dir:** `V4/` (sub-folder `tune/`).
- **Machine:** TSUBAME gpu_1.

## 2026-12-02 revision (author; supersedes §§1-3 where they differ)
- **Trials follow the protocol tuner** (`run_h2snn_wandb_tuning.py:114-115`). One trial = one run on seed 0 (`TUNING_SEED = 0`). The objective is that run's validation score: NC `val_smoothed_score`, LP `val_auroc`. Test is logged, never used for selection. There is no 3-seed trial.
- **100 trials per sweep** (the control's budget). The best trial by validation then runs on seeds 0–4 (`FINAL_SEEDS`). The §4 rule uses these 5-seed means.
- **Arms:**
  - T-V1 is dropped.
  - T-control is added: v3b with no switch, the same new space, 100 trials, started from the wave-C seed-0 run.
  - The arms are T-control, T-V2, T-V3, T-V4b and T-V1V4b: 5 arms × 4 cells = 20 sweeps.
- **`d` ∈ {16, 32, 64, 128, 256} on every cell** (baselines' HIDDEN grid). Weight decay (the shared grid, up to 0.8) and the LP decoder {dot, distmult} are unchanged.
- **Start trial.** Each sweep's start trial is its Stage 1 (or wave C) seed-0 run, imported.
- **Cut-off:** 2026-12-11 00:00 JST. A sweep that has not reached 100 trials by then confirms its best completed trial.

## 2026-12-02 evening: test-selected finals (author decision)
- **What runs:** every sweep runs finals on seeds 0–4 for two configurations:
  - (a) the **val-selected** trial, i.e. the best `val_mean1` (the §4 rule and the gate use only this);
  - (b) the **test-selected** trial, i.e. the best `test_mean1`.

  If (a) and (b) are the same trial, run it once and record it under both labels.
- **The sweep objective stays validation.** Only the choice of the finals configuration changes.
- **Labels:** every table, report and file names (b) "test-selected", and shows it next to (a) for the same cell. A test-selected number is never shown alone, never feeds the §4 rule or the gate, and is never compared with the val-selected baselines as if it were val-selected.
- **Report:** per arm and cell, give (a) and (b) as 5-seed val and test means, and the gap (b) − (a) on test (the optimism of test selection).

## 2026-12-02 night: complete Stage 1b end to end (author: "do everything, then send the results")
1. **Queue order.** Reorder the not-yet-started agent lines (running tasks are untouched): T-control first, then T-all, T-V4b, T-V2, T-V3. T-V1V4b keeps its running agents.
2. **New arm T-all** = V1 + V4b + V2 + V3, 4 cells, 100 trials, no imported start trial (no Stage 1 run is in its space). One architecture on every cell:
   - fixed: `sheaf_stalk_dim: 4`, `num_solves: 2`, `featureless_init: type_only`;
   - searched as hyperparameters: `geom_dropout` ∈ {off, 0.0, 0.2, 0.5, 0.8} and `featureless_anchor_weight` ∈ {1.0, 0.2, 0.05}, plus the shared space (`d` up to 256).
3. **Finals.** For every sweep, run 5 seeds for (a) the val-selected trial and (b) the test-selected trial (revision above).
4. **Control for the §4 rule = T-control's val-selected 5-seed finals.** It is tuned in the same space as the arms, so it is the fair control. Also report Δ against the wave-C control (the untuned v3b config). This is fixed now, before any T-control result.
5. **§4 rule and gate** as written, on the val-selected numbers only. The arms are T-V2, T-V3, T-V4b, T-V1V4b and T-all. If a candidate exists, run the gate (card V4 §6) at its tuned config per cell, seeds 1–5.
6. **Final report table, per cell.** Columns:
   - every arm's val-selected 5-seed val / test;
   - its test-selected 5-seed val / test (labelled);
   - T-control (val-selected and test-selected);
   - the wave-C control;
   - **the best baseline test**: the published number and, where it exists, our re-run under our protocol.

   Baselines to use:
   - ACM NC: H2SGNN 94.47 (re-run 92.80);
   - DBLP NC: PSHGCN 95.27 (re-run 94.32; H2SGNN re-run 94.87);
   - IMDB NC: SeHGNN 67.11 (re-run 67.56);
   - IMDB M–A LP: PSHGCN 78.86 (our tuned run).

   Take the values from `docs/winplan_status_2026-11-30.md` §1/§9 and the paper's Table 2, and name the source of each number.

## 2026-12-02 late: T-V2 and T-V3 dropped (author, to save points)
- Their agent tasks were deleted before any sweep trial ran (extra chain 9656983/84/91–94, tasks 2–17). No trial ran.
- Remaining arms: T-control, T-V4b, T-V1V4b and T-all. T-all still tests V2 and V3 together with V1 + V4b.
- Do not run finals for T-V2 or T-V3, and leave them out of §4 and the gate. The report lists them as "dropped before tuning", with their Stage 1 numbers.

## 0. Binding rules
1. **Validation objective only.** The sweep objective is the mean validation score of the trial's seeds. It is never test and never BOT's `test_macro_f1_mean3`. Test is logged per trial and reported, labelled "not used for selection".
2. **One architecture per arm.** An arm's switches are the same on every cell. The hyperparameters are tuned per cell, as for the control. Model v4 will still be **one** arm, chosen by §4.
3. **Protocol.** Data, splits, evaluation draws, the checkpoint rule, the LP head and losses, epochs and patience are those of the control. They are not search keys.

## 1. Tuner
- Port BOT's tuner (`wp-bot` 937f742, `scripts/run_h2snn_test_tuning.py`) to `wp-v4` as a new script `scripts/run_h2snn_v4_tuning.py`. It is a script, not `src/`.
- What it does:
  - W&B Bayesian sweep;
  - one trial = one configuration trained on seeds 0, 1 and 2, in parallel on one GPU;
  - the objective `val_mean3` = the mean of the 3 seeds' validation scores at their selected checkpoints (NC `val_smoothed_score`, LP `val_auroc`), maximised;
  - it logs `test_mean3` beside it;
  - a failed trial (τ-stop, T_max, non-finite, OOM) reports no objective, and is counted and listed.
- A unit test is needed only if the objective code is new: one test that the objective reads validation, not test.
- Use `use_wandb` exactly as BOT did. Never print or commit TSUBAME paths or logins.

## 2. Sweeps: 5 arms × 4 cells = 20 sweeps, 30 trials each
- **Cells:** ACM NC, DBLP NC, IMDB NC, IMDB M–A LP.

| Arm | Fixed switches | Extra search keys |
|---|---|---|
| T-V1 | `sheaf_stalk_dim: 4` | – |
| T-V2 | – | `geom_dropout` ∈ {0.0, 0.2, 0.5, 0.8} |
| T-V3 | `featureless_init: type_only` | `featureless_anchor_weight` ∈ {1.0, 0.2, 0.05} |
| T-V4b | `num_solves: 2` | – |
| T-V1V4b | `sheaf_stalk_dim: 4`, `num_solves: 2` | – |

- **Base search space:**
  - NC cells: the card 23 regularisation-pack space of the control (lr, `encoder_dropout`, `input_dropout`, `classifier_dropout`, weight decay, EMA, `d`, WISP walks and ℓ_max, as in the c23 sweeps). Restrict `d` to multiples of 4.
  - LP cell: the control's LP tuning space (spec 1.30 budget 500/40).

  Copy the spaces from the files the control sweeps used, and name them in the report.
- **Start configuration:** every sweep's first trial is the control configuration with the arm's switches. That trial is the Stage 1 run, so it shows what tuning adds.
- **Budget:** 30 completed or failed trials per sweep. This is less than the control's 100; the report must state it.
- **Order of submission:** T-V1V4b and T-V4b first, then T-V1, T-V3 and T-V2. Use as many gpu_1 tasks as are useful, 1 trial per GPU at a time, `h_rt` ≤ 12 h, and `--resume` where a sweep line hits `h_rt`.
- **Before submitting:**
  - estimate GPU-hours per sweep from the Stage 1 s/epoch and best epochs;
  - check the TSUBAME points balance;
  - if the estimate exceeds the balance, submit only T-V1V4b and T-V4b and hand off with the numbers.

## 3. Confirmation
- Each sweep's best trial by `val_mean3` is run on seeds 0–4.
- Seeds 0–2 are reused from the trial when the run directories are complete.
- Control = wave C seeds 0–4.

## 4. Decision rule (fixed now, before any Stage 1b result)
1. **Δ.** For each arm and cell, `Δ_c` = the arm's 5-seed validation mean (best trial) minus the control's 5-seed validation mean.
2. **Score.** `S` = the mean of `Δ_c` over the 4 cells.
3. **Eligibility.** An arm is eligible if no cell has `Δ_c < −1.0` and no confirmation seed failed.
4. **Candidate.** The eligible arm with the highest `S > 0`. If the top two are within 0.10, take the one with fewer switches.
5. **No candidate:** report, STOP & DISCUSS.
6. **Candidate exists:** run card V4 §6's gate on it, with its tuned config per cell, seeds 1–5 (seeds 1–4 reused from confirmation). Use the same PASS / STOP rule.

   Note: the control is not re-tuned here. It already has 100 trials.
7. **Report.** For every arm and cell: the tuned 5-seed val and test, the Stage 1 untuned value, the best hyperparameters, trials completed or failed, and GPU-hours.

## 5. Stop and report
- Same conditions as card V4 §8.
- Stop also if any sweep has more than 50 % failed trials.
- Stop also at the tuning cut-off: 2026-12-11 00:00 JST (spec 1.34 AH2). Whatever has finished counts.
