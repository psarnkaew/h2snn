# Step 2C results (15 runs, lab) — raw facts

**Date:** 2026-12-05 (JST). **Executor:** Model Session (Claude Code). Raw facts only; no conclusions and no new proposals.

## 1. Code and tests

| item | fact |
|---|---|
| branch / commit | `wp-v4-lean`, `428fae50c942da3b3468e658af5305d03a4476fe` (parent `d0e62d9`), pushed |
| change 1 | `model.label_dropout` (float, default 0.2, validated in [0, 1), in `V4_LEAN_KEYS` so a default value is stripped from the fingerprint, ignored when `use_label_reuse` is false). `TypeSpecificNodeEncoder.forward` now applies `self.dropout(hidden)` first and then adds `F.dropout(label_encoder(label_full), label_dropout, training)`; the label input is no longer added before GELU / `encoder_dropout`. With `label_encoder` None or `label_full` None the path is the one of `d0e62d9` (the dropout is applied to the same tensor). |
| change 2 | `model.featureless_init: "type_only"`: a featureless type reads its type vector only (`GELU(q_t)`), no `nn.Embedding` (the slot is `nn.Identity`). I also changed the model's routing so that an all-featureless graph uses the node encoder for every `featureless_init` other than `"embedding"` (before: for `hybrid_d3` only). |
| new tests | 2 (the order asked for 1): `test_label_signal_is_added_after_encoder_dropout` (the ordered test: `encoder_dropout` 0.99, `label_dropout` 0.0, non-zero `label_encoder.weight`, zero raw features: the label rows differ from the no-label output and the other rows do not) and `T4bTypeOnlyTests` (the featureless type's `h0` equals `GELU(q_t)`; no embedding-row parameters; finite logits). The second test is mine, not in the order. |
| lab CPU unit tests (Slurm 20183, same 3 files as before: `test_v4_lean`, `test_card23`, `test_anchored_solve`) | 47 tests, OK. No existing test had to be changed. |
| bit-identity vs `fe25277` | not re-run for `428fae5` (the order did not ask; the Step 2B check was on `d0e62d9`). |

## 2. How the 15 runs were executed

- Lab Slurm: array job 20184, tasks 1–15, `%2`, `--time=02:00:00`, `--exclude=g3an01,g2n01` (`g2n01` excluded by me as in Step 2B), gated on the test job (`afterok:20183`). All 15 runs finished with exit 0.
- GPU used: **TITAN RTX** for all 15 runs (from `run_info.json`). Times are lab times, not H100.
- Configurations: each run starts from the Step 2B lab configuration of the same cell (which is the T-control best configuration plus the Step 2B arm switches) and changes only what the order's table lists: `L_B_postdrop` = Step 2B `L_B` + `label_dropout: 0.2` (explicit); `LP_d32_wd08` = Step 2B `LP_A` with `d` 32, `encoder_dropout` 0.3, `weight_decay` 0.8 (lr 5e-4, `input_dropout` 0.35, `lp_shared_head`, distmult unchanged); `LP_d32_noemb` = `LP_d32_wd08` + `featureless_init: type_only`.
- **Fact that differs from the order's wording:** the order says a 93 % `encoder_dropout` destroyed the label signal on IMDB. In the IMDB T-control configuration used here `encoder_dropout` is **0.393**, and `input_dropout`/others are as in the Step 2B file. (ACM's T-control `encoder_dropout` was not looked at in this step.)
- No sweep, no extra arm. Seeds 0–4 for each arm. Selection metric as in Step 2B (NC `val_smoothed_score`, LP `val_auroc`); the test column is not used for selection.

## 3. Results

Values are ×100. Val = selection metric; test = `test_macro_f1` (NC) or `test_random_auroc` (LP). "Train metric at best epoch": NC macro-F1, LP AUROC, both read from the run's `metrics.jsonl` at `best_epoch`. "Last epoch run" is the last epoch with a training record (the early-stopping point). Step 2B and T-control rows are repeated from `step2b_results_2026-12-04.md` for side-by-side reading.

| cell | arm | n | val mean ± std | test mean ± std (not used for selection) | per-seed val | per-seed test | best epochs | train loss at best epoch | train metric at best epoch (NC: macro-F1; LP: AUROC) | last epoch run |
|---|---|---|---|---|---|---|---|---|---|---|
| imdb | T-control (val-selected finals) | 5 | 65.96 ± 1.10 | 64.51 ± 0.67 | 67.79 64.95 66.06 65.71 65.32 | 65.59 64.51 63.77 64.51 64.18 | 40 49 56 78 54 | n/a | n/a | n/a |
| imdb | Step 2B L_B | 5 | 64.71 ± 1.36 | 63.36 ± 1.49 | 63.91 62.72 65.30 65.82 65.82 | 62.36 61.33 64.87 63.74 64.52 | 79 74 70 69 53 | 0.237 0.314 0.356 0.249 0.396 | 84.69 77.33 73.97 81.89 69.92 | 119 114 110 109 93 |
| imdb | Step 2C L_B_postdrop | 5 | 66.06 ± 0.99 | 64.15 ± 0.85 | 66.31 64.82 66.61 65.30 67.27 | 63.92 64.12 64.49 62.95 65.26 | 91 66 77 82 72 | 0.327 0.407 0.355 0.195 0.356 | 74.26 68.27 72.50 87.78 73.57 | 131 106 117 122 112 |
| imdb | best own baseline (rerun) | - | - | 67.56 | - | - | - | - | - | - |
| imdb_ma | T-control (val-selected finals) | 5 | 71.71 ± 2.39 | 70.54 ± 2.29 | 73.70 67.75 73.40 72.27 71.44 | 72.66 66.82 72.14 70.54 70.52 | 160 283 171 150 214 | n/a | n/a | n/a |
| imdb_ma | Step 2B LP_A | 5 | 65.19 ± 0.45 | 64.45 ± 0.31 | 64.65 64.86 65.40 65.26 65.80 | 64.58 63.94 64.48 64.77 64.48 | 19 21 18 12 12 | 0.374 0.379 0.401 0.495 0.472 | 92.15 91.89 90.73 84.19 86.10 | 59 61 58 52 52 |
| imdb_ma | Step 2C LP_d32_wd08 | 5 | 67.96 ± 0.89 | 67.29 ± 1.22 | 68.85 67.26 66.84 68.78 68.06 | 68.40 66.90 66.20 68.76 66.20 | 36 59 31 28 48 | 0.508 0.432 0.497 0.490 0.462 | 83.96 89.37 84.25 84.96 87.16 | 76 99 71 68 88 |
| imdb_ma | Step 2C LP_d32_noemb | 5 | 68.11 ± 1.02 | 66.81 ± 0.83 | 68.41 69.36 66.72 67.52 68.55 | 67.53 67.67 65.86 66.06 66.92 | 32 121 26 109 102 | 0.464 0.272 0.499 0.264 0.244 | 87.59 96.06 84.58 96.25 96.76 | 72 161 66 149 142 |
| imdb_ma | best own baseline (rerun) | - | - | 78.86 | - | - | - | - | - | - |

### Arithmetic differences (test mean, ×100)

| cell | arm | test mean | Δ vs T-control | Δ vs best own baseline |
|---|---|---|---|---|
| imdb | Step 2C L_B_postdrop | 64.15 | −0.36 | −3.41 |
| imdb | (Step 2B L_B, for reference) | 63.36 | −1.15 | −4.20 |
| imdb_ma | Step 2C LP_d32_wd08 | 67.29 | −3.25 | −11.57 |
| imdb_ma | Step 2C LP_d32_noemb | 66.81 | −3.73 | −12.05 |
| imdb_ma | (Step 2B LP_A, for reference) | 64.45 | −6.09 | −14.41 |

Val means: imdb `L_B_postdrop` 66.06 vs T-control 65.96 (Δ +0.10); imdb_ma `LP_d32_wd08` 67.96 and `LP_d32_noemb` 68.11 vs T-control 71.71 (Δ −3.75, −3.60).

### Runtime and memory (lab, TITAN RTX)

```
runtime L_B_postdrop: mean 679 s, max peak allocated 2.93 GiB, gpu ['NVIDIA TITAN RTX']
runtime LP_d32_wd08: mean 143 s, max peak allocated 1.51 GiB, gpu ['NVIDIA TITAN RTX']
runtime LP_d32_noemb: mean 194 s, max peak allocated 1.50 GiB, gpu ['NVIDIA TITAN RTX']
total 5080 s = 1.41 GPU-hours over 15 runs
```

## 4. Freebase (TSUBAME job 9689990)

Not finished. At 2026-12-05 20:37 JST `qstat` shows job 9689990 (10 tasks, `h_rt` 2:00:00, submitted 13:12) still `qw`; no task has started and there is no result directory. Left running as ordered; nothing appended.
