# Step 2B results — INTERIM (60 of 70 runs; Freebase pending)

**Date:** 2026-12-05 (JST). **Executor:** Model Session (Claude Code). **Raw facts only; no conclusions are drawn here.**
**Status:** the 60 small runs (ACM, DBLP, IMDB NC; IMDB M–A LP) are finished. The 10 Freebase runs are submitted to TSUBAME (job 9689990, 10 tasks, `gpu_1`, `h_rt` 2:00:00) and were all still `qw` (not started) at the time of writing; they will be appended when they finish.

## 1. Code and tests

| item | fact |
|---|---|
| branch / commit | `wp-v4-lean`, `d0e62d9bca4775bede382ef9b3fdf76b29f65766` (from v3b `fe25277`); all 60 runs used this commit |
| first test run (commit `cb38c5c`, TSUBAME job 9683432) | 3 problems: 2 were mine (a missing import in `tests/test_v4_lean.py`; the trainer read `cfg.model` directly while the `test_card23` stub has no `.model`) and 1 was `test_v3b_golden` (751 differing tensors vs the stored capture) |
| fix | `d0e62d9`: `getattr(getattr(cfg, "model", None), ...)` in the trainer, import added in the test |
| bit-identity vs `fe25277` (TSUBAME CPU job 9689758, on `d0e62d9`) | golden: 1,282 tensors in 23 configurations, differing: none; mb0: 136 tensors, differing: none; state_xcheck: 5 cases, differing: none (the same result was also obtained on `cb38c5c`) |
| unit tests, TSUBAME `cpu_4` (job 9689758) | `test_v4_lean`, `test_card23`, `test_anchored_solve`: 45 tests, OK |
| unit tests, lab CPU (Slurm 20112, node g3an01, CPU only) | same 3 files: 45 tests, OK |
| `test_v3b_golden` | not part of the final test run (accepted as known by the Orchestrator). I did NOT re-run it on `fe25277` itself (that job, 9689636, was cancelled); the statement that `fe25277` fails it comes from the Orchestrator / `docs/H2S-NN_v4_stage1_report.md` §4. |

## 2. How the 60 runs were executed (deviations from the order, stated)

- Lab Slurm (author lifted the lab ban for these runs): job 20113, array 1–60, `%2` (at most 2 GPUs at a time), `--time=04:00:00`, `--exclude=g3an01,g2n01`. **`g2n01` (2080 Ti, 11 GB) was excluded by me in addition to the ordered `g3an01`**, to avoid OOM; the order did not name it.
- GPU types actually used (from `run_info.json`): **TITAN RTX × 55, RTX 3090 × 5**. Wall-clock times below are lab times, not H100 times.
- Data: the lab data directory has the same `PROVENANCE.md` md5 as the TSUBAME data (checked); the configs are the 60 TSUBAME-validated files with only `output_dir` changed.
- Each run: one process, `scripts/train_h2snn.py --config ...` through `run_one.py`; seeds 0–4; no sweep, no extra arm, no tuning.
- Failures: none (60 of 60 exit 0, `best_test_metrics.json` present).
- Hyperparameters of the arms: every cell starts from the T-control best configuration (`V4lean/base/<cell>.json`, selected with the Stage 1b `select_best` rule from `V4/tune4/T-control/<cell>`) and the arm's switches from the order are applied on top. For LP the order's `LP_A` settings (lp_shared_head, distmult, d 128, input_dropout 0.35, encoder_dropout 0.5, weight_decay 0.1, lr 5e-4) **override** the corresponding T-control values; the other T-control LP values (for example the path settings) are kept. I did not list which T-control LP values the override replaced, so the size of the LP difference to T-control is not written down here.

## 3. Results (5 seeds each)

Columns: val = the selection metric (NC: `val_smoothed_score` ×100; LP: `val_auroc` ×100); test = `test_macro_f1` (NC) or `test_random_auroc` (LP) ×100, not used for selection. T-control rows are the val-selected final seeds 0–4 of the Stage 1b T-control run (`V4/tune4/T-control/<cell>/results_v4.jsonl`). The "best own baseline" values are the numbers given in the order (ACM 93.13, DBLP 94.87, IMDB 67.56, IMDB M–A 78.86).

| cell | arm | n | val mean ± std | test mean ± std (not used for selection) | per-seed test | per-seed val | best epochs |
|---|---|---|---|---|---|---|---|
| acm | T-control (val-selected finals) | 5 | 95.34 ± 0.75 | 93.10 ± 0.65 | 92.62 93.40 93.44 92.23 93.82 | 96.07 94.84 95.38 94.36 96.06 | 39 41 31 24 49 |
| acm | L_B | 5 | 95.20 ± 0.66 | 93.29 ± 0.51 | 92.96 93.03 93.38 92.94 94.14 | 94.67 94.43 95.54 96.07 95.29 | 126 53 39 22 45 |
| acm | L_BC | 5 | 95.50 ± 0.39 | 93.44 ± 0.36 | 93.16 93.22 93.78 93.16 93.88 | 95.54 95.47 94.96 96.07 95.46 | 46 43 42 32 45 |
| acm | L_BCD | 5 | 95.44 ± 0.66 | 93.28 ± 0.46 | 93.34 92.56 93.34 93.33 93.85 | 96.07 94.99 95.50 94.58 96.07 | 67 84 37 43 32 |
| acm | best own baseline | - | - | 93.13 | - | - | - |
| dblp | T-control (val-selected finals) | 5 | 95.06 ± 0.99 | 94.37 ± 0.18 | 94.26 94.22 94.39 94.30 94.68 | 96.61 94.09 95.30 94.37 94.96 | 80 69 82 91 78 |
| dblp | L_B | 5 | 95.57 ± 1.17 | 94.30 ± 0.28 | 94.56 93.88 94.30 94.55 94.24 | 95.88 93.51 96.23 95.94 96.29 | 103 94 96 98 88 |
| dblp | L_BC | 5 | 95.40 ± 1.08 | 94.32 ± 0.22 | 94.57 94.00 94.37 94.43 94.23 | 95.61 93.51 95.98 95.77 96.13 | 103 93 96 97 93 |
| dblp | L_BCD | 5 | 95.12 ± 0.84 | 94.33 ± 0.20 | 94.18 94.28 94.39 94.64 94.14 | 95.82 94.58 94.10 94.99 96.11 | 82 107 94 85 88 |
| dblp | best own baseline | - | - | 94.87 | - | - | - |
| imdb | T-control (val-selected finals) | 5 | 65.96 ± 1.10 | 64.51 ± 0.67 | 65.59 64.51 63.77 64.51 64.18 | 67.79 64.95 66.06 65.71 65.32 | 40 49 56 78 54 |
| imdb | L_B | 5 | 64.71 ± 1.36 | 63.36 ± 1.49 | 62.36 61.33 64.87 63.74 64.52 | 63.91 62.72 65.30 65.82 65.82 | 79 74 70 69 53 |
| imdb | L_BC | 5 | 64.68 ± 1.34 | 63.33 ± 1.67 | 62.18 61.16 65.22 63.50 64.57 | 64.88 62.35 65.09 65.31 65.76 | 82 73 77 81 57 |
| imdb | L_BCD | 5 | 65.92 ± 0.99 | 64.24 ± 1.06 | 65.08 64.73 63.81 62.57 64.99 | 66.82 65.67 65.33 64.73 67.04 | 108 49 91 63 87 |
| imdb | best own baseline | - | - | 67.56 | - | - | - |
| imdb_ma | T-control (val-selected finals) | 5 | 71.71 ± 2.39 | 70.54 ± 2.29 | 72.66 66.82 72.14 70.54 70.52 | 73.70 67.75 73.40 72.27 71.44 | 160 283 171 150 214 |
| imdb_ma | LP_A | 5 | 65.19 ± 0.45 | 64.45 ± 0.31 | 64.58 63.94 64.48 64.77 64.48 | 64.65 64.86 65.40 65.26 65.80 | 19 21 18 12 12 |
| imdb_ma | LP_AC | 5 | 65.20 ± 0.47 | 64.44 ± 0.32 | 64.56 63.91 64.48 64.78 64.50 | 64.64 64.84 65.40 65.28 65.81 | 19 21 18 12 12 |
| imdb_ma | LP_ACD | 5 | 63.40 ± 0.37 | 62.47 ± 0.46 | 62.48 61.76 62.42 62.63 63.04 | 63.12 63.08 63.27 63.52 63.99 | 14 109 14 15 16 |
| imdb_ma | best own baseline | - | - | 78.86 | - | - | - |

### Differences (arithmetic only, test mean)

| cell | arm | test mean | T-control test mean | Δ vs T-control | best own baseline | Δ vs best baseline |
|---|---|---|---|---|---|---|
| acm | L_B | 93.29 ± 0.51 | 93.10 | +0.19 | 93.13 | +0.16 |
| acm | L_BC | 93.44 ± 0.36 | 93.10 | +0.34 | 93.13 | +0.31 |
| acm | L_BCD | 93.28 ± 0.46 | 93.10 | +0.18 | 93.13 | +0.15 |
| dblp | L_B | 94.30 ± 0.28 | 94.37 | -0.07 | 94.87 | -0.57 |
| dblp | L_BC | 94.32 ± 0.22 | 94.37 | -0.05 | 94.87 | -0.55 |
| dblp | L_BCD | 94.33 ± 0.20 | 94.37 | -0.04 | 94.87 | -0.54 |
| imdb | L_B | 63.36 ± 1.49 | 64.51 | -1.15 | 67.56 | -4.20 |
| imdb | L_BC | 63.33 ± 1.67 | 64.51 | -1.18 | 67.56 | -4.23 |
| imdb | L_BCD | 64.24 ± 1.06 | 64.51 | -0.27 | 67.56 | -3.32 |
| imdb_ma | LP_A | 64.45 ± 0.31 | 70.54 | -6.09 | 78.86 | -14.41 |
| imdb_ma | LP_AC | 64.44 ± 0.32 | 70.54 | -6.10 | 78.86 | -14.42 |
| imdb_ma | LP_ACD | 62.47 ± 0.46 | 70.54 | -8.07 | 78.86 | -16.39 |

### Learned α at the best checkpoint (arms with `multiscale_readout`)

```
alpha (min/mean/max over the d channels at the best checkpoint): cell arm seed | alpha_low min mean max | alpha_high min mean max
acm L_BC s0 | 0.984 1.071 1.129 | -0.164 -0.088 0.024
acm L_BC s1 | 0.980 1.071 1.140 | -0.154 -0.091 -0.016
acm L_BC s2 | 0.969 1.060 1.137 | -0.155 -0.091 -0.018
acm L_BC s3 | 0.965 1.054 1.119 | -0.117 -0.066 0.050
acm L_BC s4 | 0.961 1.058 1.143 | -0.151 -0.076 -0.010
acm L_BCD s0 | 0.930 1.081 1.193 | -0.169 -0.089 0.052
acm L_BCD s1 | 0.931 1.102 1.220 | -0.215 -0.105 0.035
acm L_BCD s2 | 0.971 1.055 1.140 | -0.143 -0.081 -0.007
acm L_BCD s3 | 0.943 1.067 1.151 | -0.149 -0.090 -0.012
acm L_BCD s4 | 0.981 1.057 1.113 | -0.115 -0.069 -0.008
dblp L_BC s0 | 0.953 1.036 1.090 | -0.091 -0.060 -0.032
dblp L_BC s1 | 0.961 1.035 1.082 | -0.077 -0.056 -0.032
dblp L_BC s2 | 0.957 1.034 1.086 | -0.087 -0.056 -0.027
dblp L_BC s3 | 0.956 1.028 1.084 | -0.088 -0.058 -0.037
dblp L_BC s4 | 0.961 1.037 1.079 | -0.081 -0.057 -0.025
dblp L_BCD s0 | 0.968 1.022 1.076 | -0.071 -0.046 0.000
dblp L_BCD s1 | 0.961 1.041 1.100 | -0.093 -0.064 -0.034
dblp L_BCD s2 | 0.963 1.030 1.082 | -0.082 -0.055 -0.019
dblp L_BCD s3 | 0.964 1.030 1.080 | -0.082 -0.050 -0.022
dblp L_BCD s4 | 0.963 1.031 1.079 | -0.082 -0.051 -0.020
imdb L_BC s0 | 0.825 1.034 1.344 | -0.379 -0.101 0.053
imdb L_BC s1 | 0.869 1.033 1.432 | -0.435 -0.086 0.131
imdb L_BC s2 | 0.835 1.021 1.346 | -0.441 -0.119 0.094
imdb L_BC s3 | 0.886 1.037 1.408 | -0.460 -0.115 0.085
imdb L_BC s4 | 0.908 1.012 1.200 | -0.238 -0.059 0.124
imdb L_BCD s0 | 0.851 1.038 1.371 | -0.469 -0.114 0.095
imdb L_BCD s1 | 0.833 1.003 1.193 | -0.211 -0.045 0.109
imdb L_BCD s2 | 0.879 1.039 1.412 | -0.407 -0.118 0.094
imdb L_BCD s3 | 0.840 1.009 1.210 | -0.223 -0.052 0.116
imdb L_BCD s4 | 0.855 1.026 1.312 | -0.404 -0.122 0.090
imdb_ma LP_AC s0 | 0.987 0.996 1.015 | -0.020 -0.013 0.000
imdb_ma LP_AC s1 | 0.988 0.997 1.018 | -0.023 -0.014 0.002
imdb_ma LP_AC s2 | 0.989 0.996 1.017 | -0.021 -0.012 0.003
imdb_ma LP_AC s3 | 0.989 0.994 1.008 | -0.013 -0.009 0.004
imdb_ma LP_AC s4 | 0.990 0.996 1.012 | -0.013 -0.009 0.003
imdb_ma LP_ACD s0 | 0.988 0.994 1.013 | -0.015 -0.010 0.006
imdb_ma LP_ACD s1 | 0.990 1.033 1.090 | -0.099 -0.053 -0.013
imdb_ma LP_ACD s2 | 0.989 0.992 1.004 | -0.015 -0.011 0.002
imdb_ma LP_ACD s3 | 0.988 0.994 1.012 | -0.016 -0.010 0.005
imdb_ma LP_ACD s4 | 0.987 0.993 1.012 | -0.016 -0.011 0.001
```
(No α value was reported for the C-arms of Freebase; Freebase has not finished.)

### Runtime and memory (lab, per arm, mean of 5 runs)

| cell | arm | mean wall s | max peak allocated GiB | max peak reserved GiB |
|---|---|---|---|---|
| acm | L_B | 1086 | 2.70 | 3.54 |
| acm | L_BC | 798 | 2.70 | 3.60 |
| acm | L_BCD | 955 | 2.71 | 3.61 |
| dblp | L_B | 911 | 5.15 | 5.54 |
| dblp | L_BC | 916 | 5.15 | 5.56 |
| dblp | L_BCD | 882 | 5.15 | 5.56 |
| imdb | L_B | 611 | 2.93 | 3.31 |
| imdb | L_BC | 634 | 2.94 | 3.34 |
| imdb | L_BCD | 687 | 2.96 | 3.36 |
| imdb_ma | LP_A | 259 | 3.89 | 4.78 |
| imdb_ma | LP_AC | 258 | 3.90 | 4.78 |
| imdb_ma | LP_ACD | 333 | 3.92 | 4.78 |

Total over the 60 runs: 41,657 s = 11.57 GPU-hours (two runs at a time, so about 5.8 h of wall clock per GPU). Per-run values are in each run's `run_info.json` under `/mnt/data/peeradon/h2snn-out/winplan_v4lean/runs/`.

## 4. Freebase (pending)

- 10 runs (`L_D` × 5 seeds, `L_BCD` × 5 seeds), TSUBAME job 9689990, list `t4_list_step2b_freebase.txt`, commit `d0e62d9`, one run per task. At the time of writing all 10 tasks were `qw`.
- **Note on the control configuration:** the Freebase base configuration is built from `configs/experiments/freebase_h2snn_v3b.yaml` with the values from the order (wisp length 3, 16 walks per anchor, d 64, encoder dropout 0.5, lr 3e-3, weight decay 1e-4, 500 epochs, patience 40). The Stage 1b card-D Freebase configuration is different (d 16, lr 0.0098, weight decay 0.01, l_max 5, r 64, with keys that were removed since). I used the order's list; the Freebase arms are therefore not the same configuration as the card-D control.

## 5. Questions for the Orchestrator

1. Freebase: wait for TSUBAME job 9689990 (queue time unknown; the first test job on `gpu_1` waited about 14 h), or run the 10 Freebase runs on the lab as well (author's lifted ban covers only the 60 small runs)?
2. LP arms: the order's `LP_A` settings replace several T-control tuned LP values (see section 2). Do you want the exact diff of the two LP configurations written down?
3. `test_v3b_golden`: do you want me to run it once on `fe25277` to confirm the failure directly?
