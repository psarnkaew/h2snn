# Step 3-Fix results: `Exp_diag_v2` (explicit path-sheaf with the init / GELU / dynamic-map fixes), 2026-12-06

Executor report, raw facts only. 20 of 20 runs done (lab Slurm array 20242, all COMPLETED, exit 0). Nothing here is a conclusion; the Orchestrator reads the numbers.

## 1. Code and test

- Branch `wp-v5-explicit`, commit **540dc91ad5f3605c7d7473b1e5dfa7a80fa95fe5** (`540dc91`, parent `d2daeb0`), pushed. Only `H2S-NN/src/models/explicit_sheaf.py` changed.
- The three fixes, as ordered:
  1. Identity-centred map init: the final `nn.Linear` of every edge-map MLP has zero weight and bias; maps are `tanh(2.0 + raw)` (diag) / `tanh(2.0 * I_2 + raw)` (general2); `W_t` is `nn.init.eye_` (no bias). At init every diag map is `tanh(2)` = 0.964; read-back of `mean|s-1|` on the unit-test fixture at init: 0.036 (diag) and 0.018 (general2, mean over the 4 block entries, the off-diagonals being 0).
  2. GELU outside the update: `x = gelu(LN((1 - alpha) x + alpha h0 - eta_t * Dropout(Delta_hat(x W_t))))`.
  3. The edge-map MLP of layer t reads `X^(t)` (the layer input), not `h0`.
- Unchanged from Step 3 (not in the order): the face weights `w_f = sigmoid(gate(Dropout(latent)))` still read `h0` (one shared `PathEncoder`); path transport and degree use the maps of the layer (so they follow `X^(t)` too).
- `python -m unittest tests.test_explicit_sheaf` on lab CPU: `Ran 3 tests in 6.235s  OK` (the three tests unchanged).
- Added a read-only analysis hook (`record_activity`, `last_activity` in `ExplicitPathSheafEncoder`); it is off in training.

## 2. Execution

- Lab Slurm array **20242**, `--array=1-20%2`, `--exclude=g3an01,g2n01`, `--time=01:30:00`; files under `/mnt/data/peeradon/h2snn-out/winplan_v4lean/step3fix/` (cfg, runs, logs, `list.txt`, `activity.json`). Checkout `/mnt/data/peeradon/h2snn-runs/540dc91ad5f3605c7d7473b1e5dfa7a80fa95fe5/H2S-NN`.
- GPU: NVIDIA TITAN RTX only (g2tn01). Non-zero exits 0; no OOM, no traceback, no timeout (longest run 3,764 s of the 5,400 s limit). Total 20,470 s = 5.69 GPU-hours.
- Only `Exp_diag_v2` was run; `Exp_gen2_v2` was not (as ordered).
- Configs, as ordered: the T-control config of each cell (the Step 2B lab config with the v4-lean keys removed) with only `propagation explicit_anchored`, `explicit_map_type diag`, `explicit_layers 4`, `explicit_alpha_init 0.2`, `explicit_layer_dropout 0.3` set on the three NC cells. IMDB M-A LP: T-control LP config with `propagation explicit_anchored`, `explicit_map_type diag`, `explicit_layers 4`, `explicit_alpha_init 0.2`, `explicit_layer_dropout 0.3`, `lp_shared_head true`, `decoder_type distmult`, `d 64`, `lr 1e-3`, `input_dropout 0.35`, `encoder_dropout 0.2`, `weight_decay 1e-2`, `wisp_max_length 3`, `wisp_walks_per_anchor 16`.
- Facts about the NC configs actually used (T-control's own values, so they differ from the Step 3 `Exp_diag` runs, which used d 128, lr 1e-3, input_dropout 0.35, encoder_dropout 0.5, weight_decay 1e-3, wisp 3/16 on every NC cell):

| cell | d | lr | encoder_dropout | input_dropout | classifier_dropout | weight_decay | ema_decay | wisp_max_length / walks |
|---|---|---|---|---|---|---|---|---|
| ACM | 32 | 0.00637 | 0.805 | 0.679 | 0.042 | 1e-3 | 0.9 | 5 / 64 |
| DBLP | 64 | 0.00072 | 0.796 | 0.690 | 0.724 | 1e-3 | 0.0 | 4 / 64 |
| IMDB | 256 | 0.00815 | 0.393 | 0.857 | 0.326 | 1e-3 | 0.9 | 4 / 8 |
| IMDB M-A LP | 64 | 0.001 | 0.2 | 0.35 | 0.1 | 1e-2 | none | 3 / 16 |

## 3. Results (x100; test not used for selection)

Best own baselines (rerun, from the order): ACM 93.13, DBLP 94.87, IMDB 67.56, IMDB M-A 78.86. NC metric macro-F1 (val = `val_smoothed_score`); LP AUROC (val `val_auroc`, test `test_random_auroc`).

| cell | arm | n | seeds done | val mean ± std | test mean ± std (not used for selection) | per-seed val | per-seed test | best epochs | last epoch run | runtime s (per seed) | peak VRAM GiB (per seed) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| acm | v3b T-control (val-selected finals) | 5 | 0-4 | 95.34 ± 0.75 | 93.10 ± 0.65 | 96.07 94.84 95.38 94.36 96.06 | 92.62 93.40 93.44 92.23 93.82 | 39 41 31 24 49 | n/a | n/a | n/a |
| acm | Exp_diag_v2 | 5 | 0,1,2,3,4 | 93.49 ± 0.80 | 92.22 ± 0.27 | 93.21 93.28 92.49 94.64 93.81 | 92.22 92.35 91.85 92.56 92.12 | 23 72 27 32 34 | 63 112 67 72 74 | 310 535 334 354 369 | 2.03 2.03 2.03 2.03 2.03 |
| acm | best own baseline (rerun) | - | - | - | 93.13 | - | - | - | - | - | - |
| dblp | v3b T-control (val-selected finals) | 5 | 0-4 | 95.06 ± 0.99 | 94.37 ± 0.18 | 96.61 94.09 95.30 94.37 94.96 | 94.26 94.22 94.39 94.30 94.68 | 80 69 82 91 78 | n/a | n/a | n/a |
| dblp | Exp_diag_v2 | 5 | 0,1,2,3,4 | 90.47 ± 1.22 | 89.98 ± 1.18 | 90.03 89.72 92.55 89.55 90.48 | 89.42 88.85 91.54 89.19 90.92 | 185 142 289 176 312 | 225 182 329 216 352 | 2412 1996 3580 2315 3764 | 4.16 4.16 4.16 4.15 4.16 |
| dblp | best own baseline (rerun) | - | - | - | 94.87 | - | - | - | - | - | - |
| imdb | v3b T-control (val-selected finals) | 5 | 0-4 | 65.96 ± 1.10 | 64.51 ± 0.67 | 67.79 64.95 66.06 65.71 65.32 | 65.59 64.51 63.77 64.51 64.18 | 40 49 56 78 54 | n/a | n/a | n/a |
| imdb | Exp_diag_v2 | 5 | 0,1,2,3,4 | 63.05 ± 0.84 | 61.26 ± 0.45 | 63.85 62.32 62.59 64.08 62.43 | 60.77 61.52 61.13 61.90 60.96 | 26 35 35 39 40 | 66 75 75 79 80 | 412 472 473 497 504 | 2.73 2.73 2.73 2.72 2.72 |
| imdb | best own baseline (rerun) | - | - | - | 67.56 | - | - | - | - | - | - |
| imdb_ma | v3b T-control (val-selected finals) | 5 | 0-4 | 71.71 ± 2.39 | 70.54 ± 2.29 | 73.70 67.75 73.40 72.27 71.44 | 72.66 66.82 72.14 70.54 70.52 | 160 283 171 150 214 | n/a | n/a | n/a |
| imdb_ma | Exp_diag_v2 | 5 | 0,1,2,3,4 | 70.59 ± 0.42 | 69.62 ± 0.87 | 71.01 70.42 69.95 70.80 70.79 | 70.56 68.64 68.81 69.79 70.31 | 110 73 76 59 54 | 150 113 116 99 94 | 559 421 437 371 356 | 1.73 1.73 1.72 1.73 1.73 |
| imdb_ma | best own baseline (rerun) | - | - | - | 78.86 | - | - | - | - | - | - |

Differences of the mean test (arithmetic only, x100):

| cell | v2 - T-control | v2 - best baseline | v2 - Step 3 `Exp_diag` (different config, see §2) |
|---|---|---|---|
| ACM | -0.88 | -0.91 | +4.48 (87.74 -> 92.22) |
| DBLP | -4.39 | -4.89 | +5.50 (84.48 -> 89.98) |
| IMDB | -3.25 | -6.30 | +1.06 (60.20 -> 61.26) |
| IMDB M-A LP | -0.92 | -9.24 | +2.18 (67.44 -> 69.62) |

Facts read off the tables: mean val of `Exp_diag_v2` vs T-control val: ACM 93.49 vs 95.34, DBLP 90.47 vs 95.06, IMDB 63.05 vs 65.96, IMDB M-A 70.59 vs 71.71. The order's reference `h0_only = 87.94` on ACM (not measured by me): `Exp_diag_v2` ACM test 92.22. DBLP runs are long: best epochs 142-312, last epochs 182-352, runtimes 1,996-3,764 s (mean 2,813 s), against 5-9 minutes (310-559 s) for the other cells; no run reached the 500-epoch limit.

## 4. Learned scalars at the best checkpoint

alpha = sigmoid(theta_alpha); eta_t = sigmoid(theta_eta_t); gamma_t = softplus(theta_gamma_t); beta = softmax(w_layer), index 0 on `h0`, 1..4 on the layer outputs. Initial values: alpha 0.2, eta 0.5, gamma 0.5, beta 0.2 each.

| cell | arm | seed | alpha | eta_0..3 | gamma_0..3 | beta_0..4 | ckpt epoch |
|---|---|---|---|---|---|---|---|
| acm | Exp_diag_v2 | 0 | 0.106 | 0.559 0.569 0.669 0.681 | 0.794 0.834 0.787 0.834 | 0.139 0.152 0.139 0.234 0.336 | 23 |
| acm | Exp_diag_v2 | 1 | 0.102 | 0.450 0.608 0.623 0.679 | 3.014 3.615 3.017 3.361 | 0.288 0.222 0.048 0.175 0.267 | 72 |
| acm | Exp_diag_v2 | 2 | 0.121 | 0.547 0.528 0.657 0.705 | 1.103 0.964 0.965 0.835 | 0.111 0.194 0.135 0.201 0.359 | 27 |
| acm | Exp_diag_v2 | 3 | 0.100 | 0.494 0.566 0.658 0.764 | 1.047 1.336 1.157 1.227 | 0.168 0.148 0.130 0.225 0.329 | 32 |
| acm | Exp_diag_v2 | 4 | 0.107 | 0.500 0.601 0.701 0.757 | 1.090 1.321 1.198 1.258 | 0.165 0.181 0.129 0.198 0.328 | 34 |
| dblp | Exp_diag_v2 | 0 | 0.066 | 0.508 0.654 0.675 0.810 | 1.165 1.105 1.165 0.213 | 0.053 0.105 0.056 0.216 0.569 | 185 |
| dblp | Exp_diag_v2 | 1 | 0.079 | 0.517 0.693 0.748 0.780 | 0.858 1.017 0.965 0.335 | 0.060 0.115 0.075 0.275 0.476 | 142 |
| dblp | Exp_diag_v2 | 2 | 0.053 | 0.511 0.705 0.626 0.788 | 1.809 1.994 2.052 0.083 | 0.035 0.048 0.028 0.184 0.705 | 289 |
| dblp | Exp_diag_v2 | 3 | 0.063 | 0.518 0.689 0.686 0.795 | 1.067 1.140 1.194 0.183 | 0.053 0.085 0.058 0.260 0.544 | 176 |
| dblp | Exp_diag_v2 | 4 | 0.047 | 0.522 0.671 0.636 0.806 | 2.107 2.241 2.248 0.048 | 0.033 0.050 0.026 0.186 0.706 | 312 |
| imdb | Exp_diag_v2 | 0 | 0.170 | 0.418 0.411 0.385 0.538 | 0.521 0.511 0.563 0.315 | 0.109 0.197 0.228 0.184 0.282 | 26 |
| imdb | Exp_diag_v2 | 1 | 0.179 | 0.422 0.360 0.327 0.537 | 0.408 0.587 0.531 0.302 | 0.080 0.207 0.168 0.286 0.259 | 35 |
| imdb | Exp_diag_v2 | 2 | 0.173 | 0.386 0.350 0.290 0.575 | 0.566 0.335 0.343 0.342 | 0.059 0.185 0.212 0.306 0.238 | 35 |
| imdb | Exp_diag_v2 | 3 | 0.148 | 0.335 0.367 0.291 0.485 | 0.553 0.533 0.729 0.456 | 0.066 0.144 0.179 0.355 0.256 | 39 |
| imdb | Exp_diag_v2 | 4 | 0.146 | 0.369 0.342 0.314 0.514 | 0.467 0.493 0.681 0.538 | 0.053 0.112 0.241 0.323 0.271 | 40 |
| imdb_ma | Exp_diag_v2 | 0 | 0.064 | 0.495 0.588 0.609 0.621 | 0.433 1.298 0.955 0.691 | 0.037 0.034 0.027 0.252 0.650 | 110 |
| imdb_ma | Exp_diag_v2 | 1 | 0.091 | 0.506 0.535 0.581 0.646 | 0.443 0.463 0.473 0.457 | 0.059 0.053 0.059 0.302 0.527 | 73 |
| imdb_ma | Exp_diag_v2 | 2 | 0.082 | 0.510 0.555 0.598 0.646 | 0.438 0.865 0.793 0.521 | 0.048 0.047 0.041 0.309 0.554 | 76 |
| imdb_ma | Exp_diag_v2 | 3 | 0.082 | 0.503 0.567 0.609 0.657 | 0.709 1.005 1.002 0.378 | 0.057 0.054 0.062 0.345 0.482 | 59 |
| imdb_ma | Exp_diag_v2 | 4 | 0.086 | 0.522 0.578 0.596 0.655 | 0.574 0.926 0.920 0.372 | 0.055 0.060 0.060 0.351 0.474 | 54 |

## 5. Map activity `mean(|s - 1|)`

Read-only, one evaluation forward per run (CPU, `activity.py`, Slurm job 20262): the best checkpoint's weights, the run's own config and seed (the evaluation graph and WISP draw are rebuilt from the seed, not the exact draw of the run), the maps of layer t taken from `X^(t)`; mean over facts, channels and both sides (`F_src`, `F_tgt`) of `|s - 1|`. Init value 0.036 (all maps at tanh(2)). A value of 2 would mean every map at -1.

| cell | seed | layer 0 | layer 1 | layer 2 | layer 3 | mean of layers |
|---|---|---|---|---|---|---|
| acm | 0 | 0.098 | 0.173 | 0.162 | 0.179 | 0.153 |
| acm | 1 | 0.302 | 0.316 | 0.280 | 0.348 | 0.311 |
| acm | 2 | 0.098 | 0.159 | 0.148 | 0.205 | 0.153 |
| acm | 3 | 0.149 | 0.189 | 0.191 | 0.182 | 0.178 |
| acm | 4 | 0.125 | 0.265 | 0.273 | 0.284 | 0.237 |
| acm | **mean of seeds** | 0.154 | 0.221 | 0.211 | 0.240 | 0.206 |
| dblp | 0 | 0.169 | 0.376 | 0.388 | 0.454 | 0.347 |
| dblp | 1 | 0.113 | 0.238 | 0.278 | 0.378 | 0.252 |
| dblp | 2 | 0.201 | 0.420 | 0.514 | 0.632 | 0.442 |
| dblp | 3 | 0.112 | 0.354 | 0.375 | 0.446 | 0.322 |
| dblp | 4 | 0.200 | 0.377 | 0.488 | 0.574 | 0.410 |
| dblp | **mean of seeds** | 0.159 | 0.353 | 0.409 | 0.497 | 0.354 |
| imdb | 0 | 0.065 | 0.044 | 0.048 | 0.058 | 0.054 |
| imdb | 1 | 0.063 | 0.045 | 0.092 | 0.044 | 0.061 |
| imdb | 2 | 0.044 | 0.059 | 0.051 | 0.088 | 0.060 |
| imdb | 3 | 0.105 | 0.042 | 0.060 | 0.071 | 0.070 |
| imdb | 4 | 0.045 | 0.056 | 0.063 | 0.048 | 0.053 |
| imdb | **mean of seeds** | 0.064 | 0.049 | 0.063 | 0.062 | 0.059 |
| imdb_ma | 0 | 0.347 | 0.423 | 0.386 | 0.454 | 0.402 |
| imdb_ma | 1 | 0.326 | 0.314 | 0.374 | 0.383 | 0.349 |
| imdb_ma | 2 | 0.292 | 0.403 | 0.334 | 0.333 | 0.340 |
| imdb_ma | 3 | 0.292 | 0.369 | 0.349 | 0.374 | 0.346 |
| imdb_ma | 4 | 0.265 | 0.395 | 0.351 | 0.348 | 0.340 |
| imdb_ma | **mean of seeds** | 0.304 | 0.380 | 0.359 | 0.378 | 0.355 |

## 6. Runtime and memory

acm Exp_diag_v2: mean 380 s/run, max peak 2.03 GiB
dblp Exp_diag_v2: mean 2813 s/run, max peak 4.16 GiB
imdb Exp_diag_v2: mean 472 s/run, max peak 2.73 GiB
imdb_ma Exp_diag_v2: mean 429 s/run, max peak 1.73 GiB
total 20470 s = 5.69 GPU-hours over 20 runs; gpus ['NVIDIA TITAN RTX']; nonzero exits 0

Runtime = wall seconds per run, 2 runs sharing the array. Peak VRAM = `torch.cuda.max_memory_allocated` of the run (GiB).

## 7. Not done

`Exp_gen2_v2`, no tuning, no other arm (as ordered). Stopping for the Orchestrator's next order.
