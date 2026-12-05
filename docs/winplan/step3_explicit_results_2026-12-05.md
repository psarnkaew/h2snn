# Step 3 results (final): explicit multi-layer anchored path-sheaf, 2026-12-05

Executor report, raw facts only. All 40 runs done (lab Slurm array 20199, 40 of 40 COMPLETED, exit 0). Nothing here is a conclusion; the Orchestrator reads the numbers.

## 1. Code and sanity tests

- Branch `wp-v5-explicit` from `wp-v4-lean` 428fae5. Commit **d2daeb07b3d01725f7bcea43cdd9adac930c1612** (`d2daeb0`), pushed to origin.
- New: `H2S-NN/src/models/explicit_sheaf.py` (`ExplicitPathSheafEncoder`), `H2S-NN/tests/test_explicit_sheaf.py`. Changed: `src/configs/config.py` (`propagation` accepts `explicit_anchored`; keys `explicit_map_type`, `explicit_layers`, `explicit_alpha_init`, `explicit_layer_dropout`, all in `V4_LEAN_KEYS` at their defaults so fingerprints of other configs are unchanged), `src/models/h2snn_model.py` (branch in `encode`; `node_to_edge` is None under the explicit propagation).
- Sanity test output (lab CPU, `python -m unittest tests.test_explicit_sheaf`): `Ran 3 tests in 6.646s  OK`.
  1. diag forward+backward finite, NC and LP fixtures, arms `full` and `no_path_cells`.
  2. general2 forward+backward finite, same fixtures; closed-form 2x2 `A^-1/2`: `A^-1/2 A A^-1/2 = I_2` to 1e-5 on 64 random SPD matrices.
  3. default `propagation: anchored` untouched: same parameter names (no `explicit*`), `node_to_edge` present, explicit keys stripped from the fingerprint payload.
- `tests/test_v4_lean.py` also run after the change: 20 tests OK. No full suite, no golden (as ordered).

## 2. Execution

- Lab Slurm array **20199**, `--array=1-40%2`, `--exclude=g3an01,g2n01`, `--time=02:00:00`; `list.txt`, cfg, runs and logs under `/mnt/data/peeradon/h2snn-out/winplan_v4lean/step3/`. Checkout `/mnt/data/peeradon/h2snn-runs/d2daeb07b3d01725f7bcea43cdd9adac930c1612/H2S-NN`.
- GPUs used: NVIDIA TITAN RTX (g2tn01) and NVIDIA GeForce RTX 3090 (g3n01). Non-zero exits: 0. No OOM and no traceback in any log. Total 28,090 s = 7.80 GPU-hours (the order estimated 20-30 minutes).
- Tasks 1 and 2 (ACM `Exp_diag` seeds 0 and 1) started on g2tn01 at 21:43, were requeued by Slurm after about a minute (cause unknown to me); they ran later in the array and completed (their partial first logs were overwritten).
- Config per run: the Step 2B T-control config of the cell (lab `cfg/L_B/<cell>` for the NC cells, `cfg/LP_A/imdb_ma` for LP, with the v4-lean keys removed) with only the keys of the order's table overwritten: `propagation explicit_anchored`, `explicit_map_type`, `explicit_layers 4`, `explicit_layer_dropout 0.3`, `explicit_alpha_init 0.2`, `d` (Exp_diag 128 NC / 64 LP; Exp_gen2 64 NC / 32 LP), `lr 1e-3`, `input_dropout 0.35`, `encoder_dropout` (0.5 NC / 0.2 LP), `weight_decay` (1e-3 NC / 1e-2 LP), `wisp_max_length 3`, `wisp_walks_per_anchor 16`, `feature_normalization none`; LP only: `lp_shared_head true`, `decoder_type distmult`. Everything the order does not list stays at the T-control value (e.g. `classifier_dropout`: ACM 0.042, DBLP 0.724, IMDB 0.326, IMDB M-A 0.1; `ema_decay`: ACM 0.9, DBLP 0.0, IMDB 0.9; `checkpoint_smoothing 5` and `eval_draws 8` on NC; `epochs 500`, patience 40, `scalar_lr_scale 10`, adamw, no scheduler).
- Fact: the T-control imdb_ma config that these runs replace had `wisp_max_length` 2 and `wisp_walks_per_anchor` 64; here 3 and 16, as ordered.
- `featureless_init` stays `embedding` (the default; not set in the configs).

## 3. Implementation details the order did not fix (my choices, for the Orchestrator to confirm or change)

1. The edge-map MLP of every layer reads `h0` (the node-encoder output) of both endpoints plus the relation embedding, not `X^(t)`. Per-layer MLP weights, shared relation embedding.
2. One `PathEncoder` and gate is shared across the L layers (the existing `H2SNN.path_encoder`, `path_gate`); `w_f = sigmoid(gate(Dropout(latent)))`, times `m_f`. The gate bias keeps the existing init `log(0.5)`, so the initial `w_f` is about 0.33 before `m_f` (ACM epoch 0: `path_w_mean` 0.023, `path_w_max` 0.249, both including `m_f`).
3. Self-inverse relations: `F_tgt` of such a fact is the first-block output of the MLP on the swapped endpoints; other relations use both blocks of one MLP call.
4. `alpha`, `eta_t`, `gamma_t`, `w_layer` are in the optimizer's scalar group (`lr * scalar_lr_scale` = 1e-2, no weight decay), the convention of `theta_tau`.
5. Epsilon 1e-4 is added to the total degree in both map types; diag `D^-1/2 = rsqrt(max(D, 1e-4))`.
6. Activation checkpointing per layer (`model.checkpointing`, default true).
7. Evaluation uses the existing trainer path (ema, `eval_draws 8` on NC unchanged); there is no solver and no warm start.

## 4. Results so far (x100; test not used for selection)

Best own baselines (rerun, from the order): ACM 93.13, DBLP 94.87, IMDB 67.56, IMDB M-A 78.86. NC metric: macro-F1 (val = `val_smoothed_score`); LP: AUROC (val `val_auroc`, test `test_random_auroc`). Per-seed lists follow the order of the "seeds done" column.

All 8 (cell, arm) pairs have 5 seeds (0-4). `Exp_diag`: d 128 NC / 64 LP; `Exp_gen2`: d 64 NC / 32 LP.

| cell | arm | n | seeds done | val mean ± std | test mean ± std (not used for selection) | per-seed val | per-seed test | best epochs | last epoch run | runtime s (per seed) | peak VRAM GiB (per seed) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| acm | v3b T-control (val-selected finals) | 5 | 0-4 | 95.34 ± 0.75 | 93.10 ± 0.65 | 96.07 94.84 95.38 94.36 96.06 | 92.62 93.40 93.44 92.23 93.82 | 39 41 31 24 49 | n/a | n/a | n/a |
| acm | Exp_diag | 5 | 0,1,2,3,4 | 91.83 ± 0.90 | 87.74 ± 0.67 | 92.10 92.75 92.25 91.67 90.38 | 88.76 87.69 87.25 87.95 87.07 | 92 43 27 66 24 | 132 83 67 106 64 | 599 386 402 587 302 | 3.28 3.28 3.28 3.28 3.28 |
| acm | Exp_gen2 | 5 | 0,1,2,3,4 | 91.53 ± 0.44 | 87.42 ± 1.04 | 91.84 91.85 90.87 91.28 91.83 | 87.37 88.40 85.76 87.38 88.20 | 32 60 24 31 32 | 72 100 64 71 72 | 885 1198 789 856 886 | 3.42 3.42 3.42 3.42 3.42 |
| acm | best own baseline (rerun) | - | - | - | 93.13 | - | - | - | - | - | - |
| dblp | v3b T-control (val-selected finals) | 5 | 0-4 | 95.06 ± 0.99 | 94.37 ± 0.18 | 96.61 94.09 95.30 94.37 94.96 | 94.26 94.22 94.39 94.30 94.68 | 80 69 82 91 78 | n/a | n/a | n/a |
| dblp | Exp_diag | 5 | 0,1,2,3,4 | 83.60 ± 1.00 | 84.48 ± 0.32 | 84.02 83.12 84.79 83.91 82.15 | 84.41 84.04 84.41 84.65 84.88 | 42 114 41 45 42 | 82 154 81 85 82 | 415 783 414 435 425 | 2.99 3.00 3.00 2.99 2.99 |
| dblp | Exp_gen2 | 5 | 0,1,2,3,4 | 83.14 ± 0.62 | 83.56 ± 0.19 | 82.14 83.16 83.13 83.80 83.48 | 83.68 83.82 83.39 83.52 83.37 | 52 58 53 60 45 | 92 98 93 100 85 | 1024 1115 1035 1137 947 | 2.88 2.88 2.88 2.88 2.88 |
| dblp | best own baseline (rerun) | - | - | - | 94.87 | - | - | - | - | - | - |
| imdb | v3b T-control (val-selected finals) | 5 | 0-4 | 65.96 ± 1.10 | 64.51 ± 0.67 | 67.79 64.95 66.06 65.71 65.32 | 65.59 64.51 63.77 64.51 64.18 | 40 49 56 78 54 | n/a | n/a | n/a |
| imdb | Exp_diag | 5 | 0,1,2,3,4 | 60.64 ± 0.62 | 60.20 ± 0.49 | 60.42 59.93 60.36 60.95 61.53 | 60.32 59.74 60.65 60.68 59.64 | 53 50 66 56 108 | 93 90 106 96 148 | 441 430 504 460 695 | 2.16 2.16 2.16 2.16 2.15 |
| imdb | Exp_gen2 | 5 | 0,1,2,3,4 | 60.60 ± 1.45 | 60.15 ± 0.51 | 62.65 59.19 60.61 61.26 59.28 | 59.91 60.61 60.70 59.48 60.04 | 52 64 64 94 120 | 92 104 104 134 160 | 861 949 971 1220 1481 | 1.95 1.95 1.95 1.95 1.95 |
| imdb | best own baseline (rerun) | - | - | - | 67.56 | - | - | - | - | - | - |
| imdb_ma | v3b T-control (val-selected finals) | 5 | 0-4 | 71.71 ± 2.39 | 70.54 ± 2.29 | 73.70 67.75 73.40 72.27 71.44 | 72.66 66.82 72.14 70.54 70.52 | 160 283 171 150 214 | n/a | n/a | n/a |
| imdb_ma | Exp_diag | 5 | 0,1,2,3,4 | 68.74 ± 0.95 | 67.44 ± 0.55 | 68.14 69.18 70.20 68.31 67.87 | 67.41 66.97 68.38 67.23 67.19 | 76 67 112 73 91 | 116 107 152 113 131 | 440 408 562 429 482 | 1.73 1.73 1.73 1.73 1.73 |
| imdb_ma | Exp_gen2 | 5 | 0,1,2,3,4 | 68.22 ± 0.89 | 67.34 ± 1.20 | 68.44 69.57 67.43 68.27 67.39 | 68.19 68.83 66.24 67.40 66.05 | 46 102 46 43 56 | 86 142 86 83 96 | 543 906 545 525 619 | 1.55 1.55 1.54 1.55 1.54 |
| imdb_ma | best own baseline (rerun) | - | - | - | 78.86 | - | - | - | - | - | - |

Differences of the mean test (arithmetic only, x100):

| cell | Exp_diag - T-control | Exp_diag - best baseline | Exp_gen2 - T-control | Exp_gen2 - best baseline |
|---|---|---|---|---|
| ACM | -5.36 | -5.39 | -5.68 | -5.71 |
| DBLP | -9.89 | -10.39 | -10.81 | -11.31 |
| IMDB | -4.31 | -7.36 | -4.36 | -7.41 |
| IMDB M-A LP | -3.10 | -11.42 | -3.20 | -11.52 |

Facts read off the tables: the explicit runs' mean val is below the T-control val in every cell (ACM 91.83 / 91.53 vs 95.34; DBLP 83.60 / 83.14 vs 95.06; IMDB 60.64 / 60.60 vs 65.96; IMDB M-A 68.74 / 68.22 vs 71.71). On DBLP, `Exp_diag` val (83.60) is below its test (84.48), the reverse of the T-control (95.06 val, 94.37 test). Best epochs are 24-120 (median about 55) with the run stopping 40 epochs later; no run reached the 500-epoch limit.

## 5. Learned scalars at the best checkpoint

Read from `checkpoints/best.pt` of each run: alpha = sigmoid(theta_alpha); eta_t = sigmoid(theta_eta_t); gamma_t = softplus(theta_gamma_t); beta = softmax(w_layer), index 0 on `h0`, 1..4 on the layer outputs. Initial values: alpha 0.2, eta 0.5, gamma 0.5, beta 0.2 each.

| cell | arm | seed | alpha | eta_0..3 | gamma_0..3 | beta_0..4 | ckpt epoch |
|---|---|---|---|---|---|---|---|
| acm | Exp_diag | 0 | 0.162 | 0.573 0.556 0.560 0.567 | 0.437 0.451 0.439 0.432 | 0.144 0.142 0.222 0.242 0.250 | 92 |
| acm | Exp_diag | 1 | 0.167 | 0.560 0.552 0.549 0.528 | 0.434 0.439 0.467 0.506 | 0.172 0.151 0.213 0.233 0.231 | 43 |
| acm | Exp_diag | 2 | 0.186 | 0.533 0.526 0.521 0.526 | 0.482 0.460 0.479 0.476 | 0.178 0.174 0.212 0.214 0.222 | 27 |
| acm | Exp_diag | 3 | 0.164 | 0.557 0.583 0.548 0.557 | 0.448 0.421 0.490 0.479 | 0.161 0.136 0.226 0.235 0.242 | 66 |
| acm | Exp_diag | 4 | 0.183 | 0.525 0.524 0.522 0.532 | 0.468 0.480 0.477 0.451 | 0.203 0.179 0.192 0.209 0.217 | 24 |
| acm | Exp_gen2 | 0 | 0.182 | 0.532 0.531 0.526 0.507 | 0.422 0.454 0.439 0.492 | 0.187 0.157 0.214 0.220 0.221 | 32 |
| acm | Exp_gen2 | 1 | 0.160 | 0.565 0.586 0.560 0.549 | 0.435 0.413 0.441 0.458 | 0.134 0.129 0.252 0.240 0.245 | 60 |
| acm | Exp_gen2 | 2 | 0.177 | 0.539 0.529 0.502 0.500 | 0.446 0.470 0.502 0.482 | 0.195 0.171 0.215 0.210 0.210 | 24 |
| acm | Exp_gen2 | 3 | 0.175 | 0.547 0.523 0.525 0.498 | 0.426 0.476 0.489 0.498 | 0.193 0.172 0.211 0.214 0.210 | 31 |
| acm | Exp_gen2 | 4 | 0.174 | 0.541 0.548 0.512 0.500 | 0.451 0.451 0.495 0.482 | 0.197 0.160 0.215 0.215 0.213 | 32 |
| dblp | Exp_diag | 0 | 0.138 | 0.613 0.602 0.613 0.615 | 0.439 0.478 0.452 0.439 | 0.120 0.138 0.179 0.279 0.284 | 42 |
| dblp | Exp_diag | 1 | 0.111 | 0.673 0.652 0.667 0.661 | 0.982 0.879 0.533 0.486 | 0.084 0.096 0.130 0.335 0.355 | 114 |
| dblp | Exp_diag | 2 | 0.137 | 0.599 0.612 0.609 0.592 | 0.476 0.410 0.447 0.479 | 0.128 0.141 0.191 0.272 0.268 | 41 |
| dblp | Exp_diag | 3 | 0.132 | 0.623 0.606 0.613 0.619 | 0.448 0.515 0.463 0.387 | 0.114 0.133 0.166 0.289 0.299 | 45 |
| dblp | Exp_diag | 4 | 0.136 | 0.614 0.612 0.602 0.604 | 0.437 0.469 0.453 0.406 | 0.111 0.133 0.209 0.274 0.274 | 42 |
| dblp | Exp_gen2 | 0 | 0.121 | 0.632 0.644 0.607 0.641 | 0.460 0.412 0.484 0.408 | 0.107 0.123 0.157 0.292 0.321 | 52 |
| dblp | Exp_gen2 | 1 | 0.114 | 0.654 0.661 0.657 0.663 | 0.478 0.403 0.408 0.401 | 0.087 0.106 0.182 0.304 0.320 | 58 |
| dblp | Exp_gen2 | 2 | 0.119 | 0.648 0.645 0.647 0.637 | 0.441 0.412 0.410 0.434 | 0.105 0.118 0.134 0.320 0.323 | 53 |
| dblp | Exp_gen2 | 3 | 0.111 | 0.664 0.658 0.647 0.663 | 0.532 0.376 0.436 0.364 | 0.093 0.108 0.167 0.306 0.326 | 60 |
| dblp | Exp_gen2 | 4 | 0.137 | 0.626 0.603 0.604 0.611 | 0.426 0.430 0.395 0.373 | 0.109 0.129 0.186 0.288 0.287 | 45 |
| imdb | Exp_diag | 0 | 0.169 | 0.529 0.572 0.546 0.523 | 0.479 0.418 0.434 0.439 | 0.157 0.136 0.193 0.248 0.266 | 53 |
| imdb | Exp_diag | 1 | 0.162 | 0.559 0.555 0.532 0.522 | 0.456 0.456 0.478 0.463 | 0.167 0.135 0.192 0.247 0.259 | 50 |
| imdb | Exp_diag | 2 | 0.151 | 0.596 0.574 0.573 0.560 | 0.420 0.431 0.443 0.450 | 0.141 0.113 0.173 0.264 0.308 | 66 |
| imdb | Exp_diag | 3 | 0.161 | 0.561 0.568 0.553 0.533 | 0.451 0.457 0.463 0.510 | 0.145 0.130 0.191 0.262 0.272 | 56 |
| imdb | Exp_diag | 4 | 0.119 | 0.668 0.650 0.572 0.570 | 0.431 0.418 0.476 0.437 | 0.083 0.072 0.176 0.311 0.358 | 108 |
| imdb | Exp_gen2 | 0 | 0.151 | 0.574 0.581 0.533 0.537 | 0.439 0.430 0.491 0.514 | 0.186 0.126 0.206 0.228 0.254 | 52 |
| imdb | Exp_gen2 | 1 | 0.146 | 0.566 0.619 0.577 0.514 | 0.451 0.392 0.395 0.514 | 0.154 0.113 0.195 0.268 0.270 | 64 |
| imdb | Exp_gen2 | 2 | 0.135 | 0.601 0.616 0.576 0.571 | 0.460 0.383 0.452 0.447 | 0.178 0.119 0.183 0.252 0.268 | 64 |
| imdb | Exp_gen2 | 3 | 0.112 | 0.662 0.644 0.566 0.572 | 0.421 0.411 0.427 0.488 | 0.121 0.083 0.176 0.298 0.322 | 94 |
| imdb | Exp_gen2 | 4 | 0.138 | 0.630 0.560 0.556 0.547 | 0.553 0.401 0.392 0.397 | 0.058 0.057 0.115 0.352 0.418 | 120 |
| imdb_ma | Exp_diag | 0 | 0.087 | 0.671 0.736 0.724 0.745 | 0.550 0.382 0.420 0.454 | 0.074 0.052 0.056 0.227 0.590 | 76 |
| imdb_ma | Exp_diag | 1 | 0.092 | 0.674 0.710 0.695 0.733 | 0.500 0.417 0.500 0.415 | 0.089 0.068 0.067 0.217 0.560 | 67 |
| imdb_ma | Exp_diag | 2 | 0.068 | 0.711 0.794 0.773 0.746 | 0.545 0.382 0.473 0.429 | 0.050 0.040 0.051 0.173 0.686 | 112 |
| imdb_ma | Exp_diag | 3 | 0.096 | 0.684 0.707 0.739 0.741 | 0.508 0.446 0.468 0.498 | 0.060 0.059 0.065 0.228 0.587 | 73 |
| imdb_ma | Exp_diag | 4 | 0.092 | 0.659 0.723 0.736 0.756 | 0.688 0.410 0.358 0.316 | 0.053 0.050 0.049 0.173 0.675 | 91 |
| imdb_ma | Exp_gen2 | 0 | 0.111 | 0.675 0.698 0.691 0.686 | 0.513 0.356 0.425 0.401 | 0.160 0.096 0.134 0.237 0.373 | 46 |
| imdb_ma | Exp_gen2 | 1 | 0.058 | 0.769 0.760 0.786 0.745 | 0.394 0.515 0.523 0.375 | 0.043 0.048 0.044 0.149 0.716 | 102 |
| imdb_ma | Exp_gen2 | 2 | 0.103 | 0.674 0.684 0.698 0.706 | 0.617 0.436 0.415 0.403 | 0.074 0.074 0.069 0.324 0.459 | 46 |
| imdb_ma | Exp_gen2 | 3 | 0.101 | 0.679 0.673 0.690 0.701 | 0.451 0.437 0.391 0.409 | 0.124 0.084 0.116 0.285 0.391 | 43 |
| imdb_ma | Exp_gen2 | 4 | 0.089 | 0.680 0.719 0.687 0.735 | 0.490 0.387 0.453 0.337 | 0.089 0.071 0.076 0.223 0.540 | 56 |

## 6. Runtime and memory

acm Exp_diag: mean 455 s/run, max peak 3.28 GiB
acm Exp_gen2: mean 923 s/run, max peak 3.42 GiB
dblp Exp_diag: mean 494 s/run, max peak 3.00 GiB
dblp Exp_gen2: mean 1051 s/run, max peak 2.88 GiB
imdb Exp_diag: mean 506 s/run, max peak 2.16 GiB
imdb Exp_gen2: mean 1097 s/run, max peak 1.95 GiB
imdb_ma Exp_diag: mean 464 s/run, max peak 1.73 GiB
imdb_ma Exp_gen2: mean 627 s/run, max peak 1.55 GiB
total 28090 s = 7.80 GPU-hours over 40 runs; gpus ['NVIDIA GeForce RTX 3090', 'NVIDIA TITAN RTX']; nonzero exits 0

Runtime = wall seconds per run with 2 runs sharing the array. Peak VRAM = `torch.cuda.max_memory_allocated` of the run (GiB).

## 7. Not done yet

Nothing from the order. No tuning, no extra arm, no `no_path_cells` run on real data (that arm is covered by the unit tests only). Stopping here for the Orchestrator's next order.
