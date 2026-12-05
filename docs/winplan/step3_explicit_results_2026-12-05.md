# Step 3 results (interim): explicit multi-layer anchored path-sheaf, 2026-12-05

Executor report, raw facts only. **INTERIM**: 21 of 40 runs were done when this was written (lab Slurm array 20199, still running). Nothing here is a conclusion; the Orchestrator reads the numbers.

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
- GPUs used so far: NVIDIA TITAN RTX (g2tn01) and NVIDIA GeForce RTX 3090 (g3n01). Non-zero exits: 0. No OOM and no traceback in any log.
- Tasks 1 and 2 (ACM `Exp_diag` seeds 0 and 1) started on g2tn01 at 21:43, were requeued by Slurm after about a minute (cause unknown to me) and are still PENDING; they run at the end of the array. Their partial logs will be overwritten.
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

Cells with all 5 seeds: `Exp_diag` on DBLP, IMDB, IMDB M-A. ACM `Exp_diag` has seeds 2,3,4 (0,1 requeued); ACM `Exp_gen2` has seeds 0,1,2 (3,4 running). `Exp_gen2` on DBLP, IMDB, IMDB M-A has not started.

| cell | arm | n | seeds done | val mean ± std | test mean ± std (not used for selection) | per-seed val | per-seed test | best epochs | last epoch run | runtime s (per seed) | peak VRAM GiB (per seed) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| acm | v3b T-control (val-selected finals) | 5 | 0-4 | 95.34 ± 0.75 | 93.10 ± 0.65 | 96.07 94.84 95.38 94.36 96.06 | 92.62 93.40 93.44 92.23 93.82 | 39 41 31 24 49 | n/a | n/a | n/a |
| acm | Exp_diag | 3 | 2,3,4 | 91.43 ± 0.96 | 87.42 ± 0.47 | 92.25 91.67 90.38 | 87.25 87.95 87.07 | 27 66 24 | 67 106 64 | 402 587 302 | 3.28 3.28 3.28 |
| acm | Exp_gen2 | 3 | 0,1,2 | 91.52 ± 0.57 | 87.18 ± 1.33 | 91.84 91.85 90.87 | 87.37 88.40 85.76 | 32 60 24 | 72 100 64 | 885 1198 789 | 3.42 3.42 3.42 |
| acm | best own baseline (rerun) | - | - | - | 93.13 | - | - | - | - | - | - |
| dblp | v3b T-control (val-selected finals) | 5 | 0-4 | 95.06 ± 0.99 | 94.37 ± 0.18 | 96.61 94.09 95.30 94.37 94.96 | 94.26 94.22 94.39 94.30 94.68 | 80 69 82 91 78 | n/a | n/a | n/a |
| dblp | Exp_diag | 5 | 0,1,2,3,4 | 83.60 ± 1.00 | 84.48 ± 0.32 | 84.02 83.12 84.79 83.91 82.15 | 84.41 84.04 84.41 84.65 84.88 | 42 114 41 45 42 | 82 154 81 85 82 | 415 783 414 435 425 | 2.99 3.00 3.00 2.99 2.99 |
| dblp | Exp_gen2 | 0 | - | - | - | - | - | - | - | - | - |
| dblp | best own baseline (rerun) | - | - | - | 94.87 | - | - | - | - | - | - |
| imdb | v3b T-control (val-selected finals) | 5 | 0-4 | 65.96 ± 1.10 | 64.51 ± 0.67 | 67.79 64.95 66.06 65.71 65.32 | 65.59 64.51 63.77 64.51 64.18 | 40 49 56 78 54 | n/a | n/a | n/a |
| imdb | Exp_diag | 5 | 0,1,2,3,4 | 60.64 ± 0.62 | 60.20 ± 0.49 | 60.42 59.93 60.36 60.95 61.53 | 60.32 59.74 60.65 60.68 59.64 | 53 50 66 56 108 | 93 90 106 96 148 | 441 430 504 460 695 | 2.16 2.16 2.16 2.16 2.15 |
| imdb | Exp_gen2 | 0 | - | - | - | - | - | - | - | - | - |
| imdb | best own baseline (rerun) | - | - | - | 67.56 | - | - | - | - | - | - |
| imdb_ma | v3b T-control (val-selected finals) | 5 | 0-4 | 71.71 ± 2.39 | 70.54 ± 2.29 | 73.70 67.75 73.40 72.27 71.44 | 72.66 66.82 72.14 70.54 70.52 | 160 283 171 150 214 | n/a | n/a | n/a |
| imdb_ma | Exp_diag | 5 | 0,1,2,3,4 | 68.74 ± 0.95 | 67.44 ± 0.55 | 68.14 69.18 70.20 68.31 67.87 | 67.41 66.97 68.38 67.23 67.19 | 76 67 112 73 91 | 116 107 152 113 131 | 440 408 562 429 482 | 1.73 1.73 1.73 1.73 1.73 |
| imdb_ma | Exp_gen2 | 0 | - | - | - | - | - | - | - | - | - |
| imdb_ma | best own baseline (rerun) | - | - | - | 78.86 | - | - | - | - | - | - |

Differences of the mean test, arithmetic only. Exp_diag minus v3b T-control: ACM -5.68 (3 seeds, not the same seeds), DBLP -9.89, IMDB -4.31, IMDB M-A -3.10. Exp_diag minus best own baseline: ACM -5.71 (3 seeds), DBLP -10.39, IMDB -7.36, IMDB M-A -11.42.

## 5. Learned scalars at the best checkpoint

Read from `checkpoints/best.pt` of each run: alpha = sigmoid(theta_alpha); eta_t = sigmoid(theta_eta_t); gamma_t = softplus(theta_gamma_t); beta = softmax(w_layer), index 0 on `h0`, 1..4 on the layer outputs. Initial values: alpha 0.2, eta 0.5, gamma 0.5, beta 0.2 each.

| cell | arm | seed | alpha | eta_0..3 | gamma_0..3 | beta_0..4 | ckpt epoch |
|---|---|---|---|---|---|---|---|
| acm | Exp_diag | 2 | 0.186 | 0.533 0.526 0.521 0.526 | 0.482 0.460 0.479 0.476 | 0.178 0.174 0.212 0.214 0.222 | 27 |
| acm | Exp_diag | 3 | 0.164 | 0.557 0.583 0.548 0.557 | 0.448 0.421 0.490 0.479 | 0.161 0.136 0.226 0.235 0.242 | 66 |
| acm | Exp_diag | 4 | 0.183 | 0.525 0.524 0.522 0.532 | 0.468 0.480 0.477 0.451 | 0.203 0.179 0.192 0.209 0.217 | 24 |
| acm | Exp_gen2 | 0 | 0.182 | 0.532 0.531 0.526 0.507 | 0.422 0.454 0.439 0.492 | 0.187 0.157 0.214 0.220 0.221 | 32 |
| acm | Exp_gen2 | 1 | 0.160 | 0.565 0.586 0.560 0.549 | 0.435 0.413 0.441 0.458 | 0.134 0.129 0.252 0.240 0.245 | 60 |
| acm | Exp_gen2 | 2 | 0.177 | 0.539 0.529 0.502 0.500 | 0.446 0.470 0.502 0.482 | 0.195 0.171 0.215 0.210 0.210 | 24 |
| dblp | Exp_diag | 0 | 0.138 | 0.613 0.602 0.613 0.615 | 0.439 0.478 0.452 0.439 | 0.120 0.138 0.179 0.279 0.284 | 42 |
| dblp | Exp_diag | 1 | 0.111 | 0.673 0.652 0.667 0.661 | 0.982 0.879 0.533 0.486 | 0.084 0.096 0.130 0.335 0.355 | 114 |
| dblp | Exp_diag | 2 | 0.137 | 0.599 0.612 0.609 0.592 | 0.476 0.410 0.447 0.479 | 0.128 0.141 0.191 0.272 0.268 | 41 |
| dblp | Exp_diag | 3 | 0.132 | 0.623 0.606 0.613 0.619 | 0.448 0.515 0.463 0.387 | 0.114 0.133 0.166 0.289 0.299 | 45 |
| dblp | Exp_diag | 4 | 0.136 | 0.614 0.612 0.602 0.604 | 0.437 0.469 0.453 0.406 | 0.111 0.133 0.209 0.274 0.274 | 42 |
| imdb | Exp_diag | 0 | 0.169 | 0.529 0.572 0.546 0.523 | 0.479 0.418 0.434 0.439 | 0.157 0.136 0.193 0.248 0.266 | 53 |
| imdb | Exp_diag | 1 | 0.162 | 0.559 0.555 0.532 0.522 | 0.456 0.456 0.478 0.463 | 0.167 0.135 0.192 0.247 0.259 | 50 |
| imdb | Exp_diag | 2 | 0.151 | 0.596 0.574 0.573 0.560 | 0.420 0.431 0.443 0.450 | 0.141 0.113 0.173 0.264 0.308 | 66 |
| imdb | Exp_diag | 3 | 0.161 | 0.561 0.568 0.553 0.533 | 0.451 0.457 0.463 0.510 | 0.145 0.130 0.191 0.262 0.272 | 56 |
| imdb | Exp_diag | 4 | 0.119 | 0.668 0.650 0.572 0.570 | 0.431 0.418 0.476 0.437 | 0.083 0.072 0.176 0.311 0.358 | 108 |
| imdb_ma | Exp_diag | 0 | 0.087 | 0.671 0.736 0.724 0.745 | 0.550 0.382 0.420 0.454 | 0.074 0.052 0.056 0.227 0.590 | 76 |
| imdb_ma | Exp_diag | 1 | 0.092 | 0.674 0.710 0.695 0.733 | 0.500 0.417 0.500 0.415 | 0.089 0.068 0.067 0.217 0.560 | 67 |
| imdb_ma | Exp_diag | 2 | 0.068 | 0.711 0.794 0.773 0.746 | 0.545 0.382 0.473 0.429 | 0.050 0.040 0.051 0.173 0.686 | 112 |
| imdb_ma | Exp_diag | 3 | 0.096 | 0.684 0.707 0.739 0.741 | 0.508 0.446 0.468 0.498 | 0.060 0.059 0.065 0.228 0.587 | 73 |
| imdb_ma | Exp_diag | 4 | 0.092 | 0.659 0.723 0.736 0.756 | 0.688 0.410 0.358 0.316 | 0.053 0.050 0.049 0.173 0.675 | 91 |

## 6. Runtime and memory

acm Exp_diag: mean 431 s/run, max peak 3.28 GiB
acm Exp_gen2: mean 957 s/run, max peak 3.42 GiB
dblp Exp_diag: mean 494 s/run, max peak 3.00 GiB
imdb Exp_diag: mean 506 s/run, max peak 2.16 GiB
imdb_ma Exp_diag: mean 464 s/run, max peak 1.73 GiB
total 11486 s = 3.19 GPU-hours over 21 runs; gpus ['NVIDIA GeForce RTX 3090', 'NVIDIA TITAN RTX']; nonzero exits 0

Runtime = wall seconds per run with 2 runs sharing the array. Peak VRAM = `torch.cuda.max_memory_allocated` of the run (GiB).

## 7. Not done yet

ACM `Exp_diag` seeds 0,1; ACM `Exp_gen2` seeds 3,4; `Exp_gen2` on DBLP, IMDB, IMDB M-A (all seeds). The array keeps running to its 40 runs; the final version of this file replaces this one, then I stop.
