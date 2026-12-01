# Win-plan card V4 report: H2S-NN v4 architecture, Stage 1 (2026-12-02)

**Verdict: STOP & DISCUSS. No candidate under the card §5 rule, so the gate (§6) was not run.**
- The only eligible arm is V1_V4b. Its score is S = −0.15, and the rule needs S > 0.
- Every other arm is ineligible: each has a cell with Δ_c < −1.0 or a failed seed.
- Wave 2 was not run. By §5.5 the `combined` arm is V1 + V4b plus the best V2 and V3 arms only if their S > 0. No V2 or V3 arm has S > 0, so `combined` is exactly V1_V4b, which already ran in wave 1.

Selection uses the validation score only. Test is reported but **not used for selection**.

- **Validation keys:**
  - NC: `val_smoothed_score`, the card 23 C6 checkpoint score (smoothed validation Macro-F1).
  - LP: `val_auroc`.
- **Test keys:** NC `test_macro_f1`; LP `test_random_auroc`.
- **Units:** points (×100).

## Code and where the runs ran
- **Branch and commits:** `wp-v4` from fe2527744a22260ca2d5728a2f1ba3867ac37e3e.

  | Commit | Content |
  |---|---|
  | e990a28 | config |
  | d3003e0 | V3 weighted-anchor solve |
  | 437a152 | V1 operator and sheaf |
  | 87cdeb7 | encoder (V2 h_clean, V3 type_only) |
  | 0f326c1 | model wiring |
  | 3c3a4e5 | tests |
  | 2c17d59 | layer-1 call arity, fix (a) |
  | 4c443e0 | V1 matrix_exp chunking |

- **Deviation, accepted by the design session:** commits are split by file, not by variant. The variants share edits in `h2snn_model.py` and `config.py`, and interactive hunk staging was not available.
- **Machine:** all runs used TSUBAME gpu_1 (NVIDIA H100 94 GB). Nothing ran on the lab.

| Runs | sha |
|---|---|
| Wave C (control seeds 0–5 on 4 cells; V4a_ego on IMDB M–A LP seeds 0–2) | fe25277 (config only) |
| Wave 1 (96 runs), except ACM V1 and ACM V1_V4b | 3c3a4e5 |
| ACM V1 s0–2 and ACM V1_V4b s0–2 (reruns) | 4c443e0 |

- **Why the ACM reruns use another sha:**
  - At 3c3a4e5 all six ACM V1 / V1_V4b runs crashed in `loss.backward` at epoch 0–1:
    - five with a CUDA illegal memory access;
    - one with a CUDA out-of-memory error (a 10.45 GiB allocation, while 3 runs shared the GPU).
  - Two of them were run again alone on a GPU with `CUDA_LAUNCH_BLOCKING=1` (job 9648784). Both crashed the same way, so packing was not the cause.
  - ACM is the only cell where V1 is this large: about 273k facts × 32 channels = 8.75M 4×4 blocks. DBLP has 3.77M.
  - 4c443e0 splits `torch.linalg.matrix_exp` into chunks when the batch is larger than 2^22 matrices. Batches of 2^22 or fewer use the same single call as before, so the training path of every other completed V1 run is unchanged. Only ACM exceeds 2^22.
  - With the fix, all 6 ACM reruns completed.
- **The exact faulting op is not identified:** a single `matrix_exp` forward and backward on 8.75M blocks ran fine in an isolated probe (28.7 GB peak; chunked 15.8 GB). The crash needs the full V1 backward, and chunking removes it.
- **Chunked against single call** (`mexp_compare.log`, 5M matrices, 2 chunks):
  - Not bit-equal.
  - Forward max|diff| = 4.8e-7, for values up to 1.0.
  - Backward max|diff| = 7.2e-7, for values up to 5.6.
  - This is float32 rounding. The design session accepted the fix on this condition.

## Default-path checks (bit-identity)
- **Same-node comparison against a fresh fe25277 capture,** with environment E pinned (`ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 ONEDNN_MAX_CPU_ISA=AVX2`):

  | sha | log | golden | mb0 | state (5 cases) |
  |---|---|---|---|---|
  | 3c3a4e5 | `xcheck/v4.log` | 1282 tensors, differing: none | 136 tensors, differing: none | differing: none |
  | 2c17d59 | `xcheck2/new.log` | none | none | none |
  | 4c443e0 | `xcheck3/new.log` | none | none | none |

- **Node-level failures (TSUBAME hardware, not code):**
  - fe25277 itself differs from the lab cluster golden capture on the TSUBAME node, with the same set of differing tensors as wp-v4 (rounding level, 1e-8 to 1e-11).
  - So `test_v3b_golden` (751 tensors differing from the lab capture) and `test_card5_protocol_hooks.test_T4_records_equal_the_base_commit` fail on fe25277 and on wp-v4 alike.
  - The card LPL suite on TSUBAME had the same failures.
- **State check:** `state_xcheck.py` compares parameter names, shapes and initial values, and the optimizer groups and hyperparameters. Cases: full, no_path_cells, S2, endpoints, ego_head.
- **Targeted tests at 3c3a4e5:** 62 tests; the only failure is the node-level golden test.
- **Tests at 2c17d59 and 4c443e0** (`test_v4_architecture`, `test_stop_conditions`, `test_partO_reload`, `test_card5_protocol_hooks`): 33 tests; the only failure is node-level T4, which the fe25277 base also fails on the same node.
- **Full suite at 3c3a4e5** (1044 tests: failures=3, errors=1):
  - Node-level: `test_v3b_golden`, `test_card5` T4.
  - `test_stop_conditions` error: the test monkeypatches `_cell_weights` with a 3-argument function. Fixed in 2c17d59: layer 1 keeps the fe25277 call arity. No computation changes.
  - `test_partO_reload` failed with "group 0 w_f". **Open item, re-check before any merge:** in isolation the test passes twice on fe25277, twice on 3c3a4e5 and on 2c17d59 and 4c443e0, all on the same node. It fails only inside the full suite and does not reproduce.

## Verified facts and deviations
- The card §1 facts hold on fe25277.
- **Featureless types**, logged per run (`map_activity.json`): ACM term, DBLP venue, IMDB keyword, IMDB M–A LP Actor.
- **Control configs:** the 0b9873d final-seed configs. Seeds without a final-seed config (NC 3–5, LP 5) use the seed-0 config with `seed` and `data.run_index` set to s.
  - Final-seed configs differ from seed 0 only in `seed`, `exp_name` and `data.run_index`.
  - `run_index` is read only by graph classification, so it has no effect on NC or LP.
- **Additions not listed in the card:**
  - V2 and V3 `type_only` are refused when no node type has features (`in_channels == 0`).
  - V4b puts layer 2's gate bias in the scalar optimizer group, like layer 1.
  - V4b keeps a layer-2 evaluation warm start per evaluation draw.
- **Fingerprints:** the new keys at their off values are stripped from tuning fingerprints (`V4_KEYS`).

## §5 table (seeds 0–2, validation, Δ against control)
| arm | acm val (n) | Δ_acm | dblp val (n) | Δ_dblp | imdb val (n) | Δ_imdb | imdb_ma val (n) | Δ_imdb_ma | S | eligible |
|---|---|---|---|---|---|---|---|---|---|---|
| control | 95.29 (3) | 0 | 94.82 (3) | 0 | 65.86 (3) | 0 | 71.62 (3) | 0 | 0 | ref |
| V1 | 92.29 (3) | -3.00 | 93.66 (3) | -1.16 | 63.62 (3) | -2.24 | 71.14 (3) | -0.48 | -1.72 | no: a cell Δ < -1.0 |
| V2_g0 | 94.34 (3) | -0.95 | 94.64 (3) | -0.18 | 60.64 (2) | -5.22 | 72.04 (3) | +0.43 | -1.48 | no: failed/missing seed(s) |
| V2_g02 | 94.47 (3) | -0.82 | 94.66 (3) | -0.16 | 62.49 (2) | -3.37 | 72.11 (3) | +0.50 | -0.96 | no: failed/missing seed(s) |
| V2_g05 | 93.79 (3) | -1.50 | 95.42 (3) | +0.60 | 65.94 (3) | +0.08 | 71.96 (3) | +0.35 | -0.12 | no: a cell Δ < -1.0 |
| V3a | 94.18 (3) | -1.12 | 94.13 (3) | -0.69 | 65.24 (3) | -0.62 | 70.68 (3) | -0.94 | -0.84 | no: a cell Δ < -1.0 |
| V3b | 94.26 (3) | -1.03 | 93.70 (3) | -1.11 | 66.43 (3) | +0.57 | 70.52 (3) | -1.09 | -0.66 | no: a cell Δ < -1.0 |
| V4b | 95.42 (3) | +0.13 | 94.31 (3) | -0.51 | 63.78 (3) | -2.08 | 72.08 (3) | +0.46 | -0.50 | no: a cell Δ < -1.0 |
| V1_V4b | 94.66 (3) | -0.63 | 94.23 (3) | -0.58 | 65.18 (3) | -0.68 | 72.89 (3) | +1.27 | -0.15 | yes |

- **Candidate: none.** V1_V4b is eligible with S = −0.15, which is not > 0. Card §5.7 applies: STOP & DISCUSS.
- **Failed seeds:** IMDB V2_g0 seed 2 and IMDB V2_g02 seed 2 hit τ-stop (τ = 50.04 at epoch 95 and 50.19 at epoch 82, in an evaluation forward). τ rose steadily from about 1 to 50; validation was about 61–62 at the time.
  - These count as failed seeds and were not rerun.
  - Each arm has one such seed, so neither is a §8 stop item.
- No run hit T_max or a non-finite value.
- **Control over 6 seeds (validation):** ACM 95.30, DBLP 94.81, IMDB 66.17, IMDB M–A 71.52.

## V4a LP diagnostic (`[x*, h0]` readout, IMDB M–A LP, fe25277)
- Validation 65.71 against 71.62 for control (Δ −5.91).
- Test 64.85 against 70.54 (not used for selection).
- The ego readout hurts IMDB M–A LP.

## Train against validation at the control hyperparameters (NC Macro-F1)
Train is measured in train mode, under encoder dropout of 0.91 or more.

### ACM
| run | best ep | train Macro-F1 @best | val (smoothed) | val Macro-F1 @best | train loss | val loss | last ep |
|---|---|---|---|---|---|---|---|
| acm__control__seed0 | 82 | 89.01 | 94.94 | 94.94 | 0.269 | 0.156 | 122 |
| acm__control__seed1 | 35 | 94.60 | 96.05 | 96.05 | 0.153 | 0.142 | 75 |
| acm__control__seed2 | 93 | 93.71 | 94.88 | 94.88 | 0.166 | 0.163 | 133 |
| acm__V1__seed0 | 43 | 80.39 | 93.79 | 93.80 | 0.520 | 0.233 | 83 |
| acm__V1__seed1 | 68 | 86.05 | 91.16 | 91.04 | 0.362 | 0.280 | 108 |
| acm__V1__seed2 | 56 | 82.95 | 91.93 | 91.97 | 0.433 | 0.289 | 96 |
| acm__V4b__seed0 | 67 | 96.40 | 94.70 | 94.37 | 0.115 | 0.207 | 107 |
| acm__V4b__seed1 | 81 | 96.25 | 95.82 | 96.05 | 0.112 | 0.322 | 121 |
| acm__V4b__seed2 | 53 | 98.77 | 95.73 | 95.52 | 0.055 | 0.224 | 93 |
| acm__V1_V4b__seed0 | 25 | 94.21 | 94.11 | 93.73 | 0.159 | 0.194 | 65 |
| acm__V1_V4b__seed1 | 58 | 95.22 | 94.91 | 94.91 | 0.142 | 0.229 | 98 |
| acm__V1_V4b__seed2 | 36 | 93.75 | 94.97 | 94.97 | 0.162 | 0.192 | 76 |

### DBLP and IMDB
| run | best ep | train Macro-F1 @best | val (smoothed) @best | val Macro-F1 @best | gap train-val | train loss | val loss | last ep |
|---|---|---|---|---|---|---|---|---|
| dblp__control__seed0 | 63 | 88.78 | 95.15 | 94.34 | -5.57 | 0.387 | 0.176 | 103 |
| dblp__control__seed1 | 51 | 88.94 | 94.98 | 94.73 | -5.80 | 0.346 | 0.192 | 91 |
| dblp__control__seed2 | 62 | 88.01 | 94.33 | 94.01 | -6.00 | 0.361 | 0.172 | 102 |
| dblp__V1__seed0 | 89 | 87.29 | 93.97 | 93.43 | -6.14 | 0.424 | 0.263 | 129 |
| dblp__V1__seed1 | 165 | 92.69 | 93.78 | 93.55 | -0.86 | 0.228 | 0.167 | 205 |
| dblp__V1__seed2 | 110 | 90.02 | 93.23 | 93.17 | -3.15 | 0.316 | 0.193 | 150 |
| dblp__V4b__seed0 | 45 | 90.31 | 94.21 | 93.93 | -3.62 | 0.347 | 0.248 | 85 |
| dblp__V4b__seed1 | 147 | 94.40 | 94.75 | 94.75 | -0.35 | 0.170 | 0.248 | 187 |
| dblp__V4b__seed2 | 86 | 93.35 | 93.97 | 93.97 | -0.62 | 0.209 | 0.316 | 126 |
| dblp__V1_V4b__seed0 | 102 | 91.49 | 93.18 | 93.34 | -1.85 | 0.276 | 0.345 | 142 |
| dblp__V1_V4b__seed1 | 158 | 93.71 | 94.44 | 94.37 | -0.66 | 0.197 | 0.277 | 198 |
| dblp__V1_V4b__seed2 | 90 | 93.44 | 95.08 | 94.77 | -1.33 | 0.222 | 0.218 | 130 |
| imdb__control__seed0 | 112 | 73.96 | 66.84 | 65.40 | +8.57 | 0.336 | 0.497 | 152 |
| imdb__control__seed1 | 95 | 74.38 | 66.06 | 65.26 | +9.12 | 0.360 | 0.509 | 135 |
| imdb__control__seed2 | 63 | 72.89 | 64.68 | 66.33 | +6.56 | 0.370 | 0.500 | 103 |
| imdb__V1__seed0 | 105 | 74.08 | 66.68 | 65.72 | +8.36 | 0.358 | 0.497 | 145 |
| imdb__V1__seed1 | 84 | 45.27 | 57.86 | 57.65 | -12.39 | 0.536 | 0.561 | 124 |
| imdb__V1__seed2 | 188 | 78.55 | 66.32 | 66.20 | +12.35 | 0.301 | 0.552 | 228 |
| imdb__V4b__seed0 | 51 | 69.76 | 63.93 | 63.35 | +6.41 | 0.383 | 0.665 | 91 |
| imdb__V4b__seed1 | 55 | 70.36 | 64.76 | 65.14 | +5.22 | 0.373 | 0.696 | 95 |
| imdb__V4b__seed2 | 38 | 64.61 | 62.64 | 63.13 | +1.48 | 0.434 | 0.660 | 78 |
| imdb__V1_V4b__seed0 | 77 | 67.43 | 64.49 | 64.36 | +3.07 | 0.422 | 0.600 | 117 |
| imdb__V1_V4b__seed1 | 58 | 63.91 | 63.82 | 63.35 | +0.56 | 0.425 | 0.682 | 98 |
| imdb__V1_V4b__seed2 | 92 | 63.56 | 67.23 | 67.46 | -3.90 | 0.437 | 0.536 | 132 |

**Reading:**
- **V1 alone underfits on ACM** (train 80–86 against 89–95 for control, higher validation loss) and is unstable on IMDB (seed 1: train 45).
- **V4b and V1_V4b fit the training set more on ACM and DBLP but generalise slightly worse.** Validation loss is higher (ACM V4b 0.21–0.32 against 0.14–0.16; DBLP 0.22–0.35 against 0.17–0.19).
- **On IMDB, V4b peaks early** (epochs 38–55) with a large validation loss (0.66–0.70 against 0.50).
- All runs use the control's lr, dropout and patience. The card forbids a hyperparameter search in Stage 1.

**V3b on IMDB M–A LP, seed 0:**
- Validation AUROC peaked at 65.2 at epoch 3, then early stopping at epoch 43 (patience 40). Train AUROC was 79.9 by then.
- Seeds 1 and 2 dipped early the same way but recovered slowly, reaching 73.5 at epoch 168 and 72.9 at epoch 285.
- So this is an early-stopping artefact at the control's patience, not a divergence. It pulls V3b's IMDB M–A mean to 70.52.

## Diagnostics summary (per-run table below)
- **Time per epoch** (3 runs per GPU for wave 1 and control; the ACM reruns ran alone, one per GPU):
  - V1: DBLP 23–27 s against 8 s for control; IMDB 11 s against 6 s.
  - V4b: about 2× control.
  - V1_V4b: DBLP about 50 s.
- **Peak GPU memory** (`max_memory_allocated`): control 1.2–3.0 GB; V1 ACM 20 GB, DBLP 14–15 GB, IMDB 6 GB; V4b 1.4–3.4 GB.
- **Map activity at the best checkpoint:**
  - TD-1 (mean ‖exp(C_e)−I‖_F of the stored 4×4 factor; rotates 4/d of the stalk): about 2.7 on NC, 1.5 on LP.
  - V1 (all d dimensions; 100 % of channels active): ACM about 15.7, DBLP 4.5–12.5, IMDB 3.7–11, LP about 3.6.
  - Neither family stays at I.
- **PCG iterations:** V4b layer 2 (35–41 forward / 30–33 backward on ACM) needs more than layer 1.
- **τ:** V4b layer-2 τ₂ is 8–16 on NC and about 1.5 on LP.
- **Parameter counts:**
  - V1 is about the same as control.
  - V3 removes the per-node embedding rows: ACM 0.95M against 1.19M; IMDB 1.71M against 2.73M; IMDB M–A 0.13M against 0.35M.
  - V4b adds about 0.2–0.4M.

## Per run (val / test in points; test not used for selection)
Columns: best epoch, s/epoch, peak GB, PCG forward/backward at the best epoch, τ, τ₂, layer-2 PCG, map activity (layer 1, V1 share of active channels, layer 2), parameters.

| run | val | test | best ep | s/epoch | peak GB | PCG f/b | tau | tau_2 | PCG f/b l2 | map act l1 | V1 act. ch. | map act l2 | params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| acm__control__seed0 | 94.94 | 93.24 | 82 | 7.3 | 3.0 | 26/25 | 5.01 | - | -/- | 2.711 | - | - | 1190348 |
| acm__control__seed1 | 96.05 | 93.36 | 35 | 7.2 | 3.0 | 19/19 | 2.43 | - | -/- | 2.692 | - | - | 1190348 |
| acm__control__seed2 | 94.88 | 93.24 | 93 | 7.1 | 3.0 | 29/25 | 5.55 | - | -/- | 2.711 | - | - | 1190348 |
| acm__control__seed3 | 95.48 | 93.69 | 28 | 7.7 | 3.0 | 20/17 | 2.37 | - | -/- | 2.700 | - | - | 1190348 |
| acm__control__seed4 | 94.37 | 93.20 | 67 | 6.5 | 3.0 | 23/21 | 4.24 | - | -/- | 2.713 | - | - | 1190348 |
| acm__control__seed5 | 96.05 | 93.94 | 45 | 7.2 | 3.0 | 24/23 | 3.94 | - | -/- | 2.724 | - | - | 1190348 |
| dblp__control__seed0 | 95.15 | 93.94 | 63 | 8.2 | 2.9 | 44/39 | 14.98 | - | -/- | 2.723 | - | - | 893053 |
| dblp__control__seed1 | 94.98 | 94.41 | 51 | 8.0 | 2.9 | 39/35 | 10.68 | - | -/- | 1.961 | - | - | 893053 |
| dblp__control__seed2 | 94.33 | 94.42 | 62 | 7.9 | 2.9 | 40/35 | 11.45 | - | -/- | 2.830 | - | - | 893053 |
| dblp__control__seed3 | 94.46 | 94.49 | 58 | 7.8 | 2.9 | 40/36 | 12.01 | - | -/- | 2.982 | - | - | 893053 |
| dblp__control__seed4 | 94.59 | 94.83 | 45 | 8.1 | 2.9 | 43/38 | 13.95 | - | -/- | 2.315 | - | - | 893053 |
| dblp__control__seed5 | 95.34 | 94.09 | 56 | 7.8 | 2.9 | 40/34 | 11.10 | - | -/- | 2.089 | - | - | 893053 |
| imdb__control__seed0 | 66.84 | 63.84 | 112 | 5.6 | 2.0 | 22/21 | 3.52 | - | -/- | 2.734 | - | - | 2732670 |
| imdb__control__seed1 | 66.06 | 64.49 | 95 | 5.9 | 2.0 | 21/19 | 3.69 | - | -/- | 2.709 | - | - | 2732670 |
| imdb__control__seed2 | 64.68 | 65.18 | 63 | 6.3 | 2.0 | 19/18 | 3.47 | - | -/- | 2.674 | - | - | 2732670 |
| imdb__control__seed3 | 65.15 | 64.12 | 45 | 6.4 | 2.0 | 20/19 | 3.88 | - | -/- | 2.876 | - | - | 2732670 |
| imdb__control__seed4 | 67.21 | 65.82 | 109 | 5.7 | 2.0 | 21/20 | 3.26 | - | -/- | 2.691 | - | - | 2732670 |
| imdb__control__seed5 | 67.06 | 65.34 | 142 | 5.3 | 2.0 | 21/21 | 3.55 | - | -/- | 2.711 | - | - | 2732670 |
| imdb_ma__control__seed0 | 73.70 | 72.66 | 160 | 0.9 | 1.2 | 19/19 | 1.91 | - | -/- | 1.463 | - | - | 354273 |
| imdb_ma__control__seed1 | 67.75 | 66.82 | 283 | 0.7 | 1.2 | 21/20 | 2.29 | - | -/- | 1.639 | - | - | 354273 |
| imdb_ma__control__seed2 | 73.40 | 72.14 | 171 | 0.9 | 1.2 | 20/19 | 2.02 | - | -/- | 1.949 | - | - | 354273 |
| imdb_ma__control__seed3 | 72.27 | 70.54 | 150 | 0.9 | 1.2 | 18/17 | 1.64 | - | -/- | 1.997 | - | - | 354273 |
| imdb_ma__control__seed4 | 71.44 | 70.52 | 214 | 0.8 | 1.2 | 21/20 | 2.39 | - | -/- | 2.109 | - | - | 354273 |
| imdb_ma__control__seed5 | 70.58 | 70.33 | 153 | 0.9 | 1.2 | 18/17 | 1.54 | - | -/- | 1.632 | - | - | 354273 |
| acm__V1__seed0 | 93.79 | 90.14 | 43 | 7.3 | 20.4 | 17/15 | 2.64 | - | -/- | 15.606 | 1.00 | - | 1180550 |
| acm__V1__seed1 | 91.16 | 88.03 | 68 | 6.0 | 20.0 | 7/8 | 0.11 | - | -/- | 15.700 | 1.00 | - | 1180550 |
| acm__V1__seed2 | 91.93 | 88.96 | 56 | 6.2 | 20.6 | 9/9 | 0.34 | - | -/- | 15.751 | 1.00 | - | 1180550 |
| dblp__V1__seed0 | 93.97 | 93.57 | 89 | 26.5 | 13.9 | 50/45 | 21.97 | - | -/- | 4.454 | 1.00 | - | 891703 |
| dblp__V1__seed1 | 93.78 | 94.52 | 165 | 23.0 | 15.1 | 61/53 | 31.95 | - | -/- | 12.491 | 1.00 | - | 891703 |
| dblp__V1__seed2 | 93.23 | 93.57 | 110 | 26.7 | 13.9 | 59/50 | 29.78 | - | -/- | 4.153 | 1.00 | - | 891703 |
| imdb__V1__seed0 | 66.68 | 62.96 | 105 | 10.7 | 5.6 | 20/20 | 3.39 | - | -/- | 3.744 | 1.00 | - | 2731320 |
| imdb__V1__seed1 | 57.86 | 56.80 | 84 | 10.7 | 6.2 | 12/12 | 0.91 | - | -/- | 10.950 | 1.00 | - | 2731320 |
| imdb__V1__seed2 | 66.32 | 64.95 | 188 | 8.1 | 5.6 | 22/21 | 3.96 | - | -/- | 4.154 | 1.00 | - | 2731320 |
| imdb_ma__V1__seed0 | 72.21 | 71.16 | 106 | 1.7 | 1.4 | 17/17 | 1.50 | - | -/- | 3.576 | 1.00 | - | 356115 |
| imdb_ma__V1__seed1 | 70.90 | 69.92 | 201 | 1.5 | 1.4 | 20/19 | 2.08 | - | -/- | 3.788 | 1.00 | - | 356115 |
| imdb_ma__V1__seed2 | 70.31 | 69.82 | 190 | 1.6 | 1.4 | 19/19 | 2.11 | - | -/- | 4.406 | 1.00 | - | 356115 |
| acm__V2_g0__seed0 | 93.56 | 92.64 | 29 | 8.5 | 3.0 | 25/23 | 4.92 | - | -/- | 2.740 | - | - | 1190348 |
| acm__V2_g0__seed1 | 94.87 | 93.13 | 23 | 8.0 | 3.0 | 21/20 | 2.80 | - | -/- | 2.936 | - | - | 1190348 |
| acm__V2_g0__seed2 | 94.59 | 92.44 | 40 | 8.2 | 3.0 | 34/27 | 11.68 | - | -/- | 2.337 | - | - | 1190348 |
| dblp__V2_g0__seed0 | 94.05 | 94.24 | 62 | 7.8 | 2.9 | 39/33 | 12.31 | - | -/- | 2.395 | - | - | 893053 |
| dblp__V2_g0__seed1 | 94.95 | 93.79 | 46 | 7.9 | 2.9 | 38/33 | 11.50 | - | -/- | 2.379 | - | - | 893053 |
| dblp__V2_g0__seed2 | 94.92 | 93.70 | 85 | 6.9 | 2.9 | 41/34 | 14.64 | - | -/- | 2.390 | - | - | 893053 |
| imdb__V2_g0__seed0 | 61.79 | 59.92 | 41 | 8.9 | 2.0 | 27/27 | 5.84 | - | -/- | 2.498 | - | - | 2732670 |
| imdb__V2_g0__seed1 | 59.49 | 59.06 | 32 | 9.5 | 2.0 | 30/28 | 7.40 | - | -/- | 2.934 | - | - | 2732670 |
| imdb__V2_g0__seed2 | FAILED (error) | | | | 2.0 | | | | | | | | |
| imdb_ma__V2_g0__seed0 | 73.71 | 72.69 | 147 | 0.9 | 1.2 | 19/18 | 1.86 | - | -/- | 1.343 | - | - | 354273 |
| imdb_ma__V2_g0__seed1 | 68.66 | 67.78 | 254 | 0.7 | 1.2 | 20/19 | 2.20 | - | -/- | 1.845 | - | - | 354273 |
| imdb_ma__V2_g0__seed2 | 73.76 | 72.16 | 165 | 0.9 | 1.2 | 20/19 | 2.06 | - | -/- | 2.705 | - | - | 354273 |
| acm__V2_g02__seed0 | 95.27 | 93.51 | 50 | 6.6 | 3.0 | 22/19 | 3.65 | - | -/- | 2.702 | - | - | 1190348 |
| acm__V2_g02__seed1 | 94.35 | 92.76 | 22 | 7.8 | 3.0 | 20/21 | 3.79 | - | -/- | 1.981 | - | - | 1190348 |
| acm__V2_g02__seed2 | 93.79 | 92.64 | 28 | 8.2 | 3.0 | 26/22 | 9.56 | - | -/- | 2.589 | - | - | 1190348 |
| dblp__V2_g02__seed0 | 94.58 | 93.66 | 52 | 7.8 | 2.9 | 38/35 | 12.04 | - | -/- | 2.073 | - | - | 893053 |
| dblp__V2_g02__seed1 | 94.92 | 94.13 | 59 | 7.7 | 2.9 | 40/35 | 12.20 | - | -/- | 2.574 | - | - | 893053 |
| dblp__V2_g02__seed2 | 94.47 | 94.01 | 69 | 7.4 | 2.9 | 40/35 | 13.10 | - | -/- | 2.059 | - | - | 893053 |
| imdb__V2_g02__seed0 | 65.70 | 63.15 | 55 | 8.0 | 2.0 | 24/23 | 4.58 | - | -/- | 2.894 | - | - | 2732670 |
| imdb__V2_g02__seed1 | 59.28 | 56.47 | 34 | 9.7 | 2.0 | 29/28 | 6.63 | - | -/- | 2.893 | - | - | 2732670 |
| imdb__V2_g02__seed2 | FAILED (error) | | | | 2.0 | | | | | | | | |
| imdb_ma__V2_g02__seed0 | 73.78 | 72.67 | 146 | 0.9 | 1.2 | 19/18 | 1.84 | - | -/- | 1.368 | - | - | 354273 |
| imdb_ma__V2_g02__seed1 | 68.66 | 67.57 | 255 | 0.7 | 1.2 | 20/19 | 2.18 | - | -/- | 1.509 | - | - | 354273 |
| imdb_ma__V2_g02__seed2 | 73.89 | 72.08 | 170 | 0.8 | 1.2 | 20/19 | 2.08 | - | -/- | 2.575 | - | - | 354273 |
| acm__V2_g05__seed0 | 94.30 | 94.12 | 40 | 7.7 | 3.0 | 21/18 | 3.57 | - | -/- | 2.725 | - | - | 1190348 |
| acm__V2_g05__seed1 | 93.26 | 92.69 | 65 | 7.3 | 3.0 | 31/26 | 14.34 | - | -/- | 2.116 | - | - | 1190348 |
| acm__V2_g05__seed2 | 93.81 | 92.09 | 53 | 7.9 | 3.0 | 29/24 | 8.90 | - | -/- | 2.433 | - | - | 1190348 |
| dblp__V2_g05__seed0 | 95.19 | 93.45 | 143 | 6.8 | 2.9 | 39/33 | 12.48 | - | -/- | 2.163 | - | - | 893053 |
| dblp__V2_g05__seed1 | 96.29 | 94.41 | 67 | 7.8 | 2.9 | 39/36 | 11.90 | - | -/- | 2.168 | - | - | 893053 |
| dblp__V2_g05__seed2 | 94.78 | 94.21 | 112 | 7.4 | 2.9 | 43/38 | 16.34 | - | -/- | 1.992 | - | - | 893053 |
| imdb__V2_g05__seed0 | 66.20 | 65.47 | 68 | 6.9 | 2.0 | 21/21 | 3.49 | - | -/- | 2.704 | - | - | 2732670 |
| imdb__V2_g05__seed1 | 63.93 | 61.52 | 53 | 7.6 | 2.0 | 23/25 | 4.11 | - | -/- | 2.944 | - | - | 2732670 |
| imdb__V2_g05__seed2 | 67.69 | 65.13 | 56 | 8.4 | 2.0 | 35/33 | 12.76 | - | -/- | 2.974 | - | - | 2732670 |
| imdb_ma__V2_g05__seed0 | 73.78 | 72.89 | 212 | 0.8 | 1.2 | 21/20 | 2.32 | - | -/- | 1.621 | - | - | 354273 |
| imdb_ma__V2_g05__seed1 | 68.41 | 67.45 | 256 | 0.8 | 1.2 | 20/19 | 2.19 | - | -/- | 1.514 | - | - | 354273 |
| imdb_ma__V2_g05__seed2 | 73.70 | 72.07 | 172 | 0.9 | 1.2 | 20/19 | 2.08 | - | -/- | 2.265 | - | - | 354273 |
| acm__V3a__seed0 | 94.37 | 93.30 | 41 | 7.6 | 3.0 | 24/22 | 3.65 | - | -/- | 2.851 | - | - | 946636 |
| acm__V3a__seed1 | 94.34 | 93.36 | 51 | 7.3 | 3.0 | 23/21 | 3.29 | - | -/- | 2.522 | - | - | 946636 |
| acm__V3a__seed2 | 93.81 | 93.13 | 103 | 6.2 | 3.0 | 30/29 | 7.78 | - | -/- | 2.713 | - | - | 946636 |
| dblp__V3a__seed0 | 94.52 | 94.06 | 49 | 8.4 | 2.9 | 45/39 | 16.16 | - | -/- | 2.404 | - | - | 890237 |
| dblp__V3a__seed1 | 94.32 | 94.42 | 103 | 7.4 | 2.9 | 49/41 | 18.96 | - | -/- | 2.692 | - | - | 890237 |
| dblp__V3a__seed2 | 93.56 | 94.37 | 49 | 8.1 | 2.9 | 44/39 | 14.98 | - | -/- | 2.223 | - | - | 890237 |
| imdb__V3a__seed0 | 65.48 | 65.56 | 50 | 6.4 | 2.0 | 19/18 | 3.49 | - | -/- | 2.336 | - | - | 1712126 |
| imdb__V3a__seed1 | 64.61 | 65.52 | 73 | 5.9 | 2.0 | 20/19 | 3.65 | - | -/- | 2.545 | - | - | 1712126 |
| imdb__V3a__seed2 | 65.63 | 64.46 | 69 | 6.1 | 2.0 | 21/20 | 3.11 | - | -/- | 2.524 | - | - | 1712126 |
| imdb_ma__V3a__seed0 | 72.38 | 71.41 | 207 | 0.7 | 1.2 | 20/19 | 2.05 | - | -/- | 1.542 | - | - | 128689 |
| imdb_ma__V3a__seed1 | 71.73 | 70.64 | 166 | 0.8 | 1.2 | 18/18 | 1.77 | - | -/- | 1.794 | - | - | 128689 |
| imdb_ma__V3a__seed2 | 67.93 | 67.72 | 88 | 0.8 | 1.2 | 17/17 | 1.44 | - | -/- | 1.693 | - | - | 128689 |
| acm__V3b__seed0 | 94.94 | 93.18 | 67 | 7.0 | 3.0 | 25/20 | 3.63 | - | -/- | 2.326 | - | - | 946636 |
| acm__V3b__seed1 | 93.94 | 93.47 | 64 | 6.9 | 3.0 | 23/19 | 2.79 | - | -/- | 3.576 | - | - | 946636 |
| acm__V3b__seed2 | 93.91 | 92.98 | 34 | 7.6 | 3.0 | 26/23 | 3.84 | - | -/- | 2.208 | - | - | 946636 |
| dblp__V3b__seed0 | 93.41 | 93.73 | 48 | 8.8 | 2.9 | 48/42 | 14.05 | - | -/- | 2.341 | - | - | 890237 |
| dblp__V3b__seed1 | 94.32 | 94.62 | 107 | 7.1 | 2.9 | 50/45 | 16.06 | - | -/- | 2.287 | - | - | 890237 |
| dblp__V3b__seed2 | 93.38 | 94.14 | 47 | 8.7 | 2.9 | 45/39 | 13.04 | - | -/- | 2.459 | - | - | 890237 |
| imdb__V3b__seed0 | 67.06 | 64.65 | 99 | 6.5 | 2.0 | 28/24 | 8.91 | - | -/- | 2.614 | - | - | 1712126 |
| imdb__V3b__seed1 | 65.95 | 64.72 | 92 | 6.4 | 2.0 | 23/20 | 4.67 | - | -/- | 2.687 | - | - | 1712126 |
| imdb__V3b__seed2 | 66.29 | 65.98 | 70 | 6.6 | 2.0 | 22/20 | 2.81 | - | -/- | 2.363 | - | - | 1712126 |
| imdb_ma__V3b__seed0 | 65.17 | 64.43 | 3 | 0.9 | 1.2 | 12/13 | 1.01 | - | -/- | 0.039 | - | - | 128689 |
| imdb_ma__V3b__seed1 | 73.48 | 72.30 | 168 | 0.8 | 1.2 | 25/26 | 1.74 | - | -/- | 1.578 | - | - | 128689 |
| imdb_ma__V3b__seed2 | 72.91 | 71.88 | 285 | 0.7 | 1.2 | 31/32 | 2.22 | - | -/- | 1.491 | - | - | 128689 |
| acm__V4b__seed0 | 94.70 | 93.66 | 67 | 14.6 | 3.2 | 8/9 | 0.73 | 9.11 | 36/31 | 2.705 | - | 2.698 | 1421141 |
| acm__V4b__seed1 | 95.82 | 93.78 | 81 | 13.5 | 3.2 | 10/11 | 1.03 | 16.08 | 35/31 | 2.707 | - | 2.722 | 1421141 |
| acm__V4b__seed2 | 95.73 | 93.70 | 53 | 14.8 | 3.2 | 11/13 | 1.73 | 6.25 | 30/25 | 2.742 | - | 2.789 | 1421141 |
| dblp__V4b__seed0 | 94.21 | 93.93 | 45 | 16.5 | 3.4 | 42/41 | 16.86 | 11.16 | 39/34 | 2.630 | - | 2.190 | 1206982 |
| dblp__V4b__seed1 | 94.75 | 94.54 | 147 | 13.1 | 3.4 | 35/35 | 13.84 | 12.20 | 40/34 | 2.666 | - | 2.560 | 1206982 |
| dblp__V4b__seed2 | 93.97 | 94.01 | 86 | 14.7 | 3.4 | 30/28 | 10.50 | 13.59 | 42/36 | 2.908 | - | 2.375 | 1206982 |
| imdb__V4b__seed0 | 63.93 | 62.66 | 51 | 11.4 | 2.4 | 15/16 | 1.37 | 8.41 | 26/25 | 2.709 | - | 2.996 | 3157191 |
| imdb__V4b__seed1 | 64.76 | 63.98 | 55 | 11.3 | 2.4 | 17/19 | 1.97 | 8.26 | 25/23 | 2.814 | - | 2.869 | 3157191 |
| imdb__V4b__seed2 | 62.64 | 62.35 | 38 | 11.7 | 2.4 | 14/16 | 1.26 | 8.34 | 26/25 | 2.785 | - | 2.799 | 3157191 |
| imdb_ma__V4b__seed0 | 73.05 | 72.35 | 145 | 1.5 | 1.4 | 19/18 | 1.85 | 1.54 | 18/17 | 1.571 | - | 1.770 | 373826 |
| imdb_ma__V4b__seed1 | 70.01 | 69.39 | 131 | 1.5 | 1.4 | 19/18 | 1.76 | 1.77 | 19/18 | 1.693 | - | 2.085 | 373826 |
| imdb_ma__V4b__seed2 | 73.17 | 71.68 | 94 | 1.6 | 1.4 | 17/16 | 1.45 | 1.33 | 17/16 | 2.023 | - | 2.180 | 373826 |
| acm__V1_V4b__seed0 | 94.11 | 93.03 | 25 | 14.5 | 19.5 | 4/4 | 0.12 | 12.85 | 38/32 | 15.897 | 1.00 | 9.185 | 1401545 |
| acm__V1_V4b__seed1 | 94.91 | 94.26 | 58 | 17.1 | 20.3 | 7/8 | 0.10 | 15.71 | 41/33 | 15.915 | 1.00 | 9.429 | 1401545 |
| acm__V1_V4b__seed2 | 94.97 | 93.08 | 36 | 15.4 | 20.4 | 7/7 | 0.08 | 10.99 | 35/30 | 15.887 | 1.00 | 12.126 | 1401545 |
| dblp__V1_V4b__seed0 | 93.18 | 93.84 | 102 | 51.7 | 14.6 | 20/21 | 5.15 | 31.98 | 60/49 | 11.460 | 1.00 | 11.631 | 1204282 |
| dblp__V1_V4b__seed1 | 94.44 | 93.87 | 158 | 42.8 | 14.9 | 29/30 | 6.18 | 32.15 | 56/41 | 11.601 | 1.00 | 13.518 | 1204282 |
| dblp__V1_V4b__seed2 | 95.08 | 94.16 | 90 | 55.7 | 14.9 | 34/35 | 15.09 | 26.21 | 54/41 | 13.476 | 1.00 | 12.655 | 1204282 |
| imdb__V1_V4b__seed0 | 64.49 | 63.69 | 77 | 23.5 | 6.2 | 12/13 | 0.99 | 11.43 | 34/32 | 6.027 | 1.00 | 14.157 | 3154491 |
| imdb__V1_V4b__seed1 | 63.82 | 60.89 | 58 | 24.3 | 7.2 | 7/8 | 0.42 | 13.44 | 31/30 | 15.923 | 1.00 | 6.400 | 3154491 |
| imdb__V1_V4b__seed2 | 67.23 | 64.85 | 92 | 21.0 | 6.6 | 4/6 | 0.15 | 8.27 | 33/29 | 13.958 | 1.00 | 5.865 | 3154491 |
| imdb_ma__V1_V4b__seed0 | 71.76 | 71.03 | 135 | 3.2 | 1.5 | 18/18 | 1.73 | 1.53 | 16/16 | 2.749 | 1.00 | 4.613 | 377510 |
| imdb_ma__V1_V4b__seed1 | 73.99 | 72.26 | 184 | 2.8 | 1.5 | 20/20 | 2.20 | 1.67 | 17/17 | 3.906 | 1.00 | 4.075 | 377510 |
| imdb_ma__V1_V4b__seed2 | 72.91 | 71.53 | 116 | 3.3 | 1.5 | 18/18 | 1.68 | 1.25 | 15/16 | 3.353 | 1.00 | 3.295 | 377510 |
| imdb_ma__V4a_ego__seed0 | 70.99 | 69.88 | 217 | 0.6 | 1.2 | 20/20 | 2.33 | - | -/- | 2.263 | - | - | 354529 |
| imdb_ma__V4a_ego__seed1 | 52.86 | 52.60 | 5 | 0.8 | 1.2 | 9/9 | 1.02 | - | -/- | 0.120 | - | - | 354529 |
| imdb_ma__V4a_ego__seed2 | 73.27 | 72.07 | 148 | 0.7 | 1.2 | 19/19 | 1.96 | - | -/- | 2.605 | - | - | 354529 |

## Files
All in `/mnt/data/peeradon/h2snn-analysis/winplan_2026-11-29/V4/`:
- `STATE.txt`
- `make_configs.py`, `run_mem.py`, `map_activity.py`, `state_xcheck.py`, `mexp_probe.py`, `mexp_compare.py`, `collect.py`
- `table_wave1.md`, `trainval_*.md`
- `t4/` (pulled results)

TSUBAME job ids:

| Job | What |
|---|---|
| 9646809 | wave C |
| 9646951 | targeted tests |
| 9646958 | full suite |
| 9647351 | wave 1 |
| 9647352 | wave C map activity |
| 9648782 | (b) isolation and xcheck2 |
| 9648784 | ACM diagnostic |
| 9648796 | ACM reruns and probe |
| 9648798 | xcheck3 |
| 9648802 | matrix_exp compare |
