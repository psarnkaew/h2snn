# H2S-NN v4, Stage 1: verification, decisions and results

**Written by:** the model session, 2026-12-02.
**For:** whoever reviews or continues the v4 design, including the author of `docs/H2S-NN_v4_architecture_card.md`.
**Scope:** everything done since the 2026-12-01 brief that asked to verify the v4 card against the frozen code, write the coding card and run Stage 1.

| Item | Where |
|---|---|
| Design card | `docs/H2S-NN_v4_architecture_card.md` (edited: §1 item 4b, §2.0) |
| Coding card | `docs/winplan/card_V4.md` (d9feabe) |
| Stage 1b card | `docs/winplan/card_V4_stage1b.md` (bd1863c) |
| Code | branch `wp-v4`, head `4d284bf` (code shas 3c3a4e5 → 2c17d59 → 4c443e0) |
| Agent report | `docs/winplan_report_V4.md` on `wp-v4` |
| Run tables | `/mnt/data/peeradon/h2snn-analysis/winplan_2026-11-29/V4/` (`table_wave1.md`, `trainval_*.md`) |

## 1. Summary
1. **At the v3b control's hyperparameters, no v4 repair improved H2S-NN.** By the rule fixed before the runs (§5 of card V4), no arm qualified, so the core-thesis ablation gate was not run.
2. **The best arm, V1 + V4b, scored S = −0.15 on validation.** Its four cells were ACM −0.63, DBLP −0.58, IMDB −0.68 and IMDB M–A LP +1.27.
3. **V1 alone made every cell worse.** Validation: ACM −3.00, DBLP −1.16, IMDB −2.24, LP −0.48. Test agrees.
4. **The comparison is confounded.** The control's hyperparameters came from 100 tuning trials for v3b; the v4 arms had none. The train-versus-validation curves fit this:
   - V4b and V1 + V4b overfit;
   - V1 underfits on ACM.

   The author therefore ordered Stage 1b, a tuned comparison with a validation objective; it is running.
5. **Two of the card's diagnoses are not supported by evidence so far:**
   - **Bottleneck A** (rank-4 maps, identity on most dimensions). With full-dimension SO(4) maps, every channel's maps do move away from I, yet results got worse. Card H's `map_rank` 8 and 16 were within seed noise.
   - **Bottleneck C on LP.** Removing the per-node `Actor` embedding (`type_only`) did not raise IMDB M–A LP: Δ −0.9 to −1.1 on validation. The −8.3 gap to PSHGCN has another cause.

## 2. Verification of the v4 card against frozen v3b `fe25277`
All code was read in the clean checkout `h2snn-runs/fe2527744a…`, checked `HEAD = fe25277` and clean.

| Card claim | Finding in code or data |
|---|---|
| Bottleneck A: TD-1 rank-4 maps cancel on symmetric meta-paths | Correct as algebra (`sheaf_maps.py:166-172`). But the identity dimensions do relation-blind PPR smoothing; they are not "dead". Card H `map_rank` 8/16 (seed 0, val) was within seed noise: ACM 94.93/94.34 vs 94.39; DBLP 95.66/95.10 vs 94.80; IMDB 66.74/68.08 vs 67.76. So this was treated as a hypothesis. |
| Bottleneck B: one dropped `h0` feeds the anchor, the edge MLP and g | Correct: `geometry_inputs()` and `path_inputs()` return the dropped `h0` (`h2snn_model.py:664-673`); the encoder applies its dropout last (`node_encoder.py:126`). |
| V3 touchpoints | Correct: `AnchoredSystem.apply/right_hand_side/jacobi_inverse` (`anchored_solve.py:239-263`), `grad_h0` (339); Jacobi uses the Schur-corrected `diagonal_scalars` (`sheaf_energy.py:535`). |
| V4a: `[x*, h0]` readout | It already exists as `ablation.ego_head`. Card G (`readout_mode: concat`) tested it with 3 seeds on NC: no gain. Val: DBLP 93.5–94.4 vs control 95.7; IMDB 66.2–67.5 vs 68.7. |
| Card F's `k = 4` channels are like V1 | No. Each block has its own sheaf and its own `c_e`; the k systems are solved one after another; the code refuses the S2 and `no_path_cells` arms. With `map_rank` 4 in 64-wide blocks, 93.75 % of each block is identity. |
| Card D's D3 structural features can be reused | `structural_features()` does not need a schema list. It is built only for graphs with no features on any type and only in the NC builder, and it uses the full edge set (LP would need the message graph). The "2-hop type visitation" part belongs to D4, which is meta-path pre-propagation. |
| Featureless types in the Stage 1 cells | Checked in HGB `node.dat`: ACM term (1,902 nodes), DBLP venue (20), IMDB keyword (7,971), IMDB M–A LP `Actor` (F17). |

**Maths checked numerically** (toy scalar Laplacians, not the full sheaf):
- V3 gradient `∂L/∂h0 = Λμ` (with `Mμ = g`) matches finite differences to 2e-10.
- **V3 risk the card did not mention.** On a graph with no featured type, `Λ = λI`, so V3 only rescales τ to τ/λ: no new function. The Jacobi-preconditioned condition number also grows to about 2,000 (λ = 0.01, τ = 12), which needs about 200 PCG iterations, more than `T_max = 100`. On a bipartite featured/featureless graph it stays ≤ 49.
- **V4b risk as written.** Its residual on the undropped `h_clean` would carry raw features to the output and reopen the label-memorisation route that dropout ≥ 0.91 closes on ACM.

## 3. Decisions approved by the author (2026-12-01)
- **One architecture.** v4 must be one architecture for every dataset and task. Stage 1 selects by a rule over all four cells, fixed before results.
- **D1 – D3 (V1):**
  - block-diagonal SO(4) frames `R_r^{(c)} = exp(skew(A))`;
  - one scale `c_e` per fact, shared by all K = d/4 blocks;
  - one anchored solve;
  - the gate arms are supported.
- **D4 (V3):**
  - V3a = `type_only` (no per-node embedding; featureless types start from `GELU(q_t)`);
  - V3b = `type_only` + `λ_fl = 0.05`;
  - λ is fixed and normalised, `λ_t / max_s λ_s`, so a graph with no featured type gets `Λ = I`, the v3b solve.
- **D5 (V4b):**
  - two stacked solves with `h^{(1)} = LN(x^{⋆(1)} + Dropout(GELU(W_mix [x^{⋆(1)}, h_anchor^{(0)}])))`, residual on `x*`;
  - layer 2 has its own maps, g and τ, and uses the same cells;
  - the readout is `x^{⋆(2)}` alone.
- **D6:** V4a is not run on NC; one diagnostic run on LP.
- **D7:** V5 is deferred.
- **D8:** Stage 1 uses only `type_only` (± λ); `structural_d3` is deferred to Stage 2.
- **Arms:** `V1 + V4b` added.

## 4. Implementation (`wp-v4`)
- **New `ModelConfig` keys** (off by default, bit-identical): `sheaf_stalk_dim`, `geom_dropout`, `featureless_init`, `featureless_anchor_weight`, `num_solves`. Scope: full-batch NC and LP only.
- **Commits:**

  | Commit | Content |
  |---|---|
  | 3c3a4e5 | main code |
  | 2c17d59 | layer 1 calls `_cell_weights` with 3 arguments again, as v3b (a test regression) |
  | 4c443e0 | `matrix_exp` is chunked above 2^22 matrices; V1 on ACM (8.75M 4×4 blocks) crashed in backward with a CUDA illegal memory access |
  | 4d284bf | report |

- **Bit-identity, checked against an fe25277 capture made on the same TSUBAME node:**
  - golden 1,282 tensors, mb0 136 tensors, state 5 cases: differing: none, at 3c3a4e5, 2c17d59 and 4c443e0;
  - chunked and single `matrix_exp` match to float32 rounding (max |diff| 4.8e-7 forward, 7.2e-7 backward).
- **Full suite** (1,044 tests):
  - `test_v3b_golden` and `test_T4_records` fail at node level (fe25277 fails them on the same node too, and so does card LPL);
  - `test_stop_conditions` was fixed in 2c17d59;
  - `test_partO_reload` failed only inside the suite and passes alone at both shas. It is an open item before any merge.
- **Review by the model session:** the solver, Λ, V2 dropout order, V4b mixing and readout, and the V1 map composition were checked against the card.

## 5. Stage 1 results
- **Setup:**
  - TSUBAME H100;
  - every arm uses the control's configuration (card 23 for NC, the 0b9873d final seeds for LP), changing only its own switches;
  - no hyperparameter search;
  - seeds 0–2.
- **Metrics (points ×100):** validation is `val_smoothed_score` (NC) or `val_auroc` (LP). Test is reported but not used for selection.
- **Selection rule (card V4 §5):**
  - `S` = the mean over the four cells of `Δ_c`;
  - an arm is eligible if no cell has `Δ_c < −1` and no seed failed;
  - the candidate must have `S > 0`.

### Validation (Δ vs control)
| Arm | ACM | DBLP | IMDB | IMDB M–A LP | S | Eligible |
|---|---|---|---|---|---|---|
| control (val) | 95.29 | 94.82 | 65.86 | 71.62 | 0 | ref |
| V1 | −3.00 | −1.16 | −2.24 | −0.48 | −1.72 | no |
| V2 geom 0 | −0.95 | −0.18 | −5.22 (one τ-stop seed) | +0.43 | −1.48 | no |
| V2 geom 0.2 | −0.82 | −0.16 | −3.37 (one τ-stop seed) | +0.50 | −0.96 | no |
| V2 geom 0.5 | −1.50 | +0.60 | +0.08 | +0.35 | −0.12 | no |
| V3a | −1.12 | −0.69 | −0.62 | −0.94 | −0.84 | no |
| V3b | −1.03 | −1.11 | +0.57 | −1.09 | −0.66 | no |
| V4b | +0.13 | −0.51 | −2.08 | +0.46 | −0.50 | no |
| V1 + V4b | −0.63 | −0.58 | −0.68 | +1.27 | −0.15 | yes, but S ≤ 0 |

### Test (not used for selection; Δ vs control)
| Arm | ACM | DBLP | IMDB | IMDB M–A LP |
|---|---|---|---|---|
| control (test) | 93.28 | 94.26 | 64.50 | 70.54 |
| V1 | −4.24 | −0.37 | −2.93 | −0.24 |
| V2 geom 0.5 | −0.31 | −0.23 | −0.46 | +0.26 |
| V3a | −0.02 | +0.03 | +0.68 | −0.62 |
| V3b | −0.07 | −0.09 | +0.61 | −1.00 |
| V4b | +0.43 | −0.10 | −1.51 | +0.60 |
| V1 + V4b | +0.18 | −0.30 | −1.36 | +1.07 |

For reference, the best baselines are ACM 94.47, DBLP 95.27, IMDB 67.11 and IMDB M–A 78.86 (published numbers; some re-runs under our protocol are lower, see `docs/winplan_status_2026-11-30.md` §9).

**V4a diagnostic** (`[x*, h0]` readout, IMDB M–A LP): val Δ −5.91, test 64.85 vs 70.54.

### Why the arms lost (train vs validation at the best epoch; full tables in `V4/trainval_*.md`)
- **V1:**
  - underfits on ACM: train 80–86 against the control's 89–95, with higher validation loss;
  - on DBLP it trains about 2× longer and generalises worse;
  - on IMDB it is unstable across seeds: one seed underfits (train 45), another overfits (train 79).
- **V4b and V1 + V4b:**
  - overfit on ACM and DBLP: train up, validation loss up (DBLP 0.22–0.35 vs 0.17–0.19);
  - on IMDB they peak early with a much higher validation loss (0.66–0.70 vs 0.50).
- **V3b on LP, seed 0:** stopped early (best epoch 3, then patience 40). Seeds 1–2 recovered slowly to 73.5 and 72.9 after epochs 168 and 285.
- **V2 on IMDB:** τ crossed `tau_stop` = 50 in one seed each (V2 geom 0 and geom 0.2).

### Cost
- Per epoch: V1 is 2–3× the control on DBLP (23–27 s vs 8 s) and 2× on IMDB. V1 + V4b is up to about 6× on DBLP.
- Peak memory: V1 on DBLP 14–15 GB vs 2.9 GB.
- Parameters: V3 removes 0.2–1.0M embedding parameters; V4b adds 0.2–0.4M.
- V1's maps are active: every channel moves away from I (mean ‖exp(C) − I‖_F between 3.7 and 12.5).

## 6. Conclusion and what is running
- **Conclusion.** Under the v3b-tuned hyperparameters, none of V1–V4b is an improvement, and the core-thesis gate has no candidate to test. Under the author's rules this is a warning signal: discuss the thesis before Stage 2.
- **Stage 1b (running; card `docs/winplan/card_V4_stage1b.md`).** The author's view is that the arms lost because they were not tuned.
  - Sweeps: W&B Bayesian, validation objective (mean of seeds 0–2), 30 trials per arm and cell, for T-V1, T-V2 (`geom_dropout` searched), T-V3 (λ searched), T-V4b and T-V1V4b.
  - Each sweep's first trial is the Stage 1 configuration.
  - The best trials are confirmed on 5 seeds and judged by the same rule; the gate runs only if an arm qualifies.
  - Budget: below the control's 100 trials. Tuning cut-off 2026-12-11 00:00 JST.
- **Open items:**
  - `test_partO_reload`, the suite-only failure, must be re-checked before any merge;
  - Freebase must use the same featureless-type input as every other dataset before a v4 freeze;
  - `structural_d3` and its fairness with the baselines are decided only if Stage 2 is reached.
