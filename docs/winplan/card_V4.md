# Card V4: H2S-NN v4 architecture, Stage 1 (code, screen, ablation gate)

Read `docs/winplan/README_rules.md` first; this card overrides it where it says so. Design source: `docs/H2S-NN_v4_architecture_card.md` (§2.0 holds the author decisions of 2026-12-01; where §§2–4 there differ from this card, this card wins).

- **Branch:** `wp-v4`, from `fe2527744a22260ca2d5728a2f1ba3867ac37e3e` (v3b, card 24).
- **Worktree:** `/mnt/data/peeradon/h2snn-wpv4`.
- **Analysis dir:** `/mnt/data/peeradon/h2snn-analysis/winplan_2026-11-29/V4/`. On TSUBAME: `$WP/V4`.
- **Machine:** TSUBAME `gpu_1` (H100) only.

## 0. Binding rules
1. **Validation only.** Every choice in this card uses the validation metric. Test is reported, labelled "not used for selection". Never use BOT, the test-objective tuner, or any test-selected configuration or checkpoint.
2. **One architecture.** Model v4 must be one architecture, used unchanged on every dataset and task. Stage 1 compares architectures; it never picks a variant per cell. The candidate is chosen by the rule in §5 over all four cells together.
3. **Same protocol as the control.**
   - Unchanged: data, splits, evaluation draws, checkpoint rule, LP head (spec 1.22 W2, BCE with 1:1 negatives), losses, epochs and patience.
   - Each arm changes only its own keys (§4).
   - No hyperparameter search in Stage 1. This overrides the README's allowance of 40 configurations.
4. **Defaults are bit-identical.** Every new key is off by default, and the default forward and backward equal `fe25277`:
   - `test_v3b_golden.py` and the mb0 compare report `differing: none`;
   - tuning fingerprints are unchanged (strip the new keys at their off values, as card F did with `CAPACITY_KEYS`).
5. **Never edit** the spec, the pre-registration, `v3b`, `vendor/`, other branches, or other sessions' jobs and checkouts. In-flight ops jobs that are not yours: 9645514, 9645515, 9645516, 9645528 and 9645529.

## 1. Facts verified on fe25277 (model session, 2026-12-01)
- **Maps.** `src/models/sheaf_maps.py` `TD1NodeToEdgeSheaf`:
  - `U_r` ∈ ℝ^{d×4} and `C_e` ∈ so(4), with `map_rank` = 4 (`MAP_RANK`);
  - the edge MLP is `2d + d_r → hidden → 7`, with the skew rows zero-initialised;
  - shared roles (ρ(r) = r) are antisymmetrised.
- **Encoder.** `src/models/node_encoder.py` computes `h0 = Dropout_enc(GELU(LN(W_t x) + q_t))`. A featureless type uses `GELU(LN(Emb_t[v]) + q_t)`, and the dropout is the last line (126).
- **The same `h0` goes everywhere.** In `h2snn_model.py`, `geometry_inputs()` and `path_inputs()` (664–673) return that dropped `h0` to the edge MLP and to g. The solve RHS is `h0` as well.
- **Solver.** `src/models/anchored_solve.py`:
  - `AnchoredSystem.apply / right_hand_side / jacobi_inverse` are at 239–263;
  - `grad_h0 = lam[:N]` is at 339;
  - the Jacobi values are `1 + τ·d_v`, with `d_v` from `EliminatedOperator.diagonal_scalars` (`sheaf_energy.py:535`).
- **`[x*, h0]` readout.** It already exists as `ablation.ego_head`, and card G (`readout_mode: concat`) tested it on NC: no gain.
- **Card F (`wp-f`) is not reused.** It has a separate sheaf per block, its own `c_e` per block, and solves the blocks one after another. It also refuses the gate arms.
- **Featureless types in the Stage 1 cells:**

  | Cell | Featureless type |
  |---|---|
  | ACM NC | type 3, term (1,902) |
  | DBLP NC | type 3, venue (20) |
  | IMDB NC | type 3, keyword (7,971) |
  | IMDB M–A LP | `Actor` (F17) |

  Log, per run, which types are featureless and their λ.
- **Control `d`:** 128 on the three NC cells; 16 on IMDB M–A LP. Both are divisible by 4.

## 2. Code: new `ModelConfig` keys (all off by default)

| Key | Default (off) | Stage 1 values | Variant |
|---|---|---|---|
| `sheaf_stalk_dim` | `None` (TD-1 as now) | 4 | V1 |
| `geom_dropout` | `None` (geometry reads the anchor's `h0`) | 0.0, 0.2, 0.5 | V2 |
| `featureless_init` | `"embedding"` | `"type_only"` | V3 |
| `featureless_anchor_weight` | 1.0 | 0.05 | V3 |
| `num_solves` | 1 | 2 | V4b |

Validate every key in `ModelConfig.__post_init__` (not cast silently). Stage 1 scope: full-batch NC and LP only. With any key on, refuse (raise):
- mini-batch scopes (`scope_index` not None);
- graph classification;
- graphs with no featured type (`in_channels == 0`) under `type_only`;
- the combinations listed per variant below.

Mini-batch support is a Stage 2 card.

### V1: block SO(4) sheaf (`sheaf_stalk_dim: 4`)
- **Shape.** Requires `d % 4 == 0`. K = d / 4 channels; the stalk `x_v` is viewed as `[K, 4]`.
- **Maps, per fact `e = (u → v)` of relation `r`, per channel `c`:**
  - ρ(r) ≠ r: `F_{u◁e} = c_e I_4` and `F_{v◁e} = c_e R_r^{(c)} exp(C_e^{(c)})`;
  - ρ(r) = r: `F_{u◁e} = c_e exp(−C_e^{(c)}/2)` and `F_{v◁e} = c_e exp(+C_e^{(c)}/2)`, with the edge-MLP skew part antisymmetrised over the two input orders and the scale input symmetrised, exactly as `_edge_outputs` does now.
- **Frames.** `R_r^{(c)} = matrix_exp(skew(A_r^{(c)}))`, with `A` of shape `[R_f, K, 6]` drawn N(0, 1) per coefficient, one per relation with ρ(r) ≠ r. There is no FastHPP frame and no `U_r` under V1, and `map_rank` is unused.
- **Edge MLP.** `2d + d_r → edge_mlp_hidden_dim → 6K + 1`. The 6K skew rows (weights and bias) are zero (so `C_e = 0` at init); the scale row keeps the default `nn.Linear` init. `c_e = softplus(s_e) + map_scale_eps`.
  - **One `c_e` per fact, shared by all K blocks.** So `a_e = c_e²`, `D_v` stays scalar, and there is **one sheaf and one anchored solve on `[rows, d]`**. The solve, normalisation, PCG, Jacobi and backward are unchanged.
- **Operator.** A new matrix-free `BlockSOMapOperator` in `map_operators.py` implements every method and attribute of the map-operator protocol that `SheafEnergyOperator`, `EliminatedOperator`, `PathTransportOperator`, `build_cell_group`, `IncidenceComplex` and the model use:
  - `apply`, `apply_T`, `apply_inverse`, `apply_inverse_T`, `apply_orthogonal`, `apply_orthogonal_T`, `select`, `num_edges`, `d`, `scale`, `stored_elements`, and `materialize` (tests only);
  - inputs `[E, d]` and `[E, n, d]`;
  - storage per fact: `[K, 4, 4]` orthogonal blocks plus the scale.

  Grep for every call site; do not assume the list above is complete.
- **Anchored-solve params.** `(scale [E], instance blocks [E, K, 4, 4], frames [R_f, K, 4, 4], *betas)`, so `build(*params)` rebuilds the operator, as with `TD1Factors`. The edge MLP runs under `checkpoint_if_grad`, as now.
- **Arms under V1:**
  - `ablation.fact_maps_identity` (S2): `IdentityMapOperator`, scale only, as now;
  - `evaluation.type_only_maps` (N2c): `C_e = 0`;
  - `arm: no_path_cells` and `ablation.path_weight_input: endpoints` work unchanged;
  - refuse `arm: free_cell_maps`.

### V2: separate geometry input (`geom_dropout`)
- **Encoder.** `TypeSpecificNodeEncoder` can return `h_clean`, its output before the dropout.
- **When `geom_dropout` is set**, the model computes, in this RNG order:
  1. `h_anchor = F.dropout(h_clean, encoder_dropout)`;
  2. `h_geom = F.dropout(h_clean, geom_dropout)`, skipped when `geom_dropout == 0`.
- **Where each goes.** `h_geom` feeds the edge MLP (`geometry_inputs`) and g (`path_inputs`). `h_anchor` feeds the solve RHS and everything else that reads `h0` now.
- **`None`** (default): the current code path, one dropout call, one tensor.
- **At evaluation**, `h_geom == h_anchor == h_clean`.

### V3: featureless types (`featureless_init`, `featureless_anchor_weight`)
- **`type_only`.** A featureless type gets no `nn.Embedding`; its pre-activation is the type embedding alone: `h_clean_v = GELU(q_t)` (same LN-free form for every node of the type). Featured types are unchanged.
- **Weighted anchor.** The anchor weight of node v is `λ_v = w_{t(v)} / max_s w_s`, where:
  - `w_t = featureless_anchor_weight` if type t is featureless, else 1;
  - the max runs over the node types present in the graph;
  - λ is fixed, never learned.

  With weights `Λ = diag(λ_v)` on the node block:
  - `apply`: `M Y = τ L̂ Y + P^T Λ P Y`;
  - RHS `b = P^T Λ h0`;
  - Jacobi `1 / (λ_v + τ d_v)` on nodes (other rows unchanged);
  - backward `grad_h0 = Λ μ_x`, with `Mμ = g`; the `θ_τ` and map gradients keep their current form.

  Pass `Λ` into `AnchoredSolve` as a constant, non-differentiable `[N]` tensor. `None` keeps today's code path exactly (no multiplication by ones).
- **No-featured-type case.** Under the normalisation `Λ = I`. Test that the output then equals the default.

### V4b: two stacked solves (`num_solves: 2`)
- **Layer 1** is the current solve: geometry from `h_geom^{(0)}` (= `h_anchor^{(0)}` without V2), RHS `h_anchor^{(0)}`, `θ_τ`, giving `x^{⋆(1)}`.
- **Mixing:** `h^{(1)} = LN(x^{⋆(1)} + Dropout_{classifier_dropout}(GELU(W_mix [x^{⋆(1)}, h_anchor^{(0)}] + b_mix)))`, with `W_mix: 2d → d`.
  - The residual is on `x*`, never on `h_clean`, so no undropped feature reaches the output.
  - There is no new dropout key.
- **Layer 2:**
  - its own edge-map module (same family as layer 1: TD-1, or V1 blocks when `sheaf_stalk_dim` is set), its own g (path encoder plus gate, bias init `log(path_weight_init)`) and its own `θ_τ^{(2)}` (init `log(tau_init)`, in the scalar parameter group, and `tau_stop` applies);
  - geometry and RHS are both `h^{(1)}`;
  - same WISP cells as layer 1 (no new draw);
  - same `Λ`;
  - solves for `x^{⋆(2)}`.
- **Readout:** `x^{⋆(2)}` alone, on NC and on LP (shared LP head unchanged). Refuse `ablation.ego_head`.
- **Creation order.** Layer-2 modules and `W_mix` are created **after every existing parameter**, so the default build draws the same RNG. At `num_solves: 1` none of them exists.
- **Arms.** Under `fact_maps_identity`, `no_path_cells` and `endpoints`, both layers take the arm. Refuse every other arm, `knockout_nodes`, `type_only_maps` and `record_solve_state`.
- **Bookkeeping:**
  - the WISP adaptive proposal keeps reading layer 1's `w_f`;
  - warm start is per layer;
  - log `tau_2`, the PCG stats and the path log-weight stats of layer 2 with the suffix `_l2`.
- **Refactor.** Moving the solve body into a per-layer helper is fine only if golden and mb0 still compare `differing: none`.

## 3. Diagnostics (every Stage 1 run)
- Time per epoch (s);
- peak GPU memory (`torch.cuda.max_memory_allocated`, GB);
- PCG forward/backward iterations at the best epoch;
- τ (and `tau_2`) at the best epoch;
- **map activity at the best checkpoint**, computed by an analysis-only script that reads the checkpoint (no `src/` change) in an evaluation forward:
  - the mean over facts of `‖exp(C_e) − I‖_F`, and the share of the d dimensions it rotates (4/d for TD-1, all for V1);
  - for V1, the share of channels with `‖exp(C_e^{(c)}) − I‖_F > 1e-3`.

  It shows whether the maps stay at I.

## 4. Runs
- **Configs.** Every run's config is the control config of its cell and seed (README rule 5), with only the arm's keys changed.
  - Control dirs: `…/0b9873d…/experiments/h2snn/{acm,dblp,imdb}_h2snn_c23/final_seeds/` and `…/h2snn_link_prediction_imdb_ma/final_seeds/`.
  - Where a seed has no final-seed config, take the seed-0 config and set `seed` (and `exp_name`, `output_dir`). Check, and record in the report, that seed-s configs differ from seed 0 only in those keys.
  - Set `use_wandb: false`, with `exp_name = <cell>__<arm>__seed<s>`.
- **Where runs execute.**
  - Control and V4a run on the existing fe25277 checkout (config only).
  - Code arms run on a clean checkout of the `wp-v4` code sha (`wp_checkout.sh`).

| Wave | Arms | Cells | Seeds | Runs | When |
|---|---|---|---|---|---|
| C | `control` (fe25277, config only) | 4 | 0–5 | 24 | **submit first, before any coding** |
| C | `V4a_ego` = `ablation.ego_head: true` (fe25277, diagnostic only) | IMDB M–A LP | 0–2 | 3 | with wave C |
| T | full suite: `python -m unittest discover -s tests -t .` → `$WP/V4/suite.log` | – | – | 1 | after the code commit |
| 1 | `V1`; `V2_g0`, `V2_g02`, `V2_g05`; `V3a` (`type_only`); `V3b` (`type_only` + λ 0.05); `V4b`; `V1_V4b` | 4 | 0–2 | 96 | after the targeted tests pass (§7) |
| 2 | `combined` (rule in §5) | 4 | 0–2 | 12 | after wave 1 |
| 3 | gate (§6) | 4 | 1–5 | ≤ 80 | after the §5 rule names a candidate |

Pack short runs several per task (`cmd1 & cmd2 & wait`) when memory allows. `h_rt` ≤ 12:00:00.

## 5. Selection rule (fixed before any result; mechanical)
1. **Metric.** For each cell, the validation score is the quantity the control's checkpoint rule selects on:
   - NC (card 23 C6): the smoothed validation Macro-F1;
   - LP: validation ROC-AUC.

   Take the value at the selected checkpoint from `best_test_metrics.json`, and name the key in the report. Values are in points (×100).
2. **Δ.** `Δ_c(arm)` = the arm's 3-seed validation mean minus the control's 3-seed validation mean (seeds 0–2), per cell.
3. **Score.** `S(arm)` = the mean of `Δ_c` over the four cells.
4. **Eligibility.** An arm is eligible if no cell has `Δ_c < −1.0`. A run that stops (τ-stop, T_max, non-finite) counts as a failed seed. An arm with any failed seed in a cell is ineligible and is reported.
5. **The `combined` arm (wave 2)** is `V1 + V4b`, plus:
   - the V2 arm with the highest `S`, if that `S > 0` (else no V2);
   - the V3 arm (V3a or V3b) with the highest `S`, if that `S > 0` (else no V3).
6. **Candidate.** The eligible arm with the highest `S` among the wave-1 and wave-2 arms. If the top two are within 0.10, take the one with fewer keys on.
7. **No candidate.** If no eligible arm has `S > 0`, do **not** run the gate: report and stop (STOP & DISCUSS).

## 6. Phase 1b: core-thesis ablation gate (candidate only; seeds 1–5, paired)
- **Arms on the candidate:**
  - `v4_full`;
  - `v4_no_path_cells` (`model.arm: no_path_cells`);
  - `v4_S2` (`ablation.fact_maps_identity: true`);
  - `v4_endpoints` (`ablation.path_weight_input: endpoints`).

  `v4_full` seeds 1–2 are reused from waves 1–2 (same code and config), so only seeds 3–5 run. The control comes from wave C.
- **PASS** if both hold:
  - (i) the mean over the four cells of the paired 5-seed validation difference `v4_full − control` is > 0;
  - (ii) on IMDB NC **and** IMDB M–A LP, the paired 5-seed validation means satisfy `v4_full − v4_no_path_cells` > 0 and `v4_full − v4_S2` > 0.
- **Otherwise: STOP & DISCUSS.**
- **Warning signal.** Report `v4_endpoints` on every cell. Flag it in the report's first lines whenever it ties or beats `v4_full` on IMDB NC or IMDB M–A LP: by the author's rule this calls for a discussion even if the gate passes.
- **Seed overlap.** Selection used seeds 0–2, so the `v4_full − control` number on seeds 1–2 is mildly optimistic. State this. The paired arm differences are not affected.
- **After the gate, stop in every case.** Do not start Stage 2, sweeps or other datasets.

## 7. Tests (minimal; synthetic fixtures; never real data)
Write them in `tests/test_v4_architecture.py`. Run each targeted test as a TSUBAME task.
1. **Defaults.**
   - `test_v3b_golden.py`, the mb0 compare and the fingerprint tests pass unchanged;
   - with every new key off, model and optimizer state equal fe25277 (same parameter names, shapes and init values for a fixed seed).
2. **V1 operator.**
   - `apply`, `apply_T`, `apply_inverse` and `apply_inverse_T` equal the materialised block-diagonal matrices;
   - every block is orthogonal with det +1 (1e-6);
   - swapping the stored orientation of a ρ(r) = r fact leaves the materialised `L` unchanged.
3. **V1 non-cancellation.** On a symmetric 2-hop path u –r→ m ←r– v with nonzero C (perturbed last layer) and `h_u ≠ h_v`, the composite transport differs from I on every channel.
4. **V3.**
   - `torch.autograd.gradcheck` (float64) of `AnchoredSolve` with λ ∈ {1, 0.05} on a toy operator, for `h0`, `θ_τ` and one map parameter;
   - an isolated featureless node gives finite output;
   - a graph whose types are all featureless gives the default output (normalisation `Λ = I`);
   - `type_only` has no per-node parameter, and all rows of a featureless type have equal `h_clean`.
5. **V2.** In train mode, with `encoder_dropout 0.9` and `geom_dropout 0`, `h_geom` has no zeros and `h_anchor` about 90 %. In eval mode they are equal.
6. **V4b.**
   - forward and backward are finite, and `θ_τ`, `θ_τ^{(2)}`, both edge MLPs, both g's and `W_mix` get nonzero gradients;
   - it runs under `no_path_cells`, `fact_maps_identity` and `endpoints`, alone and with V1.
7. **Full suite** once (wave T).

## 8. Stop and report (do not work around)
Stop and report if any of these happens:
- the base hash differs;
- a default-path test differs;
- this card is ambiguous or contradicts the code;
- a new key would need a spec decision not listed here;
- more than one seed of an arm hits T_max or τ-stop (do not change solver settings or tolerances);
- the gate says STOP.

## 9. Deliver
- `report.md` in the analysis dir, and `docs/winplan_report_V4.md` on `wp-v4`, containing:
  - the verified facts and any deviations;
  - per arm, cell and seed: val / test (test not used for selection), failed seeds, time per epoch, peak memory, PCG iterations, τ, map activity;
  - the §5 table (`Δ_c`, `S`, eligibility) and the candidate;
  - the gate table (paired differences per cell) and the verdict;
  - the V4a LP diagnostic;
  - parameter counts per arm;
  - code sha(s), with the GPU type for each run.
- Hand-offs (phase 1, while jobs run): job ids, expected end, what to run next.
- The last line of the final report:
  `branch=wp-v4 sha=<full head sha> card=docs/winplan/card_V4.md base=fe2527744a22260ca2d5728a2f1ba3867ac37e3e`
