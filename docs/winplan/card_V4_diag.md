# Card V4-diag + V4-S: finish Stage 1b, diagnostics A/C, structural input for featureless types

Author decision, 2026-12-03: do everything now. The design session will be handed to a new account, so every step must leave its state on disk and in git.
- **Branch:** `wp-v4`.
- **Analysis dir:** `/mnt/data/peeradon/h2snn-analysis/winplan_2026-11-29/V4/`.
- **Rules:** card V4 and card V4 Stage 1b (validation selects; test-selected finals are labelled; one architecture for every dataset; cut-off 2026-12-11 00:00 JST).
- **Jobs:** short (h_rt ≤ 12 h) and not chained more than 2 rounds. A long held chain locks a TSUBAME point deposit, which is why the earlier V4 chain was cancelled.

## Author decision 2026-12-03: structural input is part of the model
If `featureless_init: structural_d3` is adopted, it is **a component of H2S-NN itself**: the input encoder for featureless node types.
- **Every dataset and task:** HGB NC/LP, Freebase, H2GB (mini-batch included) and GC (a no-op where every type has features).
- **The paper** states it in the method section. It is not a per-dataset option, and it is not given to the baselines (they keep their own published inputs).
- **Consequences:**
  - the v4 freeze card must add mini-batch support (features computed once on the full training graph; the LP message graph only);
  - the fairness note becomes a method statement, not an open question;
  - an arm with `structural_d3` competes under the same §4 rule as every other arm.

## Phase 1: submit at once (no new code)
1. **Finals.** Run `finals_and_report.sh finals --force` for the 13 sweeps that are at or within 1 trial of their cap. Each gets val-selected and test-selected finals on seeds 1–4.
2. **Resubmit the unfinished sweeps** to their cap:
   - T-all ACM (42/100);
   - T-V1V4b ACM (39/99), IMDB M–A LP (54/99) and IMDB (93/99);
   - T-V4b ACM (61/99).

   When each finishes, run its finals.
3. **Diagnostic A (core mechanism, after tuning).**
   - On the T-control val-selected config of each cell, run `model.arm: no_path_cells` and `ablation.fact_maps_identity: true` (S2), seeds 0–4.
   - Paired against T-control's finals.
   - Report the paired val and test differences per cell.
4. **Diagnostic C (does smoothing help or hurt?).**
   - On the same configs, run (i) `ablation.h0_only_readout: true` (no diffusion) and (ii) τ fixed low: `tau_init` 0.1 with the τ learning rate 0 (or the existing fixed-τ hook, N2b), seeds 0–4.
   - Report as in A.
5. **Pre-fixed reading.** This is analysis only; nothing is adopted from it.
   - If (i) or (ii) is ≥ T-control on IMDB or LP by more than 1 point (5-seed val), the smoothing is hurting there, and a band-pass anchored solve (spec designated extension L13) is worth building.
   - If `no_path_cells` or S2 ties or beats T-control on 3 or more cells, record "core mechanism adds no measurable signal after tuning" for the author.

## Phase 2: code V4-S (structural input for featureless types)
- **New option** `model.featureless_init: structural_d3`, off by default and bit-identical.
  - Every featureless node type gets the D3 features of `wp-d` `src/data/featureless_features.structural_features()`: log1p counts per (relation, direction), the fraction of neighbours per node type, and log degree, z-scored. Reuse the function.
  - These go through the type's ordinary Linear + LayerNorm encoder, in place of the per-node `nn.Embedding`.
  - Works for graphs with some featured types (ACM term, DBLP venue, IMDB keyword, IMDB M–A actor) and graphs with none (Freebase).
- **LP.** Compute the features on the training message graph only: no validation or test edge. The leak test: adding or removing held-out edges changes no feature.
- **Tests** (minimal):
  - defaults bit-identical (golden / mb0 / state xcheck against a same-node fe25277 base);
  - the leak test;
  - the feature width per type;
  - one finite forward/backward on NC and on LP.
- **Arms** (one architecture each, 100 trials, seed-0 trials, d up to 256, finals val- and test-selected):
  - T-controlS = v3b + `structural_d3`;
  - T-allS = T-all with `structural_d3` in place of `type_only`.

  4 cells each.
- **Fairness note** for the report: the baselines do not get these features. The author decides on this before any number goes into the paper.

## Phase 3: report
- `tune4/stage1b_report.md` plus `docs/winplan_report_V4_stage1b.md` on `wp-v4`.
- Per cell:
  - every arm's val-selected and test-selected 5-seed val/test;
  - T-control;
  - the wave-C control;
  - **best baseline = the best of OUR OWN runs** (tuned cells and card PUB re-runs, 5 seeds; never paper values; name the source of each);
  - the §4 rule result and the gate if a candidate exists;
  - diagnostics A and C.

## Hand-off discipline
- After every unit, update `V4/STATE.txt`: jobs, shas, what is next, and the exact commands.
- Commit and push. Never leave work only in a session.
