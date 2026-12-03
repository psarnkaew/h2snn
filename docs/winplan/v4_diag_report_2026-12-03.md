<!-- Copy of docs/winplan_report_V4_diag.md on branch wp-v4 (e629d32), for reading in design-docs. -->
# Card V4-diag Phase 1: diagnostics A and C (analysis only, nothing adopted)

- **Card:** `docs/winplan/card_V4_diag.md` (design-docs), Phase 1 items 3-5.
- **Runs:** TSUBAME job 9666199, code 21d560ca9701cc4f5008b06c69fa43d493f438cf, one H100 per task. 80 runs, all `status: ok`, none missing or non-finite. Total wall time 3.7 h (ACM 1.06, DBLP 1.62, IMDB 0.43, IMDB M-A 0.59). Peak GPU memory ≤ 5.6 GB (DBLP).
- **Configs:** T-control's val-selected trial per cell (`V4/diag/tcontrol_val_selected.json`, built by `V4/diag/make_diag.py`), seeds 0-4, with one change per variant:
  - `no_path_cells`: `model.arm: no_path_cells`;
  - S2: `ablation.fact_maps_identity: true`;
  - h0only: `ablation.h0_only_readout: true`;
  - lowtau: `tau_init 0.1` + `optim.scalar_lr_scale 1e-9`. No fixed-τ hook exists, and this also freezes g's bias.
- **Pairing:** with T-control's val-selected 5-seed finals (`results_v4.jsonl`, `per_seed_all`; seed 0 = trial run), by seed.
- **Script:** `H2S-NN/scripts/analyze_v4_diag.py`. Full output: `V4/diag/diag_table.md`.
- **Units:** points ×100. NC uses val = `val_smoothed_score` and test = `test_macro_f1`. LP uses val = `val_auroc` and test = `test_random_auroc`.

## Paired differences (diag − T-control), 5 seeds

| cell | T-control val / test | variant | val | test | Δ val | Δ test | per-seed Δ test (s0..s4) |
|---|---|---|---|---|---|---|---|
| ACM | 95.34 / 93.10 | no_path_cells | 93.85 | 92.80 | −1.49 | −0.30 | +0.76 −0.49 −0.35 −0.79 −0.63 |
| | | S2 | 94.78 | 93.88 | −0.56 | +0.78 | +1.05 +0.27 +0.34 +1.80 +0.44 |
| | | h0only | 91.69 | 87.94 | −3.65 | −5.16 | −4.60 −4.93 −6.28 −4.26 −5.74 |
| | | lowtau | 93.58 | 90.12 | −1.76 | −2.98 | −2.11 −2.82 −3.11 −1.13 −5.71 |
| DBLP | 95.06 / 94.37 | no_path_cells | 90.27 | 89.32 | −4.79 | −5.05 | −8.08 −0.50 −0.05 −8.30 −8.34 |
| | | S2 | 95.40 | 94.40 | +0.34 | +0.03 | −0.46 −0.52 +0.54 +0.46 +0.13 |
| | | h0only | 79.17 | 78.72 | −15.89 | −15.65 | −16.96 −16.08 −14.41 −13.78 −17.01 |
| | | lowtau | 85.99 | 85.71 | −9.07 | −8.66 | −7.91 −7.52 −5.37 −7.85 −14.66 |
| IMDB | 65.96 / 64.51 | no_path_cells | 65.06 | 63.24 | −0.90 | −1.28 | −2.53 −1.85 −0.24 −1.23 −0.53 |
| | | S2 | 65.96 | 64.64 | +0.00 | +0.13 | −0.60 −0.51 +1.19 +0.81 −0.25 |
| | | h0only | 54.21 | 55.54 | −11.75 | −8.97 | −9.19 −8.69 −9.16 −8.85 −8.96 |
| | | lowtau | 64.76 | 62.67 | −1.21 | −1.84 | −2.84 −2.06 −2.41 −1.51 −0.39 |
| IMDB M-A LP | 71.71 / 70.54 | no_path_cells | 70.75 | 69.63 | −0.96 | −0.90 | −1.27 −1.91 −1.08 −0.33 +0.07 |
| | | S2 | 68.86 | 67.96 | −2.85 | −2.58 | −1.04 −9.83 −1.53 +1.67 −2.17 |
| | | h0only | 52.20 | 50.81 | −19.51 | −19.73 | −21.88 −16.16 −22.81 −19.64 −18.15 |
| | | lowtau | 58.70 | 57.74 | −13.01 | −12.79 | −5.53 −14.97 −22.56 −0.71 −20.19 |

Fails / missing seeds: 0 in every row.

**Cross-check with the model session's paired Δ test:** all 16 values agree to 0.01. This includes the DBLP `no_path_cells` split (3 seeds about −8, 2 about 0) and the IMDB M-A S2 per-seed values.

## Reading rule (card item 5, applied literally)
- **(i) h0only.** Δ val is −11.75 on IMDB and −19.51 on LP. The rule needs > +1.0, so it **does not fire**.
- **(ii) lowtau.** Δ val is −1.21 on IMDB and −13.01 on LP. It **does not fire**. Removing or freezing the smoothing hurts on every cell, so nothing here supports building the L13 band-pass solve.
- **"Ties or beats" definition.** A cell ties or beats T-control when the paired Δ is ≥ −1.0. Two readings are given:
  - val only;
  - val and test together, i.e. both inside ±1.0 or above. The strict "both within ±1.0" gives the same counts here.
- **`no_path_cells`.**
  - Val only: 2/4 cells (IMDB −0.90, LP −0.96).
  - Val and test: 1/4 (LP).
  - It **does not fire** on either reading.
- **S2 (`fact_maps_identity`).**
  - Val only: 3/4 (ACM −0.56, DBLP +0.34, IMDB +0.00).
  - Val and test: 3/4 (the same cells; Δ test +0.78 / +0.03 / +0.13).
  - It **fires** on both readings. Record for the author: "core mechanism adds no measurable signal after tuning", for the learned fact maps (S2). It is not recorded for path cells.
  - S2 is worse on LP (Δ val −2.85). That cell is partly carried by seed 1 (next section).

## The two odd cases (read from metrics.jsonl / run logs)
- **DBLP `no_path_cells`, seeds 0, 3 and 4 (Δ test about −8): early stopping on a plateau.** There was no collapse and no non-finite value.
  - All 5 seeds rise to a val macro-F1 plateau of about 0.85-0.88 by epochs 80-120, with train accuracy about 0.80-0.83 there.
  - Seeds 0, 3 and 4 hit patience 40 on that plateau:
    - seed 0: best epoch 121, stopped at 161;
    - seed 3: best 113, stopped at 153;
    - seed 4: best 79, stopped at 119.
  - Seeds 1 and 2 had a val improvement inside the patience window. They then climbed again after about epoch 150-200, reaching train accuracy about 0.96-0.98 and val about 0.95:
    - seed 1: best 297, stopped at 337;
    - seed 2: best 358, stopped at 398.
  - So the −8 seeds are runs stopped before a second rise that the other seeds reached. The epoch cap (500) was not hit.
  - T-control's DBLP best epochs are 69-91.
- **IMDB M-A S2, seed 1 (Δ test −9.83): the checkpoint is epoch 0.**
  - Val AUROC was highest at epoch 0 (0.571) and fell steadily to 0.517 by epoch 40, while the train loss fell from 1.02 to 0.68 and val loss from 0.87 to 0.70. Early stopping fired at epoch 40, so the selected checkpoint is the epoch-0 model (test 56.99).
  - The epoch-0 train loss (1.02) is higher than seed 0's (0.68).
  - PCG converged at every epoch, and no value is non-finite.
  - T-control seed 1 is itself the weak control seed (66.82, best epoch 283).

## Not checked
- Why the DBLP `no_path_cells` plateau is escaped on some seeds and not others: no run beyond patience was made.
- Why IMDB M-A S2 seed 1's val AUROC falls from epoch 0: initialisation was not inspected.
- The same early-checkpoint pattern is visible in other LP diag rows but was not analysed: lowtau seeds 2 and 4 have best epochs 2 and 0, and h0only seed 2 has best epoch 2. lowtau seeds 0 and 3 stopped at the 500-epoch cap (best epoch 499).
- lowtau is not a pure fixed-τ test, because g's bias is frozen too.
- Diagnostics were run only at T-control's config, not re-tuned per variant. No other arm was checked.

## Addendum (2026-12-03 evening JST): independent reproduction, the undefined "ties", caveats

### Reproduction
- **Check:** all 80 run directories of job 9666199 have `best_test_metrics.json`, and no `run.log` contains a Traceback. All 20 tasks ended with exit status 0. Nothing is missing.
- **Second script:** `V4/diag/analyze_AC.py` (analysis dir, not in git; also on TSUBAME). It is written independently of `scripts/analyze_v4_diag.py` and was run from `$WP/V4`. Its output is `V4/diag/diag_AC.md`.
- **Pairing:** each diag run is paired by seed with T-control's val-selected 5-seed finals (`tune4/T-control/<cell>/results_v4.jsonl`, `per_seed_all`). The last column counts the seeds where the variant's val beats the control's.
- **Result:** every Δ val and Δ test agrees with the table above to 0.01.

| cell | variant | n | ctrl val | var val | Δval | ctrl test | var test | Δtest | seeds val>ctrl |
|---|---|---|---|---|---|---|---|---|---|
| acm | no_path_cells | 5 | 95.34 | 93.85 | -1.49 | 93.10 | 92.80 | -0.30 | 0/5 |
| acm | S2 | 5 | 95.34 | 94.78 | -0.56 | 93.10 | 93.88 | +0.78 | 0/5 |
| acm | h0only | 5 | 95.34 | 91.69 | -3.65 | 93.10 | 87.94 | -5.16 | 0/5 |
| acm | lowtau | 5 | 95.34 | 93.58 | -1.76 | 93.10 | 90.12 | -2.98 | 1/5 |
| dblp | no_path_cells | 5 | 95.06 | 90.27 | -4.79 | 94.37 | 89.32 | -5.05 | 1/5 |
| dblp | S2 | 5 | 95.06 | 95.40 | +0.34 | 94.37 | 94.40 | +0.03 | 3/5 |
| dblp | h0only | 5 | 95.06 | 79.17 | -15.89 | 94.37 | 78.72 | -15.65 | 0/5 |
| dblp | lowtau | 5 | 95.06 | 85.99 | -9.07 | 94.37 | 85.71 | -8.66 | 0/5 |
| imdb | no_path_cells | 5 | 65.96 | 65.06 | -0.90 | 64.51 | 63.24 | -1.28 | 1/5 |
| imdb | S2 | 5 | 65.96 | 65.96 | +0.00 | 64.51 | 64.64 | +0.13 | 4/5 |
| imdb | h0only | 5 | 65.96 | 54.21 | -11.75 | 64.51 | 55.54 | -8.97 | 0/5 |
| imdb | lowtau | 5 | 65.96 | 64.76 | -1.21 | 64.51 | 62.67 | -1.84 | 1/5 |
| imdb_ma | no_path_cells | 5 | 71.71 | 70.75 | -0.96 | 70.54 | 69.63 | -0.90 | 0/5 |
| imdb_ma | S2 | 5 | 71.71 | 68.86 | -2.85 | 70.54 | 67.96 | -2.58 | 1/5 |
| imdb_ma | h0only | 5 | 71.71 | 52.20 | -19.51 | 70.54 | 50.81 | -19.73 | 0/5 |
| imdb_ma | lowtau | 5 | 71.71 | 58.70 | -13.01 | 70.54 | 57.74 | -12.79 | 0/5 |

IMDB S2's Δ val is 0.0000 to four decimals.

### Item 5 applied literally, and where it is not numerically defined
- **Smoothing rule.** The card's text: "(i) or (ii) ≥ T-control on IMDB or LP by more than 1 point (5-seed val)". This is numerically defined.
  - h0only: −11.75 (IMDB), −19.51 (LP).
  - lowtau: −1.21 (IMDB), −13.01 (LP).
  - No cell is above +1.0, so the rule **does not fire**. Nothing here supports building the L13 band-pass solve.
- **Core-mechanism rule.** The card's text: "`no_path_cells` or S2 ties or beats T-control on 3 or more cells".
  - "Beats" is defined: Δ val > 0.
  - **"Ties" is not defined in the card.** It gives no tolerance, and it does not say whether a per-seed test or the paired mean is meant.
  - The section above chose the tolerance Δ val ≥ −1.0. That tolerance is borrowed from §4 eligibility; the card does not give it.
  - The outcome depends on that choice, as the table below shows (counts of cells with Δ val ≥ −t).

| tolerance t (points) | no_path_cells | S2 | rule fires? |
|---|---|---|---|
| 0 (beats, or exactly equal) | 0/4 | 2/4 (DBLP +0.34; IMDB +0.00) | no |
| 0.5 | 0/4 | 2/4 | no |
| ≥ 0.56 (e.g. 1.0) | 2/4 at 1.0 (IMDB −0.90, LP −0.96) | 3/4 (+ ACM −0.56) | yes, for S2 only |

- **What decides it:** whether ACM's S2 Δ val of −0.56 counts as a tie. In that cell S2 is below the control on all 5 seeds (0/5).
- **"Or" across the two variants.** The card's "or" can be read per variant (as above) or per cell (either variant ties on that cell). The per-cell reading gives 2/4 cells at t = 0 and 4/4 at t = 1.0.
- **Seeds 1–4 only** (seed 0 removed, caveat (c)):
  - S2 Δ val is −0.32 / +0.50 / +0.31 / −3.27 (ACM / DBLP / IMDB / LP). That is 2/4 at t = 0 and 3/4 at t ≥ 0.32.
  - no_path_cells is −1.31 / −3.45 / −0.11 / −0.90.
- **Decision on "ties" is the author's.**
  - With any tolerance below 0.56, the core-mechanism rule does not fire.
  - With the −1.0 tolerance used above, it fires for S2 (learned fact maps) only, and never for path cells.

### Caveats
- **(a) No re-tuning.** h0only and lowtau ran on T-control's tuned configuration without re-tuning. A drop therefore mixes two effects: "diffusion helps", and "the config was tuned for a model with diffusion". The size of the h0only and lowtau drops is an upper bound on the value of smoothing, not a measurement of it. The same holds, more weakly, for `no_path_cells` and S2.
- **(b) lowtau also freezes g's bias.** lowtau uses `optim.scalar_lr_scale 1e-9`, which freezes τ and also g's bias. It is not a pure fixed-τ test (no fixed-τ hook exists).
- **(c) Selection optimism.** Seed 0 is the tuned trial itself, chosen as the best of 100 by its own validation score.
  - In T-control's finals, seed 0 has the highest val on every cell: ACM 96.07, DBLP 96.61, IMDB 67.79, LP 73.70.
  - Every variant's seed-0 pair therefore starts against an optimistically selected control. This biases the 5-seed Δ val against the variants.
  - Seeds 1–4 only are given above. They shrink the S2 and `no_path_cells` gaps on ACM, DBLP and IMDB, and do not change any smoothing-rule verdict.

First version: branch=wp-v4 sha=e5c810a28cfda97217f144f3889dd8caa3f323a4 card=docs/winplan/card_V4_diag.md base=88c0e9beea8b65884cc56696e2a89d877ecd95e7. The addendum is in the next commit on wp-v4.
