# Win-plan card MPF: meta-path pre-propagated feature input (ACM / DBLP / IMDB NC)

**Code:** branch `wp-mpf`, sha `3e6a473ac47bc891fdc088f12e0fdaa7ca3813fa` (from wp-df 68c1f14). Off by default and bit-identical.
**Runs:** TSUBAME gpu_1, one H100 94 GB per task, 3 runs packed per GPU. Jobs 9624613 (grid + search + suite), 9625106 (reg runs, main session) and 9628283 (seeds 1–4).

## What it is
- `data.metapath_feature_hops` H ∈ 1..3: for every node-type meta-path of 1..H hops from the target type, the end type's raw features are averaged along the path (card D's row-normalised type operators). Each path gives one block.
- Featureless end types are skipped (ACM term, DBLP venue, IMDB keyword). On all-featureless graphs, card D's structural features count as the input; with no featured end type, the build raises.
- **Model:** each block gets its own Linear to d; the blocks are fused (`mean`, or SeHGNN's semantic transformer + mean); then LayerNorm, GELU, Dropout. The result is added to the target rows of h0, and optionally also concatenated to the classifier input.
- WISP and the diffusion are unchanged. It works with `label_input_hops` and uses features only.
- **Tests** (`tests/test_winplan_mpf.py`): default bit-identical; block = dense reference; featureless graph raises.

## Phase 1 (seed 0, val Macro-F1)
- **Grid** H{1,2} × fusion × to_classifier × label hops, at the default MPF dropout 0.5: every cell is **below** the base seed 0.
  - ACM best 94.91 vs 94.39 (base seed 0 is low).
  - DBLP mean 87.7, best 90.81 vs 96.21.
  - IMDB mean 63.7, best 66.54 vs 67.57.

  The MPF branch overfits: train acc reaches 0.99 by about epoch 20.
- **Random search** (40 per cell over d, lr, dropouts, wd, walks, max_length and the MPF options): best ACM 95.52 (r34), DBLP 95.24 (r07), IMDB 67.23 (r04).
  - 15 configs failed: my sampler drew `label_input_hops: 1` on DBLP/IMDB, where no 1-hop meta-path returns to the target.
  - 8 runs stopped on the spec τ > 50 stop condition.
- **Heavy MPF regularisation** (main session, 18 runs: input/output dropout (0.5, 0.95), (0.8, 0.8), (0.9, 0.9), wd 0.01, mean fusion): this was the best family on DBLP and IMDB.

## Confirmation (top 3 per cell by seed-0 val, plus ties; seeds 0–4)
Cells show val / test. **Test was not used for selection.** min/run = wall minutes per run with 3 packed on one H100.

| Cell | Variant | s0 | s1 | s2 | s3 | s4 | val mean | test mean | Δval vs base | min/run |
|---|---|---|---|---|---|---|---|---|---|---|
| acm | base | 94.39 / 93.23 | 96.05 / 93.50 | 94.88 / 93.31 | 95.48 / 93.50 | 95.52 / 93.21 | 95.26 (5) | 93.35 | +0.00 | nan |
| acm | r34 | 95.52 / 92.01 | 93.82 / 92.19 | 94.34 / 92.04 | 94.39 / 92.36 | 94.37 / 93.46 | 94.49 (5) | 92.41 | -0.78 | 9.4 |
| acm | r32 | 95.50 / 93.69 | 94.41 / 93.57 | 95.50 / 93.60 | 94.39 / 92.97 | 93.77 / 93.92 | 94.71 (5) | 93.55 | -0.55 | 7.0 |
| acm | reg_h1_mi90_md90 | 94.94 / 93.23 | 94.91 / 93.41 | 94.37 / 93.46 | 94.91 / 93.55 | 93.24 / 93.07 | 94.48 (5) | 93.34 | -0.79 | 15.6 |
| acm | reg_h1_mi50_md95 | 94.94 / 92.66 | 96.05 / 93.50 | 94.94 / 93.33 | 96.62 / 93.75 | 93.81 / 93.18 | 95.27 (5) | 93.28 | +0.01 | 13.7 |
| dblp | base | 96.21 / 93.96 | 95.18 / 94.16 | 95.73 / 94.48 | 94.05 / 94.35 | 95.74 / 94.46 | 95.38 (5) | 94.29 | +0.00 | nan |
| dblp | reg_h2_mi50_md95 | 96.10 / 93.91 | 95.12 / 94.14 | 93.88 / 93.26 | 93.05 / 93.25 | 95.62 / 94.27 | 94.76 (5) | 93.77 | -0.62 | 61.0 |
| dblp | reg_h2_mi90_md90 | 95.27 / 93.96 | 94.34 / 94.11 | 94.87 / 94.51 | 94.48 / 94.15 | 95.26 / 94.29 | 94.85 (5) | 94.21 | -0.53 | 91.0 |
| dblp | r07 | 95.24 / 93.71 | 93.21 / 93.14 | 93.51 / 93.42 | 92.63 / 92.92 | 92.68 / 93.32 | 93.45 (5) | 93.30 | -1.93 | 23.6 |
| dblp | reg_h2_mi80_md80 | 95.24 / 94.17 | 94.35 / 93.93 | 94.37 / 94.10 | 92.75 / 93.57 | 94.03 / 94.06 | 94.15 (5) | 93.96 | -1.23 | 48.0 |
| imdb | base | 67.57 / 66.52 | 69.53 / 66.74 | 69.07 / 66.08 | 67.83 / 65.89 | 67.01 / 66.15 | 68.20 (5) | 66.27 | +0.00 | nan |
| imdb | reg_h2_mi80_md80 | 67.68 / 66.79 | 68.08 / 67.87 | 68.84 / 67.19 | 68.54 / 65.95 | 67.77 / 66.30 | 68.18 (5) | 66.82 | -0.02 | 9.1 |
| imdb | r04 | 67.23 / 64.81 | 66.93 / 65.61 | 66.92 / 64.95 | 67.79 / 64.81 | 65.65 / 62.08 | 66.90 (5) | 64.45 | -1.30 | 4.7 |
| imdb | reg_h2_mi50_md95 | 67.20 / 66.75 | 67.31 / 67.65 | 68.41 / 66.92 | 67.39 / 66.78 | 68.69 / 66.48 | 67.80 (5) | 66.92 | -0.40 | 9.3 |

## Recommendation (validation only)
- **Do not adopt MPF.** No configuration beats its base on the 5-seed val mean.
  - ACM `reg_h1_mi50_md95`: 95.27 vs 95.26 (tie).
  - IMDB `reg_h2_mi80_md80`: 68.18 vs 68.20 (tie).
  - DBLP best 94.85 vs 95.38 (−0.5).
- Test, for information only (not used for selection): IMDB `reg_h2_mi80_md80` 66.82 vs 66.27 base, and `reg_h2_mi50_md95` 66.92. Neither leads on val, so neither is recommended on this evidence. Both remain below SeHGNN 67.11.
- Seed-0 leaders fell back on seeds 1–4 (DBLP 96.10 to a 94.76 mean; ACM r34 95.52 to 94.49). Seed-0 selection over about 60 configs mostly picks noise at these noise levels (±0.7 DBLP, ±1.5 IMDB).
- **Why it does not help:** the target's own features already go through h0, and WISP paths cover the same 1–2-hop neighbourhoods. Added as a parallel input, the extra blocks mainly add capacity to overfit. The SeHGNN gain needs its full pipeline (multi-layer per-path MLPs, label propagation of many hops, multi-stage training), not just the input.
- **Lever outside this card:** the MPF+reg runs give the same val with lower variance on IMDB (val sd about 0.5 vs 1.0 base). If the model session wants, an ensemble or average with the base is a cheap check. A full SeHGNN-style head replacing the readout would be a model change and is not proposed here.

## Notes
- **Full suite:** the TSUBAME line ran until `h_rt` 3:00 and stopped inside a W&B-syncing graph-classification test (the known WANDB_MODE nit). No ERROR or FAIL was printed before that. Card tests: MPF + card D + card F, 12 OK on the lab CPU.
- **Configs:** `make_mpf.py` (grid, search, `confirm`), `configs/`, `t4_list*.txt`. Results are in `t4/experiments/`; `summarize.py` prints the table.
- **Peak memory:** not new in kind. The ACM H=2 blocks are 3025×17118 floats, about 0.2 GB.
