# H2S-NN v7.3 Phase A4 results

13 December 2026 JST · ABCI 3186341.pbs1 · code `34a3a66ab54acee165c707677f8f622959a4d4ef` · 8 H200 GPUs · 22 s queue · 6 min 50 s PBS wall time · exit 0

## Decision

Keep both v7.3 switches off by default. D1, the strongest A4 arm by exploratory test mean on both tasks, trails H2SGNN on ACM by 0.88 pp and PSHGCN on DBLP by 0.30 pp. This smoke test provides no reason to launch a large sweep of these switches.

- Clean geometry reduced selected test Macro-F1 in all 18 paired comparisons across D2 versus B0, D3 versus B7 and D4 versus D1. These comparisons share seeds and references. D3 increased final training F1 to 100.00% on ACM and 99.80% on DBLP while final validation loss rose from 0.172 to 0.443 and from 0.279 to 2.276 respectively. Even the D3 oracles fell below the B7 selected means. This pattern is consistent with overfitting. The bundled intervention cannot identify which dropout site caused it.
- D1 changed selected test by −0.14 pp on ACM and +0.07 pp on DBLP against B7. DBLP node gates varied across targets, but D1 trailed the global C5 by 0.07 pp. ACM lacks a matched global control, so D1 versus B7 there measures scaling and adaptivity together. Three seeds give limited precision.
- D1 on DBLP has an oracle 0.24 pp above PSHGCN. Its selected mean falls short. D1 on ACM has an oracle 0.46 pp below H2SGNN. Both oracles describe only the epochs observed before early stopping.
- D1 inference face knockout changed the score by +0.16 pp on ACM and +0.03 pp on DBLP (full minus knockout). A small change alone does not establish the contribution of intermediate nodes. Test that claim with matched retraining of full, no-face and endpoint-only controls under a frozen validation protocol.

## Protocol

Diagnostic only. Phase A2 anchors ACM t_opt0082 (multi_view) and DBLP t_opt0103 (sum) came from test-ranked sweeps. Each run uses the first maximum of the trailing validation Macro-F1 average over up to five epochs. Test ranking of arms is exploratory. An independent evaluation is needed for a paper claim.

Each reported H2S-NN mean and sample SD uses seeds 0, 1 and 2 on the same split. Epoch oracle averages the highest logged test Macro-F1 per seed, including different epochs. Regret is oracle minus selected test. Δ face subtracts inference with all faces removed from full inference at the same checkpoint. This differs from the retrained no-face arm C3.

### Best SOTA baselines

Five-seed snapshot from the design worktree, `paper/ijcai27/h2snn_ijcai27_v3b.tex`, tables `tab:node-cls` and `tab:link-pred`. Gaps use the selected H2S-NN mean minus the baseline mean in percentage points. IMDB and IMDB-MA are references only in A4.

| Dataset | Metric | Best SOTA baseline | Mean ± SD (%) |
|---|---|---|---:|
| ACM | Macro-F1 | H2SGNN | 94.47 ± 0.25 |
| DBLP | Macro-F1 | PSHGCN | 95.27 ± 0.13 |
| IMDB | Macro-F1 | SeHGNN | 67.11 ± 0.25 |
| IMDB-MA | ROC-AUC, random negatives | MAGNN | 81.50 ± 12.80 |

### Arms

B0 is the original anchor. B7 adds the structural path residual and unshared rank d/2 weights. C3 trains B7 without faces. DBLP C5 adds a learned global gate to B7. B and C results are from archived Phase A2 and A3 runs.

D1 adds a per-node gate to B7. D2 and D3 enable clean geometry on B0 and B7 respectively. D4 enables both changes on B7. Gate slopes start at zero with a sigmoid bias giving 0.25. Clean geometry bypasses input, embedding, encoder, visible-label and edge-MLP dropout for static restriction maps. The signal path retains training dropout. Both encodings use shared parameters and the same visible labels. Removing dropout changes the training RNG sequence. Matched seeds do not guarantee identical stochastic masks.

## ACM · H2SGNN 94.47 ± 0.25%

| Arm | Test @ val S5 (%) | Gap (pp) | Epoch oracle (%) | Regret (pp) | Δ face (pp) | Selected epoch by seed |
|---|---:|---:|---:|---:|---:|---|
| B0 | 93.83 ± 0.28 | -0.64 | 94.28 ± 0.10 | 0.45 | +0.11 | 60, 74, 81 |
| B7 | 93.73 ± 0.38 | -0.74 | 94.04 ± 0.14 | 0.30 | +0.30 | 55, 74, 65 |
| C3 | 93.12 ± 0.54 | -1.35 | 93.87 ± 0.26 | 0.75 | +0.00 | 63, 65, 68 |
| D1 | 93.59 ± 0.55 | -0.88 | 94.01 ± 0.23 | 0.42 | +0.16 | 64, 73, 65 |
| D2 | 90.17 ± 1.17 | -4.30 | 90.30 ± 1.02 | 0.13 | +0.28 | 69, 54, 47 |
| D3 | 90.33 ± 0.56 | -4.14 | 90.83 ± 0.53 | 0.50 | +0.33 | 44, 44, 46 |
| D4 | 89.87 ± 0.86 | -4.60 | 90.37 ± 0.62 | 0.50 | +0.06 | 44, 45, 40 |

### Paired changes in selected test Macro-F1 (pp)

| Contrast | Seed 0 | Seed 1 | Seed 2 | Mean | Wins |
|---|---:|---:|---:|---:|---:|
| D1 − B7 | -0.38 | -0.06 | -0.0012 | -0.14 | 0/3 |
| D2 − B0 | -4.51 | -3.85 | -2.62 | -3.66 | 0/3 |
| D3 − B7 | -3.33 | -3.14 | -3.75 | -3.40 | 0/3 |
| D4 − D1 | -3.35 | -3.24 | -4.56 | -3.72 | 0/3 |
| D4 − D3 | -0.40 | -0.16 | -0.82 | -0.46 | 0/3 |

### Checkpoint diagnostics

A dash marks a missing or inapplicable diagnostic. Each gate statistic averages a within-seed statistic across three seeds, evaluated on draw zero and target nodes. Train F1 uses the final logged training epoch and the training label mask. Transport is the mean absolute endpoint transport for length-two paths (diagonal maps).

| Arm | Gate mean | Gate SD across nodes | Transport | Final train F1 (%) | Final val loss | Test by seed (%) |
|---|---:|---:|---:|---:|---:|---|
| B0 | — | — | 0.8033 | 93.57 | 0.192 | 93.51, 94.03, 93.95 |
| B7 | — | — | 0.7658 | 92.23 | 0.172 | 93.36, 94.12, 93.72 |
| D1 | 0.6160 | 0.0385 | 0.7730 | 92.95 | 0.183 | 92.98, 94.06, 93.72 |
| D2 | — | — | 0.4826 | 100.00 | 0.428 | 89.00, 90.18, 91.33 |
| D3 | — | — | 0.4027 | 100.00 | 0.443 | 90.03, 90.98, 89.97 |
| D4 | 0.3956 | 0.0253 | 0.3943 | 100.00 | 0.479 | 89.64, 90.82, 89.16 |

## DBLP · PSHGCN 95.27 ± 0.13%

| Arm | Test @ val S5 (%) | Gap (pp) | Epoch oracle (%) | Regret (pp) | Δ face (pp) | Selected epoch by seed |
|---|---:|---:|---:|---:|---:|---|
| B0 | 94.90 ± 0.88 | -0.37 | 95.56 ± 0.22 | 0.66 | +0.14 | 48, 72, 20 |
| B7 | 94.90 ± 0.07 | -0.37 | 95.51 ± 0.09 | 0.61 | -0.23 | 52, 75, 40 |
| C3 | 94.61 ± 0.56 | -0.66 | 95.35 ± 0.09 | 0.74 | +0.00 | 32, 45, 52 |
| C5 | 95.04 ± 0.30 | -0.23 | 95.45 ± 0.25 | 0.41 | -0.01 | 86, 38, 38 |
| D1 | 94.97 ± 0.45 | -0.30 | 95.51 ± 0.20 | 0.54 | +0.03 | 85, 75, 49 |
| D2 | 83.28 ± 0.85 | -11.99 | 84.88 ± 0.72 | 1.60 | +0.51 | 25, 29, 15 |
| D3 | 82.30 ± 1.16 | -12.97 | 84.19 ± 0.12 | 1.89 | +0.90 | 29, 17, 10 |
| D4 | 82.39 ± 1.02 | -12.88 | 83.72 ± 1.31 | 1.33 | -0.03 | 31, 33, 24 |

### Paired changes in selected test Macro-F1 (pp)

| Contrast | Seed 0 | Seed 1 | Seed 2 | Mean | Wins |
|---|---:|---:|---:|---:|---:|
| D1 − B7 | -0.52 | +0.40 | +0.33 | +0.07 | 2/3 |
| D2 − B0 | -11.54 | -13.31 | -10.01 | -11.62 | 0/3 |
| D3 − B7 | -12.27 | -11.68 | -13.84 | -12.60 | 0/3 |
| D4 − D1 | -10.90 | -13.60 | -13.25 | -12.58 | 0/3 |
| D4 − D3 | +0.85 | -1.52 | +0.92 | +0.09 | 2/3 |
| D1 − C5 | -0.39 | -0.09 | +0.29 | -0.07 | 1/3 |

### Checkpoint diagnostics

A dash marks a missing or inapplicable diagnostic. Each gate statistic averages a within-seed statistic across three seeds, evaluated on draw zero and target nodes. Train F1 uses the final logged training epoch and the training label mask. Transport is the mean absolute endpoint transport for length-two paths (diagonal maps).

| Arm | Gate mean | Gate SD across nodes | Transport | Final train F1 (%) | Final val loss | Test by seed (%) |
|---|---:|---:|---:|---:|---:|---|
| B0 | — | — | 0.7251 | 95.81 | 0.263 | 95.17, 95.62, 93.92 |
| B7 | — | — | 0.7800 | 96.26 | 0.279 | 94.98, 94.89, 94.84 |
| D1 | 0.3459 | 0.1381 | 0.7441 | 95.68 | 0.321 | 94.46, 95.29, 95.16 |
| D2 | — | — | 0.6240 | 99.87 | 1.715 | 83.62, 82.31, 83.90 |
| D3 | 1.0000 | 0.0000 | 0.5551 | 99.80 | 2.276 | 82.71, 83.21, 80.99 |
| D4 | 0.5445 | 0.1506 | 0.6232 | 99.78 | 2.033 | 83.56, 81.69, 81.91 |

## Verification

The lab CPU suite passed all 62 tests including the real HGB feature-space test. All 24 input configs matched their archived anchors after excluding the two switches, run name and output directory. The 24 A4 checkpoints reproduced the logged selected test score within 1e-7. The replayed S5 epoch, per-seed oracle, regret, knockout difference, baseline gap and paired differences were checked against the run records.

Reproduction uses `H2S-NN/scripts/run_v73_phase_a4.py` and `H2S-NN/scripts/run_v73_phase_a4.pbs`. The default design runs four arms per dataset. The optional G1 and G4 global controls are excluded. ABCI records are under `~/h2snn-out/v73_phase_a4/`, with `arm_summaries/` for JSON and Markdown and `runs/<cell>__<arm>__seed<seed>/` for checkpoints, metrics and `a4_seed.json`. Reference directories are `~/h2snn-out/v72_phase_a2/` and `~/h2snn-out/v72_phase_a3/`.
