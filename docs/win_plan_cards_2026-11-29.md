# H2S-NN win plan — cards A–L (ops draft for the author, 2026-11-29)

**Goal.** H2S-NN wins or ties every Table 1 cell before 2027-01-04, under a protocol that reviewers accept.

The model session owns design, spec and pre-registration. Ops wrote these cards from the run data: the ops evidence §13 on design-docs, up to e20f89f.

**Timeline**

| Phase | Dates | Work |
|---|---|---|
| 1 | 2026-11-30 → 12-06 | Lab diagnostics and candidate fixes (cards B–K, in parallel, one seed). Card A in parallel. |
| 2 | 12-07 | The author and the model session freeze model v4 (the fixes that won) and the protocol changes (card L). |
| 3 | 12-08 → 12-20 | TSUBAME re-tune of H2S-NN v4 on every cell (100 trials), then 5 seeds. Baselines are re-run only where card L requires it. |
| 4 | 12-21 → 01-04 | Paper. |

**Where we stand** (5-seed mean; ceiling = the best test score over all 100 seed-0 trials; best baseline):

| Cell | Ours | Ceiling | Best baseline | Cause found so far | Cards |
|---|---|---|---|---|---|
| ACM NC | 93.30 | 93.8 | H2SGNN 94.47 | capacity ceiling | E F G H |
| DBLP NC | 94.47 | 95.3 | PSHGCN 95.27 | capacity ceiling | E F G H |
| IMDB NC | 65.78 | 66.1 | SeHGNN 67.11 | capacity ceiling (d 128 gave +2.0 in the gap analysis) | E F G H |
| ACM P–P LP | 0.935 | 0.958 | NSD 0.958 | early stopping cuts a seed | C I |
| DBLP A–P LP | 0.855 | 0.877 | NSD 0.877 | epoch cap and early stopping | C I |
| IMDB M–A LP | 0.706 | 0.728 | PSHGCN 0.789 | weak LP head; slow basin | C I |
| Freebase NC | 24.52 | 25.7 | HiNormer 52.26 | confidently wrong (val loss 3–4 > ln 7) | B D G H |
| IEEE-CIS-G NC | 51.77 | 55.0 | R-GCN 61.20 | mini-batch trainer underfits | J E G |
| H2GB rest | running | — | — | same trainer as IEEE-CIS-G | J (A for H-Pokec speed) |

More trials will not help: the best configuration is found by trial 25–75, and val–test correlation is 0.93–1.00. Every card below changes the model or the training, not the trial budget.

**Rules for every card**
- Lab GPUs only, sbatch with `--mem` and `--time`.
- One seed (seed 0) per variant, plus seed 1 to confirm a winner. Minimal tests.
- Select on validation only. Report test only in the final table, never for selection.
- Do not change the spec, the pre-registration or the results. A card delivers a short report on design-docs: a table of val/test per variant, GPU time, and a recommendation.
- Base checkout: v3b `fe25277`. The control is the configuration that produced the current result.

---

## A. Featureless-type inputs as index lookups; NSD d-range (code fix, unblocks H-Pokec)

**Problem.** `src/baselines/minibatch.py::batch_type_inputs` (from card 22 B) builds a dense one-hot row for every sampled node of a featureless type, as wide as that type's node count. It is rebuilt on CPU and copied to the GPU every batch.

H-Pokec has 15 such types, with up to 22,067 nodes each. The effect on TSUBAME:
- the homogeneous baselines took 4–9+ h per trial (job 9602950, now stopped);
- 5 heterogeneous H-Pokec U–U LP cells completed 0 of 40 trials in a 24 h leg.

**Fix.** Return node ids and read the input layer's weight rows by id. This is mathematically the same as `Linear(one_hot)`; keep the parameter shapes and the initialisation.
- Callers: `fit_homogeneous_on_hgt` (GCN, GAT, NSD, CSNN), the R-GCN and MAGNN adapters, and `large_lp_training.py`.
- Leave `vendor/` unchanged.

**NSD.** Restrict the search space so that the orthogonal map type that supports only d = 2–3 is never paired with a larger d. It currently fails with `AssertionError: assert 2 <= self.d <= 3`.

**Tests.**
1. The lookup and the one-hot product give the same output and gradients.
2. No invalid NSD (map type, d) pair can be sampled.

Then run the full suite once, and report seconds per epoch before and after on one H-Pokec cell.

## B. Freebase: find the fault

**Facts** (0b9873d, 100 trials):
- Best val macro-F1 0.298, test 0.241. That is below GCN (27.8).
- Micro-F1 is 38, against about 60 for the baselines.
- The best trial's val loss is 4.21 and the median is 3.14, against ln 7 = 1.95 for a uniform guess.
- The top 6 trials all have d = 16, the lowest value in the range. The best has lr 0.0098, near the top of the range.
- All 8 types are featureless (learned per-node embeddings). The card 23 pack was not applied.

**Runs.**
- **B0.** Reproduce the control. Log train and val loss/F1 per epoch.
- **B1.** Measure the epoch at which train F1 exceeds 0.95.
- **B2 (bug check).**
  - For each type, report the gradient norm and the change in the embedding weights. Are the non-target embeddings actually trained?
  - Report their init scale against the other inputs.
  - Check that embedding rows are indexed by global node id in every scope, using `global_node_id`.
- **B3.** Run HGB GCN's input path, a one-hot followed by a Linear, as H2S-NN's input layer. If that alone lifts the score, the fault is in the embedding path.

**Deliver.** The cause, and the smallest fix.

## C. LP: seeds that end low

**Facts** (patience 40, cap 500):
- **ACM P–P seed 1.** Stopped at epoch 77; best epoch 37, test 0.848. Val was flat at about 0.84 from epoch 37 while train loss fell from 0.54 to 0.40. PCG converged and τ was normal. Seed 0 had the same plateau and then reached 0.954. The other seeds reached 0.955–0.958.
- **DBLP A–P.** Seed 0 had its best epoch at 497 of 500 (0.880). Seeds 1–4 stopped at epochs 191–370 with 0.827–0.866.
- **IMDB M–A seed 1.** A slow, lower basin (val 0.676), with lr 1.8e-4 and d 16.

**Runs.** Seeds 0–9 at each cell's best configuration:
- **C0.** Control.
- **C1.** Patience 80 and 120.
- **C2.** No stop before epoch 150.
- **C3.** Early stopping on the card 23 smoothed monitor.
- **C4.** Cap 1000 (DBLP A–P).
- **C5.** IMDB: lr ×3 and ×10, and a 20-epoch warmup followed by cosine decay.

**Report.** Mean ± std over 10 seeds, the number of seeds more than 0.02 below the median, the median best epoch, and GPU time.

## D. Freebase / featureless datasets: input encoding

Run after B, or in parallel.
- **D1.** Embedding dropout (0.3, 0.5, 0.8) and an embedding weight-decay group of its own, 0 or 1e-4, separate from the model's weight decay.
- **D2.** Embedding dim decoupled from the sheaf d: an embedding of 64 or 128 projected to d.
- **D3.** Structural initial features in place of a random init: for each node, the normalised counts of its neighbour types, or a short random-walk / degree encoding, followed by a Linear. This is a fixed input transform, applied to every featureless type.
- **D4.** Pre-propagated meta-path features as an extra input, in the SeHGNN style: for each meta-path of the target type, the mean of the neighbours' (structural) features, concatenated. Report the gain, and whether it is acceptable as input preprocessing. SeHGNN itself does this, so it is a known technique.
- **D5.** Label usage, only if the published baseline numbers we compare against use it (check SeHGNN's HGB Freebase setting): training labels propagated along meta-paths as extra input, with the target node's own label masked. If the baselines do not use labels, report the result but mark it as not adoptable.

## E. Training recipe (all NC cells)

- **E1.** Linear warmup (5% of epochs) followed by cosine decay, against a constant lr.
- **E2.** Label smoothing 0.1.
- **E3.** Apply the card 23 regularisation pack (encoder dropout up to 0.95, smoothed objective with eval_draws 8 and checkpoint_smoothing 5) to Freebase, IEEE-CIS-G and the H2GB cells. So far it has been applied only to ACM, DBLP and IMDB.
- **E4.** Gradient clipping at 1.0 and AdamW β2 0.99.

Run each on ACM, IMDB, Freebase and IEEE-CIS-G.

## F. Capacity (ACM, DBLP, IMDB NC; ceiling within 1 point of the best baseline)

- **F1.** d ∈ {64, 128} (IMDB gained +2.0 test at d 128 in the gap analysis), with d_r scaled accordingly.
- **F2.** Several sheaf channels (heads): k ∈ {2, 4} independent stalk blocks of size d/k, each with its own maps, concatenated.
- **F3.** Classifier depth 2 → 3, and hidden 128 → 256.
- **F4.** Input MLP: 2 layers with LayerNorm before the sheaf.

## G. Multi-scale readout (all NC)

- **G1.** Jumping knowledge: concatenate or attend over h0 and the diffused state(s), not just the final state. The gap analysis showed that h0_only gives 86.0 on ACM, so h0 carries information of its own.
- **G2.** A residual mix α·h0 + (1−α)·h_diffused with a learned α per type.
- **G3.** Meta-path / relation attention at the readout (semantic attention, as in HAN or SeHGNN) over the per-relation contributions.

## H. Sheaf components (all NC)

- **H1.** l_max and the WISP walks: extend the ranges where the best value sits at the edge. On Freebase, d sits at 16 (the lower edge) and lr at about 0.01 (the upper edge). Report each cell's best-at-edge parameters from the 100-trial runs.
- **H2.** Orthogonal map family: fasthpp, Householder or Cayley at the same d. Identity maps were within noise on ACM, so check that the maps are not collapsing to identity, and that their learning rate is adequate.
- **H3.** τ: learnable τ with a lower bound or a fixed schedule. τ grows with lr (card 11), so check it.

## I. LP head (IMDB M–A, ACM, DBLP)

The decoder is already tuned over {dot, distmult}: ACM and DBLP chose distmult, IMDB chose dot.
- **I1.** An MLP decoder on [h_u, h_v, h_u⊙h_v, |h_u−h_v|].
- **I2.** Negatives per positive: 1 → 5 and 10, and a mix of hard (2-hop) negatives during training only. The test negatives stay as they are.
- **I3.** BPR or margin loss against BCE.
- **I4.** Endpoint-type-specific projections before the decoder (movie and actor live in different spaces).
- **I5.** Combine with card C's stopping fix.

## J. Mini-batch trainer (IEEE-CIS-G and the other H2GB cells)

**Facts** (gap analysis, 2026-11-25): the trainer evaluates only 10–20 times per run and has no lr schedule. The trainer does not log τ or PCG.

- **J1.** Evaluate every epoch on the B1a validation subset, with patience counted in evaluations.
- **J2.** Warmup followed by cosine decay (as in E1).
- **J3.** Fan-out and batch size: 2× fan-out, and batch size ×2 and ×4.
- **J4.** More epochs and steps per epoch (within the budget rule, or a reported change of it).
- **J5.** Log τ and the PCG iterations and residual in the mini-batch trainer.
- **J6.** IEEE-CIS-G: class weights, as now, and focal loss with γ 2.

## K. Ensembling check (not for adoption unless every method gets it)

Report what a 5-seed logit average would give, so the author knows the size of the gap that variance accounts for. Do not use it in Table 1 unless the baselines get the same treatment.

## L. Protocol decisions (model session and author; no runs)

- **L1.** If a training rule changes (early stopping, epoch cap, lr schedule, smoothed monitor), either apply the same rule to the tuned baselines and re-run the affected baseline cells, or state in the paper that H2S-NN alone uses it. The first is stronger with reviewers; estimate its TSUBAME cost.
- **L2.** If a search range is widened for H2S-NN, widen it for the baselines too, or state otherwise.
- **L3.** Input preprocessing (D3, D4) is part of the model. Say so in the method section, and list which baselines use similar inputs.
- **L4.** Record every adopted change as model v4 in spec and pre-registration before the phase-3 re-tune, and only then look at test.
