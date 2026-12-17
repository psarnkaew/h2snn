# H2S-NN audit 2: model-level checks of the remaining baselines (2026-12-18)

Model session, for the author's audit round 2. Ops writes the result-level scan of the finished cells; this report covers the
model-level checks B (input probe), C (LP batch dependence and leakage) and D (NSD).
Code: `audit-a1-a3` 72d95b6 (identical to v3b b810d5c for every adapter here except HetSheaf, H2SGNN and the MAGNN LP evaluation).
Scripts and raw outputs: TSUBAME `$WORK/model_audit_1218/` (`probe_nc.py`, `probe_lp.py`, `probe_nsd.py`, `nsd_fail_scan.py`,
`pick_cfg.py`, `summarize.py`, `b_*.jsonl`, `c_*.jsonl`, `d_nsd.jsonl`, `b_summary.txt`, `nsd_fail_scan.out`).
Jobs: gpu_h, 9859048–9859099 (20 short jobs). No campaign code, spec, results or frozen checkout touched; no qdel.

Evidence tags: VERIFIED-CODE (read in the code), VERIFIED-RUN (measured by the probes), DERIVED, UNVERIFIED.

## Summary

| # | Finding | Cells | Tag | Severity |
|---|---|---|---|---|
| 1 | IEEE-CIS-G target features are near-constant (column std / mean abs value about 1e-4) for **every** adapter except HetSheaf and H2SGNN after A1. Tuned cells still learn from the graph (validation 0.65–0.67), so none of them collapsed. But after A1 the IEEE input is no longer the same across methods. | GCN, GAT, R-GCN, HAN, H2G-former (published), Hetero²Net, PSHGCN, SeHGNN, CSNN, ChebNetII, NSD on IEEE-CIS-G | VERIFIED-RUN (9 adapters), VERIFIED-CODE (all) | **FLAG: protocol, author decision** |
| 2 | NSD `GeneralSheaf` hits non-finite maps on OAG in **24 of 24** trials (oag-cs 8, oag-eng 16). The cause is a NaN gradient from the SVD backward in the normalised Laplacian when two singular values coincide. This is the vendor's known limitation, not an input or adapter bug. | NSD oag-cs, oag-eng (also 2–5 trials on acm_pp, freebase, pubmed, ieee-cis-g, h-pokec) | VERIFIED-RUN | FLAG (explains the failed trials; no fix proposed) |
| 3 | NSD and CSNN search spaces allow `orth = euler` with `d` 4–5, but the vendor asserts `2 <= d <= 3`. Those trials fail at once (1–5 per NSD cell; 26 trials over 11 NSD cells). | NSD; CSNN (`d` up to 4) | VERIFIED-CODE + log scan | FLAG (wasted trials, not a correctness bug) |
| 4 | No batch dependence in any non-MAGNN LP adapter. Scores are bit-equal whether a pair is scored alone, in a positives-only call or in a mixed call, at init and after 3 epochs (HetSheaf differs by ≤ 3e-8, which is float noise). | GCN, GAT, HAN, PSHGCN, H2G-former, Hetero²Net, H2SGNN, HetSheaf, NSD, CSNN on acm_pp and dblp_ap; R-GCN by code | VERIFIED-RUN / VERIFIED-CODE | OK |
| 5 | No leakage. 0 validation and 0 test positives in the message graph (both orientations); test negatives are the HGB files; a training negative equals a test positive in 2 of 15,913 draws on dblp_ap and 0 on acm_pp. That is HGB's own uniform sampler: noise against the model, not a leak. | all small-LP adapters | VERIFIED-RUN + VERIFIED-CODE | OK |
| 6 | No non-finite input or init logits in any probed cell. No adapter applies NormalizeFeatures to H2GB graphs. One adapter applies it to HGB data: Hetero²Net on DBLP, in the vendor's own loader. | all | VERIFIED-RUN / VERIFIED-CODE | OK |
| 7 | Large LP (cut from the tables): `fit_large_lp` scores positives and negatives in separate calls. Under the `hgt` sampler, a node's sampled neighbourhood depends on the other seeds of the call. That is a weaker form of the MAGNN problem. | ogbn-mag_pp, h-pokec_uu (not in the tables) | VERIFIED-CODE | note only |

**What to decide (author):**
- **Finding 1.** After A1, HetSheaf and H2SGNN get z-scored IEEE features and nobody else does. Options:
  - (a) Apply the same z-score to every *tuned* IEEE cell and re-tune them (CSNN, ChebNetII, Hetero²Net, NSD, PSHGCN, SeHGNN; 40 trials each, about 0.5–2 days per cell, DERIVED). Published cells keep H2GB's own input.
  - (b) Keep the others as they are and footnote that HetSheaf and H2SGNN take standardised input because they cannot learn without it.
  - (c) Undo the z-score in A1 and keep only the chain fix for HetSheaf.
- H2S-NN's own IEEE input is the same open question (answered 2026-12-16).

## B. Input probe (what the model receives, and its output at initialisation)

**Method** (`probe_nc.py`, VERIFIED-RUN):
- Each cell runs through `campaign.fit_cell` with seed 0, on the cell's selected configuration. That is the best trial of the newest finished sweep on TSUBAME; where no trial exists, the published configuration or the adapter defaults (column "cfg").
- Every optimizer step is a no-op, so the first validation pass scores the model at initialisation (eval mode).
- A global forward pre-hook records the first 2-D float inputs of the model's modules. The first one is the feature tensor after every adapter and vendor transform.
- Reported: mean |x|, median column std across nodes, share of duplicate rows, non-finite count; then across-node std of the logits / mean |logit|, and the number of predicted classes.
- Caveat for the tables: a sparse identity input larger than 2e8 entries is summarised by its non-zero values. That shows as width 1, |x| = 1, std 0, dup 1.0 and is a per-node identity, not a constant (DBLP papers, Freebase types).

**IEEE-CIS-G (FLAG, finding 1).** Target `transaction` input, 4,785 columns. VERIFIED-RUN for each adapter:

| adapter (cfg) | input mean abs value | median column std | init logit std / mean abs | predicted classes at init |
|---|---|---|---|---|
| GCN (published) | 2.1e-4 | 1.1e-8 | 0.28 | 1 |
| GAT (published) | 2.1e-4 | 1.3e-8 | 0.53 | 2 |
| R-GCN (published) | 2.1e-4 | 1.4e-8 | 0.66 | 2 |
| HAN (published) | 2.1e-4 | 1.6e-8 | 0.88 | 2 |
| H2G-former (published) | 2.1e-4 | 1.2e-8 | 0.42 | 2 |
| Hetero²Net (tuned) | 2.1e-4 | 1.7e-8 | 0.86 | 2 |
| CSNN (tuned) | 2.1e-4 | 1.4e-8 | 0.17 | 2 |
| ChebNetII (tuned) | 2.1e-4 | 1.8e-8 | **1.2e-7** (exactly uniform output) | 1 |
| NSD (tuned) | 2.1e-4 | 1.3e-8 | 0.13 | 2 |
| PSHGCN (tuned) | not captured | — | **0.010** | 1 |
| SeHGNN (tuned) | probe did not finish (process ended without output; likely host RAM on gpu_h) | — | — | — |

- Why this happens (VERIFIED-CODE): H2GB's IEEE transform ends in `NormalizeFeatures` (`vendor/H2GB/H2GB/loader/master_loader.py:764`). `STANDARDISED_INPUT` covers only `h2sgnn` and `hetsheaf` (`src/baselines/minibatch.py:130`). No other adapter normalises features.
  - LayerNorm and BatchNorm do not rescue the input. LayerNorm works per node. BatchNorm cannot recover it either: after a Linear layer the column variance is about 1e-14, far below BatchNorm's eps of 1e-5.
- What the models learn from instead: one-hot or embedding inputs of the featureless types and the graph structure. Hetero²Net and H2G-former also have a training-label channel.
- The tuned cells still reach validation Macro-F1 0.652–0.667 (ChebNetII 0.656, CSNN 0.660, Hetero²Net 0.658, NSD 0.652, PSHGCN 0.667, SeHGNN 0.661; TSUBAME trial records). So the transaction features act only as a bias, but nothing collapsed. That is unlike HetSheaf and H2SGNN, whose extra `NormalizeFeatures` or lack of other inputs left them all-negative.

**Other datasets (VERIFIED-RUN, OK unless noted).** Target input statistics are the same for every adapter that keeps the raw features:

| dataset | target input (raw features) | per-adapter differences | verdict |
|---|---|---|---|
| ACM (paper 1,902) | mean abs value 0.044, median column std 0.14, 0 duplicate rows | R-GCN: identity (`feats_type` 3) | OK |
| DBLP (author) | raw 334-d (HAN, H2G-former, PSHGCN, Hetero²Net) or sparse identity (GCN, GAT, R-GCN, CSNN, ChebNetII, NSD: tuned `feats_type`). Hetero²Net: vendor NormalizeFeatures (mean abs value 3e-3, median column std 0.018, still varied) | identity vs raw is HGB's `feats_type` axis | OK |
| IMDB (movie 3,489) | mean abs value 5.5e-3, median column std 0.028, 0.9 % duplicate rows | — | OK |
| Freebase (book) | sparse identity for every homogeneous adapter (the width-1 rows are the identity caveat above); SeHGNN random 256-d | H2G-former, Hetero²Net and NSD went out of GPU memory in the probe at 46 GB (dense identity / one-hot). The table cells ran elsewhere | OK (probe incomplete for 3) |
| ogbn-mag (paper 128) | mean abs value 0.175, median column std 0.11 | — | OK |
| oag-cs / oag-eng (paper 768) | mean abs value 0.60–0.62, median column std 0.35, 0–0.2 % duplicate rows | published GCN, GAT and R-GCN: hidden activations have mean abs value 30–48 after H2GB's encoder and pre-message-passing layer. That is H2GB's code as written | OK |
| H-Pokec (user 65) | mean abs value 0.41, median column std 0.48, 6–9 % duplicate rows | — | OK |
| PDNS (10 features) | mean abs value 0.21–0.27, median column std 0.12–0.36, **25–48 % duplicate rows** | the same for every method (raw data) | INFO: data property |

**Initialisation outputs.** No non-finite logits anywhere. Some cells predict one class at init:
- GAT ACM, Hetero²Net ACM, PSHGCN DBLP, CSNN DBLP, ChebNetII DBLP, HAN, PSHGCN and ChebNetII Freebase, GCN published on IEEE, oag-cs and oag-eng.
- At init this comes from small logits plus a bias. It is not a defect by itself. Whether a *trained* cell collapsed is in ops' result scan.
- ChebNetII's output is uniform at init on several datasets (logit std / mean abs value 1e-7 on IEEE, 2e-3 on ogbn-mag, 6e-3 on OAG). VERIFIED-CODE: `relu(temp)` coefficients and `log_softmax`, so its first epochs depend on the coefficients leaving zero. Its tuned results learn (for example ogbn-mag validation 0.22, IEEE 0.656), so this is INFO.
- NSD oag-cs (tuned DiagSheaf) starts with mean abs logit 131: large but finite (INFO).

**Probe gaps (not run or not finished; no conclusion drawn):**
- SeHGNN on the H2GB datasets: the process ended without output. Likely host RAM in the feature precomputation on gpu_h (48 GB); UNVERIFIED.
- PSHGCN on H-Pokec.
- H2G-former (published) on ogbn-mag, H-Pokec and PDNS: over the 15-minute probe limit.
- H2G-former, Hetero²Net and NSD on Freebase: out of GPU memory at 46 GB.
- R-GCN LP with adapter defaults: `num_bases` divisibility. This is a probe-config error; the tuned cells ran.
- Two gpu_h jobs were still running at writing time (ogbn-mag and H-Pokec, first half). Their rows are added to `b_summary.txt` on TSUBAME when they finish.

**Transforms per adapter (VERIFIED-CODE):**
- **NormalizeFeatures:** none on H2GB; Hetero²Net DBLP only (vendor `hetero2net/dataset.py:15-17,30`).
- **Featureless types:** sparse identity (GCN, GAT, R-GCN, CSNN, ChebNetII, NSD via `bundles.build_homogeneous_view`), `torch.eye` (H2G-former HGB, Hetero²Net, SeHGNN HGB), U(-0.5, 0.5) random 256-d (SeHGNN and PSHGCN on H2GB), learned embeddings (H2GB published encoders).
- **Normalisation of propagated features:**
  - SeHGNN and PSHGCN: row-normalised D^-1 A means.
  - ChebNetII: −D^-1/2 A D^-1/2 bases.
  - NSD: degree-normalised Laplacian.
  - CSNN: (D+1)^-1.
  - PSHGCN: also a per-node z-score across hidden dims, with NaN → 0.
- **Logit normalisation:**
  - SeHGNN HGB ACM/DBLP: `BatchNorm1d(nclass, affine=False, track_running_stats=False)`, so eval uses batch statistics (`vendor/SeHGNN/hgb/model.py:155`). Validation and test are each one batch, so a prediction depends on the whole split. This is the vendor's design; INFO.
  - SeHGNN IMDB/Freebase: LayerNorm on logits.
  - SeHGNN H2GB: BatchNorm1d on logits.
  - ChebNetII H2GB: `log_softmax`.
  - No L2 on logits anywhere (H2G-former `l2_norm=False`).
- **Dropout ≥ 0.9 reachable:** the shared U(0, 0.9) axis everywhere. Inputs are directly exposed on:
  - HGB HAN (GATConv `feat_drop` acts on raw input);
  - SeHGNN and PSHGCN (`input_drop`);
  - NSD (`input_dropout`);
  - ChebNetII HGB (`dprate` ∈ {0, 0.5, 0.9} on logits before propagation).
- **Hetero²Net label channel:** with `p` ∈ {0.6, 0.7}, the vendor masks only a fraction p of the batch's own labels in training (`vendor/Hetero2Net/hetero2net/utils.py:31-39`). Validation and test labels are always hidden (`src/baselines/adapters/hetero2net.py:150-164`, card 1c). This is the method's own design; INFO.
- **No finite-loss check:** the SeHGNN HGB loop and both Hetero²Net loops do not call `check_finite_loss`, so a NaN loss there would not fail a trial. INFO; the probes saw no NaN.

## C. Link prediction (non-MAGNN)

**Batch dependence (VERIFIED-RUN, `probe_lp.py`):**
- Setup: acm_pp and dblp_ap, adapter defaults. Of the 256 validation positives taken, 64 are compared across three ways of scoring (alone, in a positives-only call of 256, in a mixed call of 256 + 256), at init and after epochs 1–3.
- Max |difference|:
  - 0.0 for GCN, GAT, HAN, PSHGCN, H2G-former, Hetero²Net, H2SGNN, NSD and CSNN;
  - ≤ 3e-8 for HetSheaf (float noise).
- R-GCN's probe failed at default parameters (`num_bases`). By code it embeds the whole graph once (`rgcn.py:374-377`), so it is batch-independent.
- Why (VERIFIED-CODE): every non-MAGNN adapter calls `embed()` once over the whole graph in `eval()` / `no_grad()`, and the shared head scores each pair from its own two embeddings (`src/baselines/training.py:330-336`, `src/baselines/heads.py:21-59`). ChebNetII, SeHGNN and HINormer have no LP cells (registry).

**Leakage (VERIFIED-RUN + VERIFIED-CODE):**
- 0 of 478/531 (acm_pp) and 0 of 1,768/1,964 (dblp_ap) validation/test positives are in `data.edge_index`, checked in both orientations.
- Validation facts and their exact-inverse partner relation are removed by the loader (`src/data/link_prediction_dataset.py:408-466, 644`). The loader also asserts `assert_no_held_out_facts` on the message graph (`:1252-1257`).
- Every small-LP adapter propagates over `data.edge_index` or structures derived from it. None rebuilds the graph from raw `link.dat` on an LP path.
- Test negatives are the `hgb_negatives/` files, checked by md5 (`:553-592`).
- Training negatives are HGB's uniform tails and do not exclude known positives: 2 of 15,913 equal a test positive on dblp_ap, 0 on acm_pp. That pushes scores the wrong way (noise), as in HGB.
- INFO: training positives stay in the message graph while being scored (no per-step edge masking, unlike MAGNN's own exclude). That is a train/test shift, not a leak.

## D. NSD

**Non-finite maps on OAG (VERIFIED-RUN).**
- Log scan (`nsd_fail_scan.py` over all NSD line logs):
  - Every "non-finite maps" failure is `sheaf_model = GeneralSheaf`.
  - On oag-cs and oag-eng, GeneralSheaf failed in all 24 of its trials, at epoch 0–9, at every learning rate drawn (1e-4 to 1e-2).
  - DiagSheaf and BundleSheaf ran: oag-cs 24 + 8 OK, oag-eng 14 + 9 OK.
  - Elsewhere GeneralSheaf failed 2–5 times per cell (acm_pp, freebase, pubmed, ieee-cis-g, h-pokec).
- Re-run with autograd anomaly detection (`probe_nsd.py`; one failing configuration each):
  - oag-cs failed at optimizer step 8: `LinalgSvdBackward0 returned nan`.
  - oag-eng failed after about 50 steps with the same error.
  - Forward path: `disc_models.py:275` → `laplacian_builders.py:320` (`normalise`) → `:286` `batched_sym_matrix_pow` → `lib/laplace.py:418` `torch.linalg.svd`.
- Before the failure:
  - Largest gradient norm per step: 1.4e3–9.7e3.
  - Smallest relative singular-value gap of the matrices given to the SVD: 1e-7 to 1e-6, reaching **0.0** at the failing step.
- Mechanism:
  - The SVD backward divides by differences of squared singular values, so equal singular values give inf/NaN gradients.
  - The vendor perturbs the diagonal by U(−1e-3, 1e-3) in training for this reason (its own comment at `laplacian_builders.py:276-279`). On OAG's sampled graphs that perturbation is not enough.
  - The NaN parameters then make the next forward's maps non-finite, which the vendor's `assert torch.all(torch.isfinite(maps))` (`laplacian_builders.py:311`) turns into the failed trial the campaign recorded.
- Conclusion:
  - This is the method's own numerical limitation on these graphs. It is not caused by our input (the OAG input is well scaled: mean abs value 0.6, median column std 0.35) or by the adapter.
  - Not proposed for a fix (that would change NSD).
  - For the appendix: "NSD's GeneralSheaf variant failed numerically on OAG in every trial (SVD gradient at repeated singular values); NSD's OAG cells are selected among its Diag and Bundle variants."

**Other NSD and CSNN differences (VERIFIED-CODE unless noted):**
- **Euler with large d.** `orth = euler` is drawn with `d` ∈ {2..5} (NSD, `nsd.py:255-258`) and `d` ∈ {2..4} (CSNN, `csnn.py:202-205`). The vendor asserts `2 <= d <= 3` (`vendor/neural-sheaf-diffusion/models/orthogonal.py:70`), so these trials fail at once.
  - Count from the logs: 26 NSD trials over 11 cells, all BundleSheaf with euler and `d` 4–5.
  - The constraint "NSD/CSNN euler d ≤ 3" (card 25 under spec 1.34) is not in this code (72d95b6).
  - The failed trials count as failures and the budget continues, so the effect is fewer useful trials (e.g. NSD oag-eng 21 successful of 40), not a wrong number.
- **Graph view.** NSD uses the homogeneous view without self-loops (`nsd.py:341`) and its Laplacian zeroes inf degrees (`laplacian_builders.py:69-73`). Featureless types get sparse identity through `TypeProjectedInput`, as for CSNN and ChebNetII.
- **OAG validation is lowest among the baselines** (DiagSheaf selected; best oag-cs 0.038 / oag-eng 0.051 vs 0.06–0.11 for the others). With 10 and 19 of 40 trials lost to findings 2 and 3, NSD searched a smaller space than the other methods. DERIVED from the trial records.
