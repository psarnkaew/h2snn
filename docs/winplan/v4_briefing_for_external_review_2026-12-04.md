# H2S-NN v4: briefing for an outside reviewer (2026-12-04)

**Written for:** an outside researcher or AI assistant who knows heterogeneous GNNs and sheaf/graph-signal ideas but has not seen this project. It states what the model is, what we tried in v4, what the numbers say, and where we are stuck. Every number comes from our own runs unless marked "published". Nothing here is a claim of success.

**What we ask of you** (details in §10):
1. Say why the v4 changes (and tuning) do not move the numbers, using the evidence in §6–§8.
2. Propose changes that could make the model win on the four cells in §6, as one architecture for all datasets.
3. Point out errors in our reading of the evidence (§9 lists what we are unsure about).

Source documents in this repository (design-docs branch): `docs/H2S-NN_methodology_spec.md` (spec 1.37), `docs/H2S-NN_v4_architecture_card.md` (the diagnosis that led to v4), `docs/winplan/card_V4.md`, `docs/winplan/card_V4_stage1b.md`, `docs/winplan/card_V4_diag.md`, `docs/winplan/v4_diag_report_2026-12-03.md`, `docs/winplan/stage1b_interim_2026-12-03.md` (an older snapshot of the result table), `docs/H2S-NN_gap_analysis_report.md`.

---

## 1. The model in plain words (v3b, the frozen version)

**Task.** Node classification (NC) on a heterogeneous graph (a node type has a class label, e.g. paper topic) and link prediction (LP). The graph has node types (paper, author, venue, term) and relation types (author-writes-paper).

**Core idea (thesis H).** Label information sits in **typed path instances**, e.g. P1 –author→ A7 –paper→ P9, with its intermediate node A7 and its relations. If you collapse the path to "P1 is related to P9", information is lost. If H is false, a model that only uses endpoint relations of the same instances should match a model that uses the instances (we test this: arm `endpoints`).

**How it works, step by step.**
1. **Encoder.** Each node type has its own linear layer + LayerNorm + type embedding, then GELU and dropout: `h0 = Dropout(GELU(LN(W_t x) + q_t))`. A node type without features gets a learned vector per node, `GELU(LN(Emb_t[v]) + q_t)`.
2. **Paths.** A sampler (WISP) draws random self-avoiding walks of length 2..ℓ_max from each target node. One walk is one "path cell" (a face of a 2-complex). No list of meta-path schemas is given.
3. **One sheaf.** Every fact (edge) `e = (u, r, v)` gets restriction maps `F_{u◁e}`, `F_{v◁e}` ∈ SO(d), computed once from `h0` by an edge MLP. The maps are `c_e I` on the source side and `c_e R_r exp(U_r C_e U_rᵀ)` on the target side: a relation frame `R_r` times a rank-4 instance rotation (`C_e` in so(4)). Each path cell gets a learned positive weight `w_f = exp(L tanh(g(ξ_f)/L))`, where `g` reads all nodes of the instance and its relations. Transports along the path are forced by the edge maps (functoriality), so paths add no free parameters.
4. **Energy and solve.** The sheaf Laplacian `L` of nodes, facts and cells defines an energy. The output is the minimiser of `½‖x − h0‖² + (τ/2) xᵀ L̂ x`, i.e. `x* = (I + τŜ)⁻¹ h0`: a **single low-pass filter** anchored at the encoding. `τ = e^θ` is the one learned scalar. It is solved with PCG and an implicit backward pass.
5. **Head.** For NC: `x*` → Linear → GELU → Dropout → Linear. For LP: per-endpoint Linear + GELU, then dot product or DistMult.

**A concrete picture (ACM).** Paper P1 is written by author A7, who also wrote P9. The edge maps rotate A7's representation into P1's frame and P9's frame. The path cell P1–A7–P9 ties P1, A7, P9 and the two edges to one cell state. If A7 is a prolific off-topic author, the learned weight of this cell can be small. `x*` for P1 is a blend of its own encoding (the anchor) and what the sheaf transports to it.

**Cells (datasets) used in this study.**

| Cell | Task | Notes |
|---|---|---|
| ACM | NC (paper topic) | 726 training nodes, 181 validation nodes; term type has no features |
| DBLP | NC (author area) | venue type (20 nodes) has no features |
| IMDB | NC (movie genre, multi-label) | keyword type (7,971 nodes) has no features; heterophilous |
| IMDB M–A | LP (movie–actor) | actor type has no features |

**Baselines** (all run by us under one protocol; "best baseline" in our tables = the best of OUR OWN runs, never paper numbers): SeHGNN, H2SGNN, PSHGCN, HetSheaf, H2G-former, HiNormer, NSD, CSNN, Hetero²Net, ChebNetII, MAGNN and others, depending on the cell.

## 2. Where the project stands, in one paragraph

v3b is frozen (spec 1.37, code `v3b` 999ec89; its H2S-NN model is unchanged since `fe25277`). On four small cells v3b (tuned, 5 seeds) is level with the best baseline of ours on ACM (93.10 against 93.13), 0.5 below on DBLP, about 3 below on IMDB NC and about 8 below on IMDB M–A LP. We built v4 (branch `wp-v4`, base `fe25277`) with four changes aimed at the diagnosed bottlenecks (§4) and compared them under tuning (§5). **No v4 arm shows a reliable gain over a tuned v3b** (§6). One arm (V1+V4b) satisfies our pre-registered selection rule by a margin of +0.16 points, well inside seed noise. The author wants the model to win on every dataset, so we need new ideas, not more tuning.

## 3. Rules we must keep (so your proposals are usable)

- **One architecture for every dataset and task.** No per-dataset variants. Hyperparameters are tuned per cell.
- **Validation selects everything.** Test is reported, never used for selection. Exception: finals also run the test-selected trial, always labelled "test-selected" and shown next to the val-selected one; it never feeds a decision.
- **Tuning protocol.** One trial = one run on seed 0; 100 trials; the best trial by validation then runs seeds 0–4. The same budget for every arm. Search space includes: hidden size `d` ∈ {16, 32, 64, 128, 256}, learning rate, three dropouts (encoder, input, classifier), weight decay, EMA, WISP walk length ℓ_max ∈ {2..5} and walks per anchor r ∈ {8..64}; LP also decoder ∈ {dot, DistMult}. Epoch budget ≤ 500, patience 40.
- **Defaults must stay bit-identical** when a new option is off (we check golden-tensor equality).
- **Protocol parity.** The evaluation protocol and LP head are shared with every baseline. No ensembling or test-time tricks for H2S-NN only.
- **Labels as input** (train labels with the node's own label removed) are allowed by the author since 2026-11-29; v3b and v4 do not use them yet.
- **Time.** Tuning ends 2026-12-11 00:00 JST. The paper has 7 pages (IJCAI), deadline 2027-01-04 (author-confirmed). So proposals must be testable in days, on one H100 per run.
- **Cost reality.** An arm's 100 trials cost roughly 10–70 GPU-hours per cell.

## 4. What v4 changes (exact definitions)

Four options, all off by default; each arm turns on a fixed combination.

| ID | Option | What it does | Why we tried it (hypothesis from `H2S-NN_v4_architecture_card.md`) |
|---|---|---|---|
| V1 | `sheaf_stalk_dim: 4` | The stalk `x_v` ∈ ℝ^d is viewed as K = d/4 channels of 4 numbers. Per fact and channel the map is a 4×4 rotation `R_r^{(c)} exp(C_e^{(c)})` (SO(4) blocks, matrix exponential). One scale `c_e` per fact shared by all channels, so one sheaf and one solve. | In v3b the rotation touches only 4 of d dimensions; on a symmetric 2-hop path such as P–A–P the relation frames cancel on the other d − 4 dimensions (94–98 % at d ≥ 64), so most of the stalk smooths without regard to relation. Hypothesis: heterophily needs maps that act on all dimensions. (The authors noted these dimensions are not "dead": they do relation-blind smoothing, which suits ACM.) |
| V2 | `geom_dropout` | The encoder output is dropped twice with separate masks: `h_anchor = dropout(h_clean, encoder_dropout)` feeds the solve right-hand side; `h_geom = dropout(h_clean, geom_dropout)` feeds the edge MLP and `g`. Default: both get the same heavily dropped `h0`. | Best encoder dropout is 0.91–0.95 (it stops the linear anchor path from memorising training labels). The same 93 %-zeroed `h0` also feeds the edge-map MLP and the path scorer, so in training the geometry sees mostly noise. |
| V3 | `featureless_init: type_only` + `featureless_anchor_weight` λ | A featureless type has no per-node embedding: its input is the type embedding alone, `GELU(q_t)` (every keyword is identical at the input). The anchor term for those nodes is down-weighted: node v gets anchor weight `w_{t(v)} / max_s w_s` (values 1.0, 0.2, 0.05). | The anchor `½‖x_v − h_v‖²` glues featureless nodes to their memorised embedding row instead of letting diffusion infer them from featured neighbours. Evidence: H2S-NN collapses on featureless cells (IMDB M–A LP −8 vs PSHGCN). |
| V4b | `num_solves: 2` | Two stacked solves. Layer 1 is the v3b solve. Then `h1 = LN(x1* + Dropout(GELU(W_mix [x1*, h_anchor])))`. Layer 2 has its own edge-map module, its own `g`, its own τ, and reads `h1` for both geometry and right-hand side. Readout is `x2*` only. | v3b has one linear low-pass solve and no nonlinearity between hops, unlike SeHGNN (per-hop projections), PSHGCN (signed polynomial filters) or H2G-former (stacked attention). |
| V3-S | `featureless_init: structural_d3` | Replaces the per-node embedding of featureless nodes by structural features: log1p counts per (relation, direction), the fraction of neighbours per node type, and log degree, z-scored, through the type's ordinary Linear + LayerNorm. For LP they are computed on the training message graph only (a leak test checks this). | Gives K1 (a keyword linked to 50 movies) a different input from K2 (linked to 2). Author decision 2026-12-03: if adopted it is part of H2S-NN on every dataset and task, and it is not given to the baselines. |

**Arms tuned (100 trials each, seed 0, finals seeds 0–4):**

| Arm | Switches | Switch count |
|---|---|---|
| T-control | none (v3b, retuned in the same space) | 0 |
| T-V4b | V4b | 1 |
| T-V1V4b | V1 + V4b | 2 |
| T-all | V1 + V4b + V2 + V3 (`type_only`; `geom_dropout` ∈ {off, 0, 0.2, 0.5, 0.8} and λ ∈ {1, 0.2, 0.05} are searched) | 4 |
| T-controlS | v3b + `structural_d3` | 1 |
| T-allS | T-all with `structural_d3` in place of `type_only` | 4 |

Dropped before tuning to save compute: T-V2 and T-V3 alone, T-V1 alone (V1 alone was worse on every cell at Stage 1).

**Selection rule (fixed before any result).** For each arm and cell, Δ = arm's 5-seed validation mean (its val-selected trial) minus T-control's. Score S = mean of Δ over the four cells. An arm is eligible if no cell has Δ < −1.0 and no seed failed. Candidate = eligible arm with the highest S > 0. If a candidate exists, a gate runs: full vs `no_path_cells`, vs `S2` (identity maps) and vs `endpoints`, seeds 1–5 paired. PASS needs the mean Δ vs control > 0 and, on IMDB NC and IMDB M–A LP, full > no_path_cells and full > S2.

## 5. Experiments done

1. **Stage 1 (untuned, at v3b's hyperparameters, 3 seeds):** no arm beat v3b. V1 alone was worse on every cell. S(V1+V4b) = −0.15, so no candidate.
2. **Stage 1b (tuned, 100 trials per arm and cell; the control is tuned in the same space).** Results in §6.
3. **Diagnostics A and C (after tuning, on T-control's val-selected config, seeds 0–4):** A = remove the mechanism (`no_path_cells`: no path cells; `S2`: identity maps, scale only). C = remove or weaken smoothing (`h0only`: no diffusion; `lowtau`: τ initial 0.1 with its learning rate nearly 0, which also freezes the bias of `g`). Results in §7.
4. **Earlier evidence** (v3b era, from the architecture card and gap analysis): more than 550 tuning trials did not move v3b past its ceiling; a model-session ceiling analysis (2026-11-29, not re-run now) found the best achievable val-selected score of v3b below the best baseline on ACM and IMDB NC, IMDB LP, Freebase and IEEE-CIS-G. Raising `map_rank` to 8 or 16 changed nothing beyond seed noise. The ego readout `[x*, h0]` gave no gain (card G). Encoder dropout of about 0.95 gave about +4 points on ACM in the gap analysis (ACM 93.16, from an earlier setting), and "diffusion +3.1, maps no gain" was the conclusion there.

## 6. Stage 1b results (5 seeds, points ×100; NC = macro-F1, LP = ROC-AUC)

Snapshot of 2026-12-04 18:07 JST. Some sweeps are still running (T-all ACM 90/100, T-allS ACM 60/100, DBLP 18/100, IMDB 57/100); blanks are missing finals. "Val-selected" is the trial with the best seed-0 validation score; seeds 1–4 are then run on that configuration.

**Val-selected, 5-seed mean, val / test**

| Row | ACM | DBLP | IMDB | IMDB M–A (LP) |
|---|---|---|---|---|
| T-control | 95.34 / 93.10 | 95.06 / 94.37 | 65.96 / 64.51 | 71.71 / 70.54 |
| T-V4b | 95.66 / 93.51 | 95.05 / 94.25 | 64.70 / 63.39 | 72.41 / 71.31 |
| T-V1V4b | 95.43 / 93.34 (stopped at 40/99 trials) | 95.14 / 94.79 | 65.99 / 63.85 | 72.17 / 70.97 |
| T-all | – | 95.29 / 94.24 | 60.74 / 61.55 | 72.63 / 71.22 |
| T-controlS | 94.75 / 93.32 | 94.81 / 94.04 | 59.66 / 58.48 | 69.39 / 68.31 |
| T-allS | – | – | – | 72.53 / 71.67 |
| wave-C control (v3b untuned, original config) | 95.15 / 93.34 | 94.70 / 94.42 | 65.99 / 64.69 | 71.71 / 70.54 |
| **Best baseline of ours (test)** | 93.13 (SeHGNN) | 94.87 (H2SGNN) | 67.56 (SeHGNN) | 78.86 (PSHGCN, ±5.95) |

**Δ val against T-control (the selection rule)**

| Arm | ACM | DBLP | IMDB | IMDB M–A | S | Eligible |
|---|---|---|---|---|---|---|
| T-V4b | +0.32 | −0.02 | −1.26 | +0.70 | −0.07 | no (IMDB below −1.0) |
| T-V1V4b | +0.09 | +0.07 | +0.02 | +0.46 | **+0.16** | yes |
| T-all | – | +0.22 | −5.22 | +0.92 | – | no (IMDB) |
| T-controlS | −0.59 | −0.26 | −6.31 | −2.32 | −2.37 | no |
| T-allS | – | – | – | +0.82 | – | not yet evaluable |

**Reading.** (a) T-V1V4b is the only eligible arm; its gain of 0.16 val points averaged over four cells is far smaller than the seed standard deviation (§6.1) and its test differences have mixed signs (ACM +0.24, DBLP +0.42, IMDB −0.66, IMDB M–A +0.43 against T-control). (b) T-controlS (structural input alone) hurts IMDB by 6 points; the reason is not yet known (§9). (c) On test, no arm approaches the best baseline on IMDB (−3.0 or more) or on IMDB M–A LP (−7 or more). On ACM (+0.2 to +0.4) and DBLP (about −0.1 to −0.6) the arms are level with the best baseline.

### 6.1 Seed behaviour (why single numbers mislead)

Per-seed val / test of the val-selected configuration (seed 0 is the seed the trial was tuned on):

| Run | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|
| T-control ACM | 96.1 / 92.6 | 94.8 / 93.4 | 95.4 / 93.4 | 94.4 / 92.2 | 96.1 / 93.8 |
| T-control IMDB | 67.8 / 65.6 | 65.0 / 64.5 | 66.1 / 63.8 | 65.7 / 64.5 | 65.3 / 64.2 |
| T-control IMDB M–A | 73.7 / 72.7 | 67.8 / 66.8 | 73.4 / 72.1 | 72.3 / 70.5 | 71.4 / 70.5 |
| T-all IMDB | 66.2 / 64.8 | 60.0 / 59.3 | 58.8 / 60.4 | 58.0 / 61.2 | 60.7 / 62.0 |
| T-all IMDB M–A | 77.0 / 75.2 | 71.1 / 69.9 | 71.9 / 69.9 | 75.9 / 74.7 | 67.2 / 66.5 |

- Seed 0 has the highest validation score in nearly every row: the trial is selected on it (winner's curse). T-all IMDB scores 66.2 on seed 0 and 58–61 on seeds 1–4.
- Seed-to-seed standard deviation of validation is about 0.7–1.5 points on ACM and IMDB and up to 2.5 on IMDB M–A (seed 1: 67.8 against 73 elsewhere). ACM has only 181 validation nodes; across 100 earlier trials, validation and test had a Spearman correlation of 0.09.
- Consequence: a tuned arm that is better by 0.1–0.5 points cannot be told from v3b with five seeds. Selecting the trial on seed 0 alone may favour unstable configurations (T-all IMDB).

## 7. Diagnostics A and C (paired over seeds 0–4 with T-control; Δ val / Δ test)

| Cell | `no_path_cells` | `S2` (identity maps) | `h0only` (no diffusion) | `lowtau` |
|---|---|---|---|---|
| ACM | −1.49 / −0.30 | −0.56 / +0.78 | −3.65 / −5.16 | −1.76 / −2.98 |
| DBLP | −4.79 / −5.05 | +0.34 / +0.03 | −15.89 / −15.65 | −9.07 / −8.66 |
| IMDB | −0.90 / −1.28 | 0.00 / +0.13 | −11.75 / −8.97 | −1.21 / −1.84 |
| IMDB M–A (LP) | −0.96 / −0.90 | −2.85 / −2.58 | −19.51 / −19.73 | −13.01 / −12.79 |

What it shows, and what it does not:
- **Diffusion is doing real work.** Removing it costs 4–20 points. It does not hurt IMDB or LP, so the "single low-pass solve is the wrong bias for heterophily" idea is not supported by this test. Caveat: these runs reuse T-control's configuration without retuning, so a drop mixes "diffusion helps" with "the configuration was tuned for diffusion". `lowtau` also freezes the bias of `g`.
- **Path cells carry some signal** (`no_path_cells` is worse on all four cells), but on DBLP the −5 comes from early stopping on a plateau in three of five seeds (stopped at epochs 119–161 before a second rise that seeds 1 and 2 reached, to about 95). So the DBLP deficit is partly a training-dynamics artefact.
- **Learned maps carry little.** Identity maps (S2) tie T-control on ACM, DBLP and IMDB within 0.6 val points (test +0.78, +0.03, +0.13) and lose on LP (−2.85, driven by one seed whose checkpoint is epoch 0). This matches earlier findings (`map_rank` 8 and 16 equal rank 4; maps give no gain in the gap analysis). The card did not define "ties", so we have not recorded a verdict.

## 8. What the numbers suggest (our reading, not established)

1. The parts that move scores are generic: dropout, width `d`, loss and input features, not the sheaf geometry. Several different geometry changes (rank 8/16, V1, V2) all tie.
2. v3b and v4 are strong where a relation-blind smoother is enough (ACM, DBLP: level with the best baseline) and weak where baselines have components we lack: SeHGNN's label propagation and per-metapath transformer on IMDB NC; PSHGCN's width, DistMult decoder and strong weight decay on LP.
3. Featureless node types are a real weak spot (IMDB M–A LP, Freebase NC), but neither `type_only` nor structural features has helped under tuning so far.
4. Validation is noisy (small validation sets, one-seed trials), so many apparent differences are noise, and selection overfits seed 0.

## 9. What we are unsure about

- Whether V2 and V3 alone would help; they were dropped for compute. T-all tests them only jointly and is unstable on IMDB.
- Why `structural_d3` lowers IMDB by 6 points in T-controlS: a bug, a feature-scale problem, or real overfitting? (Its tests pass: defaults bit-identical, width per type, LP leak test, finite forward and backward.)
- Whether the T-all IMDB failure comes from `geom_dropout`/λ choices or from trial selection on a single lucky seed.
- Whether the gap to PSHGCN on IMDB M–A LP (about 8 points) is capacity, decoder or optimisation. v3b LP training AUROC reaches 0.96 while validation stays 0.68–0.72 (heavy overfitting), and LP seed 1 sometimes collapses to a bad basin.
- Whether the tuning protocol (one-seed trials) is itself the limit. It was fixed by the author and is shared with the baselines, so we cannot change it for H2S-NN alone.
- Results are from our reimplementations of the baselines under one protocol; some published numbers are higher than our reruns (about 2–3 points on HGB for HetSheaf).

## 10. Questions for you

1. **Diagnosis.** Given §6–§8, what is the most likely reason that geometry changes (V1, V2, rank, identity maps) tie while dropout and width matter? Is the sheaf adding anything beyond a learned PPR smoother on these benchmarks, and how would you test that cleanly?
2. **IMDB NC (heterophilous, multi-label).** The best baseline is SeHGNN (67.6) with label propagation and per-meta-path projection; we are at 64.5–66. What single architectural component, compatible with "one architecture on every dataset", would close this? (Train labels may be used as input with the node's own label removed.)
3. **LP (IMDB M–A).** v3b overfits (train 0.96, val 0.7) and PSHGCN reaches 78.9. Which mechanism (decoder, width, regularisation, featureless actor handling) would you change first?
4. **Featureless types.** What input scheme for featureless nodes avoids both memorising per-node embeddings and losing node identity? Why might structural features hurt IMDB by 6 points?
5. **Two-solve design (V4b).** Is stacking two anchored solves with a nonlinear mixing step a sound way to add depth and nonlinearity, or would a different design (signed or band-pass response, per-hop projections like SeHGNN) be better within the sheaf framework? (A band-pass extension "L13" is designated but unbuilt; diagnostic C does not support needing it.)
6. **Selection noise.** Is there a protocol-compatible way to reduce the winner's curse (we may not use test, nor change the number of trials)?
7. **What would you cut?** With the paper at 7 pages and a few weeks left, which claim should the paper make if no v4 variant beats v3b: for example that path cells add signal but learned maps do not, with the ablations in §7?

Please state clearly which of your suggestions are supported by the evidence above and which are guesses, and which cost a code change versus a configuration change.
