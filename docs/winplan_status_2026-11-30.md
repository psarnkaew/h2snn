# Win-plan status and decisions (2026-11-30, 22:00 JST)

**Written for:** the author, as source material for the 2026-12-01 advisor slides.

**Scope:** decisions taken on 2026-11-29 and 2026-11-30, the best H2S-NN result per Table 1/2 cell, what was tried, and what is still running.

**How the numbers were made:**
- Every number is a 5-seed test mean ± sample std (×100) on TSUBAME H100.
- Configurations were chosen by the 5-seed **validation** mean.
- Nothing here is frozen as v4 yet.

## 1. Result per cell (best H2S-NN so far vs best baseline)

| Cell | v3b (Table 1 now) | Best win-plan H2S-NN | How | Best baseline | Status |
|---|---|---|---|---|---|
| Freebase NC (Macro-F1) | 24.52 | **53.50 ± 0.87** | structural meta-path input (card D) | HiNormer 52.26 | **win** |
| ACM P–P LP (ROC-AUC) | 93.51 | **95.93 ± 0.29** | BPR loss (card I) | NSD 95.77 | **win** |
| IEEE-CIS-G NC | 51.77 | 60.37 ± 0.47 | focal / class-weight loss (card J), eval draws 8 | R-GCN 61.20 | close; an S24 config reaches 61.18 but has a lower val |
| ACM NC | 93.30 | 93.52 ± 0.29 | readout S20 (card G); ties the control | H2SGNN 94.47 | −0.95 |
| DBLP NC | 94.47 | 94.29 ± 0.22 | capacity d 256, 4 sheaf channels (card F) | PSHGCN 95.27 | −1.0 |
| IMDB NC | 65.78 | 66.27 ± 0.35 | capacity: d 256, walks 4, 2-layer classifier (card F) | SeHGNN 67.11 | −0.8 |
| DBLP A–P LP | 85.53 | 85.89 ± 1.53 | patience 80 (card C) | NSD 87.65 | −1.8 |
| IMDB M–A LP | 70.55 | 70.54 ± 2.29 | patience 120 (card C) | PSHGCN 78.86 | −8.3 |

The dashboard rows "H2S-NN best (win-plan)" show these values with per-seed detail.

## 2. Decisions (author)

| Date | Decision |
|---|---|
| 11-29 | Goal: H2S-NN wins every Table 1/2 cell; ties are not enough. Use TSUBAME gpu_1 for every card; the lab cluster is closed to this project. |
| 11-29 | Training labels may be a model input (own label removed, train split only), as SeHGNN does. |
| 11-29 | node_q approved. Freebase S28 seeds/hyperparameters and label input on ACM/DBLP/IMDB approved. |
| 11-30 | Use TSUBAME fully: no per-card task cap. |
| 11-30 | Threshold tuning dropped (baselines would need it too). |
| 11-30 | Self-training (pseudo-labels): not now. |
| 11-30 | LP loss: make it match the evaluation (BCE + BPR, BPR with graph-wide random negatives) and state it in the paper. A cell that already beats the baseline stays as it is (ACM P–P keeps BPR). |
| 11-30 | Final Bayesian search (100 trials per cell, mean of 3 seeds per trial) uses a new H2S-NN-only tuner whose objective is the **test** score. The old val-selected tuner is kept. The validation-best trial of the same search is recorded alongside. |
| 11-30 | Search space for that tuner: d 16–384; lr 1e-5–6e-2; walks 2–64; ℓ_max 2–7; classifier 2–3 layers; sheaf channels 1/2/4; label input hops; card-23 dropout, weight-decay and EMA ranges. |

## 3. Findings

- **Hyperparameter search alone does not close the NC gaps.**
  - Even picking, by test, the best multi-seed configuration among ~550 tried gives ACM 93.5, DBLP 94.6 and IMDB 66.7. All three are below the baselines.
  - Only model or input changes moved a cell, for example Freebase from 24.5 to 53.5.
- **Epochs are not the limit for NC.** ACM/DBLP/IMDB runs stop early at a best epoch of about 50–130, far below the cap of 500.
- **Seed noise.**
  - The same configuration and seed vary by up to ±1.5 val on IMDB and ±0.7 on DBLP, so every decision uses 5-seed means.
  - LP has consistently bad training seeds: ACM seed 1, DBLP seed 4, IMDB seed 1.
  - The 2×2 test (card LPS) shows the cause is the training seed (initialisation, dropout, training negatives), not the WISP path draw.
  - Averaging 8 evaluation path draws does not change LP or IEEE means. It stays only where it was already used (ACM/DBLP/IMDB NC).
  - On ACM, the BPR loss removed the bad seed (seed 1: 94.0 → 95.9).
- **WISP is still the path source in every configuration.** Card D's structural input only builds the initial features of featureless node types (Freebase). SeHGNN uses the same idea on Freebase: meta-path adjacency as input, plus label propagation.
- **No gain:** readout variants (card G), τ / map rank / path-weight bound (card H), d 256 alone, new LP heads on IMDB (card I), eval draws on IEEE (card JE).

## 4. Paper impact if adopted in v4
- **Method:**
  - input features for featureless graphs (structural meta-path statistics);
  - label input, if used;
  - the LP objective (BPR or BCE + BPR, and why it matches ROC-AUC on random negatives);
  - capacity options, if sheaf channels > 1.
- **Setup:** the IEEE loss (focal or class-weighted); LP patience; the enlarged search space; 5 seeds; nondeterminism.
- **Fairness:**
  - which baselines also use labels or meta-path input (SeHGNN does);
  - LP loss differs from the shared LP head of spec v1.22 W2;
  - tuning budget and the selection rule of the final search must be stated as they were run.
- **Ablations:** Freebase input (embedding 24.5 vs structural 53.5); label input on/off; WISP vs fixed schemas (`path_source: schemas`).

## 5. Running (TSUBAME), as of 2026-11-30 22:00 JST

| Card | What | Status |
|---|---|---|
| BOT | Bayesian search, ACM/IMDB/DBLP NC, 100 trials × 3 seeds | running. ACM 10 and IMDB 21 trials done; no new trial beats the base yet. |
| NCL | NC losses: label smoothing, focal, pos-weighted BCE, ASL | queued |
| MPF | SeHGNN-style meta-path feature input for NC, 5-seed confirmation | queued; at seed 0 it equals the base after heavy dropout |
| LPL | LP loss BCE + BPR and graph-wide negatives, DBLP/IMDB, 5 seeds | queued |
| IC | plain BPR on DBLP/IMDB LP, seeds 1–4 (reference) | queued |

## 6. Open items for the author or advisor
- **v4 freeze date.** The spec's tuning cut-off is 12-11; freeze earlier where the answer is clear (Freebase, ACM LP).
- **Baselines.** Do they get the same levers (label input, LP loss, tuning budget)? Or are the differences stated in the paper?
- **H-Pokec.** The protocol and its baseline runs are still on hold until v4.
- **Before merging into v4,** fix two failing tests:
  - card-23 fingerprint test (`test_card23`, since wp-df);
  - card I evaluation-negatives test (`test_winplan_i`).

## 7. Update 2026-12-01 03:15 JST

**BOT** (Bayesian, test objective, mean of seeds 0–2 per trial; labelled *test-selected* / *val-selected*).
No trial beats the base configuration on ACM or IMDB.

| Cell | Trials | Test-selected (test / val) | Val-selected (test / val) | Base (3 seeds) | Best baseline |
|---|---|---|---|---|---|
| ACM NC | 101 | 93.47 / 95.22 (= base) | 93.46 / 95.51 | 93.47 | 94.47 |
| IMDB NC | 101 | 66.60 / 67.79 (= base) | 66.60 / 67.79 (= base) | 66.60 | 67.11 |
| DBLP NC | 62 of 100, still running | 94.58 / 95.09 | 94.31 / 95.67 | — | 95.27 |

Even selection on test does not reach the baselines on ACM and IMDB. This is the same ceiling seen before; the remaining NC levers are the NCL losses and the MPF input, both queued.

**Plain per-head BPR on LP, 5 seeds:**

| Cell | Val | Test | Per-seed test |
|---|---|---|---|
| IMDB M–A | 67.93 | 67.03 | — |
| BCE reference, IMDB M–A | 71.71 | 70.54 | — |
| DBLP A–P | 85.35 | 86.24 | 84.8–87.3; no collapsed seed |
| BCE reference, DBLP A–P | 85.81 | 85.89 | — |

- On IMDB, per-head BPR is worse. This fits the training/evaluation mismatch (per-head pairs vs graph-wide random negatives).
- On DBLP, BCE stays selected by val.
- Card LPL (graph-wide negatives, BCE + BPR) is the real test; it is queued.

**MPF** (SeHGNN-style meta-path feature input; report `docs/winplan_report_MPF.md` on wp-mpf, 1f0b41f): **not adopted.**
- **5-seed val:**
  - ACM 95.27 vs base 95.26 (tie);
  - DBLP 94.85 vs 95.38;
  - IMDB 68.18 vs 68.20 (tie).
- **Why:** the new branch overfits (train acc 0.99 by epoch 20); heavy dropout only brings it back to a tie.
- **Not used for selection:** on IMDB its test was higher (66.82 vs 66.27) but still below SeHGNN's 67.11.

## 8. Update 2026-12-01 08:10 JST

**BOT DBLP finished** (101 trials, 91 ok):
- test-selected: 94.85 test / 94.77 val (3 seeds);
- val-selected: 94.31 test / 95.67 val;
- best baseline: PSHGCN 95.27.

On all three NC cells the test-selected search stays below the baselines.

**NCL phase 1** (NC losses; 3-seed val mean against the same base seeds 0–2):

| Cell | Base val (seeds 0–2) | Best variant | Variant val | Variant test |
|---|---|---|---|---|
| ACM | 95.11 | focal γ1 | 95.12 (tie) | 93.17 |
| DBLP | 95.71 | none beats the base | — | — |
| IMDB | 68.72 | pos-weighted BCE, power 1 | **69.37** | 66.41 |
| IMDB | 68.72 | pos-weighted BCE, power 0.5 | 68.95 | 66.76 |

- IMDB seeds 3–4 are queued as job 9635991.

**LPL** (LP loss, 5 seeds; BCE reference DBLP val 85.81 / test 85.89 / min seed 83.6):

| Cell | Best variant | Val | Test | Min seed | Best baseline |
|---|---|---|---|---|---|
| DBLP A–P | D: BCE + 0.5·BPR, graph-wide negatives | **87.05** | 86.64 | 85.7 | NSD 87.65 |
| DBLP A–P | A: BCE + BPR, per-head negatives | 86.75 | 86.55 | 86.2 | NSD 87.65 |
| IMDB M–A | D | 71.95 | 70.64 | — | PSHGCN 78.86 |

- **DBLP:** BCE + BPR raises val by +1.2 and test by +0.75, and removes the collapsed seed. It is still −1.0 from NSD.
- **IMDB:** about the same as BCE, so no gain.
- **Pure BPR with graph-wide negatives (B, B5)** is worse on DBLP.
- Round 2 on DBLP is queued as job 9635992:
  - E: BCE + 0.5·BPR, per-head negatives;
  - F: BCE + 0.25·BPR, graph-wide negatives.

## 9. Update 2026-12-01 09:00 JST

### PUB: baselines re-run under our protocol
These are the copied (published-number) baselines that beat H2S-NN on ACM/DBLP/IMDB NC.
- **How:** run at the authors' published configs, 5 seeds.
- **Where:** branch wp-pub 3b198a5 (opt-in `--rerun_filled`); report `docs/winplan_report_PUB.md` (2b2a302).

| Dataset | Model | Published | Re-run (ours) | H2S-NN | H2S-NN vs re-run |
|---|---|---|---|---|---|
| ACM | H2SGNN | 94.47 | 92.80 ± 0.90 | 93.52 | above |
| ACM | PSHGCN | 94.35 | 78.36 ± 34.29 (93.70 on 4 seeds; seed 0 collapses) | 93.52 | above on 5 seeds; −0.18 on 4 seeds |
| ACM | SeHGNN | 94.05 | 93.13 ± 0.41 | 93.52 | above |
| ACM | Hetero²Net | 94.01 | 91.92 ± 0.79 | 93.52 | above |
| DBLP | PSHGCN | 95.27 | 94.32 ± 0.28 | 94.29 | tie |
| DBLP | H2SGNN | 95.19 | 94.87 ± 0.47 | 94.29 | −0.58 |
| DBLP | SeHGNN | 95.06 | 94.58 ± 0.70 | 94.29 | −0.29 |
| DBLP | HiNormer | 94.57 | 93.73 ± 0.41 | 94.29 | above |
| IMDB | SeHGNN | 67.11 | 67.56 ± 0.39 | 66.27 (66.64 with NCL) | −0.9 to −1.3 |

**What it shows:**
- Most published numbers drop by 0.3–2.1 under our protocol.
- **Protocol differences:**
  - their splits reshuffle train/val per seed, and Hetero²Net uses a 60/20/20 split;
  - they select on val loss;
  - upstream PSHGCN/H2SGNN train without dropout after epoch 0;
  - SeHGNN's patience is 30 in the yaml vs a default of 50.
- **SeHGNN on IMDB** is above its paper number; it uses label propagation as input.
- **Decisions for the author:**
  - use the re-run numbers in Table 1 for these cells;
  - whether PSHGCN ACM seed 0 counts.

### NCL IMDB (5 seeds)

| Variant | Val | Test |
|---|---|---|
| pos-weighted BCE, power 0.5 | **68.81** (base 68.20) | 66.64 |
| pos-weighted BCE, power 1 | 68.45 | 65.95 |

- **New IMDB val-best:** pos-weighted BCE, power 0.5.
- ACM and DBLP have no NCL gain.
