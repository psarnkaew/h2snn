# Audit report: large-graph baselines and MAGNN link prediction (2026-12-16)

Model session, for the author. Task: `docs/handoff_model_audit_2026-12-16.md` (ops, c6c8b75). Frozen checkout v3b `1feb708`,
unchanged. Nothing in the spec, the paper, the results or any run was changed. Diagnostics ran on TSUBAME (`gpu_h`, with the
author's approval for diagnostics; lab cluster fully allocated); every patch was in memory, in the diagnostic process only.
Scripts and raw output: `$WORK/model_audit_1216/` on TSUBAME (`diag_nc.py`, `diag_magnn_mix.py`, `*.jsonl`).
Evidence tags: VERIFIED-CODE `file:line` (frozen checkout unless stated), VERIFIED-RUN (diagnostic, output file), DERIVED,
UNVERIFIED.

## 0. Summary

| # | Finding | Class | Cause (evidence) | Smallest fix | Card |
|---|---|---|---|---|---|
| M | "Numbers far too low" on oag-*, ogbn-mag | **metric** | oag-cs has **3,514 venue classes** (1,314 present in val, 1,216 in test), not 22; Macro-F1 over ~1,300 classes is 2–9 % for every method, including H2GB's own models; our accuracy reproduces H2GB (VERIFIED-RUN) | report H2GB's metric (accuracy; F1 of class 1 on IEEE-CIS-G, PDNS) next to Macro-F1 | none (table decision, §6) |
| 2.1 | IEEE-CIS-G H2SGNN, HetSheaf predict all-negative | **data pipeline x baseline** (not the class weights) | H2GB's IEEE transform `NormalizeFeatures` turns the z-scored 4,785-d transaction features into near-constant rows (every value in [1.6e-4, 4.4e-4], column std 8e-8); a weighted linear probe on them predicts all-negative, on the same features z-scored it reaches Macro-F1 0.73. H2SGNN and HetSheaf have no input normalisation; with the target features z-scored both learn at once (VERIFIED-RUN) | standardise the target features of IEEE-CIS-G (train statistics) before H2SGNN / HetSheaf | A1 |
| 2.2 | HetSheaf near chance on oag-cs, oag-eng; low on ogbn-mag, H-Pokec | **bug in our adaptation** | our H2GB path applies HetSheaf's HGB chain, incl. `NormalizeFeatures` (shift by the global minimum, divide by the row sum), to H2GB's dense embeddings: oag-cs paper features go from signal ratio 0.64 to 0.0026 (field 6e-5); a linear probe on the chain's output predicts one class (VERIFIED-RUN) | drop `NormalizeFeatures` from the chain on the H2GB datasets (keep `Constant`, `ToUndirected`, self-loop and duplicate removal) | A1 |
| 2.3 | HiNormer collapses (oag-cs 3/5 finals, oag-eng 4/5 stop at epoch 41) | **baseline does not suit the task + protocol** | (a) HINormer's L2-normalised output (`l2norm` default True) bounds every logit to [-1, 1]: with 3,514 classes the softmax stays near uniform (loss 8.11 at epoch 1 vs log 3514 = 8.16; spread of the logits 0.49), so learning is very slow; (b) patience 40 counts from epoch 0 on a Macro-F1 that does not move while the prediction is one constant class, so a seed that has not left the plateau by epoch 41 stops there (VERIFIED-RUN, VERIFIED-CODE) | while a run has not improved once, do not stop it before epoch 200 (every H2GB NC run, H2S-NN included); rerun the 7 stopped finals; `l2norm` axis only with a re-tune (not recommended) | A2 |
| 2.4 | Tuned vs published budgets differ | protocol (stated, not a bug) | tuned: AdamW, no schedule, 500 epochs, patience 40; published: H2GB yaml (cosine, no early stop, 500). Both caps bind on several cells | none before the deadline; one appendix sentence | none |
| 2.5 | SeHGNN, Hetero²Net, PSHGCN, CSNN, ChebNetII, H2SGNN on oag/mag/Pokec | no defect found | they learn (accuracy between H2GB's GCN and R-GCN on oag-cs); HAN published reproduces H2GB | none | none |
| 3 | MAGNN LP ACM P–P: seed 0 AUROC 1.000 | **bug in our adaptation (evaluation)**; mechanism VERIFIED-CODE, the perfect state not reproduced in 3 reruns, `gpu_1` replay pending (§5) | MAGNN's inter-meta-path attention averages over the nodes of one forward call (`base_MAGNN.py:239`), and our LP loop scores all positives in one call and all negatives in another, at training and at evaluation; a score can then depend on which call a pair is in, not on the pair. HGB's own MAGNN test scores one mixed, label-blind list | score positives and negatives in the same call (mixed, random order) at evaluation; rerun MAGNN LP | A3 |

What needs the author: the table decision of §6 (metric; what to print for the affected cells) and a go or no-go for each of
cards A1, A2, A3 (`docs/H2S-NN_audit_card_1.md`, `_2.md`, `_3.md`). Draft spec text: `docs/H2S-NN_audit_spec_draft_2026-12-16.md`.

## 1. The metric (why the H2GB columns look "far too low")
- **oag-cs is a 3,514-class task** (H2GB's paper-venue labels): train 182,310 targets with 3,208 classes present, val 19,551
  with 1,314, test 27,243 with 1,216; the largest class is 2.2 % of train, 4.8 % of val (VERIFIED-RUN `feat.jsonl`, `classes`).
  The ops note "chance 4.5 % for 22 classes" is wrong: there are not 22 classes.
- Our Macro-F1 averages over the classes present in the split (`src/baselines/metrics.py:98-100`); with ~1,300 mostly tiny
  classes it is at most 9 % for every model, also H2GB's best (H2G-former oag-cs: accuracy 28.7, Macro-F1 9.4; our published-config
  cells, VERIFIED-RUN `scan_large.py`). A linear probe on the raw paper features gets accuracy 8.2 %, Macro-F1 1.5–2.0 %.
- H2GB reports accuracy on ogbn-mag, mag-year, oag-*, H-Pokec and F1 of class 1 on IEEE-CIS-G and PDNS (handoff §1). Our
  published-config cells reproduce H2GB's accuracy (handoff §1), so the vendor code and the shared loop are sound for them.
- Our records hold `test_acc` and `test_micro_f1` for every final seed (no rerun needed). They do **not** hold the F1 of class
  1; for a binary task it is determined by accuracy, Macro-F1 and the test class counts (DERIVED: with N test targets, P
  positives, TP = a, FP = b: accuracy fixes a − b, Macro-F1 = (F1₁ + F1₀)/2 then fixes a, solved numerically on [0, P]; uniqueness not checked). IEEE-CIS-G test:
  N = 14,424, P = 1,355 (9.39 %; VERIFIED-RUN). PDNS draws its split per seed, so its counts come from each seed's split record.
  Card none: ops can compute it from the JSONs; I recommend checking the formula on one seed against a stored prediction
  before using it.

## 2. IEEE-CIS-G: H2SGNN and HetSheaf do not learn (finding 2.1)
**What the runs show.** In both tunings (plain CE `0b9873d`, weighted CE `a20d790`) **all 40 of 40 trials** of H2SGNN and of
HetSheaf end at validation Macro-F1 0.476–0.477 = all-negative (VERIFIED-RUN `trials_all.py`; ops counted 37–38 "collapsed" by
best epoch, but the few later best epochs are also at the prior). HiNormer was all-negative too under plain CE and learned
after AI4 (60.4), so class weights help some models, but not these two.

**The class weights reach the loss.** `train_minibatch_node_classification` wraps the criterion when no source schedule is
given (`src/baselines/minibatch.py:488-489`); H2SGNN passes `F.cross_entropy` (`adapters/h2sgnn.py:532`), HetSheaf the same
(`adapters/hetsheaf.py:796`). VERIFIED-RUN: the diagnostic logs `criterion ... weighted: true` for both.

**Cause: the input features carry almost no variation.** H2GB builds the transaction features as one-hot categoricals plus
z-scored numerics (`vendor/H2GB/H2GB/datasets/ieee_cis_dataset.py:207-222`) and then applies
`T.Compose([ToUndirected(), AddSelfLoops(), NormalizeFeatures()])` (`H2GB/loader/master_loader.py:764`), which shifts by the
global minimum and divides each row by its sum. Measured on the graph our adapters receive (`load_h2gb_nc`; VERIFIED-RUN
`feat.jsonl`): 144,233 x 4,785, every value in [1.63e-4, 4.41e-4], each row sums to 1, mean column std **8.1e-8**, std /
mean |x| = 3.9e-4. Linear probe (AdamW, CE with weights [1, 5], 600 steps of 8,192 targets):

| input | lr 1e-3 | lr 1e-2 |
|---|---|---|
| H2GB's features as given | Macro-F1 0.476, predicts no positive | 0.476, no positive |
| HetSheaf's chain on them | 0.476, no positive | 0.476, no positive |
| the same features z-scored (train mean / std) | **0.712** (F1 of class 1 0.495) | **0.730** (0.521) |

The other tuned methods learn on the same input (Macro-F1 ≈ 0.60–0.61) because their own layers rescale it (normalisation
layers, attention; UNVERIFIED per method). H2SGNN's forward is `feat_project` (no bias) → `lin1` → ReLU → `lin2` → polynomial
propagation with no normalisation except on IMDB/AMiner (`vendor/H2SGNN/model.py:67-87`), so every node gets almost the same
logits. HetSheaf adds its own `Constant` column and `NormalizeFeatures` (`adapters/hetsheaf.py:211-221`; the transaction rows
become 4,786 columns with the constant at 0.5 and the rest ~2e-4; every featureless type a single 0).

**Settling run (VERIFIED-RUN, selected configurations, seed 0, 12 epochs, no early stopping; validation-subset Macro-F1 at
epochs 0 / 3 / 7 / 11):**

| run | Macro-F1 (val subset) |
|---|---|
| H2SGNN as in the campaign | 0.476 / 0.476 / 0.476 / 0.476 (all-negative) |
| H2SGNN, target features z-scored | 0.477 / 0.511 / 0.539 / **0.555** (rising) |
| HetSheaf as in the campaign | 0.477 / 0.476 / 0.476 / 0.476 |
| HetSheaf, z-scored and no `NormalizeFeatures` in its chain | 0.380 / 0.652 / 0.643 / **0.665** |

Whole test split after the 12 epochs (best-epoch weights): H2SGNN 47.5 → **56.0** Macro-F1, HetSheaf 47.5 → **69.3**
(the tuned baselines' 5-seed means are 60.0–61.4). (Files `h2sgnn_ieee_{none,zscore}.jsonl`,
`hetsheaf_ieee_{none,zscore+nonorm}.jsonl`.) Short runs of one configuration that
was selected on the broken input: they settle the cause, not the final number.

**Class.** Not a bug in our loop, and not the class weights: H2GB's own transform leaves features that a model without an
input normalisation cannot use. It matters beyond these two: a linear model on z-scored features reaches validation Macro-F1 0.73,
while every tuned baseline reaches test Macro-F1 ≤ 0.614 on the transformed input (validation vs test, one probe; indicative
only), so the whole IEEE-CIS-G column is shaped by this transform. H2S-NN reads the same graph; whether its input
encoder rescales was not checked (UNVERIFIED; see card A1 test 3).

## 3. HetSheaf on the large graphs (finding 2.2)
**Cause: our adaptation.** On the H2GB datasets we apply HetSheaf's HGB NC chain once to the whole H2GB graph
(`adapters/hetsheaf.py:666-668, 772`; decision H-4, module docstring lines 23-30): `Constant(node_types=None)`,
`ToUndirected`, `RemoveSelfLoops`, `NormalizeFeatures`, `RemoveDuplicatedEdges` (`:211-221`). The chain was written for HGB's
non-negative bag-of-words features. H2GB's oag features are dense embeddings with large negative outliers (paper: min
−151.5, field −84,414, author −1,968; VERIFIED-RUN). `NormalizeFeatures` subtracts that global minimum and divides by the row
sum, so every row becomes ~1/769 per entry:

| oag-cs type | std / mean abs before | after the chain |
|---|---|---|
| paper (target) | 0.635 | 0.0026 |
| author | 1.02 | 3.0e-4 |
| field | 1.98 | 6.0e-5 |
| affiliation | 1.71 | 3.0e-4 |

A linear probe on the paper features: raw accuracy 8.2 % (Macro-F1 1.5–2.0 %); after the chain it predicts **one class**
(accuracy 0.85–1.74 %, Macro-F1 1.3e-5 / 2.6e-5) at both learning rates (VERIFIED-RUN). HetSheaf's oag-cs finals sit at
accuracy 4.6–5.2 % (Macro-F1 0.3–0.4 %), its trials at 0.5–5.5 %.

**Settling run (VERIFIED-RUN, selected oag-cs configuration, seed 0, no early stopping):** as in the campaign, the validation
subset reaches accuracy 3.5 % at epoch 41 (Macro-F1 0.15 %), loss 5.9. Without `NormalizeFeatures` (same configuration and seed): accuracy 4.4 % at epoch 5, 8.3 % at
epoch 29, 9.4 % at epoch 33 and rising (Macro-F1 1.41 %, loss 4.74), against 2.1 %, 2.9 % and 3.5 % at epochs 5, 29, 41 as in
the campaign (best campaign final: 5.2 % after 271 epochs). Validation subset (4,096 targets). Whole test split at the end of
the 60 epochs: as in the campaign accuracy 3.6 % / Macro-F1 0.14 %; without `NormalizeFeatures` **12.2 % / 1.37 %** (still
rising; the campaign's five finals: 4.6–5.2 % / 0.3–0.4 %). A short run of a configuration selected on the broken input: it
settles the cause, not the final number.
(`hetsheaf_oagcs_{none,nonorm}.jsonl`.)

**Scope.** Every HetSheaf H2GB NC cell went through the chain: ogbn-mag (accuracy 25.2), oag-cs (4.9), oag-eng (7.3), H-Pokec
(62.4), IEEE-CIS-G (all-negative), PDNS (91.2, 4 seeds). The damage depends on each dataset's feature range; the fix should
apply to all of them, for one rule. The HGB cells (ACM, DBLP, IMDB, Freebase; bag-of-words or featureless) keep the chain as
HetSheaf's own code does.

## 4. HiNormer collapse (finding 2.3)
**What the finals show.** oag-cs seeds 0, 2, 4 stop at epoch 41 with best epoch 0–1 and identical metrics (val accuracy
0.017442, Macro-F1 2.6e-5: one constant class for every target); seeds 1, 3 train to epoch 461 / 499 (accuracy 17 %).
oag-eng seeds 1–4 stop at 41. In the 40 oag-cs trials, 19 stop at 41–45 the same way (VERIFIED-RUN `trials_all.py`).

**Cause (a), the output head.** HINormer L2-normalises its output before the softmax (`vendor/HINormer/model.py:212-214`;
`run.py:243` `--l2norm type=bool default=True`, which is always true; our adapter keeps it, `adapters/hinormer.py:349`). Every
logit lies in [−1, 1]. With 3,514 classes the softmax can put at most e/(e + 3,513/e) ≈ 0.2 % on any class (DERIVED), so the
loss cannot fall far below log 3,514 and the gradient is small. VERIFIED-RUN (seed 0, selected configuration, no early
stopping): loss 8.112 at epoch 1, 8.056 at epoch 15 (log 3514 = 8.164); the logits differ across targets by 0.005 (std over
rows) and across classes by 0.49; validation-subset accuracy 1.9 % (epochs 1, 3) → 3.9 % (epoch 15) → 6.9 % (epoch 41) → 8.5 % (epoch 65; loss 7.980); the run continues to its 2.5 h cap. The
two finals that escaped reached 17 % only at epochs 421–475 of 500, so this model is still learning at the epoch cap. On HGB
(3–5 classes, where HINormer was designed) the bound does not matter.

**Cause (b), the stopping rule.** `stops_early` stops when `epoch − best_epoch ≥ 40` (`src/baselines/minibatch.py:199-202`),
and a new best needs a strictly higher subset Macro-F1 (`:514`, `:627`). While the prediction is one constant class the
Macro-F1 does not change, so a seed still on that plateau at epoch 41 stops there. In my rerun of seed 0 the monitor first
moved at epoch 5 (it did not in the campaign's seed 0): leaving the plateau is a matter of chance between runs (non-deterministic
GPU kernels; same seed, same configuration). HINormer's own code stops on validation **loss** with patience 50 and
`ReduceLROnPlateau` (`run.py:144-149`), which keeps falling on this plateau. H2S-NN's mini-batch trainer uses the same rule as
the baselines (`src/trainers/minibatch_trainer.py:251-263`), so any change must apply to H2S-NN too.

**Class.** (a) the baseline as published does not suit a 3,514-class task; (b) our protocol makes the outcome depend on luck
in the first 40 epochs. HiNormer H-Pokec seed 0 (best 47, stop 87; 73.5 against ~79) is the same rule on a 2-class task.

## 5. MAGNN link prediction, ACM P–P (section 3 of the handoff)
**Mechanism (VERIFIED-CODE).** MAGNN combines its meta-path embeddings with weights β computed from the **mean over all nodes of
one forward call** (`vendor/HGB/LP/benchmark/methods/MAGNN/model/base_MAGNN.py:236-248`: `fc1_mean = torch.mean(fc1, dim=0)`).
So the embedding of a node, and the score of a pair, depend on which other pairs are in the same call. Our LP loop scores
positives and negatives in **separate calls**: in training (`src/baselines/training.py:293-294`) and in evaluation
(`:255` validation, `:269` chunks of 4,096, `src/utils/misc.py:231-232` test: positives once, each negative set separately).
Validation has 478 positives and 478 negatives, the random test set 531 and 531: each set is one call. A model that learns a
β that differs between "a batch of positives" and "a batch of negatives" (positive training batches have the training mask
applied, negative ones do not; positive tails are better connected) can shift every positive score above every negative
score: AUROC 1.000 on every set, MRR 1.000, without ranking pairs. HGB's own MAGNN runner scores the test set as **one mixed,
label-blind list** (`vendor/HGB/LP/benchmark/methods/MAGNN/run_LastFM.py:182-199`; the separate negative pass is commented
out); it uses separate positive and negative batches only for the training and validation loss. Our selection on validation
AUROC then picks exactly the trials where the shift appeared (7 of 40 above 0.99, all DistMult, hidden 128, 8 heads).

**The split is clean** (ops `audit_lp_split.py`: no overlap, no held-out pair in the message graph, every instance hop
checked by `assert_no_held_out`, `magnn.py:149`).

**Why the mechanism fits every 1.000 (DERIVED).** A shift of all positive scores against all negative scores gives AUROC,
AUPR and MRR 1.000 at once on validation, the random test set and the 2-hop test set, because each of them compares a
positive call with a negative call. A real leak in the data would hardly be perfect on 2-hop negatives (hard negatives),
and the split audit found none.

**Settling run (not reached).** Three reruns of ACM P–P configurations that scored ≥ 0.99 in the campaign (the selected
configuration with seed 0, mine and ops' job 9835987, both on `gpu_h`; and the trial that peaked at epoch 33, with the random
states restored around my extra scoring) did **not** reach the perfect state: test AUROC 0.51–0.56 after 30–37 epochs, whereas
the campaign's run of the selected configuration and seed was at 1.000, identically in its trial and its final seed (both on
`gpu_1`; DGL kernels are not deterministic across devices). In these ordinary runs, scoring positives and negatives mixed in
one call gives the same AUROC as separate calls (differences ≤ 0.03, mixed slightly higher;
`magnn_mix_s0.jsonl`, `magnn_mix2_trial33_s0.jsonl`), so separate scoring does not inflate an ordinary run. The mechanism is
therefore VERIFIED-CODE, not VERIFIED-RUN. **Pending:** a replay on `gpu_1` (job 9837324, output
`$WORK/model_audit_1216/magnn_mix3_trial33_s0_gpu1.jsonl`). Reading rule: on the first `eval` line with
`test_random_separate` > 0.99, `test_random_mixed` and `test_random_single_pair_200` (200 positives and 200 negatives, each
scored alone) back near the ordinary 0.5–0.85 confirm the batch artefact; both also near 1 mean the pairs really separate
(then look for a leak elsewhere: training negatives, feature type 3).

The fix does not depend on that result: HGB's MAGNN test scores mixed lists, and a score that depends on the composition of
its call is not a property of the pair. The current MAGNN LP numbers (one configuration: 1.000 for seed 0, 0.60–0.86 for seeds
1–4) should not be printed as they are.

**Class.** A bug in our adaptation (the evaluation call structure), made possible by a batch-level statistic in MAGNN's
model. Only MAGNN is affected: every other baseline in the small-LP loop encodes the whole graph once per step or evaluation (`embed()`,
`training.py:288, 310`), so its pair scores do not depend on the call. The large-LP loop (`large_lp_training.py:172-173`)
also scores positives and negatives in separate calls at evaluation (training mixes them, `:188`); with a sampler that
chooses nodes per batch this could matter too (UNVERIFIED; the large-LP cells were cut, so no reported cell depends on it).

## 6. Recommendation for Table 1 and Table 2 (deadline 2027-01-04)
1. **Metric (Table 1, H2GB columns).** Print H2GB's own metric, accuracy (F1 of class 1 for IEEE-CIS-G and PDNS), as the
   H2GB columns' main number, and Macro-F1 in the appendix table; HGB columns keep Macro-F1 as now. No rerun: `test_acc` is in
   every record; class-1 F1 from §1. This needs H2S-NN's records to hold accuracy too (they hold micro-F1, which equals
   accuracy for single-label; UNVERIFIED for every H2S-NN H2GB cell, ops to check). Caption: "Accuracy (%) on the H2GB datasets
   as in H2GB; Macro-F1 in Appendix X."
2. **HetSheaf, all H2GB NC cells; H2SGNN IEEE-CIS-G.** If card A1 is approved and finishes: print the new numbers with the
   appendix note below. If not: print "—" with the footnote "did not train under our adaptation (input normalisation; App. X)"
   instead of a number; do not rank these cells. Printing the current numbers ranks a broken run as a baseline.
3. **HiNormer oag-cs, oag-eng.** If card A2 is approved: rerun the 7 stopped finals under the new rule and print all five
   seeds. If not: keep the five-seed mean (dropping seeds would break "a cell reports every seed it has") and print it with the footnote "3 of 5 seeds (oag-eng 4 of
   5) stopped at epoch 41 before learning; App. X".
4. **MAGNN LP (Table 2), every MAGNN LP cell.** Do not print the current numbers: they are not comparable with the other LP
   rows. If card A3 is approved and finishes: print the rerun. If not: "—" with the footnote "excluded: evaluation depends on
   batch composition (App. X)".
5. **IEEE-CIS-G column, other methods.** Keep (they learn); one appendix sentence: "H2GB's IEEE-CIS-G transform normalises
   each row to sum 1; models without an input normalisation layer cannot use these features."

**Appendix wording (draft, English, for the author to edit):**
- *HetSheaf on H2GB.* "HetSheaf's preprocessing chain (constant feature, `NormalizeFeatures`) was written for HGB's
  non-negative bag-of-words features. On H2GB's dense, signed embeddings it removes almost all variation between nodes (std /
  mean |x| from 0.64 to 0.003 on oag-cs papers), so on the H2GB datasets we apply the chain without `NormalizeFeatures`."
- *IEEE-CIS-G input.* "H2GB normalises each transaction feature vector to sum 1 after z-scoring; H2SGNN and HetSheaf, which
  have no input normalisation, then predict only the majority class. For these two methods we z-score the target features
  with training-set statistics."
- *HiNormer.* "HiNormer L2-normalises its logits (as in its code); on 3,514-class oag-cs this bounds every class probability
  below 0.2 % and slows learning. On the H2GB datasets a run that has not yet improved on its first evaluation is not stopped before epoch 200 (every method, H2S-NN included)."
- *MAGNN LP.* "MAGNN's meta-path attention averages over the nodes of a batch. As in HGB's test, we score positive and
  negative pairs in the same mixed batch; scoring them in separate batches lets a pair's score depend on its batch."

## 7. Cost of the diagnostics
Seven `gpu_h` jobs (≤ 3 h each, most ended earlier) and four `gpu_1` jobs that, once moved, exit within seconds (a skip marker in
the output folder). Points balance 1,614.5 at 13:20, 1,601.4 at 15:40 (reserve
300; the balance also moves with other jobs' deposits). Still queued at hand-off: `gpu_1` replay 9837324 (MAGNN, §5) and the
four `gpu_1` no-op jobs 9835960–9835963 (they exit at start because of the skip markers; not deleted, by the no-`qdel` rule).
Running: HiNormer oag-cs seed 0 (9836329, ends at its cap), ops' MAGNN diagnostic 9835987, my first MAGNN rerun 9836049.
