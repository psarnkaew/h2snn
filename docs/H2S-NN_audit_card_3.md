# Audit card 3 (A3): MAGNN link prediction scored in mixed batches

Status: **proposal, needs the author's go.** Source: `docs/H2S-NN_audit_report_2026-12-16.md` §5. Base: v3b `1feb708`.

## Why
MAGNN's inter-meta-path weights are a softmax of the mean over all nodes of one forward call
(`vendor/HGB/LP/benchmark/methods/MAGNN/model/base_MAGNN.py:236-248`), so a pair's score depends on the other pairs of its call.
The shared LP loop scores positives and negatives in separate calls at evaluation (`src/baselines/training.py:255, 269`;
`src/utils/misc.py:231-232`): every positive of a set is in one call, every negative in another. HGB's own MAGNN test scores
one mixed, label-blind list (`vendor/HGB/LP/benchmark/methods/MAGNN/run_LastFM.py:182-199`). Diagnostic: report §5.

## Change (smallest)
`train_link_prediction` (`src/baselines/training.py`), only on the `score_links` path (MAGNN): the evaluation scorer receives
positives and negatives together: `mixed_scores(score_links, pos, pos_rel, neg, neg_rel, chunk=eval_chunk, seed=0)`
concatenates the two sets, permutes them with a fixed generator (seeded per evaluation call, independent of the global numpy
and torch states so training is unchanged), scores in chunks of `eval_chunk`, and returns the two score vectors in their
original order. Used for validation (selection) and for both test sets (`lp_test_set_metrics` gets a scorer of the pair
(positives, negatives) on that path; the `embed()` path is unchanged). Training keeps MAGNN's own separate positive and
negative batches (as HGB's runner).

Do not change: the `embed()` path, the large-LP loop, the bundle, the training mask, `vendor/`.

## Tests (minimal)
1. `tests/test_audit_a3.py`: with a toy scorer whose output depends on the batch mean, separate scoring gives AUROC 1.0 on
   identical pairs labelled positive and negative, mixed scoring gives 0.5 ± noise; with a batch-independent scorer, separate
   and mixed scores are identical (bit-equal) after un-permuting.

## Cells
Every MAGNN LP cell under the shared loop: ACM P–P and IMDB M–A (5 finals each, selected on the artefact), DBLP A–P (job 9820014,
running with the old evaluation on 2026-12-16), and any other MAGNN LP cell in Table 2 (ops to list; PubMed is OOT).

Cost (gpu_1, `qacct` of the ACM P–P finals 9755579: 4,730–15,469 s per seed, 44–127 epochs, ~120 s / epoch):

| option | ACM P–P | IMDB M–A | DBLP A–P |
|---|---|---|---|
| A. re-tune (40 trials of ~1.3–4.3 h) + 5 finals | ~110 GPU-h | similar order (UNVERIFIED) | stop the running job and re-tune |
| B. 5 finals at the old selected configuration with the fixed evaluation | ~12 GPU-h | ~12 GPU-h (UNVERIFIED) | finish tuning first |
| C. no rerun | "—" with footnote | "—" | "—" |

Under option B the configuration was selected on the artefact; its numbers must carry that footnote. Recommendation: **C for
the deadline**, unless the author wants MAGNN in Table 2, then **A for ACM P–P and IMDB M–A** if the queue allows (≈ 220
GPU-h), B as the fallback. DBLP A–P: ask the author before more points go into the running job, since its selection uses the
same evaluation.

## Spec
Draft text in `docs/H2S-NN_audit_spec_draft_2026-12-16.md` (item 3). Not applied.
