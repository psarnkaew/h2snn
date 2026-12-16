# Model-session task: audit of large-graph baselines and MAGNN LP (2026-12-16)

Written by the ops session. Author's request (2026-12-16): the node-classification numbers on the large graphs look far too
low next to H2GB; HetSheaf, HAN, H2SGNN, HiNormer and other baselines are low on big datasets for a reason that is not the
model (training, our vendor adaptation, or too few trials); MAGNN link prediction looks like label leakage; "check carefully
whether anything is wrong in how we train". Evidence log: `docs/ops_evidence/plan_change_2026-11-24.md`, entry 2026-12-16 12:45
(commit 79c38a9). Everything below was found read-only; **no run, code, spec or paper file was changed**.

## 0. Rules for this session
- Read first: `docs/handoff_model_2026-12-03.md`, spec 1.36 (`docs/H2S-NN_methodology_spec.md`), this file.
- You own the model/spec side. Propose spec or protocol changes as a **draft file and task cards for the author's approval**;
  do not apply them. Ops does not edit the spec; the author approves.
- v3b (frozen checkout `1feb708`, TSUBAME `$WORK/h2snn-runs/1feb7087.../H2S-NN`) moves only by fast-forward after a full suite,
  a review and the author's own "ok". Work on a branch or a copy; never edit the frozen checkout.
- The tuning cut-off of spec 1.34 AH2 (2026-12-11 00:00 JST) has passed. Any re-tune or re-run of a cell needs the author's go.
- Testing is allowed (author, 2026-12-16): **the lab cluster if it is free, otherwise TSUBAME** (`ssh t4`; env `h2snn-b`; a
  `gpu_1` job: `qsub -g <group> -l gpu_1=1 -l h_rt=...`, the group name is in `qacct -j <job> | grep submit_cmd` of an earlier
  job; never put the login, group, key or user ids into git, memory, logs or prompts). Prefer small diagnostic jobs (each at most
  3 h); keep the points balance above the cron reserve of 300 (balance on 2026-12-14: 1,721). No `qdel`, no touching jobs named
  `wp*`, no change to `t4_auto.py`.
- Minimal testing: the author said over-testing cost days. Diagnostics and one targeted check per hypothesis; no suites.
- Report in plain words, with evidence tags (VERIFIED-CODE `file:line`, VERIFIED-RUN command and output, DERIVED, UNVERIFIED).
  A gap to a published number is not by itself a design signal (CLAUDE.md), but a baseline that does not learn is a defect of the
  baseline run, and it matters because Table 1 compares against it.

## 1. What H2GB measures (VERIFIED-SOURCE: Lin et al., KDD 2025, arXiv 2407.10916v2, Table 1 and Table 3; `vendor/H2GB/configs`)
Accuracy on ogbn-mag, mag-year, oag-cs/eng/chem, H-Pokec; binary F1 of class 1 on IEEE-CIS-G, PDNS (`metric_best`; PDNS has 2 of 29
configs with accuracy). Table 1 of our paper reports Macro-F1 on all of them. Our published-config cells reproduce H2GB accuracy
(micro-F1 = accuracy of our runs): oag-cs GCN 18.1 vs 18.22, R-GCN 23.8 vs 23.10, HAN 14.4 vs 13.14, H2G-former 28.7 vs 28.47;
oag-eng GCN 29.3 vs 29.09, R-GCN 37.4 vs 37.10, H2G-former 44.2 vs 46.63; oag-chem H2G-former 30.4 vs 30.62; H-Pokec GCN 70.3 vs
70.63, HAN 52.9 vs 54.04, H2G-former 82.1 vs 82.45; ogbn-mag H2G-former 53.7 vs 55.67. So vendor code and the shared loop are sound
for the published-config cells, and part of what looks "too low" is the metric (Macro-F1 is 2–5 times accuracy on 22-class OAG).
Decision for the author and you: report accuracy (and binary F1 on IEEE/PDNS) next to Macro-F1? (Our runs hold both in every
`final_seed*.json` / `published_seed*.json`: `test_acc`, `test_micro_f1`, `test_macro_f1`; no rerun needed.)

## 2. Findings that are not about the metric (tuned cells; dirs under `$WORK/h2snn-out/<sha>/experiments/baselines/<model>_node_classification_<dataset>/`)
Scripts (ops copy, read-only, run with plain `python3` on TSUBAME): `/mnt/data/peeradon/h2snn-ops/audit_2026-12-16/scan_finals.py`
(final seeds: best/stopped epoch, test accuracy), `scan_trials.py` (trial distributions, `model:dataset` arguments), `scan_pub.py`.

1. **IEEE-CIS-G H2SGNN and HetSheaf do not learn.** H2SGNN: 38/40 trials (a20d790 dir: 37/40) have best epoch 0–2 and validation
   accuracy 0.908–0.909 in every trial, Macro-F1 0.476 = all-negative. HetSheaf: 37/40 (33/38). Class weights [1, 5] are applied in
   the shared loops (`src/baselines/minibatch.py:489,600`, `tuned_nc_criterion`), yet the others (ChebNetII, CSNN, SeHGNN, PSHGCN,
   Hetero²Net, NSD) learn. H2GB's own weight is in the dataset yaml. Question: is the weight reaching H2SGNN's and HetSheaf's loss
   (H2SGNN `adapters/h2sgnn.py:532` passes `criterion=F.cross_entropy` to the shared loop; HetSheaf `hetsheaf.py:796`)? Do features
   explode/vanish, is lr/weight-decay range (up to 0.8 in the space) killing it, is the 5x weight too weak at 9 % positives?
2. **HetSheaf on the large graphs is at chance.** oag-cs: all 37 trials validation accuracy 0.5–5.5 % (chance 4.5 % for 22 classes;
   best Macro-F1 0.005); oag-eng 7 %; ogbn-mag 26 % (H2GB GCN 42.9); H-Pokec 62 % (GCN 70.6). Check the adapter on a minibatch
   sampler (`hetsheaf.py`, `layers` up to 8 in the space), the sheaf learner on sampled subgraphs, eval mode, label/type indexing.
3. **HiNormer collapses.** oag-cs 19/40 trials collapse (best epoch <= 2), best Macro-F1 0.013 (accuracy 17 % = majority classes);
   oag-eng 12/40. Final seeds of the selected trial: oag-cs seeds 0, 2, 4 stop at epoch 41 with best epoch 0–1 (test accuracy
   2.5 %), seeds 1, 3 reach 17 %; oag-eng seeds 1–4 stop at 41 (4–6 %) against 30.9 % for seed 0; H-Pokec seed 0 stops early (73.5
   vs 79). The same config that trained to epoch 463–499 in the trial dies at epoch 41 in three of five final seeds: patience 40 is
   counted from epoch 0 while Macro-F1 is flat at the start (22 classes, low lr 1e-4). Question: does the loop need a minimum
   number of epochs or a warm-up before patience starts? The published-config baselines do not stop early (no early stopping, best
   validation epoch, cosine schedule in the H2GB yaml).
4. **Tuned vs published budgets are not comparable on the large graphs.** Published-config runs end with best epoch 430–499 of 500
   (still improving); tuned runs use AdamW, no schedule, patience 40, 1 epoch = 8,192 targets (the same definition as H2GB:
   `iter_per_epoch 256 x batch 32`). Consider whether the large-graph tuned cells should share the published schedule.
5. **Also check, not yet looked at:** HAN (published-config; ogbn-mag 8.94 is the Hetero²Net number, ours oag-cs 14.4 matches H2GB
   13.14), SeHGNN/Hetero²Net/PSHGCN tuned on oag (accuracy 17–22 %, near GCN, below R-GCN 23.8 and H2G-former 28.7), H2SGNN on
   oag/mag/H-Pokec (accuracy 17/26/34/65 %: learns, but below GCN).

## 3. MAGNN link prediction, ACM P–P (and IMDB M–A): suspected leakage
- Dashboard values: ACM 74.16 ± 17.47, per-seed ROC-AUC 100.0, 63.96, 61.01, 84.59, 61.25; IMDB 81.50 ± 12.80.
- Seed 0 of the final run: validation and test AUROC, AUPR and MRR all 1.000 (val, test random negatives, test 2-hop negatives);
  seeds 1–4 of the same configuration 0.60–0.86. Tuning (seed 0): 7 of 40 trials have validation AUROC above 0.99, all DistMult,
  hidden 128, 8 heads, dropout 0.59–0.87; median 0.70. IMDB: 1 of 40 above 0.99 (0.991).
- **Split audit (VERIFIED-RUN, `audit_lp_split.py acm_pp`, CPU, 92 s bundle):** train/val/test positives do not overlap; no held-out
  pair is in the message graph in either orientation (0/478 val, 0/531 test); train positives are all in it (4301/4301);
  `magnn.py:149 assert_no_held_out` checks every hop of every instance. Test negatives keep the positive's head and draw the tail
  (451 unique heads in both; 396 unique positive tails vs 484 negative tails). Not yet audited: `test_neg_random_*` and the
  training negatives (`hgb_epoch_train_negatives`, seed = run seed + epoch), the training mask on the reverse orientation, feature
  type 3 (id vectors), whether the bundle for seed 0 differs from seeds 1–4.
- **Ops diagnostic submitted (author-approved): TSUBAME job 9835804** (`gpu_1`, 3 h; script
  `h2snn-ops/audit_2026-12-16/diag_magnn_lp.py` + `diag_job.sh`; the frozen checkout, unchanged code, adapter's own `fit_task`
  with the selected trial's config, seeds 0 and 1). It patches `lp_test_set_metrics` to also score, on the model being trained:
  test positives against (B) fresh negatives with the same head and a random tail, (C) random head and tail, (D) tails swapped
  between test positives (negative tails from the positive tail distribution), (E) heads swapped, (F) val positives, (G) train
  positives against random negatives; at the first epoch, at the first epoch with random-test AUROC above 0.99, and every 40th
  call. Outputs: `$WORK/ops/diag_magnn_lp/diag_seed0.json`, `diag_seed1.json`, log `$WORK/ops/diag_magnn_lp_job.out`.
  How to read it: C and B near 1.0 and D, E near 0.5 = the score depends on node identity/popularity (a node-level artefact, for
  example tail popularity or ids memorising the training graph), not on the pair; D near 1.0 = the score depends on the pair
  (a leak or a real structural signal); F near 0.5 = held-out pairs are indistinguishable from each other; G tells memorisation.
  Wait for the job (it is queued, `qw`, on 2026-12-16 13:13) instead of polling `qstat`; the result file marks the end.
- Your job: from the diagnostic and the code, decide leak, artefact or legitimate, and say what the number in Table 2 should be
  (rerun with a fix, report as is with a note, or drop). Candidate fix points: negative sampling, the training mask, the id-feature
  type, DistMult capacity.

## 4. Deliverables, in this order
1. A short report `docs/H2S-NN_audit_report_2026-12-16.md`: per finding (2.1–2.5, 3) cause (evidenced) or the check that would
   settle it, and the smallest fix. Separate "bug in our adaptation/loop" from "baseline does not suit the task" from "metric".
2. For each fix the author may want: a task card (`docs/H2S-NN_audit_card_<n>.md`) with scope, files, tests, and the cells to rerun
   with points estimated (use `qacct` of the earlier legs of the same cell for a per-trial cost).
3. A recommendation on what Table 1 and Table 2 should show for the affected cells under the 2027-01-04 deadline: rerun, report
   accuracy and F1 next to Macro-F1, mark as "did not train", or drop; and the wording for the appendix.
4. Tell the author in Thai (short and plain) what you found; reports, cards and commits in English. Commit by file name and push
   `design-docs` at once (never `git add -A`).
