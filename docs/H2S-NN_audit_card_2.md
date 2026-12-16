# Audit card 2 (A2): early stopping that waits for the first improvement (H2GB NC), HiNormer reruns

Status: **proposal, needs the author's go.** Source: `docs/H2S-NN_audit_report_2026-12-16.md` §4. Base: v3b `1feb708`.

## Why
- `stops_early` (`src/baselines/minibatch.py:199-202`) stops when 40 epochs have passed since the best evaluation, counted
  from epoch 0, and a new best needs a strictly higher validation-subset Macro-F1 (`:514`, `:627`). A run whose prediction is
  still one constant class has a flat Macro-F1, so it stops at epoch 41–43 with best epoch 0–1, whatever it would have done
  later.
- HiNormer oag-cs finals: seeds 0, 2, 4 stopped at 41 (accuracy 2.5 %), seeds 1, 3 trained to 461 / 499 (17 %); oag-eng seeds
  1–4 stopped at 41 (4–6 % against 30.9 %). Rerun of oag-cs seed 0 with no early stopping: the monitor moved at epoch 5 and kept
  rising (VERIFIED-RUN `hinormer_oagcs_s0.jsonl`): the campaign's outcome was luck in the first 40 epochs.
- H2S-NN's trainer has the same rule (`src/trainers/minibatch_trainer.py:251-263`), so the rule must change for every method.

## Change (smallest)
`stops_early(epoch, best_epoch, plan, first_eval_epoch)`: unchanged, except that **while the best evaluation is still the
first one (no improvement yet), the run does not stop before epoch 200** (`MIN_EPOCHS_WITHOUT_IMPROVEMENT = 200`, protocol
constant in `src/baselines/budget.py`). Same rule in `src/trainers/minibatch_trainer.py` (H2S-NN mini-batch). After the first
improvement nothing changes (patience 40 from the best evaluation). Published cells (no early stopping) unaffected.

Why this form: it changes only runs that never improved, so every existing final with best epoch after the first evaluation
keeps its result; no blanket rerun. 200 epochs: the oag-cs trials that escaped the plateau did so within 5–40 epochs; 200
leaves a wide margin at a bounded cost (UNVERIFIED as a general bound; it is a protocol choice).

## Tests (minimal)
1. `tests/test_audit_a2.py`: `stops_early` with best = first evaluation does not stop at epoch 41, 99, 199 and stops at 200+;
   with best at a later evaluation, the old behaviour (stop at best + 40) is unchanged. The same three cases for the H2S-NN
   trainer's rule.

## Cells to rerun (finals only, at the selected configuration; no re-tune)
Ops lists, read-only, every final seed of every H2GB NC cell in the paper tables (baselines and H2S-NN) whose best epoch is the
first evaluation; from `scan_large.py` (VERIFIED-RUN, 2026-12-16):

| cell | seeds | s / epoch | expected run | GPU-h |
|---|---|---|---|---|
| HiNormer oag-cs | 0, 2, 4 | ~85 (gpu_h diag) | to the 500 cap (seeds 1, 3 best at 421–475) | 3 x ~12 h ≈ 36 |
| HiNormer oag-eng | 1, 2, 3, 4 | UNVERIFIED (B 1024, 5 GNN layers; seed 0 reached 469) | ~500 epochs | 4 x ~6–12 h ≈ 24–48 |
| H2SGNN, HetSheaf IEEE-CIS-G | all | — | covered by card 1 | — |
| H2S-NN (any H2GB cell in Table 1) | to be listed by ops | | | |

HiNormer H-Pokec seed 0 (best 47, stop 87; 73.5 vs ~79) is **not** changed by this rule (it improved once); it is ordinary
seed variance under patience 40 and stays.

Total ≈ 60–85 GPU-h. A `gpu_1` job has a 24 h limit; one seed per task.

## Not in this card (author may add)
- HiNormer's L2-normalised logits (`vendor/HINormer/model.py:212-214`, `l2norm` default True) bound the class probabilities on
  3,514-class oag-cs (report §4). An `l2norm` axis {True, False} in the search space would need a re-tune (40 trials x
  ~5–12 h per cell): does not fit the deadline. Recommendation: keep HINormer as published, footnote.

## Spec
Draft text in `docs/H2S-NN_audit_spec_draft_2026-12-16.md` (item 2). Not applied.
