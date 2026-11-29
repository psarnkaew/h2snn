# Card J: H2S-NN mini-batch trainer (IEEE-CIS-G first, then the other H2GB cells)

Read `docs/winplan/README_rules.md` first. Branch `wp-j`, worktree `/mnt/data/peeradon/h2snn-wpj`.

## Facts
**IEEE-CIS-G NC.**
| | Value |
|---|---|
| H2S-NN, 5-seed mean | 51.77 |
| Ceiling (best test over 100 trials) | 55.0 |
| Best baseline | R-GCN 61.20 |
| Seed 0 best epoch | 56 (stopped at 96; val-subset Macro-F1 0.594, test 0.540) |

- **Control config:** `inputs_t4/h2snn_node_classification_ieee-cis-g/final_seeds/*seed0*/config.yaml`.

**The trainer** (`src/trainers/minibatch_trainer.py`; gap-analysis report §8.2, §9):
- **Evaluation and stopping.** It evaluates every `eval_period` epochs (4 on IEEE-CIS-G; 2 on OAG), only 10–20 times per run. Patience (40) is counted in epochs, and runs stop while validation is still improving.
- **Learning rate.** No lr schedule.
- **Loss.** Plain cross-entropy. The published-config baselines use weighted cross-entropy on IEEE-CIS-G.
- **Logging.** No logging of τ or PCG.
- **Underfitting.** Train loss ≈ val loss.

## Changes (each its own option, off by default and bit-identical; one test per option at most)
- **J5 (first; logging only).** Log τ, PCG iterations and the final residual per evaluation in the mini-batch trainer, as the full-batch trainer does.
- **J1.** Evaluate every epoch on the B1a validation subset. Count patience in evaluations (option `patience_unit: evals`), with patience 10 and 20 evaluations.
- **J2.** Linear warmup over 5% of the epochs, then cosine decay (shared with card E1 if it exists by then; otherwise implement it here in `src/` with a flag).
- **J3.** 2× fan-out; batch size ×2 and ×4 (config only).
- **J4.** Epochs 1000, and steps per epoch ×2. This changes the budget rule, so report it as such.
- **J6.** IEEE-CIS-G:
  - weighted cross-entropy with the same class weights as the baselines (find them in the baseline adapter for IEEE-CIS-G; card 17);
  - focal loss with γ = 2.

## Runs
1. Measure on the lab first: peak GPU memory and seconds per epoch of the control. If it does not fit 11 GB, it needs the Titan; say so.
2. Seed 0 for each change alone. Then the best combination (by val), on seeds 0–1.
3. If time allows, apply the best combination to PDNS and mag-year, seed 0.
   - Their control configs are not on the lab. Ask the session to copy them; do not fetch them from TSUBAME yourself.

## Deliver
- Branch `wp-j`.
- Report: τ/PCG behaviour, and the val (test) table per change.
- A recommendation for the H2GB protocol. It feeds card L1: the baselines' published-config cells use H2GB's own scheduler and no early stopping.
