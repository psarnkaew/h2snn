# Win-plan card PUB: filled baseline cells re-run under our protocol (2026-12-01)

**Question.** Table 1 copies the paper number for 9 baseline cells on ACM/DBLP/IMDB node classification, and each one beats H2S-NN. What do these baselines score under our protocol, at the authors' published configuration?

**Code.** Branch `wp-pub`, sha `3b198a531e37793949bee151223289f8dfbf0db1`. This is v3b `fe25277` plus one change: an opt-in `--rerun_filled` flag in `scripts/run_baseline_published.py`.
- Without the flag, nothing changes: filled cells are still skipped.
- One minimal test was added to `tests/test_card8_published.py` (`PublishedRunnerTests`). It passes on the lab CPU.
- No baseline model code, TSV, register or config was changed.

**Runs.** All runs were on TSUBAME gpu_1 (NVIDIA H100 94 GB), job 9636182, 2026-12-01.
- 45 tasks: 9 cells × seeds 0–4, one seed per task.
- Configs are the published yaml files in `configs/baselines/<model>/node_classification/<dataset>.yaml`.
- W&B was disabled.
- Run time is task wall time, including data loading and preprocessing.
- Raw records: `PUB/t4/experiments/s<seed>/<token>/published_seed<seed>.json`. Aggregate: `PUB/summary.json` (`PUB/aggregate.py`). Logs: `PUB/t4/runlogs/`.

## Results: test Macro-F1 / Micro-F1, 5 seeds (mean ± sample std)

Test values are reported, not used for selection. Each model selects its epoch on validation Macro-F1.

| Dataset | Model | Published | Ours Macro-F1 | Ours Micro-F1 | Per-seed Macro-F1 (s0..s4) | Val Macro-F1 | H2S-NN vs re-run | Time/seed (s) | Peak GPU |
|---|---|---|---|---|---|---|---|---|---|
| ACM | H2SGNN | 94.47±0.25 | 92.80±0.90 | 92.71±0.92 | 93.99 92.27 92.10 92.10 93.55 | 93.27 | **above** (93.52) | 192–201 | 5.4 GB |
| ACM | PSHGCN | 94.35±0.23 | 78.36±34.29 | 81.77±26.53 | **17.04** 92.98 94.31 94.12 93.37 | 78.78 | **above** (93.52) | 213–281 | 10.7 GB |
| ACM | SeHGNN | 94.05±0.35 | 93.13±0.41 | 93.07±0.42 | 92.52 93.44 93.41 92.88 93.39 | 93.78 | **above** (93.52) | 74–162 | 5.7 GB |
| ACM | Hetero²Net | 94.01±0.54 | 91.92±0.79 | 91.83±0.79 | 90.90 92.28 92.54 91.23 92.62 | 91.74 | **above** (93.52) | 64–86 | 1.5 GB |
| DBLP | PSHGCN | 95.27±0.13 | 94.32±0.28 | 94.74±0.27 | 94.52 94.40 94.07 94.63 94.00 | 95.16 | below by 0.03, a tie (94.29) | 91–171 | 2.9 GB |
| DBLP | H2SGNN | 95.19±0.11 | 94.87±0.47 | 95.28±0.44 | 94.30 95.22 95.46 94.70 94.65 | 96.12 | **below** by 0.58 (94.29) | 79–100 | 2.8 GB |
| DBLP | SeHGNN | 95.06±0.17 | 94.58±0.70 | 94.99±0.67 | 95.30 94.86 93.68 94.00 95.08 | 95.02 | **below** by 0.29 (94.29) | 75–164 | 1.6 GB |
| DBLP | HiNormer | 94.57±0.23 | 93.73±0.41 | 94.18±0.38 | 93.14 93.51 93.98 94.19 93.84 | 94.41 | **above** (94.29) | 57–135 | 5.9 GB |
| IMDB | SeHGNN | 67.11±0.25 | 67.56±0.39 | 69.93±0.47 | 67.65 67.51 67.98 67.74 66.93 | 70.18 | **below** by 1.29 (66.27) | 75–201 | 7.6 GB |

H2S-NN reference values: ACM 93.52±0.29, DBLP 94.29±0.22, IMDB 66.27±0.35.

**PSHGCN ACM, seed 0 collapses.** It predicts one class: val Macro-F1 0.178, best epoch 0, stopped at epoch 100.
- The other 4 seeds give 93.70±0.63, still above H2S-NN... no: 93.70 is 0.18 above 93.52, so H2S-NN is **below** on those 4 seeds.
- A per-epoch diagnostic on seed 0 (`PUB/diag/diag_epochs.py`, job 9636212, outputs in `PUB/t4/diag/out/`) shows training diverging from epoch 7: val loss jumps to 7.9 at epoch 10, then settles at the uniform-prediction loss (≈1.099).
- The loss is finite throughout, so the harness NaN guard never fires.
- I also ran seed 0 with the model kept in eval mode after epoch 0, which is what upstream effectively does (see below). It still collapses (val Macro-F1 0.20).
- So the collapse comes from the published config (prop_lr 0.05, input_drop 0.85) at this seed's initialisation, not from a harness bug. I did not change anything.

## Bottom line (test numbers only; nothing was selected on test)
- **ACM:** H2S-NN (93.52) is above all four re-runs: H2SGNN 92.80, SeHGNN 93.13, Hetero²Net 91.92, PSHGCN 78.36 over 5 seeds.
  - The exception is PSHGCN without its collapsed seed: 93.70 over 4 seeds, 0.18 above H2S-NN and within one std.
  - SeHGNN at 93.13±0.41 is within 0.4 of H2S-NN.
- **DBLP:** H2S-NN (94.29) is below H2SGNN (94.87) and SeHGNN (94.58), ties PSHGCN (94.32), and is above HiNormer (93.73).
- **IMDB:** H2S-NN (66.27) is below SeHGNN (67.56). The re-run is even above SeHGNN's published 67.11.
- Every re-run except IMDB SeHGNN is below its published number, by 0.3–2.1 points (PSHGCN ACM excluded).

## Protocol differences: upstream setup vs ours
1. **Train/validation split.**
   - Ours is the project's canonical HGB carve-out: a fixed validation set inside HGB's 30% labelled part, the same for every seed. The test set is HGB's official one, and the adapters check it against the vendor's.
   - PSHGCN and H2SGNN reshuffle train/validation with the global RNG in every run.
   - SeHGNN takes a new random 20% of the train pool for each seed ("mean of 5 data partitions").
   - **Hetero²Net** discards HGB's masks and uses a random 60/20/20 split (`RandomNodeSplit`). On ACM that is about twice the training labels we allow. Its published 94.01 therefore comes from an easier protocol, which matches the largest gap here (−2.1).
   - HINormer uses HGB's standard split, the same as ours.
2. **Model selection and early stopping.**
   - We select on validation Macro-F1, with patience counted on it.
   - PSHGCN, H2SGNN and SeHGNN select on validation loss.
   - SeHGNN's published yaml sets `early_stopping: 30`, but the upstream argparse default is `--patience 50`. The README command does not set it.
3. **Train/eval mode (PSHGCN, H2SGNN).**
   - Upstream `main.py` calls `model.train()` once before the loop, and `utils.test()` calls `model.eval()` every epoch, so from epoch 1 on upstream trains with dropout and input dropout off.
   - Our loop calls `model.train()` every epoch, so the published `input_drop` (ACM PSHGCN 0.85, DBLP H2SGNN 0.8) is really applied.
   - This may explain part of the gap to the published numbers. I did not test it beyond the seed-0 diagnostic: my eval-mode patch made H2SGNN ACM seed 0 collapse, so that patch is not trustworthy as an upstream replica.
4. **Labels as input.**
   - SeHGNN runs with `--label-feats` (label propagation over meta-paths) in all three published commands, and we keep it.
   - The one-hot labels come from our training rows only, with `remove_diag`, so validation and test labels never enter.
   - H2S-NN currently uses no label inputs. The author allowed this on 2026-11-29, and card D is extending it.
5. **Multi-stage training.** SeHGNN's HGB code (`hgb/main.py`) has no multi-stage self-training; that exists only in its ogbn-mag code. None of the 9 cells uses it.
6. **Smaller differences.**
   - SeHGNN `--amp` is not replicated: we train in fp32.
   - Our seeds are 0–4; upstream uses 1–5.
   - Hetero²Net keeps its `--mask_lp` auxiliary loss (published flag).
   - PSHGCN and H2SGNN's papers label their ± as standard error, which may be a mislabel (register note).

## Levers outside this card
- **IMDB:** SeHGNN's label features look like the main source of its edge, since our IMDB SeHGNN even exceeds its paper number. Card D (labels as input for H2S-NN) is the direct counter-lever.
- **PSHGCN ACM:** the cell mean depends on whether a collapsed seed counts. The protocol keeps it, so the 5-seed number is 78.36.
- **Table 1 decision (author):** use these re-run numbers instead of the copied paper numbers for the 9 cells? Under our protocol H2S-NN would then lead all of ACM, and trail on DBLP (H2SGNN, SeHGNN) and IMDB (SeHGNN).
