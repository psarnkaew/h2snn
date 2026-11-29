# Card C: LP, seeds that end low (early stopping and the epoch cap)

Read `docs/winplan/README_rules.md` first. Branch `wp-c` (only if code is needed); analysis dir `…/winplan_2026-11-29/C/`.

## Facts (patience 40, cap 500)
- **ACM P–P.**
  - Seed 1 stopped at epoch 77 (best epoch 37, test 0.848). Val stayed flat at about 0.84 from epoch 37, while train loss fell from 0.54 to 0.40. PCG converged and τ was normal.
  - Seed 0 had the same plateau and then reached 0.954. Seeds 2–4 reached 0.955–0.958.
  - Best baseline: NSD 0.958.
- **DBLP A–P.**
  - Seed 0 had its best epoch at 497 of 500 (0.880). Seeds 1–4 stopped at epochs 191–370, with 0.827–0.866.
  - Best baseline: NSD 0.877.
- **IMDB M–A.**
  - Seed 1 ended in a slow, lower basin (val 0.676); the selected configuration has lr 1.8e-4 and d 16.
  - Best baseline: PSHGCN 0.789.

**Control configs:**
- ACM P–P and IMDB M–A: the lab final seeds.
- DBLP A–P: `inputs_t4/…dblp_ap…`.

Each cell's seed-s config differs only in `seed`. For seeds 5–9, copy the seed-0 config and change `seed`.

## Runs: seeds 0–9 at each cell's selected configuration
- **C0.** Control.
- **C1.** `early_stopping_patience` 80, and 120.
- **C2.** No early stop before epoch 150: a minimum-epochs option.
  - If the trainer has none, add `min_epochs` (default 0, bit-identical) to the LP trainer on `wp-c`.
  - Test: with `min_epochs = 0` the stop epoch is unchanged; with `min_epochs > 0` no stop happens before it.
- **C3.** Early stopping and checkpoint selection on a smoothed validation monitor:
  - the mean over the last 5 evaluations, as card 23's `checkpoint_smoothing` for NC;
  - if LP lacks it, add it the same way (default 1).
- **C4.** DBLP A–P only: `epochs` 1000 (with patience 40, and with the best of C1/C2).
- **C5.** IMDB M–A only:
  - lr ×3 and ×10;
  - a 20-epoch linear warmup followed by cosine decay. Use `optim.scheduler` if it already supports this; otherwise add it, default `none`, bit-identical.

**Order:** ACM and IMDB first (minutes per run). Then DBLP, which is larger: measure one run first and report its time.

## Report
For each cell × variant:
- val and test mean ± std over the 10 seeds;
- the number of seeds more than 0.02 below the median (val, and test);
- the median best epoch and stop epoch;
- GPU time.

Recommend one rule for all three cells, on validation:
- If no single rule wins for all three, say which rule wins where.
- Say what the rule would cost in epochs if applied to every tuned LP cell (it matters for card L1: the baselines would get the same rule).
