# Card A: featureless-type inputs as index lookups (baselines); NSD/CSNN Euler map with d ≤ 3

Read `docs/winplan/README_rules.md` first. Branch `wp-a`, worktree `/mnt/data/peeradon/h2snn-wpa`.

This card is a **baseline code fix**. If merged, ops uses it to restart the stopped H-Pokec baseline cells on TSUBAME. It also includes card 25 (`docs/H2S-NN_card25_card.md`, spec 1.34 AH3): do card 25's fix and tests as written there, in this branch.

## A1. Index lookup instead of dense one-hot
**Problem.** `src/baselines/minibatch.py::batch_type_inputs` (card 22 B) does the following for every sampled node of a featureless type:
- it builds a dense one-hot row as wide as that type's node count;
- it builds it on CPU and copies it to the GPU every batch.

H-Pokec has 15 such types, up to 22,067 nodes each (about 77k columns). On TSUBAME:
- the homogeneous baselines took 4–9+ h per trial (job 9602950, now stopped);
- 5 heterogeneous H-Pokec U–U LP cells completed 0 of 40 trials in a 24 h leg.

**Fix.**
- Return the node ids, and let the first layer read its weight rows by id: `W[:, ids].T + b`, or an `nn.Embedding` that shares the same parameter tensor.
- Keep the parameter shapes, names and initialisation exactly as the Linear had them, so the seeded init and the checkpoints are unchanged.
- Callers to cover: `fit_homogeneous_on_hgt` (GCN, GAT, NSD, CSNN), the R-GCN and MAGNN adapters, `large_lp_training.py`, and any other user of `batch_type_inputs`. Search for all of them.
- Do not change `vendor/`.

**Equality.** Mathematically the result is the same as `Linear(one_hot)`. On Ampere GPUs, TF32 matmul can make the old path differ slightly.
- State whether TF32 is enabled in these paths.
- Results need not be bit-identical, but report the max abs difference.

## Tests (only these)
1. On a small featureless type, the lookup and the one-hot product give the same output and the same weight gradients (allclose, atol 1e-6, on CPU).
2. Card 25's tests: the NSD and CSNN Euler mapping, and one NSD BundleSheaf forward at d = 4.

Then run the full suite once.

## Measurement
- Report seconds per epoch before and after on one H-Pokec cell: GCN NC on `h-pokec`, at the min grid point or one fixed config, 2 epochs, on the lab GPU. Also report peak host RSS and GPU memory.
- Then check one trial's validation metric at a fixed seed, old against new: equal, or within float noise.

## Deliver
- Branch `wp-a` with A1 and card 25.
- The report.
