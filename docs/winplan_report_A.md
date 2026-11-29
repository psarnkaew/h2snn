# Win-plan card A report: featureless-type inputs as id lookups + card 25 (NSD/CSNN euler, d ≤ 3)

**Status 2026-11-29 evening: phase 2.** Timing is done: the old and new paths give the same val. The full suite on the final sha (job 19404) and the epoch profile (job 19405) are queued.

- **Branch:** `wp-a`, base `fe25277`. Code head **`03230a8`**: bb5eb89 + d932f14 (`accept_node_ids` takes a bare `ModuleList`) + 03230a8 (a bug fix, see Tests). vendor/ unchanged; spec, results and v3b untouched.

## Diff (8 files, +174 / −16)
- `src/baselines/minibatch.py`
  - `IndexLinear(nn.Linear)`: a 1-D long input (node ids) gives `embedding(ids, W.T) + b` = `W[:, ids].T + b`. Float input goes to `nn.Linear.forward` unchanged.
  - `accept_node_ids(model)`: swaps the class of each `nn.Linear` in the model's per-type input list (`fc_list`, `i2h`, `input_projection.projections`, or the model itself if it is a `ModuleList`) to `IndexLinear` in place. Parameters, names, shapes and seeded init are unchanged; the state_dict keys are the same. It raises if no such list exists.
  - `batch_type_inputs(..., ids=False)`: with `ids=True` a featureless type gives `store.n_id` and no dense one-hot block. The default is unchanged.
  - `fit_homogeneous_on_hgt` (H2GB NC: GCN, GAT, NSD, CSNN) uses both.
- `src/baselines/large_lp_training.py::homogeneous_embed` (large LP: GCN, GAT, NSD, CSNN) uses both.
- `src/baselines/adapters/rgcn.py`, `magnn.py` `build_large_lp` use both.
- Those are all the users of `batch_type_inputs` outside tests (checked by grep). The other adapters that build `torch.eye` featureless inputs (H2G-former, Hetero2Net H2GB, SeHGNN, HGB generic) do not use `batch_type_inputs`, so they are out of scope and unchanged.
- **Card 25**, in `src/baselines/adapters/nsd.py` and `csnn.py`:
  - `effective_orth(params)`: `euler` with `d > 3` becomes `householder`; every other value is unchanged. The d defaults are NSD 2 and CSNN 3, as in `_vendor_args`.
  - `_vendor_args` is the only place either adapter builds vendor args (grep: one `"orth"` key per adapter). It now uses `effective_orth`.
  - Every path reaches `_vendor_args`: NC on HGB and H2GB (`build_h2gb_model`), LP, large LP (`build_large_lp` → `build_h2gb_model`) and GC.
  - `fit_task` now wraps the old body (renamed `_fit_task`) and adds `record["orth_effective"]`. Final seeds call `fit_task` with the stored sweep params, so they get the same mapping.
  - `search_space()` is unchanged.
- Tests: `tests/test_baselines_index_inputs.py` (A test 1) and `tests/test_baselines_sheaf_euler_d.py` (card 25 tests).

## Equality / bit-identity
- **TF32** is off in these paths: `torch.backends.cuda.matmul.allow_tf32 = False` (torch 2.4.1 default). Nothing in `src/` or `scripts/` sets it. `cudnn.allow_tf32 = True` only affects convolutions.
- **The math is exact, not just close.** With FP32 matmul, `one_hot @ W.T` sums one product `1·w` plus exact zeros, so each output equals `W[:, id]` exactly. The same holds for the weight gradient (one nonzero term per entry; the ids within a type in a batch are unique, so there is no accumulation-order difference). The old one-hot path drew no RNG.
  - Test 1 checks forward and grads with allclose at atol 1e-6 on CPU.
  - h-pokec, seed 0, 2 epochs: every val/test metric and the subset monitor of both epochs are **equal to all printed digits**. Max abs difference 0 at the record's float precision.
- **Card 25 bit-identity:** only `(orth = euler, d ≥ 4)` changes. Those configurations always failed at the vendor's `assert 2 <= self.d <= 3` on the first forward (verified on fe25277: AssertionError). Every other configuration passes the same string to the vendor as before. The only other change is the added `orth_effective` record key.

## Tests
- Targeted (login node, CPU): `tests.test_baselines_index_inputs` + `tests.test_baselines_sheaf_euler_d`: **Ran 4 tests, OK**. The same NSD BundleSheaf euler d = 4 forward on fe25277 raises AssertionError.
- Full suite, first run (job 19382, bb5eb89, 2080 Ti):
  - 702 tests passed before I cancelled it.
  - 1 ERROR: `test_card22_h2gb_failures.FeaturelessTypesTests.test_2_ieee_shape_with_workers`. Its toy model is a bare `ModuleList`, which `accept_node_ids` refused.
  - Fixed in d932f14 (a model that is itself a `ModuleList` is taken as the layer list).
  - Partial log: `logs/suite-19382.partial.out`.
- Full suite on d932f14 (job 19395): Ran 1034, FAILED (errors=1), the same test.
  - Cause: a real bug in my change. The one-hot branch's old local `ids = store.n_id` shadowed the new `ids` flag, so on the second featureless type of a batch the flag was a tensor (RuntimeError).
  - With a one-element tensor it could silently have taken the id path. This only affected the default (`ids=False`) path with two or more featureless types; the `ids=True` callers never reassign the flag.
  - Fixed in 03230a8: the local is renamed `n_id`, and `ids` is now keyword-only. The test is unchanged.
- Full suite on 03230a8: **job 19404** (queued).

## Measurement: GCN NC h-pokec
Fixed config: lr 1e-3, wd 1e-4, hidden 64, 2 layers, dropout 0.5, B = 256. Seed 0, plan epochs patched to 2 (32 steps/epoch + B1a subset eval each epoch). Lab RTX 2080 Ti, job 19387, script `time_gcn_hpokec.py`.

| code | epoch 0 s (incl. data load) | epoch 1 s | total s (incl. final full val+test eval) | peak GPU MiB | peak RSS MiB | val macro-F1 | test macro-F1 (not for selection) |
|---|---|---|---|---|---|---|---|
| new bb5eb89 (ids) | 116.2 | **46.3** | 1663 | 269 | 8736 | 0.509948 | 0.509028 |
| old fe25277 (one-hot) | 123.8 | **54.9** | 1968 | 414 | 8731 | 0.509948 | 0.509028 |

- The speed-up is only 1.19× per epoch (54.9 → 46.3 s) and 1.54× in peak GPU memory. Host RSS is unchanged.
- The one-hot block was not the main cost on this cell. At about 46 s/epoch, 500 epochs is about 6.4 h, which matches TSUBAME's 4–9 h per trial.
- The final whole-split val+test evaluation takes about 1500 s of the new run's 1663 s. See "Profile" for the breakdown.

## Profile (job 19405, queued)
- Script: `profile_gcn_hpokec.py` on 03230a8. It times separately:
  - loader-only iteration (train pass 1 with worker start-up, train pass 2, the B1a subset pass, the first 20 full-val batches);
  - host prep (reduction + inputs);
  - GPU forward/backward.
- **Provisional reading from the timing runs** (not yet measured per part):
  - One epoch is 32 training batches plus 64 subset-eval batches. `eval_loader` uses the training B = 256, not `EVAL_BATCH_TARGETS` = 1024, and the subset is 16,384 targets.
  - That is 96 sampled batches in 46 s, about 0.48 s per batch.
  - The final whole-split eval runs at the same rate per batch (about 1500 s).
  - Peak GPU is only 269 MiB and the one-hot removal saved only 8.6 s/epoch.
  - So the time is most likely in H2GB's CPU HGT sampler: depth 4 × 15 featureless types, 6 workers on 4 CPUs here.
- **Fixes in scope?**
  - More loader workers on TSUBAME (`H2SNN_LOADER_WORKERS`, an existing env option) is an ops setting.
  - Eval at B = 1024 or a cheaper sampler would change the batches, so it is a protocol change: the model session or the author decides. It is not in this card's code scope.
  - To be confirmed by 19405.

## Pending (phase 2)
- **Job 19404**: full suite on 03230a8 (log `logs/suite-19404.out`). Expect Ran 1034, OK.
- **Job 19405**: epoch profile (log `logs/prof-19405.log`, PROFILE json line). Replace the provisional reading above with the measured split.

## Recommendation
Merge `wp-a` (code 03230a8) into v3b once 19404 is OK. Old and new give equal val on h-pokec. The change removes the dense one-hot inputs (1.19× per epoch, −35% GPU memory on GCN h-pokec) and the card 25 crash configurations. It does not by itself make the H-Pokec cells fast; see "Profile".
