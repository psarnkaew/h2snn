# Baseline fixes, 2026-12-03 (branch `baseline-fixes`)

**Written for:** the author, the model session (spec owner, reviewer) and the ops record.
**Status:** in progress, ops session, 2026-12-03.
- Author: "fix all of them; do not make the code messy; use GitHub properly to merge them into one corrected folder."
- Decisions on IEEE-CIS-G (AI4) and HetSheaf PDNS were agreed with the model session under the author's delegation. The spec wording waits for the author's confirmation in the model session.

## Git
- One integration branch, `baseline-fixes`, off `v3b` `fe25277`. One commit per fix; no unrelated change.
  - Card SI: `5a92abc` (cherry-pick of `card-sheafidx` `a7db716`).
  - AI4: `a20d790`.
  - Tests as unittest: `ef5b7f0`.
- Merge path:
  1. one full suite on the lab;
  2. model-session review;
  3. `v3b` fast-forwards;
  4. new runs use the new `v3b`.
- `card-gpusample` (card GS) is not merged (failed on speed); `card-sheafidx` is superseded by this branch.

## Fixes

| # | Problem | Cause (evidence) | Fix | Cells | Code |
|---|---|---|---|---|---|
| 1 | NSD: no trial fits 24 h on the large H2GB NC graphs | Vendor `lib/laplace.py:312` `compute_left_right_map_index` loops over every edge in Python with `.item()`. It runs on every Laplacian rebuild (each batch) and in the edge-weight learners. Probe 9662103 (H-Pokec, about 1.1–1.4 × 10⁵ edges per batch): **5–6.4 s per call**, rebind about 18.8 s per batch against 0.01–0.06 s forward/backward. | Vectorised replacement, **identical output** (6/6 `torch.equal` on real batches; unit test against the vendor logic). Installed from the adapter; `vendor/` unchanged. HetSheaf's copy is already vectorised by its authors. | NSD × ogbn-mag, oag-cs, oag-eng, PDNS, H-Pokec NC (paused) | SI |
| 2 | IEEE-CIS-G: HiNormer, H2SGNN, HetSheaf predict only the majority class | Card 17 gave H2GB's weighted CE `[1, 5]` only to the 5 published-config cells; tuned cells used plain CE. | **AI4:** every tuned method on IEEE-CIS-G uses the yaml's weighted CE `[1, 5]`. It is applied in the shared loops (`train_minibatch_node_classification` tuned path, `train_index_minibatch`) and in Hetero²Net's vendor loop through a scoped `F` proxy. Published cells are unchanged. Deviation, adopted after results; the old numbers stay in the record. | 9 tuned baselines re-tuned (ChebNetII, NSD, CSNN, SeHGNN, HiNormer, PSHGCN, Hetero²Net, H2SGNN, HetSheaf); H2S-NN's cell is scheduled by the model session | AI4 |
| 3 | H2G-former ogbn-mag (published): 2/5 seeds | Seeds 0, 2, 3 were killed at a **12 h** `h_rt` on 11-24 (9537254.4, 9537255.7/.11); seeds 1 and 4 took about 11 h. | Rerun at 24 h, same lines, code `f1fc158`: **job 9662389**. No code change. | 1 | none |
| 4 | HetSheaf PDNS: seed 3 "10 tries, not rerun" | Not a time limit. Training diverges: 287,325 non-finite restriction-map values at about epoch 28, then the vendor `assert isfinite`; deterministic on all 10 tries. | Report seeds 0, 1, 2, 4 with the footnote "seed 3 diverged: non-finite restriction maps at about epoch 28, deterministic over 10 attempts". No replacement seed. | 1 | none |
| 5 | MAGNN: 10 cells never run | The LP lines existed in `cells_tuning_b1.txt` but were never placed in a run list (lab fit). The H2GB NC memory probe never ran. | LP: `cells_tuning_magnn_lp_1203.txt` added to `t4_auto` (gpu_1, C21 code). NC: the existing 1-trial memory probe for the 6 non-deferred H2GB datasets, **job 9662393**. OOM gives N/A under the spec's OOM rule; otherwise the cell is tuned. AH2 applies. | 4 LP + 6 NC | none |

## Runs
- IEEE-CIS-G re-tune: out dir and checkout `a20d790`, list `cells_tuning_ieee_ai4_1203.txt`, managed by `t4_auto`.
  - The old plain-CE lines are skipped (`AI4_TOKENS`).
  - The NSD IEEE plain-CE task 9659596.1 was deleted.
- NSD large NC: reopened on the merged code once the rebind time is confirmed (probe 2, job 9662411).

## Results (2026-12-03 evening)
- **Full suite (lab job 19859, `085a369`): 1032 tests OK.** The first run (19850) had 2 failures and 41 errors, all from an incomplete copy of `vendor/` on my side (HGB sub-folders missing) and the lab's file-descriptor limit in subprocess tests; nothing in the code.
- **NSD (probe 9662654):** Laplacian rebind per batch 22 s → 0.01 s (first call 0.61 s) on H-Pokec; the cause was `pushd_sys_path` resolving every loaded module's path on Lustre once per batch (`085a369`), not the index loop alone. End-to-end NSD epoch time: not measured yet.
- **Epoch times of the other baselines on the large NC graphs** (W&B, old runs): 0.0–1.0 min/epoch for most; HINormer oag-cs 4.1 and oag-eng 1.8 (cause unknown; profile job 9668105 queued); GAT H-Pokec and H2SGNN H-Pokec/ogbn-mag at batch 32: 4.1–4.6 (256 steps per epoch, not a bug as far as measured; the profile checks the whole-split evaluation at batch 32).
- **MAGNN NC memory probe (9662393):** ogbn-mag, oag-cs, oag-eng: MemoryError of 4.9, 2.8 and 1.2 TiB; H-Pokec and IEEE-CIS-G: host process killed (-9); PDNS passed and is being tuned. N/A (OOM) entry is the model session's.
- **H2G-former ogbn-mag:** seeds 0, 2, 3 rerunning (9662389, 24 h).
- **IEEE-CIS-G re-tune (9667951):** queued; the group's slots are full (V4 15 tasks, ours 17).
- **Dashboard login-node note:** `dash_status.py` segfaults on the login node when OpenBLAS starts 64 threads (RLIMIT_NPROC 150); run it with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`. A failed run leaves the old `rs_t4.json`; check its timestamp before uploading.

## Merge (2026-12-03 night)
- Review accepted by the model session: `src/` of `1feb708` equals `085a369`; against `fe25277` only `src/baselines` changes (`_nsd_fast_index`, `hetero2net`, `nsd`, `minibatch`, `runtime/vendor_paths`).
- Conditions met:
  - (a) AI4 coverage probe, lab job 19882: ChebNetII 1408, NSD 3328, CSNN 4096, SeHGNN 3584, HINormer 5120, PSHGCN 1408, Hetero²Net 121, H2SGNN 1408, HetSheaf 1408 training loss calls, **all weighted (1, 5), none unweighted**. Hetero²Net's one-epoch probe then stopped with a BatchNorm batch-of-1 error at the smallest grid point (not the rule; to watch in its first IEEE trial).
  - (b) lab job 19884, 4 tests OK: the vectorised map index equals the real vendor function (duplicates included); `node_classification_criterion(False) is F.cross_entropy`.
- **v3b fast-forwarded `fe25277` → `1feb7087b0f77cc65012dde5d36edc5756125da5`** (author "ok" in the ops session; spec 1.36 AI4/AI5/AI6 written by the model session, 1cbd682). The freeze item is the model session's.
- NSD on the 5 large NC cells reopened: list `cells_tuning_nsd_large_1203.txt` (out dir `a20d790`, code `1feb708`), fresh sweeps, 40 trials, AH2 cut-off unchanged.
- IEEE-CIS-G re-tune (9667951) hold released; it runs on checkout `085a369` (same `src/`).
