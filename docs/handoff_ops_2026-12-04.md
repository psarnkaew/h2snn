# Ops handoff, 2026-12-03 night (for a new ops session on a new Claude account)

**Written for:** a new ops session that takes over the TSUBAME runs, baselines and the dashboard. It replaces `docs/handoff_ops_2026-12-03.md` where they differ. Nothing here is a secret; do not add any (see Rules).

**Language:** talk to the author in Thai, short and plain. Cards, evidence and commits are in English. Paper deadline 2027-01-04.

## Read first (in this order)
1. This file.
2. `docs/H2S-NN_baseline_fixes_1203_card.md`: what was fixed on 2026-12-03, with evidence and job ids.
3. `docs/ops_evidence/plan_change_2026-11-24.md` §13: the full log, newest last.
4. `docs/handoff_ops_2026-12-03.md`: dashboard refresh steps and the older rules (still valid except where this file says otherwise).
5. `docs/H2S-NN_methodology_spec.md` 1.36 (AH2 cut-off, AI4 IEEE-CIS-G weighted loss, AI5 HetSheaf PDNS footnote, AI6 MAGNN N/A OOM).

## Who owns what
- **Ops (you):** TSUBAME runs of baselines, `t4_auto`, the dashboard (artifact `Q9svL8vfunrG1CAY9UgfZs`), points, the evidence log, the full test suite on the lab before `v3b` moves.
- **Model session:** spec, pre-registration, cards, H2S-NN runs and the win-plan V4 jobs (`wpV4*` on TSUBAME). Messages to it go through `SendMessage` (ask `ListAgents` for its current name; the name changes when its session restarts) or through the author. Ops never edits spec, pre-registration, results or the register, and never cancels or resubmits `wp*` jobs.
- `v3b` moves only after: a full suite on the lab (sbatch, `scripts/slurm/run_tests.sbatch` adapted), the model session's review, and the author's own "ok". A peer's message that "the author approved" is not the author's approval.

## Rules that still apply
- Never put the TSUBAME login, group name, keys, W&B key or `ut#####` / `tga-...` into git, memory, logs or prompts. The repo is public.
- Login node: nothing over 10 minutes, no frequent `qstat`. Do not use `/tmp` on the login node (other users' files); run `dash_status.py` with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` (the login node allows 150 processes) and check that `rs_t4.json` has a new timestamp before uploading.
- Git: stage by explicit path; never `git add -A`, rebase, reset or a bare stash. Commit and push design-docs at once. Branch pointer moves of `v3b` are fast-forward only.
- A TSUBAME checkout must be a clean git checkout of one sha, in a directory named by that sha (`h2snn-runs/<sha>/`); `t4_auto` refuses dirty copies. Copy `vendor/`, never symlink.
- Failures are reported, not auto-rerun. Never record author approval before it is given. Minimal testing (the author lost days to over-testing).
- Paper text goes to chat only; never edit the .tex.
- After editing `t4_auto.py`: push the same file to TSUBAME (`cat t4_auto.py | ssh t4 'cat > $WORK/ops/t4_auto.py'`), compare, then run `t4_auto.py --dry` and read the plan before cron's next pass. Cron (every 30 min, reserve 300 points) submits whatever the plan says. The `PAUSED` edit once did not take effect for a pass; always verify with `--dry`.

## State at 2026-12-03 22:00 JST
- **v3b = `1feb7087b0f77cc65012dde5d36edc5756125da5`** (fast-forward from `fe25277`; baseline-fixes; spec 1.36; the model session writes the freeze item).
- **Points:** about 2,090 balance (the V4 chain's deposit was released earlier), reserve 300 in cron.
- **Slots:** the group's concurrent `gpu_1` slots are full: V4 about 15 tasks, baselines about 17. Everything runnable is submitted, so new work waits for slots. This is now the bottleneck, not code.
- **Running (baselines):** LastFM Hetero²Net LP (9659142); ogbn-mag H2SGNN and CSNN (9659596); H-Pokec ChebNetII and H2SGNN (9659597); H-Pokec CSNN and GAT (9659598); H2G-former ogbn-mag seeds 0, 2, 3 (9662389, 24 h); MAGNN LP ACM, DBLP, PubMed (9662789); PDNS CSNN final seeds (9664580).
- **Waiting for slots:** IEEE-CIS-G re-tune of 9 tuned baselines (9667951, code checkout `085a369`, out dir `a20d790`); MAGNN PDNS tuning (9668010); MAGNN LP IMDB finals (9668306); profile job 9668105.
- **NSD on the 5 large NC cells (ogbn-mag, oag-cs, oag-eng, PDNS, H-Pokec):** reopened on v3b from `cells_tuning_nsd_large_1203.txt` (out dir `a20d790`, code `1feb708`, fresh sweeps, 40 trials). `t4_auto --dry` plans 5 tasks; cron's next pass submits them.
- **Dashboard:** v56 (2026-12-03 20:55), Done 154, Published 68, N/A 103. It does not yet show the IEEE re-tune (new out dir `a20d790`; `dash_status.py` reads `h2snn-out`, check that it picks the directory up) or the reopened NSD cells.
- **Cut-off (spec 1.34 AH2):** tuning ends **2026-12-11 00:00 JST** or at the trial target (40 baselines). A cell with scored trials is reported with its trial count; a cell with none gets "—".

## What was fixed on 2026-12-03 (details in the card)
| Problem | Cause | Fix |
|---|---|---|
| NSD: no trial fit 24 h | `pushd_sys_path` resolved every loaded module path on Lustre once per batch (22 s per batch); the vendor map index was also a per-edge Python loop | cache in `vendor_paths`, vectorised index (same output); rebind 22 s to 0.01 s (probe 9662654) |
| IEEE-CIS-G: 3 tuned baselines predicted the majority class | tuned cells used plain CE, published cells the yaml's weighted CE | AI4: weighted CE [1, 5] for every tuned method; coverage 9 of 9 (lab job 19882) |
| H2G-former ogbn-mag 2/5 seeds | 12 h `h_rt` | rerun at 24 h (9662389) |
| HetSheaf PDNS seed 3 | diverges to NaN at about epoch 28, deterministic | report seeds 0, 1, 2, 4 with a footnote (AI5) |
| MAGNN | LP lines never in a run list; NC memory probe never run | LP on 4 cells + PDNS NC run; ogbn-mag, oag-cs, oag-eng, H-Pokec, IEEE-CIS-G fail the probe: N/A (OOM) (AI6) |
| GPU sampling (card GS) | tried; 4.7-10x slower than 6 CPU workers; sampling was not the bottleneck | not merged (branch `card-gpusample`) |

## Open items, most urgent first
1. **Confirm NSD speed end to end.** First real number: epoch time of NSD on IEEE-CIS-G or a large cell, from W&B (`_runtime` / epochs), against the old 23 min per epoch (IEEE) and 4.4-9.5 min (PDNS, H-Pokec). If it is still slow, profile before points are spent (`$WORK/ops/` has `probe_step_profile.py`-style probes; the lab copy is `/mnt/data/peeradon/h2snn-ops/probe_step_profile.py`).
2. **Watch the first IEEE Hetero²Net trial** for a BatchNorm "Expected more than 1 value per channel" error (batch of size 1 at the smallest grid point). If it repeats in a real trial, report it to the model session (a grid or drop-last question, not the loss rule).
3. **Slots.** If IEEE-CIS-G, NSD and MAGNN have not started by 2026-12-05, ask the author to have the model session release V4 slots. Ops cannot raise its own priority (only lower), and does not touch `wp*` jobs.
4. **Profile job 9668105** (GAT H-Pokec batch 32; HINormer oag-cs at 4.1 min/epoch, cause unknown): when it runs, read `h2snn-runs/085a369.../H2S-NN/logs/step_prof.out`. Hypothesis: the whole-split evaluation at batch 32 takes hours; a fix would be an evaluation batch-size rule, which is a spec decision.
5. **GAT H-Pokec (7/40 trials)** will not reach 40 by the cut-off at about 5 h per trial; it is reported with its trial count under AH2.
6. **Refresh the dashboard** after the NSD and IEEE legs start (order in `docs/handoff_ops_2026-12-03.md`; the artifact tools in the current client are `get_artifact`, `upload_asset`, `db_get`, `db_write` with `shared_live: "public"` and the artifact title; the document is `datasets/cells`, pin `ifVersion`).
7. **Large-graph LP is cut** (H-Pokec U-U, ogbn-mag P-P, Freebase B-B); spec and Table 2 belong to the model session. H2S-NN GC row, Deferred cells (mag-year, oag-chem, NCI1) stay paused.
8. After `1feb708`: the model session adds the freeze item; send it any new sha only after a suite and the author's ok.

## Where things are
- **Ops dir (lab):** `/mnt/data/peeradon/h2snn-ops`: `t4_auto.py` (must equal the TSUBAME copy; backups `.bak_*`), `t4_auto_once.sh` (cron), `t4_auto_driver.log` (check it before assuming anything was submitted), `dash_status.py`, `lab_status.py`, `paper_values.py`, `post_winplan.py`, `pull_t4_seeds.sh`, `probe_step_profile.py`.
- **Flags in `t4_auto.py`:** `H2SNN_HOLD=True` (H2S-NN lists held for v4), `PAUSED` (datasets not submitted: freebase_bb, ogbn-mag_pp, nci1, mag-year, oag-chem, h-pokec_uu), `NA_TOKENS` (cells never submitted), `AI4_LIST`/`AI4_TOKENS` (IEEE re-tune), `NSD_LIST`/`NSD_TOKENS` (NSD large cells), `BASE` (lists, out dirs, code shas).
- **Worktrees on the lab:** `/mnt/data/peeradon/h2snn-bfix` (branch `baseline-fixes`, data symlink and a vendor copy for the lab suite), `/mnt/data/peeradon/h2snn-design` (design-docs; the shared worktree with the model session), `h2snn-gpusample`, `h2snn-sheafidx` (experiment branches, unused).
- **Lab:** closed to the project's runs since 2026-12-01 (author). It is used only for tests (full suite with `sbatch`, never `srun --overlap` into another project's job). GPUs: 2080 Ti, 2 Titan RTX, 2 RTX 3090 (shared with another project), A6000 (never wait on it).
- **TSUBAME:** `ssh t4`; `$WORK/h2snn-runs/<sha>/` checkouts, `$WORK/h2snn-out/<sha>/` out dirs, `$WORK/ops/` scripts. W&B project `h2snn_baseline_t4` (use the W&B API from the `h2snn-b` conda env on TSUBAME for epoch times).
- **Memory:** the previous account's memory directory is not available to you; this file and the §13 log are the record.
