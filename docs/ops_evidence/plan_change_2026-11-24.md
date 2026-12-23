# Plan change 2026-11-24 (author decisions, ops evidence, spec request)

Ops session, 2026-11-24. The author decided these after an ops cost review. **For the model session:** sections 1 and 4 are what the spec (and ablation pre-registration) must state. Section 2 is the evidence.

## 1. Author decisions (2026-11-24)

1. **Hardware.** Every method, including H2S-NN, runs on one TSUBAME `gpu_1`: one H100 SXM5 94 GB with 96 GB host RAM. This replaces "a quarter of a `node_f` node's host memory" (192 GB) in range rule 1. A cell is N/A (OOM) only if it OOMs at the smallest grid point (rule 1 otherwise unchanged).
2. **OOM, two layers.**
   - (1) Estimate memory from the code for each baseline × dataset. If one tensor or dense materialisation alone exceeds 94 GB at the smallest grid point, the cell is reported OOM, and the calculation goes in the appendix.
   - (2) Every remaining doubtful cell gets a 1-epoch probe at the smallest grid point on `gpu_1`.
3. **Trials.**
   - Baselines: **40** trials on every dataset.
   - H2S-NN: **50** on the slow datasets (more than about 2 h per trial: oag-cs, oag-eng, oag-chem, ogbn-mag, PDNS, H-Pokec, H-Pokec U–U) and **100** elsewhere.
   - No multi-worker sweep card.
   - Tuning can be extended later: `--resume --n_trials N` continues the same W&B sweep, because `n_trials` is not in the sweep fingerprint (`src/utils/wandb_campaign.py:582-655`).
4. **Seeds.**
   - **3 seeds (0–2)** for every method and every cell, tuned or published configuration.
   - Seeds 3–4 may be added later (`--final_seeds 3 4`) if time is left.
   - Published-configuration seeds 3–4 that were already running or finished on 2026-11-24 are kept.
   - Ablation is unchanged in scope (ACM, DBLP, IMDB, Freebase; seeds 1–5, on the lab). Its "main-table runs of seeds 1–4 reused" becomes seeds 1–2 reused, and seeds 3–5 are run.
5. **Datasets.**
   - Kept, NC: ACM, DBLP, IMDB, Freebase, ogbn-mag, oag-cs, oag-eng, IEEE-CIS-G, H-Pokec, PDNS.
   - Kept, LP: ACM, DBLP, IMDB, LastFM, PubMed, H-Pokec U–U (the large LP task).
   - Kept, GC: MUTAG, PROTEINS, ENZYMES.
   - **Deferred** (kept in the paper plan, run only if time is left, cut otherwise): **mag-year, oag-chem, Freebase B–B, ogbn-mag P–P, NCI1.**
   - PubMed and LastFM are kept; their heterophily is "n/a (no labels)" (spec 1.8 convention).
6. **Points.** Re-estimate after 2–3 days of measured baseline tuning trials. ABCI is held in reserve and not used now.

## 2. Evidence

### 2.1 Points used and available (TSUBAME)
- Used since 2026-11-20, from `qacct -o <user> -d 40` (wall time × rate; `gpu_1` 0.16/h, `node_q` 0.20/h):
  - finished jobs: 193 points (`gpu_1` 173, `node_q` 20). By day: 11-20 3, 11-21 20, 11-22 48, 11-23 109, 11-24 13.
  - running jobs: about 30 more.
  - Total about 220–230.
- `t4-user-info group point` at 15:16: balance 1,826; deposit 1,217. The deposit is held at submit (`gpu_1` 3.84 per 24 h task) and the unused part is returned at the end.
- The large balance drops seen earlier (for example 1,580 → 955 on 11-22) were deposits, not use.

### 2.2 Measured time per trial (TSUBAME, H2S-NN tuning; prov start/end)

| Dataset | h/trial | Done |
|---|---|---|
| oag-cs | 12.2 | 2 |
| oag-chem | 12.1 | 2 |
| H-Pokec U–U | 11.8 | 2 |
| ogbn-mag | 8.2 | 3 |
| oag-eng | 8.1 | 3 |
| H-Pokec | 4.7 | 5 |
| PDNS | 3.4 | 7 |
| IEEE-CIS-G | 1.2 | 20 |
| mag-year | 1.0 | 24 |
| DBLP A–P | 0.8 | 30 |
| Freebase | 0.47 | 51 |
| Freebase B–B | ~24 | 1 |
| ogbn-mag P–P | — | 0 trials in 23.6 h |

- Trials of one sweep run one after another. At 100 trials, oag-cs or oag-chem take about 51 days of wall time. At 50 trials they take about 26 days; the others take ≤ 17 days.
- Baselines: no tuning trial had finished on TSUBAME. Published-configuration runs, h per seed:
  - oag-cs 4.4–6.0
  - oag-eng 3.6–5.0
  - oag-chem 4.2–5.7
  - PDNS 4.7
  - IEEE-CIS-G 1.9–4.4
  - **mag-year GCN/GAT/HAN: all 15 seeds killed at the 12 h `h_rt`** (job 9530249 tasks 9–23, `failed 44`, exit 137)
- `h2gb_published.py` keeps no mid-training checkpoint (`"train.ckpt_period": "logging"` is ignored, and 0 checkpoint files exist), so killed seeds restart from scratch.

### 2.3 Cost estimates (GPU-h; TSUBAME points at `gpu_1` 0.16/h)

| Plan | GPU-h | Points |
|---|---|---|
| Original (100 trials everywhere, 5 seeds, all datasets) | ~57,000 | 10,000–12,000 |
| Baselines 40 + H2S-NN 50/100, 3 seeds, before deferring mag-year / oag-chem | ~15,600 | ~2,500 |
| Adopted (oag-chem and mag-year also deferred) | lower; re-estimate after measured baseline trials | — |

Baseline per-trial times above are taken from published-configuration runs (full 500 epochs). Tuning trials stop early (patience 40), so the real figure is likely lower (±30–50 %).

### 2.4 Memory (H2S-NN on 96 GB host / 94 GB GPU)
- `qacct` maxrss of the H2S-NN tuning legs, about 24 h each:
  - `node_q` (192 GB host): Freebase NC 16.2 GB, H-Pokec 5.4 GB, H-Pokec U–U 8.2 GB, ogbn-mag P–P 4.1 GB
  - `gpu_1`: 4–14 GB, with no host-memory kill
  - maxvmem (53–147 GB) includes CUDA virtual mappings and is not a limit: PDNS reached 114 GB on `gpu_1` and was not killed.
- A lab dry run of H-Pokec NC was killed at a 30 GB cgroup limit, so maxrss may under-count page cache. The first `gpu_1` legs (submitted 2026-11-24) are the check.
- H2S-NN GPU OOM on the H100 at large configurations (trial-level points, not cell N/A):
  - H-Pokec NC: 2 trials (asked for 18.7 GB more at 77 GB in use)
  - H-Pokec U–U: 1 trial (asked for 33.4 GB more)
  - Other trials of these cells finished.
- Baselines: no GPU OOM on TSUBAME yet; their large-dataset tuning had not started. The 24 GB lab dry runs (`docs/dryrun_evidence/cells.csv` at `0b9873d`) show these cells at risk:
  - NSD: ACM, Freebase, ACM P–A, Freebase B–B, PubMed; OOM even at d = 4
  - H2G-former: most datasets
  - HINormer: ACM, DBLP, IMDB
  - GAT, CSNN, HAN, PSHGCN: Freebase B–B
  - H2G-former and Hetero²Net: Freebase NC (host kill at 24 GB)
  - Layer 1 of the OOM screen (decision 2) is being computed from the code.

### 2.5 Why these datasets (author, with ops numbers)

**OAG.** oag-cs, oag-eng and oag-chem share one source (Open Academic Graph), one schema (paper, author, field, affiliation), one task (journal venue of a paper) and one feature type. They differ in structure:

| | oag-eng | oag-cs | oag-chem |
|---|---|---|---|
| Papers / authors | 371k / 505k | 547k / 511k | 747k / 1.10M |
| Edges (no reverse) | 7.5M | 19.9M | 26.7M |
| Citations per paper | 5.7 | 21.5 | 19.3 |
| Labelled papers | 79 % | 42 % | ~100 % |
| ℋ² / MLH | 0.873 / 0.912 | 0.965 / 0.980 | 0.886 / 0.921 |

- oag-chem is the closest to oag-cs and the most expensive, so it was deferred first.

**H-Pokec and PDNS are kept.**
- With IEEE-CIS-G, they are the only large non-citation graphs (social, DNS security, fraud).
- Their ℋ² is high (0.949, 0.787) although MLH is moderate (0.385, 0.485). IEEE-CIS-G has the lowest MLH (0.135).
- Source: `h2snn-card19/docs/heterophily_evidence/table.md` (card 6 records).

**H-Pokec U–U over ogbn-mag P–P.**
- ogbn-mag P–P has higher ℋ²/MLH, but H2S-NN finished 0 trials in 23.6 h.
- With the 24 h job limit and no epoch checkpoint, a trial cannot finish.
- H-Pokec U–U takes 11.8 h per trial.

### 2.6 ABCI (reserve; facts from docs.abci.ai v3 and the FY2026 tariff page)
- `rt_HG`: 1 × H200 141 GB, 160 GB host, 16 logical cores; 3 points/h standard (1.5 with Development Acceleration Use). 1 point = 220 yen.
- Spot jobs can run up to 168 h; On-demand jobs up to 12 h.
- Scheduler: PBS Pro. Deduction works like TSUBAME: the maximum is held at start and the rest is refunded at the end.
- 1,000 points ≈ 333 GPU-h.
- A different GPU from the spec. Any cell run there must run wholly there, with the GPU capped at 94 GB.

## 3. Ops actions taken (2026-11-24)
- **TSUBAME `t4_auto.py`** (ops, outside git; backups `.bak_pause`, `.bak_magyear`, `.bak_plan1124`):
  - `PAUSED` = {freebase_bb, ogbn-mag_pp, nci1, mag-year, oag-chem}
  - every list runs on `gpu_1` (the `node_q` lists included)
  - trial targets 40 / 50 / 100, applied when a leg is submitted (the lists keep `--n_trials 100`; line identity ignores the trial count)
  - final seeds 0–2
- **Deleted, queued only** (deposits refunded; no running task deleted):
  - b2 node_q 9537282 (11:45); 9523129 tasks 3–4 and 9540881 task 8 (running H2S-NN ogbn-mag P–P / H-Pokec U–U / Freebase B–B legs, 11:45, first pause)
  - 9533068 tasks 1–14
  - 9531542, 9531543, 9537281, 9540094, 9541542
  - 9540095 task 4; 9540881 tasks 1–7 and 9
  - published seeds 3–4: 9533064 tasks 14, 15, 19, 20
  - The tuning legs are resubmitted by `t4_auto` at the new targets on `gpu_1`.
- **Kept running:** H2G-former published seeds 0–4 (9537254 / 9537255, including mag-year and oag-chem, which were already running), 9530256 tasks 27–28, and 9533064 task 12.
- **`hpokec_w2.sh`** now submits H-Pokec H2G-former seeds 1–2 only (list `cells_pub_h2gf_c20_w2_hpokec_s12.txt`).
- **Lab:**
  - Pending H2S-NN / b1 jobs were cancelled to free the cluster for other users: 18444, 18445, 18458, 18459, 18560, 18561, 18562, 18563 (pending tasks only).
  - `lab_final_watch.sh` was stopped. Running tasks continue.
  - Card 19 and other projects' jobs were untouched.
  - Lab resubmission at the new targets waits for the author.

## 4. Spec items for the model session
1. Range rule 1: host memory 96 GB (`gpu_1`) instead of a quarter of `node_f`.
2. OOM layer 1 (calculated, appendix) and layer 2 (1-epoch probe at the smallest grid point).
3. Tuning budget:
   - baselines 40 trials
   - H2S-NN 50 trials on the named slow datasets, 100 elsewhere
   - extension rule (`--resume`)
4. Seeds 0–2 for the main tables and published configurations, with mean ± sample std over 3 seeds. The Welch test on 3 vs 3 seeds is weak; state this.
   - Ablation pre-registration: seeds 1–5 unchanged; reuse of main-table seeds is now 1–2.
5. Dataset list with a "deferred" status: mag-year, oag-chem, Freebase B–B, ogbn-mag P–P, NCI1.
6. Timing runs (C5) stay on one GPU type (H100, TSUBAME).

## 5. OOM decisions (author, 2026-11-24, after OOM layer 1)
- **H2G-former × Freebase NC: N/A (OOM).** Source: layer 1, `docs/ops_evidence/oom_layer1_2026-11-24/oom_layer1.md`.
  - The adapter moves a dense identity feature matrix for each of the 8 node types to the GPU (34.46 GiB) and keeps a second copy (`pristine_x`).
  - At the first forward, 94.18 GiB is live, above the 93.58 GiB device.
  - No grid axis touches these tensors.
  - Not probed (author: report OOM). The tuning leg and its probe were deleted (9545679 task 2, 9545380), and `t4_auto` skips the line (`NA_TOKENS`).
- **MAGNN published configuration × Freebase NC and × LastFM LP: N/A (OOM, host memory).**
  - Job 9533063 on `node_q` (192 GB host) was killed after 113 s and 341 s, with `qacct` maxrss 178.7 and 182.3 GB (exit 137).
  - This is above the 96 GB host of the `gpu_1` rule. Not rerun.
- Remaining layer-2 probes (job 9545379, 1 epoch at the smallest grid point):
  - Hetero²Net × Freebase NC
  - PSHGCN × H-Pokec NC
  - PSHGCN × H-Pokec U–U
  - H2SGNN × H-Pokec U–U
  - Hetero²Net × H-Pokec U–U
- Layer-1 findings for the model session:
  - The PSHGCN H-Pokec override (K = 1, hidden ≤ 64, spec 1.23) is never applied (`pshgcn.py:181-188` returns before `:202`).
  - Time risk: HINormer builds H-Pokec sequences in a Python loop, and ChebNetII recomputes whole-graph bases per batch.

## 6. Loader speed, H-Pokec crash, seeds 3–4 (author, 2026-11-24 evening)
- Measurement (job 9550269, gpu_1, 16 cores): HGT sampling at batch 32 is 95 → 19 ms/batch (PDNS) and 73 → 15 ms/batch (oag-eng) from 0 to 6 workers. A real PDNS GCN published run spends about 24 s of its 28 s epoch sampling, with 0.9 GB peak GPU memory.
- Published GCN, HAN and R-GCN on H-Pokec NC: all 11 seed lines of job 9533064 crashed with `cannot sample n_sample <= 0 samples`. The yaml gives `user` 4 hops and the other types 3, so the sampler reads an undefined size at hop 4. Not rerun.
- Card 21 (`docs/H2S-NN_card21_card.md`, b72f070): loader workers 6 (author: 6, not more) + pad shorter hop lists. Held until it merges: 9545676 (43 tasks) and 9545677.19–27.
- Seeds: keep 3 (0–2) for every cell first. After card 21 merges and points are re-estimated on measured speed, run seeds 3–4 as a second wave if points allow (estimate +80–100 points, ~500–600 GPU-h).

## 7. Card 21 merged; jobs moved to the new code (author, 2026-11-25)

Author decision 2026-11-25: conditional approval of the v3b move. Pending baseline lines move to the new v3b. Void H-Pokec NC lines are stopped and requeued. No in-place checkout update.

- **Review:** diff `f1fc158..5bb3a81 -- H2S-NN/src` shows no problem. `2e3e160` adds docs only on top of `5bb3a81`.
- **Full suite:** lab job 18861 on `5bb3a81` ran 1009 tests: 5 failures and 2 errors. All 7 came from how ops ran the suite, not from card 21:
  - The sbatch did not set the pinned AVX2 kernel settings of `scripts/slurm/run_tests.sbatch`. This failed 4 bit-exact tests: golden, card 5 T4, and 2 mb0 compare.
  - `WANDB_MODE=disabled` failed 3 W&B tests.
  - Rerun of those targets with the `run_tests.sbatch` environment: job 18862, 11 tests OK.
  - No test compares batches against a 0-worker loader.
- **v3b:** fast-forwarded `f1fc158 → 2e3e160`.
- **TSUBAME checkout:** new directory `h2snn-runs/2e3e160…`, with `vendor` copied (diff clean), `data` symlinked and the MetaPath2Vec cache copied. Running jobs keep their checkouts.
- **HINormer cache:** an ops `qsub` wrapper adds `-v H2SNN_HINORMER_SEQ_CACHE=<out>/hinormer_seq_cache` to every job submitted by t4_auto. The setting is confirmed in the job `env_list`.
- **Tuning legs:** t4_auto BASE now runs all baseline lists (early, b1, b2 gpu_1, b2 node_q, H2G-former) on `2e3e160`. H2S-NN lists are unchanged.
  - Not-started legs 9545672, 9545674, 9545676, 9545677 and 9545679 were deleted.
  - Resubmitted on `2e3e160`: 9553074 (early, 4), 9553078 (b1, 20), 9553079 (b2 gpu_1, 43), 9553082 (b2 node_q, 27), 9553085 (H2G-former, 1).
- **Void H-Pokec NC published lines:** these ran with the unequal hop dict.
  - Affected: GCN, HAN and R-GCN (job 9533064) and H2G-former (9537254 and hpokec_w2). None had a finished seed or saved state.
  - Rerun of seeds 0–2 on `2e3e160`:
    - 9553168: `cells_pub_hpokec_c21`, 9 lines.
    - 9553170, then 9553172 held as the second leg: `cells_pub_h2gf_hpokec_c21`, 3 lines.
- **Measurement still to do:** host maxrss and s/epoch with 6 workers on the first H-Pokec NC and ogbn-mag NC jobs. Then re-estimate points, before seeds 3–4.

### Lab, 2026-11-25 (author: stop H2S-NN MUTAG and LastFM, run light baselines instead)

- **Stopped:** H2S-NN MUTAG GC (18458, 6 of 100 trials) and LastFM LP (18444, 9 of 100 trials).
  - Both ran at about 1 CPU core with the GPU at 0–22%.
  - MUTAG took 150–300 s/epoch; LastFM took 24–100 s/epoch.
  - Their tuning state is kept.
- **Submitted:** 26 not-started baseline b1 lab lines, run on v3b 2e3e160 with 40 trials, 28G memory, 72 h per leg, 2 legs.
  - Lists `cells_tuning_b1_light_{2080ti,a6000,3090,titan_rtx}.lab.txt`, jobs:
    - 18863/18864 (2080 Ti, 8 lines)
    - 18865/18866 (A6000, 4 lines)
    - 18867/18868 (3090, 4 lines)
    - 18872/18873 (TITAN RTX, 10 lines)
  - 12 cells with no trial yet moved from 3090 to 2080 Ti or A6000, chosen by their fit-check peak memory. Each cell still runs on one GPU type. Backup: `lab_gpu_types.tsv.bak_c21light`.
- **Not touched:** the Hetero²Net acm_pp and dblp_ap lab sweeps (18560_5, 18562_7). They are at 69 and 86 trials, past the 40-trial target; stopping them awaits the author.

## 8. Card 22 merged; failed H2GB cells reset (author, 2026-11-25)

The author approved the card 22 merge ("อนุมัติ merge card 22 ได้เลย") and, earlier, resetting the failed sweep states after the merge.

- **Card 22:** head `b0f13fb` (code `1b03c39`), report `docs/H2S-NN_card22_report.md` on v3b.
  - The source diff touches only `hetero2net.py` and `minibatch.py`, which the card allows.
- **Full suite:** lab job 18910 on `b0f13fb`, with the `run_tests.sbatch` environment and without `WANDB_MODE`: 1011 tests OK.
- **v3b:** fast-forwarded `2e3e160 → b0f13fb`.
- **Checkouts:** both are new directories for `b0f13fb`. Running jobs keep their checkouts.
  - TSUBAME: `vendor` copied (diff clean), `data` symlinked, `experiments/` (MetaPath2Vec cache) copied.
  - Lab: a worktree, with `vendor` copied.
- **t4_auto:** the baseline lists now run on `b0f13fb`; the qsub wrapper (HINormer cache) is unchanged.
  - Baseline tasks still queued on `2e3e160` (9553079, 9553082) stay there. Card 22 changes nothing for them:
    - The Hetero²Net path changed only for H2GB NC, and all those tasks were moved off that checkout.
    - `hgb_homogeneous_batch` now gives `None` only where a type has no `x`, which happens only on IEEE-CIS-G.
- **Reset:** these four cells had 0 successful and 40 failed trials each. Their `state/<cell>` and `experiments/baselines/<cell>` directories were renamed to `<cell>.void_card22_2e3e160`. Nothing was deleted.
  - Hetero²Net oag-cs NC and IEEE-CIS-G NC.
  - CSNN and NSD IEEE-CIS-G NC.
- **Held Hetero²Net H2GB NC tasks** (all through `_fit_h2gb`, which would fail the same way) were deleted from the old checkout:
  - 9553079.22 (oag-eng), 9553079.38 (pdns), 9553082.14 (freebase), 9553082.23 (h-pokec).
  - Hetero²Net h-pokec_uu LP (9553082.6) uses the unchanged large-LP path and stays.
- **Resubmitted on `b0f13fb`:** the 4 reset cells and the 4 held cells, list `cells_tuning_b2_c22_reset.txt` (8 lines, 40 trials), job 9564510, priority −100 like other tuning legs.
- **SeHGNN IEEE-CIS-G NC:** no reset. The num_hops 4 trials are host OOM with both 6 and 0 workers (card 22 job 18887).
- **Finding for the model session (not changed by ops):** CSNN oag-cs had 1 failed trial (attempt 1, `orth: euler`, `d: 4`).
  - The vendor `orthogonal.py:74` asserts `2 <= d <= 3` for `euler`, in both the CSNN and the NSD vendor copies.
  - The search spaces still pair `euler` with larger d: CSNN `d ∈ {2,3,4}` (`csnn.py:202-205`) and NSD `d ∈ {2,…,5}` (`nsd.py:253-256`).
  - Every such grid point fails as a trial on every dataset, so it uses up a slot in the trial budget.
  - The fix is a search-space decision, owned by the spec.

## 9. Five seeds everywhere (author, advisor, 2026-11-25)

The author set the main-table seeds back to 5 (seeds 0–4), at the advisor's request ("ตั้ง N_SEEDS = 5 แล้วเริ่มเลย", set N_SEEDS = 5 and start now). This replaces "seeds 0–2" of §1.
The spec (1.32 AF) and ablation pre-registration v3 are owned by the model session. v3 reuses main-table seeds 1–2 and runs seeds 3–5, which now overlap main-table seeds 3–4.

- **Points estimate** from measured per-seed wall time on gpu_1 (0.2 points/h; balance 1,781 before submission): about 40–70 points for seeds 3–4 of every cell.
  - Tuned baselines with budget 500/40: 0.01–0.3 h per seed.
  - Published configs: 2–6 h per seed on H2GB; 32 cells already had 5 published seeds.
  - H2S-NN: 0.5–1 h on Freebase, IEEE-CIS-G and DBLP; 3–8 h on OAG, PDNS and H-Pokec; 6–11 h on ogbn-mag.
- **t4_auto:** `N_SEEDS = 5` (backup `.bak_seeds5`). Finished sweeps get per-seed lines for seeds 3–4 on the cell's own out-dir lists, with no retuning. First submission:
  - 9565207 (early, 8 lines), 9565225 (b1, 40 lines), 9565226 (b2 gpu_1, 14 lines).
- **H-Pokec NC published** (the void rerun of §7): seeds 3–4 were added on the same `2e3e160` checkout as seeds 0–2.
  - 9565183: `cells_pub_hpokec_c21_s34`, GCN/HAN/R-GCN, 6 lines.
  - 9565184: `cells_pub_h2gf_hpokec_c21_s34`, H2G-former, 2 lines.
- **Dashboard:** `dash_status.py` and `lab_status.py` count 5 seeds (data v30). A lab cell with 3 of 5 seeds shows as Stopped until the author gives the go on the lab.
- **Not run yet:**
  - Lab seeds 3–4. These need a lab resubmission, which waits for the author's go.
  - H2G-former ogbn-mag published: only seeds 1 and 4 exist. Seeds 0, 2 and 3 were killed at the 12 h job limit (6 lines, job 9537255). This is reported and not rerun.
- **Lab, 2026-11-25 17:48** (author: "ส่ง lab ได้เลย รวม 12 cell ด้วย", send the lab jobs now, the 12 cells included; big models later): watcher `lab_seeds5_watch.sh` (ops).
  - **Tuning:** the 10 cancelled light lines resumed on `b0f13fb`, 40 trials. Jobs 18937/18938 (2080 Ti, 5 lines), 18939/18940 (3090, 1 line), 18941/18942 (TITAN RTX, 4 lines).
  - **Seeds 0–4:** submitted for every lab baseline cell whose 40-trial sweep finished: the 12 cells, plus HAN DBLP, H2G-former PubMed, and Hetero²Net ACM and DBLP.
    - Jobs 18943–18959, on the same GPU type as each cell's tuning, from the checkout that ran its tuning: `2e3e160`, or `0b9873d` for Hetero²Net.
    - Hetero²Net ACM and DBLP ran 100 and 82+ trials before the 40-trial target was set. Their best configuration is selected over all recorded trials.
  - **Later cells:** the remaining sweeps (the 10 above, and HAN LastFM at 34/40) get seeds 0–4 from the watcher when they finish.
  - **Lab cells that already had final seeds:** all have 5 seeds (0–4).
  - **Later (author):** H2S-NN on the lab (LastFM and PubMed LP; MUTAG, ENZYMES and PROTEINS GC), CSNN LastFM, and H2G-former ogbn-mag published seeds 0, 2 and 3.

## 10. Card 23 merged; H2S-NN HGB NC re-tune on the lab (author, 2026-11-26)

Author decision 2026-11-26: conditional approval of the v3b move. If the full suite passes, fast-forward v3b without asking again; then re-tune ACM NC, then DBLP and IMDB NC, with the card 23 regularisation pack.

- **Review:** the `b0f13fb..528aa9b` source diff matches the card.
  - Every pack option is guarded and skipped when off (input dropout, EMA, K-draw averaged evaluation, smoothed checkpoint selection).
  - Off, the code path is that of `b0f13fb`.
  - No source problem found.
- **Full suite:** lab job 19008 on `528aa9b`, with the `run_tests.sbatch` environment and without `WANDB_MODE`: 1029 tests OK.
- **v3b:** fast-forwarded `b0f13fb → 528aa9b`. New lab worktree `h2snn-runs/528aa9b…`, with vendor copied and data linked.
- **Re-tune** (ops `lab_c23_watch.sh`): `<ds>_h2snn_c23.yaml`, `--exp_name <ds>_h2snn_c23`, 100 trials, 72 h × 2 legs, on the GPU type of each original lab cell. When a sweep finishes, the best configuration runs on seeds 0–2 (card text).
  - ACM: 3090, job 19009/19010, W&B sweep `8x9xtrkg`.
  - DBLP: TITAN RTX, job 19011/19012, sweep `ax0y6bj3`.
  - IMDB: 3090, job 19013/19014, sweep `a8pvz3p4`.
  - ACM was submitted first. DBLP and IMDB run in parallel, since the card fixed that they run whatever ACM shows.
- H2S-NN sweeps running on older SHAs are unaffected (their fingerprints are unchanged).

## 11. Card 23 seeds 3–4 on TSUBAME (author, 2026-11-27)

Card 23 asked for the best configuration on seeds 0–2. That ran on the lab and did not match the main table's 5 seeds (§9). The author asked for seeds 3–4 of every card 23 cell, on TSUBAME H100 ("สั่งเลย รัน seed 3–4 ทั้งหมด แบบบน TSUBAME", go, run seeds 3–4 for all of them, on TSUBAME).

- **Deviation from rule 1 (one cell = one GPU type), chosen by the author** when asked: seeds 0–2 ran on the lab (ACM and IMDB on RTX 3090, DBLP on TITAN RTX), seeds 3–4 run on H100.
- **Code:** a new TSUBAME checkout of v3b 528aa9b, the same code as the lab seeds. Only `best_tuned_run0.json` was copied from the lab out dir; the md5 sums match. No retuning.
- **ACM and IMDB:** job 9585871, 4 tasks, one seed per task, gpu_1, 24 h.
- **DBLP:** its sweep had 91/100 trials. `c23_dblp_s34_t4.sh` waits for the lab seeds 0–2 to start, then submits seeds 3–4 the same way.
- **Seeds 0–2 results** (test ×100, mean ± std, for reference only):
  - ACM: Macro-F1 93.32 ± 0.51. The old configuration on the same seeds scored 89.07 ± 0.69.
  - IMDB: Macro-F1 65.59 ± 0.51, against 63.59 ± 0.67.

## 12. Lab seed jobs moved to TSUBAME (author, 2026-11-27)

The author asked to move lab work to TSUBAME step by step ("ทยอยเอางานลง TSUBAME", move the work onto TSUBAME bit by bit). The first step: seven seed jobs for LP cells tuned on the lab's RTX 2080 Ti had waited more than a day in that queue.

- **Cancelled on the lab** (pending, never started): 18943, 18944, 18945, 18963, 18967, 19022, 19024.
- **Cells:** GCN, H2SGNN, R-GCN, CSNN and Hetero²Net on IMDB M–A LP; H2SGNN on LastFM LP; PSHGCN on DBLP A–P LP.
- **Submitted on TSUBAME H100**, one seed per task (seeds 0–4), with no retuning. Each cell's `best_tuned_run0.json` was copied from the lab. Out dir: `h2snn-out/lab_moved`.
  - Job 9587883: checkout 2e3e160 (GCN, H2SGNN).
  - Job 9587886: checkout b0f13fb (the rest).
  - Each cell runs on the checkout its tuning ran on.
- **Mixed hardware, as in §11:** tuning ran on the 2080 Ti, the seeds run on H100.
- **Collecting results:** `pull_t4_seeds.sh` (ops) copies finished `final_seed<N>.json` files back into the lab cell directories and never overwrites existing files. Card 23 seeds 3–4 come back the same way.
- **Card 23 DBLP:** the sweep finished. Seeds 0–2 run on the lab (job 19026); seeds 3–4 run on TSUBAME (job 9586898).
- **Card 23 results, 5 seeds** (test Macro-F1 ×100, mean ± std): ACM 93.30 ± 0.43 (old 88.78 ± 0.64); IMDB 65.78 ± 0.65 (old 64.04 ± 1.07).

## 13. Fixes and reruns (author, 2026-11-28)

**The §12 seed jobs failed and were resubmitted.**
- Jobs 9587883 and 9587886 failed on every task in under a minute. Cause: ops copied only `best_tuned_run0.json`, and `run_final_seeds` also reads `tuning_trials_run0.json`.
- Ops copied `tuning_trials_run0.json` and `tuning_summary.json` from the lab for all 7 cells and resubmitted the same lists: jobs 9602498 (2e3e160) and 9602499 (b0f13fb). The failed logs are kept in `lab_moved/logs/failed_20261127`.

**Card 23 is now the dashboard's main value** for H2S-NN on ACM, DBLP and IMDB NC (author). Five seeds, test Macro-F1 ×100: ACM 93.30 ± 0.43, DBLP 94.47 ± 0.27, IMDB 65.78 ± 0.65. The earlier v3b 0b9873d result stays in each row's note. The paper and the register are unchanged; the model session owns them.

**Seven H-Pokec cells rerun on TSUBAME** (author: "ส่งทั้ง 7 cell ขึ้น TSUBAME เลย", send all 7 cells to TSUBAME now).
- **Cells:** GAT, NSD and CSNN on H-Pokec NC; GCN, GAT, NSD and CSNN on H-Pokec U–U LP.
- **What failed:** all 40 tuning trials of each cell, on checkout 2e3e160, with `AttributeError: 'NodeStorage' object has no attribute 'x'` in `hgb_homogeneous_batch` (`src/baselines/minibatch.py`). H-Pokec has a node type without features.
- **The fix already existed:** card 22 B (featureless types), in b0f13fb. The baseline code in b0f13fb and 528aa9b is identical.
- **Rerun setup**
  - List: `cells_tuning_b2_hpokec_r1128.txt`, with the original lines and a fresh sweep state (`state_r1128`).
  - Checkout b0f13fb, gpu_1. First leg: job 9602950.
  - The failed cell directories moved to `experiments/baselines/_failed_2e3e160`; nothing was deleted.
- **t4_auto changes**
  - It tracks the new list: next legs, then 5 seeds.
  - It ignores these cells' old lines.
  - It does not count their pre-rerun final-seed tries.
- **Mixed code within H-Pokec:** these cells run on b0f13fb. The other H-Pokec baselines started on 2e3e160 and their later legs ran on b0f13fb. The only code difference that matters here is the featureless-type handling.

**Dashboard fixes in `dash_status.py`** (display only; no result changed)
- A Problem stays a Problem. Before, a failed cell whose chain had ended showed "Not started, waiting for the author's go".
- A line whose output directory holds the cell's seeds is preferred over a probe line. Before, PSHGCN H-Pokec and Hetero²Net Freebase showed Not started although their 5 seeds were done.
- Finished TSUBAME cells now fill the Result column from their seed table. 65 cells had shown it empty.

**H2SGNN Freebase NC:** all 40 trials failed on 2e3e160 with `CUBLAS_STATUS_EXECUTION_FAILED` in `loss.backward()`. The H2SGNN adapter is unchanged up to 528aa9b, so this is not a fixed bug. A lab diagnostic (job 19069, one dry-run trial at the min and max grid points, `CUDA_LAUNCH_BLOCKING=1`, no W&B) looks for the cause; it is not a result.

**H2SGNN Freebase NC: cause found** (author go for the TSUBAME diagnostic, 2026-11-28). These are diagnostic runs, not results. Files are in `h2snn-out/diag_h2sgnn_fb_1128`.
- **TSUBAME H100, job 9604709.** One dry-run trial with `CUDA_LAUNCH_BLOCKING=1` and autograd anomaly mode. The real error is `illegal memory access` in `SPMMSum::backward` of torch_sparse. Its forward op is `torch_sparse_matmul(A, x)` in `vendor/H2SGNN/model.py:116` (`GPR_GPR`). Peak GPU memory was 22.7 GiB, so this is not a memory problem. The earlier `CUBLAS_STATUS_EXECUTION_FAILED` was a follow-on error.
- **Lab CPU, jobs 19070 and 19085.** The 8 meta-path operators are 40,402 × 40,402 with 227 M nonzeros together. Their sum `A` has 185 M nonzeros. Every index is in range and every value is finite. The CPU backward works.
- **Lab RTX 3090, jobs 19086, 19089, 19096, 19097** (torch 2.4.1, torch_sparse 0.6.18):
  - `index_select` alone works up to 185 M × 7.
  - `A @ x` with backward works at the full size when `A`'s values need no gradient.
  - When they do need one (H2SGNN learns the meta-path weights β), it works at 10, 30 and 50 M nonzeros and fails at 70, 90, 100, 153 and 185 M.
  - The threshold fits 2³¹/32 ≈ 67.1 M, which suggests an int32 overflow in the value-gradient kernel. This is a reading of the numbers; the torch_sparse source was not checked.
- **Workaround tested on the lab (job 19097).** `A @ x` split into row blocks of at most 50 M nonzeros:
  - At 50 M it gives the same output and the same value gradients as the plain product, and x-gradients within 1.4e-6 (summation order).
  - At the full 185 M it runs in 4 blocks with 7.6 GiB peak memory and finite gradients.
  - This is a fix for a card (H2SGNN adapter, Freebase); ops made no code change.

**H2SGNN Freebase NC: card 24 fix and rerun** (author, 2026-11-28).
- **Code.** Branch `card24` at `fe25277` (on v3b 528aa9b). In `src/baselines/adapters/h2sgnn.py`, the NC forward binds the vendor's module-global `torch_sparse_matmul` to the row-blocked product of `src/baselines/runtime/blocked_spmm.py` (cap 50 M nonzeros per block) for the duration of the call. `vendor/` is unchanged. An operator with at most 50 M nonzeros takes the plain call, so every other H2SGNN NC cell gives bit-identical results. LP keeps its existing cap of 2²⁶−1. Report: `docs/H2S-NN_card24_report.md` on `card24`.
- **Tests.** New `tests/test_baselines_h2sgnn_nc_blocked.py` checks, on a 40-node matrix in at least 3 blocks, that the outputs are equal and the value gradients match. Full suite on lab job 19202: 1030 tests OK.
- **v3b not moved.** A fast-forward of v3b to `fe25277` keeps the same sha; that is the author's call.
- **Reset.** Old cell renamed in the `0b9873d` out dir, nothing deleted:
  - `state/h2sgnn_node_classification_freebase` → `.void_card24_2e3e160`;
  - `experiments/baselines/h2sgnn_node_classification_freebase` → `.void_card24_2e3e160`.
- **Rerun.**
  - New list `cells_tuning_b2_h2sgnn_fb_c24.txt`: the same tuning line, 40 trials.
  - `t4_auto.py`: a new BASE entry with code `C24 = fe25277` on gpu_1 (backup `t4_auto.py.bak_c24`).
  - The cell runs only from the new list. Provenance before the cut `2026-11-28T23:08:06+09:00` does not count; this follows the `RERUN_1128` precedent.
  - Dry run: only this line planned (1 task, 3.8 points; balance 2,304).
  - Submitted as TSUBAME job 9608455; checked to run from `h2snn-runs/fe25277`.
  - The driver then runs further legs and the 5 per-seed finals on the same code. Failures are reported, never rerun.

**v3b = `fe25277`** (author go, 2026-11-29).
- The author approved the fast-forward of v3b to `fe25277`. On checking, `origin/v3b` already pointed at `fe25277` (a fast-forward from `528aa9b`; same sha as `card24`), so ops pushed nothing.
- The suite on that sha (lab job 19202, 1030 OK) is the final-suite check. Running jobs keep their own per-SHA checkouts; nothing is moved or rerun.
- Lab `$OPS/t4_auto.py` re-synced from the TSUBAME copy (it lacked the card 24 entry; backup `t4_auto.py.bak_pre_c24sync`).
- Dashboard v45: Freebase H2SGNN NC Queued with a card 24 note; 7 H-Pokec rerun cells Running with a rerun note.

**H-Pokec rerun progress** (2026-11-29 00:00, about 9 h after the start of job 9602950).
- Completed trials: CSNN NC 2, GAT NC 1, NSD LP 1 (failed), the other four 0. That is 4–9+ h per trial, so 40 trials would take about 7–15+ days per cell.
- NSD LP trial 1 failed with `AssertionError: assert 2 <= self.d <= 3` in the orthogonal-map module: the search space pairs a map type that supports only d = 2–3 with a larger d. The sweep goes on to the next trial. This needs a search-space fix in a card; ops made no change.

**2026-11-29 morning.**
- **Lab: author cancelled the Hetero²Net LastFM LP tuning** ("not going to finish in time; free the GPU"). It was job 18937_5 (2080 Ti, 27 of 40 trials) plus its second leg 18938, which is the last task of `cells_tuning_b1_resume_2080ti.lab.txt`. The state is kept, nothing is deleted, and lab_seeds5_watch does not submit seeds for an unfinished sweep.
- **Freebase H2SGNN NC (card 24) is done**: 5 seeds, Macro-F1 0.4030 ± 0.1706. Dashboard v46.
- **Likely cause of the slow H-Pokec reruns (code, card 22 B):** `minibatch.batch_type_inputs` builds a dense one-hot row for every sampled node of a featureless type. Its width is that type's node count, and it is rebuilt on CPU and copied to the GPU every batch.
  - H-Pokec has 15 featureless interest types, up to 22,067 nodes each (about 77k columns in total).
  - A Linear layer on a one-hot row is the same as reading that layer's weight column, so an index lookup gives the same result at a fraction of the cost.
  - This needs a card for the model session; ops made no change.
- **H-Pokec rerun stopped** (author go, 2026-11-29): `qdel 9602950` (7 tasks); in `t4_auto.py` the BASE entry `cells_tuning_b2_hpokec_r1128.txt` is commented out (backup `t4_auto.py.bak_hpokec_stop`, lab copy synced); old lists still skip these cells; dry run: IDLE. The same dry run reports 5 more H-Pokec U–U LP cells (R-GCN, HAN, Hetero²Net, HetSheaf, H2SGNN) as `exceeds_24h (0/40 trials)`, consistent with the one-hot input cost (`large_lp_training` uses `batch_type_inputs`).
- **H2S-NN Freebase NC facts for the diagnostic card** (0b9873d, 100 trials): best val macro-F1 0.298 (median 0.233); the best trial's val loss is 4.21 and the median is 3.14, against ln 7 = 1.95 for a uniform guess over 7 classes, so predictions are confidently wrong. Best epoch median 69; the top 6 trials all have d = 16 (the lowest value in the range), and the best has lr 0.0098, close to the upper end of the range. The sweep tuned only classifier_dropout, d, lr, weight_decay, wisp_max_length and wisp_walks_per_anchor; the card 23 regularisation pack was not applied to Freebase.
- **H2S-NN tuning ceiling and LP seed spread** (author question, 2026-11-29; analysis only).
  - The best configuration is found by trial 25–75; val–test correlation is 0.93–1.00, so more trials would not help.
  - The best test score over all trials is below the best baseline on ACM NC, IMDB NC, IMDB M–A LP, Freebase NC and IEEE-CIS-G NC.
  - LP final seeds:
    - ACM P–P seed 1 was stopped at epoch 77 (best epoch 37, test 0.848) during a plateau that seed 0 also went through; the other seeds reached 0.955–0.958.
    - DBLP A–P seed 0 had its best epoch at 497 of 500; seeds 1–4 stopped at epochs 191–370 with test 0.827–0.866.
    - IMDB M–A seed 1 converged to a lower basin (test 0.666).
  - Card C drafted for the author.
- **H2S-NN first on TSUBAME** (author, 2026-11-29).
  - In `t4_auto.py`, `H2SNN_FIRST = True` submits only the `cells_h2snn*` lists. Every baseline list (tuning legs and final seeds) is held, not dropped; backup `t4_auto.py.bak_h2snn_first`.
  - The queued baseline job 9565207 (`cells_tuning_early` finals, waiting since 2026-11-25) is on `qhold`; release it with `qrls`.
  - Running baseline legs (9605878, 9611743, 9611744, 9613081; 15 tasks) finish their current leg and are not resubmitted.
  - H2S-NN legs 9605876/9605877 keep running.
  - Dry run: IDLE.
  - Dry run REPORT: `h2snn_node_classification_pdns` line status `exceeds_24h` (18/50 trials). This H2S-NN cell is not resubmitted by the auto rule; the author decides.
- **H2S-NN v3b legs cancelled** (author, 2026-11-29: "cancel the H2S-NN jobs for now").
  - `qdel 9605876` (3 tasks) and `9605877` (2 tasks): the v3b tuning of ogbn-mag, OAG-CS, OAG-Eng, H-Pokec NC and H-Pokec U–U LP.
  - `t4_auto.py` now has `H2SNN_HOLD = True`, which also holds the `cells_h2snn*` lists (backup `t4_auto.py.bak_h2snn_hold`). The sweep state is kept, so the lists can resume.
  - Dry run: IDLE. Only the running baseline legs remain; they finish their current leg.

**2026-12-01 21:10: holds released, every runnable cell submitted** (author: "fill every gpu_1; run what was held where the bug is fixed; say what is still broken").
- **The driver was down.** `t4_auto_driver.sh` was not running; it died with an earlier session, so nothing had been auto-submitted since. It is restarted with `nohup setsid` and logs to `$OPS/t4_auto_driver.log`. The reserve is now 300 points (was 0/60), to keep points for the win-plan v4 re-tune; backup `t4_auto_driver.sh.bak_1201`.
- **`t4_auto.py`** (backups `.bak_release1201`, `.bak_labmove1201`):
  - `H2SNN_FIRST = False` and `H2SNN_HOLD = False`.
  - `cells_tuning_b2_hpokec_r1128.txt` re-enabled on C21. Card A (`wp-a` 03230a8, one-hot → id lookup + card 25) is not merged: its suite never ran after the lab closed. Its report shows the same val and only 1.19× per epoch, because H-Pokec is CPU-sampler-bound.
  - New lists `cells_h2snn_lab_moved_1201.txt` and `cells_tuning_lab_moved_1201.txt`.
- **Released:** `qrls 9565207`.
- **Submitted:**
  - 9645675: b2 nodeq finals, 5 tasks.
  - 9645676 and 9645677: H2S-NN v3b H2GB legs, 3 + 2 tasks.
  - 9645678 and 9645679: b2 baseline legs, 6 + 3 tasks.
  - 9645681: 7 H-Pokec homogeneous reruns.
  - 9645697: H2S-NN LastFM LP, PubMed LP, MUTAG, ENZYMES and PROTEINS, moved from the lab with the lab state of LastFM (9/100) and MUTAG (6/100).
  - 9645698: Hetero²Net LastFM LP (27/40, lab state) and CSNN LastFM LP.
- **Still blocked (reported, not rerun):**
  - **`exceeds_24h`:** one trial does not fit a 24 h gpu_1 leg. Cells: H2S-NN PDNS (18/50); NSD ogbn-mag, OAG-CS and OAG-Eng; H-Pokec U–U LP for R-GCN, HAN, Hetero²Net, HetSheaf, H2SGNN and H2G-former. This needs a code change (per-epoch resume inside a trial, or a faster sampler).
  - **HetSheaf PDNS seed 3:** 10 tries killed with no end record.
  - **ogbn-mag H2G-former:** seeds killed at the time limit.
  - **IEEE-CIS-G HiNormer, H2SGNN and HetSheaf:** degenerate, majority class only.
  - **MAGNN:** preprocessing not wired (HGB NC/LP), and the H2GB probe has not run.
  - **Deferred (53 cells):** still paused by the author's decision of 11-24.
- **2026-12-01 21:30: H2S-NN cancelled again** (author: "cancel the H2S-NN work for a while and run baselines; keep BOT finals; keep 2 GPUs free for other experiments").
  - `qdel` of the ops H2S-NN legs: 9645676, 9645677 and 9645697 (lab-moved H2S-NN; the copied state stays on TSUBAME).
  - `qdel` of win-plan jobs: 9645516 (LPL round 3, was running) and 9645528 (BOT round 2, IMDB). The win-plan session must be told.
  - Kept: 9645529 (BOT round-1 finals) and 9645515 (PUB baselines).
  - `t4_auto.py`: `H2SNN_HOLD = True` (backup `.bak_hold1201b`).
  - The baseline jobs got `qalter -p -100`, so new jobs submitted at the default priority start before them. There is no hard GPU cap.
- **2026-12-02: t4_auto now runs from cron.** The looping driver had died again; its last pass was 2026-12-01 22:42. The author installed `*/30 * * * * t4_auto_once.sh` (one pass per run, flock, reserve 300; log `$OPS/t4_auto_driver.log`). Before that, a manual pass at 13:42 submitted 9652239 (PDNS CSNN NC finals) and 9652240 (LastFM CSNN LP finals). A test run at 13:50 returned IDLE.
- **2026-12-02 23:45**
  - **P cells keep the paper value** (author: "a cell marked P uses the paper's value; no tuning"). The new `$OPS/post_winplan.py` runs after the win-plan `dash_winplan.py` and restores the 9 card PUB rows to their Published-number value; the re-run value stays in the note for information. Dashboard v53.
  - **Points:** balance 152, deposit 1,526. The deposit holds the win-plan V4 job chain (9651430 with 29 tasks running; 9656983–9656994 at 17 × 12 h each, mostly hold-queued). With the 300 reserve, t4_auto now WAITs: the 7 H-Pokec legs need 26.9 points and the budget is −147.9.
  - **Workers on gpu_1:** a gpu_1 task gets 8 slots, so the activate hook gives about 6 loader workers (nproc − 2), the same as the old default.
- **2026-12-03 00:05: large-graph link prediction cut** (author: "cut link prediction on the large graphs for now").
  - `t4_auto.py`: `h-pokec_uu` added to `PAUSED` (backup `.bak_biglp`). No H-Pokec LP job was in the queue; the dry run plans no H-Pokec LP line.
  - Dashboard v54: every unfinished LP row of H-Pokec U–U, ogbn-mag P–P and Freebase B–B (including the H2S-NN rows) is N/A with the note "Omitted (author 2026-12-02)".
  - The reason: one LP epoch on H-Pokec U–U takes about 3 h (W&B history of the GCN run), so one trial exceeds the 24 h limit. ogbn-mag P–P and Freebase B–B were never run.
  - The spec and Table 2 change belongs to the model session. Handoff for a new ops session: `docs/handoff_ops_2026-12-03.md`.
- **2026-12-03 01:40: large-graph NC paused; GPU sampling tried (card GS)** (author: cancel the queued large-dataset NC jobs except the running one; implement GPU sampling).
  - Cancelled (all waiting, none started): 9652239 (PDNS CSNN final seeds 0–4), 9656747 (NSD IEEE-CIS-G, HiNormer oag-cs, CSNN and H2SGNN ogbn-mag), 9656748 (ChebNetII and H2SGNN H-Pokec), 9658868 (H-Pokec rerun leg, submitted by cron 00:30).
  - Not touched: 9652240 (LastFM CSNN LP seeds), 9659142 (Hetero²Net LastFM; 9645698 task 2 hit h_rt at 00:46 and cron resubmitted it), the V4 jobs.
  - `t4_auto.py`: ogbn-mag, oag-cs, oag-eng, ieee-cis-g, pdns, h-pokec added to `PAUSED` (lab = TSUBAME copy).
  - The balance rose from 152 to 683 at 00:30 (cause not checked; likely V4 deposits released).
  - Measured before the decision (W&B): H-Pokec U–U LP epochs ≈ 2.5–3.2 h (GCN 0.868 → 0.878 val AUROC over 6 epochs); NSD H-Pokec NC ≈ 10 min/epoch at d = 3, B = 1024 (119 epochs in 19 h, not stopped), and over 18 h without finishing epoch 0 at d = 5, B = 32.
  - Card GS: `docs/H2S-NN_cardGS_card.md`; branch `card-gpusample` `c4e4804`; probe job 9659662.
- **2026-12-03 ~04:00: card GS failed on speed; large NC released on the CPU sampler** (rule 3, agreed with the model session under the author's delegation).
  - Probe 9659662: the GPU sampler is 10.3× (H-Pokec), 4.7× (ogbn-mag) and 6.1× (PDNS) slower than the CPU sampler with 6 workers. CPU mean 0.03–0.1 s/batch, so sampling is not the bottleneck of these trials. Details: `docs/H2S-NN_cardGS_card.md`.
  - `t4_auto.py`: the six datasets were removed from `PAUSED`; NSD × {ogbn-mag, oag-cs, oag-eng, pdns, h-pokec} NC were added to `NA_TOKENS` (paused, not dropped; author decides). Backup `.bak_gs`.
  - The 02:00 cron pass had already resubmitted the cancelled lines: 9659595 (PDNS CSNN seeds 0–4), 9659596 (NSD IEEE-CIS-G, HiNormer oag-cs, CSNN and H2SGNN ogbn-mag), 9659597 (ChebNetII and H2SGNN H-Pokec), 9659598 (CSNN, GAT, NSD H-Pokec). So the pause was not in effect for that pass; cause not established. 9659598 task 3 (NSD H-Pokec) was deleted at 04:00.
- **2026-12-03 10:00–10:40: baseline fixes** (author: "fix all of them, one corrected branch"). Card: `docs/H2S-NN_baseline_fixes_1203_card.md`; branch `baseline-fixes`.
  - NSD slowness: vendor per-edge Python map index (5–6 s per call, about 18.8 s per batch rebind); vectorised fix (identical output). Probe 9662103, profile 9662411.
  - IEEE-CIS-G: AI4 class-weighted CE for every tuned method (model session agreed; spec wording waits for the author). 9 cells re-tuned from `cells_tuning_ieee_ai4_1203.txt` (out dir and code `a20d790`); 9659596.1 (NSD IEEE, plain CE) deleted.
  - H2G-former ogbn-mag: seeds 0, 2, 3 had been killed at a 12 h h_rt; rerun at 24 h, job 9662389.
  - HetSheaf PDNS: seed 3 diverges (NaN, deterministic); reported as 4 of 5 seeds.
  - MAGNN: LP list `cells_tuning_magnn_lp_1203.txt` added to `t4_auto`; NC memory probe job 9662393.
  - `t4_auto.py`: new BASE entries (MAGNN LP, IEEE AI4), `AI4_TOKENS` skip; backups `.bak_magnn`.
- **2026-12-03 evening:** `baseline-fixes` `085a369`: full suite lab job 19859 = 1032 OK; sent to the model session for review (the earlier model session was replaced). Dashboard v56 (20:55). MAGNN NC memory probe 9662393: ogbn-mag/oag-cs/oag-eng MemoryError 4.9/2.8/1.2 TiB, H-Pokec/IEEE-CIS-G host kill, PDNS passed (tuning from `cells_tuning_magnn_pdns_1203.txt`). NSD rebind on H-Pokec 22 s → 0.01 s per batch (probe 9662654). `dash_status.py` on the login node needs `OPENBLAS_NUM_THREADS=1` (RLIMIT_NPROC 150) and its timestamp must be checked. Waiting for slots: IEEE-CIS-G re-tune 9667951 (9 tasks), MAGNN PDNS 9668010, MAGNN LP IMDB finals 9668306, profile 9668105; running: 17 baseline tasks; V4 has 15.
- **2026-12-03 night: v3b = 1feb7087b0f77cc65012dde5d36edc5756125da5** (fast-forward from fe25277, author "ok"; model-session review accepted, spec 1.36). AI4 coverage 9 of 9 (lab job 19882), real-vendor NSD index test (lab job 19884). NSD on the 5 large NC cells reopened from `cells_tuning_nsd_large_1203.txt` (out dir a20d790, code 1feb708, `t4_auto.py` `NSD_LIST`; `.bak_nsd1204`); cron submits at the next pass. IEEE re-tune 9667951 released (hold from 21:10).
- **2026-12-03 22:20: new ops session takes over; status check.** Cron pass 22:00 submitted 9670507 (b2 nodeq finals, 5 tasks) and 9670509 (NSD large NC, 5 tasks, code `1feb708`). Queue (one `qstat`): 14 baseline tasks running; waiting: IEEE-CIS-G re-tune 9667951 (9), NSD large 9670509 (5), MAGNN PDNS 9668010, MAGNN LP IMDB finals 9668306 (5), profile 9668105, b2 finals 9670507 (5). No NSD or IEEE Hetero²Net trial has started on the fixed code, so the end-to-end NSD epoch time and the Hetero²Net BatchNorm check are still open. Dashboard data refreshed (`dash_status.py` on the `1feb708` checkout, `rs_t4.json` 22:19; lab_status with the `0b9873d` lab out dir; Done 154, Published 68, N/A 103, Deferred 28, Problem 12, Queued 11, Running 6, Stopped 6, Not started 4). The artifact `Q9svL8vfunrG1CAY9UgfZs` is not visible to this Claude account (`get_artifact` and `db_get` return not found), so the upload is pending; the json is kept at `$OPS/run_status_2026-12-03_2225.json`. Escalation deadline for IEEE-CIS-G, NSD and MAGNN slots: 2026-12-05.
- **2026-12-04 ~01:00: epoch time limit and OOT (author, in the ops session):** "if a GPU is free, run baselines at once; if a trial turns out to take over 1 h for one epoch, cut it and start a new trial; if every trial of a cell is cut, count the cell as OOT (out of time)."
  - **Free GPUs:** none. Everything runnable is already submitted (6 baseline groups wait: 9667951, 9668010, 9668105, 9668306, 9670507, 9670509); the group's `gpu_1` slots are full (30 running, V4 about 20). Baseline jobs are at `-p -100`, so V4's waiting tasks start first. cron (30 min) submits anything new. H2G-former ogbn-mag seeds 0, 2, 3 (9662389) finished with exit 0 (11.2, 12.2, 13.0 h).
  - **Code:** branch `epoch-limit` (origin), `29e0317` on v3b `1feb708`. `src/baselines/epoch_limit.py` (`EpochWatchdog`, 1 h): wraps the trial's per-epoch report in `campaign.fit_cell` (tuned trials and final seeds; not published runs). Cut when a report arrives and the report-to-report interval divided by the epochs between the reports exceeds 1 h, and by a thread when an epoch has not reported after `1 h × eval_period` (H2GB NC reports every 4th epoch, OAG every 2nd). The cut is a failed trial (K5, condition `epoch_time_limit`), counts toward the trial target, and the sweep starts the next trial. If no trial of a cell succeeded and every attempt was cut, the state gets `line_status = oot`; `t4_auto` reports a line status and does not rerun it. Unit tests: `tests/test_epoch_limit.py` (4 OK). Full suite: lab job 19893.
  - **Not decided by ops:** the spec line and the table print of OOT (sent to the model session); whether H2S-NN's own trials get the same cut (not implemented). v3b does not move until suite, model review and the author's own ok. Running jobs keep their old checkout; new legs use a new sha after the merge.
  - **2026-12-04 01:15: suite and review.** Lab job 19893 on `epoch-limit` `29e0317`: **1038 tests OK** (1926 s). Model-session review (read-only) accepted at `999ec89` (adds `all_attempts_cut` and tests: all cut = OOT, mixed cut + other failure = plain failure, the condition crosses the worker boundary; docstring notes that a cut final seed is a failed seed, that native calls are cut only when they return, and that `h_rt` is the hard fallback). `tests/test_epoch_limit.py` 6 OK on `999ec89` (targeted; `999ec89` changes no behaviour). Waiting for: the author's own ok before v3b moves, and the spec line / Tables 1-2 print of OOT (model session, after the author confirms there).
- **2026-12-04 08:10–08:30: v3b = 999ec89 (author "ok" in the ops session after the suite 1038 OK and the model review).** Fast-forward `1feb708` → `999ec89` (`git push origin epoch-limit:v3b`, ff-only). TSUBAME checkout `h2snn-runs/999ec89.../` (copy of the `1feb708` one, `git checkout`, clean apart from the `data` link; 6 epoch-limit tests OK there). `t4_auto.py` (lab = TSUBAME, `cmp` same, backup `.bak_epochlimit`): `C21`, `C24` and the IEEE AI4 / NSD large lists now name `EL` = `999ec89`, so every new leg runs on it. `qdel` of the two queued tuning legs that never started (9668010 MAGNN PDNS, 9670509 NSD large); `--dry` (balance 1990) plans MAGNN PDNS, NSD large and 5 IEEE final lines on `EL`; cron's 08:30 pass submits them. Jobs already queued or running keep their old checkout (continuation legs 9673953, 9673955, 9674071, 9674156; IEEE finals 9673806, 9674248, 9674371; b2 finals 9670507; profile 9668105; MAGNN LP IMDB finals 9668306).
  - **IEEE-CIS-G re-tune (9667951, checkout `085a369`, started 02:32):** the weighted-CE fix works: no cell is degenerate; ChebNetII 26/26, H2SGNN 40/40, PSHGCN 40/40, SeHGNN 40 attempts (9 killed -9 = host memory, 31 ok), HINormer 35/35, HetSheaf 35 (34 ok), CSNN 23 (21 ok), Hetero²Net 40 (34 ok), NSD 12 (10 ok). Tuning of 4 cells already done; finals submitted by cron (05:00, 07:00, 08:00).
  - **NSD speed, end to end (W&B, IEEE-CIS-G, batch 32):** about 0.4 min per epoch (24 s) against 23 min before the fix: roughly 57 times faster; 15 finished trials, median 0.5 h, p90 10 h. NSD on the 5 large NC cells has not started yet (queued, resubmitted on `EL`).
  - **Hetero²Net BatchNorm:** confirmed in real trials: 6 of 40 attempts failed with `ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, d])` at d = 16, 32 (twice), 64, 128, 256, so it is not only the smallest grid point (a batch of one at the end of an epoch). Sent to the model session (grid / drop-last question; not the loss rule). NSD and CSNN each have 2 `AssertionError` failures (not analysed).
  - Dashboard data 08:26 (`run_status_2026-12-04_0826.json` in the ops dir): Done 157, Published 68, N/A 103, Problem 12, Deferred 28, Queued 7, Not started 7, Running 4, Stopped 6. Upload still pending (artifact not visible to this account).
  - **Hetero²Net IEEE-CIS-G BatchNorm failures, the 6 attempts (W&B, AI4 re-tune, 2026-12-03 17:41–18:03, checkout `085a369`; model session AJ3: they stay failed trials, K5, no grid or drop_last change):** (batch size, hidden d, last logged epoch) = (256, 32, 23), (256, 256, 35), (256, 64, 3), (256, 32, 47), (32, 128, none), (32, 16, none). The error's tensor width equals d in each case (`[1, d]`). Only the two searched batch sizes 32 and 256 appear; the two batch-32 attempts failed before any epoch was logged, but the four batch-256 attempts failed at epochs 3 to 47, so a fixed `n_train mod batch_size = 1` at every epoch end does not explain them (it would fail at epoch 0): the batch of one arises later in those runs (cause not analysed). 34 of 40 attempts scored.
- **2026-12-04 17:00–17:40: status check; dashboard script fixes (no upload possible).** The author shared the dashboard artifact with this account (editor, another organisation): `get_artifact` and `db_get datasets/cells` (v56) work, but an editor from another organisation can upload only pictures and fonts, so `run_status.json` cannot be uploaded as an asset (HTTP 422) and `list_files` refuses the artifact. The data file is `$OPS/run_status_2026-12-04_1730.json`; the owner has to upload it (or give this account the owner role).
  - **Queue (one `qstat`, 17:05):** 6 baseline tasks run (9670507 b2 finals ×5, 9667951 task 7 = NSD IEEE tuning), 13 wait (9673953, 9673955, 9674071, 9674156, 9674465 MAGNN PDNS, 9674466 NSD large ×5, 9675414). No `wp*` V4 job is in the queue any more. Waiting jobs have been queued since 05:30–11:00: the cluster is saturated (cluster-wide about 2,100 `qw` and 3,650 `hqw`; `all.q` has 1,880 free slots, our `qstat -j` says "cannot run in queue" on the nodes it checked); our jobs are at `-p -100`. cron since 08:30: IDLE. Points 2,103.
  - **IEEE-CIS-G AI4 re-tune result (a20d790, 5 seeds):** ChebNetII 0.6003, CSNN 0.6139, SeHGNN 0.6118, PSHGCN 0.6144, Hetero²Net 0.6079, HiNormer 0.6044 (macro-F1, all valid); **H2SGNN 0.4754 ± 0.0000 and HetSheaf 0.4777 ± 0.0052 are still at the class prior (0.476)** after the weighted CE (micro-F1 0.906 and 0.901 = the majority fraction): not fixed by AI4. NSD IEEE: 38/40 trials, running.
  - **`dash_status.py` (TSUBAME copy is the master; the lab copy was an older version and is now replaced by it; backups `.bak_ai4`, `.lab_old_wrong`):** (1) the AI4 and NSD large lists (`SUPERSEDING`) win over the old lines of their cells; before, the dashboard showed the old plain-CE rows for the IEEE cells; (2) the hard-coded "degenerate" mark of HiNormer, HetSheaf, H2SGNN on IEEE is retired; (3) H2SGNN and HetSheaf stay Done with a note that the result is at the class prior. Counts after: Done 160, Published 68, N/A 103, Problem 9, Queued 12, Running 2, Deferred 28, Stopped 6, Not started 4. A first attempt copied the older lab version over the TSUBAME file for about 2 minutes (one refresh produced wrong counts, not uploaded); it was restored from the backup at once.
- **2026-12-04 ~18:00: dashboard moved to this account (author: "move the dashboard to this account").** The old artifact (owned by another organisation; this account was only an editor and could not upload data files) cannot be transferred, so a new one was created from the Data type: https://claude.ai/artifact/BcPUwfhosgZr7fVRfDmehU (owner = this account, private until the author shares it). The data file `run_status.json` (392 rows, sanitised, 2026-12-04 17:30 refresh) is attached to the dataset `datasets/cells`; the page is a status-count header, four filters (table, status, dataset, method) and the cell table. Refresh steps are unchanged except that the upload goes to the new artifact (asset upload, then `db_write` update of `datasets/cells` with `ifVersion`). Not yet seen in a browser (the page check needs the page open). The old link stays as it was, at v56 (2026-12-03 20:55), and is no longer updated.
- **2026-12-04 20:00–2026-12-05 12:35: queue analysis and dashboard refresh.**
  - **Quota:** `qquota` shows the project account at `njobs=3/100`, `slots=24/12288` (2026-12-04 20:33); no limit of 30 is visible. Our usage is far under the quota, so the quota is not what keeps the waiting legs back.
  - **Why the legs wait (qstat -j, 2026-12-04):** the resource request is identical for running and waiting jobs (`gg_mig=2`, `h_rt=86400`, `m_mem_free=12G` x 8 cores, same category). The only difference is priority: final seeds and IEEE finals -5, tuning legs -100 (t4_auto.py sets -100 on legs after submit, author rule 2026-11-23, finals first). Every job that started on 2026-12-04 (IEEE finals 12:17-12:46, b2 finals) was a -5 job; no -100 leg started between 05:30 and 20:30. `qhost -F gg_mig,m_mem_free` at 20:40: 133 of 240 hosts had gg_mig >= 2 free, 15 had m_mem_free >= 96 GB (the 8-core x 12 GB booking), none of those usable (several "temporarily not available" or full). At 12:35 on 2026-12-05: 121 hosts with gg_mig >= 2, 41 with m_mem_free >= 96 GB, 29 with both.
  - **State 2026-12-05 12:32:** nothing of ours runs. 9670507, the last IEEE final (9682726) and `wpV4lean` all ended exit 0. The 7 waiting legs (9673953, 9673955, 9674071, 9674156, 9674465, 9674466 NSD large x5, 9675414) are still `qw` with no -5 job ahead of them; the priority explanation is therefore not proven (to be seen if they start). Not changed: no `qalter`, no `t4_auto.py` edit, no resubmission (proposal to the author: `qalter -p -5` on one leg first).
  - **Dashboard refresh 2026-12-05 12:31** (`run_status_2026-12-05_1231.json` in the ops dir; `rs_t4.json` timestamp 12:31:39 checked; sanitisation grep 0): Published 68, Done 162, N/A 103, Problem 9, Queued 12, Deferred 28, Not started 4, Stopped 6, Running 0. Uploaded to the new artifact (`datasets/cells` v3).
- **2026-12-05 ~13:00: epoch limit 1 h -> 45 min (author, in the ops session: "I will lower it from 1 h to 45 min per epoch; cancel a trial that exceeds it; keep OOT and OOM as before").** Branch `epoch-limit` `b810d5c` (on `999ec89`): `EPOCH_TIME_LIMIT_S` 3600 -> 2700 and the comments that say 1 h; 7 lines in 3 files; nothing else changes (search space, OOT = all attempts cut, OOM = failed trial K5, published runs not cut). `tests.test_epoch_limit` 6 OK. Full suite on the lab: sbatch 20110 (running). Review request sent to the model session (spec 1.37 wording is theirs). **v3b has not moved**; it moves after suite OK, model review and the author's own ok. Jobs already submitted (the 7 waiting legs) and running jobs use the `999ec89` checkout, i.e. the 1 h limit; they would have to be resubmitted on the new checkout to get 45 min (not done, needs the author's go). `qquota`/queue: nothing running, 7 legs + `wpV4lean` waiting at 12:35; priority test (`qalter -p -5`) not done.
- **2026-12-06 13:55: correction, suite 20110 did not test b810d5c; dashboard refresh.** Lab job 20110 (submitted 2026-12-05 ~12:50 with the repo's `scripts/slurm/run_tests.sbatch` from `h2snn-bfix`) `cd`s to `/mnt/data/peeradon/h2snn/H2S-NN`, which is a different tree (branch `card8`, `2d822a4`): it ran 954 tests OK there. That says nothing about `epoch-limit` `b810d5c`. The message to the model session and the report to the author on 2026-12-05 said the suite was running on b810d5c; that was wrong. Rerun with the adapted script (`cd` and `--output` under `h2snn-bfix`): sbatch 20268 (2026-12-06 ~13:57), the log is `h2snn-bfix/H2S-NN/logs/slurm-20268.out`; the header line `git=` must show b810d5c. v3b has not moved.
  - **Queue (2026-12-06 13:54):** nothing of ours runs; the 7 tuning legs (9673953, 9673955, 9674071, 9674156, 9674465, 9674466, 9675414) are still `qw` since 2026-12-04 05:30-11:00 (about 51 h); cron IDLE, balance 2,172.85. Dashboard data `run_status_2026-12-06_1354.json` (rs_t4.json 13:54:41, sanitisation grep 0): identical counts to 2026-12-05 12:31 (Done 162, Queued 12, Problem 9, Running 0); uploaded (`datasets/cells` v5).
- **2026-12-06 15:01: suite OK on b810d5c; NSD large leg resubmitted at -5 (author, one job only).**
  - **Suite 20268 on `epoch-limit` `b810d5c`** (log header `git=b810d5c...`): **1040 tests OK** (1690 s, end 14:24). v3b has not moved: the model session reviewed the diff (no approval implied), the author's own ok for the move is still to come.
  - **Priority:** `qalter -p -5 9674466` was refused by Grid Engine ("must be operator to increase job priority"); a user can only lower priority. Evidence for the starvation: `wpV4lean` 9689990 (-5, submitted 2026-12-05 13:12) started 2026-12-06 01:23 while the -100 legs queued since 2026-12-04 05:30-11:00 did not start; 4 `wpV5` jobs (-5) were queued at 14:14; 40 hosts fit one job (gg_mig >= 2 and m_mem_free >= 96 GB).
  - **Author approval (in the ops session, 2026-12-06): `qdel` and resubmit job 9674466 only, at -5, after cron's :00/:30 pass; the other 6 legs and `t4_auto.py` stay unchanged until the result is seen** (the author will talk to the model session about sharing the -5 queue, e.g. 2-3 legs at a time).
  - **Done 15:00-15:01 (after cron's 15:00 pass, which was IDLE):** `qdel 9674466`; `submit_chain.sh --list cells_tuning_nsd_large_1203.leg.202612040830.txt --type gpu_1 --legs 1` from the `999ec89` checkout (ops qsub wrapper on PATH) -> **job 9700040**, 5 tasks, priority -5, same resources (`gg_mig=2`, `h_rt=86400`, `m_mem_free=12G`); recorded in `submitted.tsv`, so cron sees it as live (no duplicate). Waiting `qw` since 15:01:14. Balance 2,151.09. Points: `t4-user-info group point` last column.
- **2026-12-06 16:45: v3b = b810d5c (author "ok" in the ops session, after suite 20268 1040 OK on b810d5c and the model session's diff review).** Fast-forward `999ec89` -> `b810d5c` (`git push origin b810d5c:refs/heads/v3b`; `v3b` was `999ec89`, an ancestor). Epoch time limit is now 45 min (`EPOCH_TIME_LIMIT_S = 2700.0`); search space, OOT (all attempts cut), OOM (failed trial K5) and the published-run exemption unchanged.
  - **TSUBAME checkout** `h2snn-runs/b810d5c.../` (cp -a of the `999ec89` copy, `git fetch`, `git checkout --detach b810d5c`; only untracked path `H2S-NN/data`; `vendor/` is a real directory). **`t4_auto.py`:** `EL` = `b810d5c` (backups `.bak_b810d5c` on the lab, `.bak_999ec89` on TSUBAME), TSUBAME copy compared identical, `--dry` at 16:48 (balance 2,172.85, reserve 300): IDLE, nothing to submit. Every new leg and final from the next cron pass uses 45 min.
  - **Not changed:** the 6 waiting legs and the NSD large leg 9700040 (resubmitted at -5 on 2026-12-06 15:01) were submitted from the `999ec89` checkout, i.e. they run with the 1 h limit; resubmitting them on the new checkout needs the author's go (loses queue position). Priority of the other 6 legs unchanged (-100). Tuning states saved under the 1 h rule keep their `limit = 3600` failures and trials of 45-60 min epochs (the question to the author: keep them; proposed footnote).
- **2026-12-06 19:05: the -100 priority rule for baseline tuning legs is dropped (author, in the ops session).** `t4_auto.py` no longer runs `qalter -p -100` after submitting a baseline leg; legs keep `submit_chain.sh`'s default (-5, the same as finals and the V4 jobs). The H2S-NN lists (held) keep -50. Backups: `t4_auto.py.bak_prio100` on the lab and on TSUBAME; both copies identical (sha256 58c2bb55...), `--dry` with cron's environment: IDLE. Nothing in the queue was changed: the 6 waiting legs (9673953, 9673955, 9674071, 9674156, 9674465, 9675414) are still `qw` at -100 (they were submitted under the old rule); `qdel` and resubmission need the author's go.
  - **State counts (target 40) for those legs, read from the state files:** CSNN ogbn-mag 28 done; H2SGNN ogbn-mag 21; Hetero2Net LP lastfm 35; ChebNetII h-pokec 25; CSNN h-pokec 32 done (38 attempted, `state_r1128`); GAT h-pokec 8 (`state_r1128`); MAGNN NC pdns no state; MAGNN LP acm_pp 12, dblp_ap 1, pubmed 1. No cell is complete. NSD large (9700040) at 19:00: ogbn-mag 0; oag-cs 3 done / 6 failed; oag-eng 2 / 2; pdns 1 / 0; h-pokec 2 / 1 (failures: `AssertionError` with an empty message, not yet diagnosed; for the model session).
  - **Correction to the 2026-12-06 14:00 entry:** four of the waiting legs (9673953, 9673955, 9674071, 9674156) run from the `b0f13fb` checkout (no epoch limit, no `fe25277`), not `999ec89`; only 9674465, 9675414 and 9700040 use `999ec89`.
  - **Open before a resubmit on `b810d5c`:** `wandb_campaign.py` refuses to resume a state whose sweep fingerprint changed (`ValueError`); config.py and several baseline adapters differ between `b0f13fb` and `b810d5c`. Use a canary (CSNN h-pokec, Hetero2Net lastfm) first.
- **2026-12-06 19:06: the 6 waiting baseline legs resubmitted on `b810d5c` at -5 (author: "run them now, unless old version").** For each leg: `qdel` of the old job, then `submit_chain.sh --list <same leg list> --type gpu_1 --legs 1` from `h2snn-runs/b810d5c.../` (clean, HEAD verified, ops qsub wrapper on PATH); same list files, so `--state_dir` and every trial already done are kept (no 0/40 restart). First attempt (submit before `qdel`) was refused by the chain guard, nothing changed. Mapping old -> new: 9673953 -> 9701639 (CSNN, H2SGNN ogbn-mag); 9673955 -> 9701640 (Hetero2Net LP lastfm); 9674071 -> 9701641 (ChebNetII h-pokec); 9674156 -> 9701642 (CSNN, GAT h-pokec, `state_r1128`); 9674465 -> 9701643 (MAGNN NC pdns); 9675414 -> 9701644 (MAGNN LP acm_pp, dblp_ap, pubmed). All `qw`, priority -5 (verified with `qstat -j`), recorded in `submitted.tsv` (cron sees them as live). 10 tasks, about 38 points of deposit. NSD large 9700040 untouched (running, `999ec89`).
  - **Why no canary:** the config differences between `b0f13fb` and `b810d5c` are the card 23 regularisation keys (all default off, "bit-identical to b0f13fb") and the epoch limit; `wandb_campaign.py` still refuses a resume if the sweep fingerprint changed, so the first task of each leg must be watched: a `Refusing to resume` line in the first minutes of a task log means the fingerprint changed.
  - **Mixed code inside one study** (trials done on `b0f13fb`/`999ec89` before, `b810d5c` after; the 45 min rule applies only to the new trials): the footnote question to the author stays open.
- **2026-12-06 20:50: the 6 waiting legs now run (not submitted by ops).** At 19:05-19:06 the 6 old legs (9673953, 9673955, 9674071, 9674156, 9674465, 9675414, -100) were replaced by new jobs 9701639-9701644 for the same lists, priority -5, code checkout `b810d5c` (log header `head=b810d5c...`, so the 45 min limit applies); recorded in `submitted.tsv` at 19:05:56-19:06:16; ops did not submit them (cron was IDLE at 19:00 and 20:30; the 6 `qdel`s and submissions came from another session or the author; the actor is not recorded). Started 20:39-20:48: 9701639 ogbn-mag CSNN/H2SGNN (2 tasks), 9701640 LastFM Hetero2Net LP, 9701641 H-Pokec ChebNetII, 9701642 H-Pokec CSNN/GAT, 9701643 MAGNN PDNS, 9701644 MAGNN LP ACM/DBLP/PubMed (3). With 9700040 (NSD large x5, 999ec89, 1 h limit, running since 17:30): 15 tasks run, nothing waits. Balance 2,156.85.
  - **NSD large first results (20:00):** attempts oag-cs 4 (2 ok), oag-eng 4 (2 ok), H-Pokec 1, PDNS 1, ogbn-mag 0. 6 of 11 oag attempts failed in epochs 0-9 (under 2 min) with `AssertionError` at `assert torch.all(torch.isfinite(maps))` (`laplacian_builders.py:311`) and a training loss of 99-887 (finished trials end at 3.6-6.5); failed configs show no pattern in lr, orth, batch size or layers. K5 failed trials; no code change (the author's decision pending: wait about 12 h, then re-check; ask the model session for a read-only diagnosis).
- **2026-12-07 00:16: dashboard refresh** (`run_status_2026-12-07_0016.json`; `rs_t4.json` 00:15:53, sanitisation grep 0; uploaded, `datasets/cells` v6): Published 68, Done 163, N/A 103, Deferred 28, Problem 9, Queued 6, Running 5, Not started 4, Stopped 6. New since 2026-12-06 13:54: LastFM Hetero2Net LP Done (5/5 seeds, AUROC 0.9212); trials: ogbn-mag CSNN 33/40, H2SGNN 23/40, H-Pokec ChebNetII 26/40, NSD H-Pokec 4, NSD PDNS 15, NSD oag-cs 38, NSD oag-eng 29, NSD ogbn-mag 0 (no trial finished in 6.7 h), MAGNN ACM 13.
  - **Dashboard display bug (not fixed yet):** the three NSD rows ogbn-mag, oag-cs, oag-eng show `Problem` with the old `exceeds_24h` note although job 9700040 runs them (H-Pokec and PDNS NSD show `Queued`, also not `Running`); `dash_status.py` `run_state` does not take the live chain/provenance of the re-tune list for those cells. Counts of the status cards are therefore off by these rows.
- **2026-12-07 00:30: dashboard display fix and upload.** Cause of the stale `Problem` / `Queued` rows of the NSD large cells: (1) `paper_values.py` `EXCEEDS` still listed ogbn-mag, oag-cs and oag-eng NSD (written 2026-12-02, before the NSD speed fix) and forced them to `Problem` with the `exceeds_24h` note; removed those three entries (the H-Pokec U-U and PDNS H2S-NN entries stay). (2) `dash_status.py` `run_state` looked up provenance only by the base list's line text; the provenance of a leg is keyed by the leg list's own text, so a running re-tune showed `Queued`. Now, when the base line has no provenance, a running provenance record of any line of the same cell is used (only if its task is running in `qstat`). (3) the 2026-12-01 `RERUN_NOTE` of H-Pokec NSD replaced by a note about job 9700040. Backups `dash_status.py.bak_1207`, `paper_values.py.bak_1207` (lab); TSUBAME `dash_status.py` compared identical, backup `.bak_1207` there.
  - **Data `run_status_2026-12-07_0027.json`** (`rs_t4.json` 00:25:41; sanitisation grep 0; `datasets/cells` v7): Published 68, Done 163, N/A 103, Deferred 28, **Running 13**, Problem 6, Queued 1, Not started 4, Stopped 6. The 6 Problem rows: MAGNN ogbn-mag, oag-cs, oag-eng, IEEE-CIS-G, H-Pokec (old exit 1; spec 1.36 AI6 says N/A OOM, wording is the model session's) and H2S-NN PDNS. Still inexact: MAGNN PDNS shows `Queued` although task 1 of 9701643 runs (no running provenance record found for its line).
- **2026-12-07 00:47: HetSheaf PDNS row corrected (author: fix the dashboard row and the table value; H2S-NN left as is).** The row showed `Not started` with "List ready ... waiting for the author's go" although the cell had run: tuning 40 attempts (37 ok, 3 failed), final seeds 0, 1, 2, 4 written, seed 3 diverges to NaN (10 tries, not rerun; spec 1.36 AI5). Cause: the `READY` block of `dash_status.py` (lists not yet submitted) overwrote the row's status, progress and result. Fix in `dash_status.py` `run_state` (backup `.bak_1207b`; TSUBAME copy identical): a cell `hetsheaf|pdns` with 4 of 5 final seeds and no running task is `Done`, progress `4/5 seeds`, result = mean ± sample std of seeds 0, 1, 2, 4, note "4 of 5 seeds (0, 1, 2, 4): seed 3 diverges to NaN ...; spec 1.36 AI5". Value: macro-F1 0.9002 ± 0.0038, micro-F1 = acc 0.9122 ± 0.0022. Data `run_status_2026-12-07_0045.json` (sanitisation grep 0; `datasets/cells` v8): Done 164, Running 13, Problem 6, Queued 1, Stopped 6, Not started 3, Deferred 28, N/A 103, Published 68. The paper .tex is not edited (paper text goes to chat only); the table value is given to the author in the chat.
- **2026-12-07 14:14: dashboard refresh and check** (`run_status_2026-12-07_1412.json`, `rs_t4.json` 14:11:56, sanitisation grep 0; `datasets/cells` v9; the refresh script now lives in the session's new scratchpad): Published 68, Done 168, N/A 103, Deferred 28, Running 9, Problem 6, Queued 1, Stopped 6, Not started 3. New Done: ogbn-mag CSNN (5/5 seeds, macro-F1 0.2387 ± 0.0153), H-Pokec CSNN (0.7538 ± 0.0036), **NSD oag-cs** (40/40 trials, 5/5 seeds, macro-F1 0.0280 ± 0.0022) and **NSD oag-eng** (40/40, 5/5, 0.0665 ± 0.0153). Running: NSD ogbn-mag (0 trials), H-Pokec (8; 7 ok), PDNS (28; 27 ok); ogbn-mag H2SGNN 25, H-Pokec GAT 9, ChebNetII 29; MAGNN ACM 18, DBLP 2, PubMed 1, PDNS 21 (all ok). Cron IDLE at 14:00, balance 2,156.19.
  - **Risk, NSD ogbn-mag:** W&B run `iers9hsu` (the only trial of job 9700040 task 1) runs 20.6 h at epoch 419 (about 2.9 min per epoch, budget 500 epochs, patience 40); job 9700040 ends at 17:30 (24 h `h_rt`), about 67 more epochs, so the trial is probably killed at about epoch 485 before it finishes or early-stops; earlier ogbn-mag NSD runs: 2026-11-25 killed at epoch 131 after 23.6 h, 2026-11-27 crashed. A trial that needs more than 24 h cannot finish on `gpu_1` (no mid-trial resume). No action taken; options for the author in the chat.
- **2026-12-07 14:20: NSD on ogbn-mag is reported OOT (author: "give it OOT, it is fine").** Basis: W&B run `iers9hsu` (the one trial of job 9700040 task 1) ran 20.6 h at epoch 419 (2.9 min per epoch, budget 500 epochs, patience 40), so a trial needs about 24.6 h, more than a 24 h `gpu_1` job (earlier ogbn-mag NSD runs: killed at epoch 131 after 23.6 h on 2026-11-25, crashed 2026-11-27); no mid-trial resume. Note: this OOT comes from the 24 h job limit, not from the 1 h / 45 min epoch limit (`line_status = oot` of `wandb_campaign` is not set for it; the dashboard row is set by `paper_values.py`); the spec / Table 1 wording of this case is the model session's. Changes: (1) `t4_auto.py` `NA_TOKENS` += `nsd_node_classification_ogbn-mag` (no further legs; backup `.bak_oot1207`, TSUBAME copy identical, `--dry` IDLE); (2) `paper_values.py` marks the row `OOT`, 0/40 trials, with the note (backup `.bak_oot1207`); (3) the dashboard page (`files/index.html`) knows the status `OOT` (colour, tile, key, filter, order, symbol "O", explanation). The running trial of 9700040 task 1 was not stopped (the job ends at 17:30; if it finishes before, its score is not used).
  - Data `run_status_2026-12-07_1420.json` (`datasets/cells` v10; sanitisation grep 0): Published 68, Done 168, N/A 103, Deferred 28, Running 8, Problem 6, Stopped 6, Not started 3, Queued 1, **OOT 1**.
- **2026-12-07 14:25: NSD ogbn-mag trial cancelled (author: the OOT job can be cancelled).** `qdel 9700040 -t 1` (task 1 of the NSD large re-tune; task 1 = ogbn-mag, log `...line001.9700040.1.0.log`); the other tasks of 9700040 (H-Pokec and PDNS NSD; oag-cs and oag-eng had finished) were not touched. The W&B run `iers9hsu` was at epoch 419 after 20.6 h when it was stopped. `t4_auto.py` `NA_TOKENS` already holds the cell, so no leg is resubmitted.
- **2026-12-07 21:40: paper vs run check (author question: are the paper numbers real runs; any run not on the dashboard).** Dashboard data refreshed 21:25 and compared with the 14:20 version: no cell changed to Done since (only trial counts moved; Published 68, Done 168). Paper source (`h2snn_ijcai27_v3b.tex`, read only, last saved 2026-11-30) against the finished cells: 124 match, 19 differ (10 IEEE-CIS-G baselines still hold the old H2GB-style numbers, 3 HetSheaf NC rows hold other values than our rerun, 6 H2S-NN cells hold win-plan values), 17 finished cells are still `\res` (H-Pokec CSNN/H2SGNN/HetSheaf, PDNS CSNN/HetSheaf, IEEE-CIS-G NSD/HiNormer/H2SGNN/HetSheaf, oag-cs NSD/HiNormer, oag-eng NSD, ogbn-mag CSNN/H2G-former, LP IMDB MAGNN, LastFM CSNN/Hetero²Net). Author asked for the IEEE-CIS-G baselines and the 17 cells to be fixed in the paper and on the dashboard. Paper: proposed rows given in chat only (the .tex is not edited by ops). Dashboard: `paper_values.py` (ops, backup `.bak_paperflag1207`) now writes "In the paper" = "not in the paper yet (\res); our run: x" or "<paper value>; differs from our run (x), paper not updated" on every Done NC/LP cell (36 cells flagged); uploaded as `datasets/cells` v11 (sanitisation grep 0). Open flags in the proposed values: IEEE-CIS-G H2SGNN macro-F1 47.54 ± 0.00 (all seeds identical, majority-class prediction); LP IMDB MAGNN 81.50 ± 12.80; oag-cs HINormer 0.58 ± 0.78. Not asked, left as is: HetSheaf ACM/DBLP/IMDB and the six H2S-NN cells (which value goes in the main table is the author's/model session's decision); NSD ogbn-mag is OOT (paper cell still `\res`).
- **2026-12-08 14:00: dashboard refresh (author: "update dashboard"; `rs_t4.json` 13:58, `datasets/cells` v12, sanitisation grep 0).** Published 68, Done 170, N/A 103, Deferred 28, Running 7, Problem 6, Stopped 6, Not started 3, OOT 1. Newly Done: **PDNS NSD** (40/40 trials, macro-F1 91.15, job 9700040 PDNS tasks) and **PDNS MAGNN** (5/5 seeds, macro-F1 85.29). Running again: ogbn-mag H2SGNN 29/40, H-Pokec GAT 14/40, ChebNetII 33/40, NSD 10/40, LP MAGNN ACM 26/40, DBLP 2/40, PubMed 2/40. The paper source now holds the IEEE-CIS-G baselines and the 17 cells (author edited it; 228 paper numbers read, 36 flags of the 12-07 check down to 11). Remaining flags: PDNS NSD and PDNS MAGNN still `\res` (just finished), HetSheaf ACM/DBLP/IMDB NC, and six H2S-NN cells (win-plan values in the paper).
- **2026-12-09 13:55: dashboard refresh (author: "update dashboard"; `rs_t4.json` 13:53, `datasets/cells` v13, sanitisation grep 0).** Published 68, Done 170, N/A 103, Deferred 28, Running 6, Problem 6, Stopped 6, Not started 4, OOT 1. No cell newly Done. Progress: ogbn-mag H2SGNN 37/40, H-Pokec GAT 18/40, NSD 15/40, LP MAGNN ACM 32/40, DBLP 3/40, PubMed 3/40. **H-Pokec ChebNetII: tuning finished** (job 9729961 task 1, exit 0, 6.2 h on b810d5c; 40 trials, 3 failed; seed-0 test macro-F1 80.60); the dashboard shows it as "Not started" with no progress because no line is live and the seeds line (`.final.` list) does not exist yet; the cron pass after 13:35 plans it at -5. Display quirk only (it should read "Tuned"); dash_status.py not changed.
- **2026-12-10 21:20: dashboard refresh (author: "update dashboard"; `rs_t4.json` 21:15, `datasets/cells` v14, sanitisation grep 0).** Published 68, Done 171, N/A 103, Deferred 28, Running 6, Problem 6, Stopped 6, Not started 3, OOT 1. Newly Done: **H-Pokec ChebNetII** (5/5 seeds, macro-F1 80.57 ± 0.15). Still running with the tuning cut-off at 2026-12-11 00:00 JST (spec 1.34 AH2) under 3 h away: H-Pokec GAT 22/40, H-Pokec NSD 19/40, LP MAGNN ACM 37/40, DBLP 4/40, PubMed 4/40, ogbn-mag H2SGNN (progress not shown; was 37/40). At the cut-off a cell with scored trials is reported with its trial count; none → "—". No job was cancelled by ops; the cut-off gate in `t4_auto.py` is not built, so running jobs continue until the author decides.
- **2026-12-11 20:50: dashboard refresh (author: "update dashboard"; `rs_t4.json` 20:44, `datasets/cells` v15, sanitisation grep 0). The 2026-12-11 00:00 tuning cut-off has passed (spec 1.34 AH2) and `t4_auto.py` has no gate, so it kept submitting.** Published 68, Done 172, N/A 103, Deferred 28, Running 3, Queued 2, Problem 6, Stopped 6, Not started 3, OOT 1. Newly Done: **LP MAGNN ACM (P–P)** (5/5 seeds, ROC-AUC 74.16 ± 17.47: very large std, seeds disagree; to be checked before the paper). After the cut-off: legs 9767483 (finals, ogbn-mag H2SGNN seeds, submitted 19:30) and 9768257 (H-Pokec tuning leg, submitted 20:30) are waiting; running: 9742601 tasks 2–3 (LP MAGNN DBLP 5/40, PubMed) and 9762730 (H-Pokec NSD 23/40). H-Pokec GAT 29/40 is queued. Balance 1,657 points (cron reserve 300). Nothing was cancelled by ops; the author decides whether the remaining tuning legs stop.
- **2026-12-13 21:40: dashboard refresh (author: "update dashboard"; `rs_t4.json` 21:31, `datasets/cells` v16, sanitisation grep 0).** Published 68, Done 174, N/A 103, Deferred 28, Running 2, Problem 7, Stopped 6, Not started 3, OOT 1. Newly Done: **ogbn-mag H2SGNN** (5/5 seeds, macro-F1 16.85 ± 0.34) and **H-Pokec NSD** (40/40 trials, 5/5 seeds, macro-F1 74.25 ± 0.49). Running: H-Pokec GAT 32/40, LP MAGNN DBLP 6/40. New Problem: **LP MAGNN PubMed** (4/40 trials): job 9768829 task 2 (line 2) stopped with `TrialExceedsJobLimitError exceeds_24h` (one trial killed twice by the 24 h job limit, attempt 4 of the state file); not rerun (t4_auto reports, never reruns). Task 3 of 9742601 (the earlier PubMed leg) had also been killed by `h_rt`. Balance 1,716 points. Nothing cancelled by ops.
- **2026-12-14 02:45: dashboard refresh + OOT for cancelled jobs (author: "jobs that were cancelled become OOT"; `rs_t4.json` 02:2x, `datasets/cells` v17, page text v13, sanitisation grep 0).** New ops script `oot_cancelled.py` (in `h2snn-ops`, called by `refresh.sh` after `post_winplan.py`): a cell with status Stopped (tuning stopped by the author 2026-11-24/25) or a Problem with `exceeds_24h` becomes **OOT**, its scored trials stay in Progress, the note says why. Nine OOT cells now: NSD ogbn-mag (12-07), LP MAGNN PubMed (4/40; job 9768829 exceeds_24h), H2S-NN ogbn-mag 15/50, oag-cs 37/50, oag-eng 21/50, H-Pokec 33/50, PDNS 18/50 (exceeds_24h), LP LastFM 9/100, GC MUTAG 6/100. Not changed: MAGNN NC on the large graphs (Problem, exit 1 on 2026-12-03, memory probe, AI6 wording is the model session's), the three not-started lab H2S-NN cells. The dashboard text for OOT now says it also covers cancelled or killed jobs. Done 174 / OOT 9 / Problem 5 / Running 2. Paper source (saved 2026-12-14 02:09) compared with the dashboard: five finished NC cells (ogbn-mag H2SGNN 16.85 ± 0.34, H-Pokec ChebNetII 80.57 ± 0.15, H-Pokec NSD 74.25 ± 0.49, PDNS NSD 91.15 ± 0.24, PDNS MAGNN 85.29 ± 0.69) and LP MAGNN ACM (74.16 ± 17.47; per-seed ROC-AUC 100.0, 63.96, 61.01, 84.59, 61.25: a seed at exactly 100 needs a check for leakage before it goes into the paper) are still `\res`; proposed rows were given in chat (the .tex is not edited by ops). HetSheaf ACM/DBLP/IMDB NC and six H2S-NN cells still differ from the paper (author/model session decision).
- **2026-12-14 03:10: paper Tables 1-3 edited by ops (author's explicit one-time exception to the rule "ops never edits the paper source": "allowed to break the rule, edit only Tables 1, 2, 3").** In `h2snn_ijcai27_v3b.tex` (not committed; the file holds the author's other uncommitted edits): Table 1 ChebNetII Pokec 80.57±0.15; NSD mag OOT, Pokec 74.25±0.49, PDNS 91.15±0.24; MAGNN PDNS 85.29±0.69; H2SGNN mag 16.85±0.34; Ours mag/oag-cs/oag-eng/Pokec/PDNS OOT; caption gets "OOT: out of time, tuning could not finish within the time limit." Table 2 MAGNN ACM 74.16±17.47 (per-seed ROC-AUC 100.0 seed not yet checked), PubMed OOT; Ours LastFM OOT. Table 3 Ours MUTAG Macro/Micro OOT. The Micro-F1 appendix tables were not touched. `paper_values.py` on the new source: 234 numbers read; the remaining differences are HetSheaf ACM/DBLP/IMDB NC and six H2S-NN cells (win-plan values), left for the author / model session.
- **2026-12-16 12:45: dashboard refresh + audit of large-graph baselines and MAGNN LP (author: "update; baselines on large datasets look too low; MAGNN LP looks like label leakage; check the training").** `datasets/cells` v18, sanitisation grep 0. Counts: Published 68, Done 174, N/A 103, Deferred 28, OOT 9, Problem 6, Running 1, Not started 3. No cell newly Done. The only change: **H-Pokec GAT** was Running 33/40; job 9785809 was killed by `h_rt` on 2026-12-14 09:01 (exit 137), the dashboard lost its state (it lives in `state_r1128`, 29 scored of 39 attempted trials, best validation Macro-F1 72.6) and showed Not started, so the row is set by hand to Problem with that note (author's choice pending: continue / 5 seeds with the best config / OOT). MAGNN LP DBLP (A–P): Running 9/40 (job 9820014, started 11:01).
  - **Read-only audit, no job started, nothing changed in code or runs. Findings (all from the final/trial JSON on TSUBAME and the frozen checkout 1feb708):**
  - **(1) The published-configuration baselines reproduce H2GB.** H2GB (Lin et al., KDD 2025, Table 3) reports accuracy for ogbn-mag, mag-year, oag-*, H-Pokec and binary F1 of class 1 for IEEE-CIS-G and PDNS (configs: `metric_best`). Our published-config cells, micro-F1 = accuracy: oag-cs GCN 18.1 (H2GB 18.22), R-GCN 23.8 (23.10), HAN 14.4 (13.14), H2G-former 28.7 (28.47); oag-eng GCN 29.3 (29.09), R-GCN 37.4 (37.10), H2G-former 44.2 (46.63); oag-chem GCN 18.3 (18.57), H2G-former 30.4 (30.62); H-Pokec GCN 70.3 (70.63), HAN 52.9 (54.04), H2G-former 82.1 (82.45); ogbn-mag H2G-former 53.7 (55.67). So vendor code and the shared loop are not the cause for those cells. Table 1 shows Macro-F1, which is 2–5 times lower than accuracy on the 22-class OAG and the ogbn-mag tasks; this is why the numbers look too small next to H2GB. IEEE-CIS-G: H2GB's number is binary F1 of class 1 (GCN 28.79), ours is Macro-F1 (about 60).
  - **(2) Tuned cells whose training does not learn (not a metric effect).** IEEE-CIS-G H2SGNN: 38 of 40 trials (a20d790: 37 of 40) have best epoch 0–2 and validation accuracy 0.908–0.909 for every trial, Macro-F1 0.476 = all-negative prediction, with the class weights [1, 5] applied (`minibatch.tuned_nc_criterion`, lines 489 and 600); HetSheaf IEEE-CIS-G: 37 of 40 (33 of 38) the same. HetSheaf oag-cs: all 37 trials validation accuracy 0.5–5.5 % (chance for 22 classes is about 4.5 %), best Macro-F1 0.005; HetSheaf oag-eng 7 %, ogbn-mag 26 % (GCN 42.9 in H2GB). HiNormer oag-cs: 19 of 40 trials collapse (best epoch ≤ 2), best Macro-F1 0.013; oag-eng 12 of 40.
  - **(3) Final seeds that stop at epoch 41–43 with best epoch 0–1 although the selected trial trained to epoch 463–499** (patience 40 counted from epoch 0, Macro-F1 flat at the start): HiNormer oag-cs seeds 0, 2, 4 (test accuracy 2.5 % against 17.2 % for seeds 1, 3); HiNormer oag-eng seeds 1–4 (4–6 % against 30.9 %); HiNormer H-Pokec seed 0 (best epoch 47, 73.5 against 79 for the others). The H-Pokec HiNormer and oag HiNormer means in Table 1 are therefore averages over runs that never started to learn.
  - **(4) Published-config runs end with best epoch 430–499 of 500** (still improving at the cut, cosine schedule in the H2GB yaml); tuned runs use AdamW, no schedule, patience 40. Not a bug, but the tuned and the published budgets are not comparable on the large graphs.
  - **(5) MAGNN LP, ACM P–P: split audit clean, behaviour not explained.** `audit_lp_split.py` (bundle only, CPU): train/val/test positives have no overlap, no held-out pair is in the message graph in either orientation (0 of 478 val, 0 of 531 test), train positives are all in it (4301 of 4301), `assert_no_held_out` guards every instance hop (magnn.py:149). Yet seed 0 of the final run has validation and test AUROC 1.000, AUPR 1.000, MRR 1.000 on val, test random and test 2-hop negatives, while seeds 1–4 of the same configuration give 0.60–0.86; in the tuning, 7 of 40 trials reach validation AUROC above 0.99 (all DistMult, hidden 128, 8 heads, dropout 0.59–0.87), the median is 0.70. IMDB M–A: 1 of 40 above 0.99, best 0.991. A bimodal perfect/ordinary result is not explained by the clean split. The negatives keep the positive's head and draw only the tail (451 unique heads in both, 396 unique positive tails against 484 negative tails): a tail-popularity signal exists but cannot give 1.000 on 2-hop negatives. **A short diagnostic run (gpu_1, about 4 points) is needed to separate a model artefact from a leak; not started, author's approval needed.**
- **2026-12-16 13:15: MAGNN LP diagnostic submitted and audit handed to the model session (author: "run it, send it to the model session; open it automatically with Opus 5.5 high; test on the lab cluster if free, else TSUBAME").** TSUBAME job **9835804** (`gpu_1`, `h_rt` 3 h, queued 13:13): frozen checkout 1feb708 unchanged, the adapter's own `fit_task` with the selected trial's configuration, seeds 0 and 1, plus extra evaluations of the model during training (fresh-tail negatives, tail-swap and head-swap negatives, val positives, train positives); scripts in `h2snn-ops/audit_2026-12-16/`, output in `$WORK/ops/diag_magnn_lp/`. Handoff file `docs/handoff_model_audit_2026-12-16.md` (commit c6c8b75). The model session was started as a background Opus 5.5 high agent in this session's worktree; it may run small diagnostics on the lab cluster if free, else TSUBAME, must keep the balance above the 300 reserve, and may not start re-tunes or edit spec, paper or the frozen checkout.
- **2026-12-16 13:30: MAGNN LP diagnostic moved to gpu_h (author: "why not rt_HG / lab cluster", then approved the move).** The lab cluster has no free GPU (all 7 allocated at 13:23: 3 by the author's `uci_enron_v2` arrays, 4 by others, plus a pending queue; the lab is also closed to H2S-NN since 2026-11-29). `gpu_h` (half H100, MIG) is excluded for campaign cells by `docs/tsubame_guide.md:34` and card 10 A2.1 (memory limits per cell); the author allowed it for diagnostics. Job 9835804 (gpu_1, queued, no points used) deleted by the author's approval; resubmitted as **9835987** (`gpu_h`, `h_rt` 3 h, same script, log `$WORK/ops/diag_magnn_lp_job_h.out`, output unchanged). The model-session agent was told to use gpu_h for its diagnostics.
- **2026-12-16 13:50: H-Pokec GAT tuning resumed (author: "tune on to 40 trials, then run 5 seeds").** `t4_auto` reported the line "10 tries, 39/40 trials; not rerun" (MAX_STARTS 10). `t4_auto.py` gains `EXTRA_STARTS = {"gat_node_classification_h-pokec": 16}` (tune and final-seed caps; backup `t4_auto.py.bak_1216` on both sides); identical file on TSUBAME (md5 5df26723…); `--dry`: `DRY cells_tuning_b2_hpokec_r1128.leg…: 1 lines (gpu_1, 1 tasks, 3.8 points)`, so the 14:00 cron submits the leg; the final seeds follow by the usual flow once 40 trials are attempted. MAGNN LP (author: "keep tuning"): DBLP A–P continues by itself (job 9820014, 9/40); PubMed stays REPORTed (`exceeds_24h`: one trial was started twice and killed by the 24 h limit both times, `TrialExceedsJobLimitError`, `src/utils/wandb_campaign.py:164`), so a resume would fail at once; not changed, question to the author.
- **2026-12-16 14:25: MAGNN LP PubMed tuning released (author approved: "fix the PubMed state and keep tuning").** State `state/magnn_link_prediction_pubmed/tuning_state_run0.json` (backup `.bak_ops1216`): the open attempt 4 (started twice, killed by the 24 h limit both times) is recorded as a failed trial (`failures` +1, condition `exceeds_24h`, return code 137, note naming the author's approval), `attempted_trials` 5, `open_attempt` and `line_status` removed, no record added (no score reaches the Bayesian search). `t4_auto --dry`: `DRY cells_tuning_magnn_lp_1203.leg…: 1 lines (gpu_1, 1 tasks, 3.8 points)`, so the 14:30 cron submits it. Risk: the next PubMed trials can also exceed 24 h (13–37 min per epoch); the guard then stops the line again. H-Pokec GAT leg submitted by the 14:00 cron: job **9836465** (queued).

### 2026-12-16 15:30 — MAGNN LP legs deleted, MAGNN LP held (author)
- Model-session audit (report `docs/H2S-NN_audit_report_2026-12-16.md`, cards A1–A3): the MAGNN LP evaluation scores all positives in one batch and all negatives in another, and MAGNN weights meta-paths by a batch average, so AUROC 1.000 is possible. Not yet shown in a run (replay job 9837324 queued).
- Author approved: qdel of the two MAGNN LP legs, DBLP A–P tuning array 9820014 (9/40 trials) and PubMed leg 9836736 (queued). Both qdel'd by ops (own jobs).
- `t4_auto.py`: `HOLD_PREFIXES = ("magnn_link_prediction",)` skips every MAGNN LP line (nothing submitted, nothing reported). Identical file pushed to TSUBAME (md5 cf92fb9e…), `--dry` gives "IDLE nothing to submit". Tuning state files are kept (resumable). The 12-16 PubMed attempt-4 fix stays.
- Dashboard: not refreshed yet; MAGNN LP cells stay as they were until the author decides card A3.

### 2026-12-16 18:35 — audit cards A1/A3 (author approved; code by model session)
- Branch `audit-a1-a3` head `72d95b6` (A1 `e52f77e`, A3 `72d95b6`, on `b810d5c` = origin/v3b). Author decisions: A1 option B (HetSheaf IEEE-CIS-G, oag-cs, oag-eng, ogbn-mag, H-Pokec, PDNS re-tuned on the fixed input) and A3 option A (MAGNN LP ACM P–P and IMDB M–A re-tuned with mixed-batch evaluation); H2SGNN on IEEE-CIS-G re-tuned too; H2S-NN not run for now; HiNormer and A2 dropped; per-cell cut-off 2026-12-30 (unfinished cell: finals from the best finished trials, footnote with trial count). MAGNN LP DBLP A–P / PubMed stay held.
- Full suite: lab sbatch 21878 on the audit tree (script copy with `cd` and `--output` under `h2snn-audit`; header `git=` must show 72d95b6).
- TSUBAME checkout `h2snn-runs/72d95b6…` (clone of the branch, vendor copied from the 1feb708 checkout, `data` symlinked). Nothing submitted yet. New output and state dirs are required (the fingerprint does not see code changes).
- MAGNN diagnostic 9835987 (gpu_h, 3 h h_rt): seed 0 at the campaign config gives AUROC 0.55 (val, random, 2-hop), best epoch 12; the 1.000 state did NOT reproduce; seed 1 was cut by h_rt. Same as the model session's three reruns. Replay 9837324 (gpu_1) is still queued.

### 2026-12-16 18:50 — audit A1/A3 cells submitted (author: "allowed", before suite and review)
- Author: allowed to submit from the `72d95b6` checkout while suite 21878 and the model review are pending; H2SGNN IEEE-CIS-G re-tuned too; H2S-NN not run; per-cell cut-off 2026-12-30.
- `t4_auto.py`: `AUDIT_SHA`/`AUDIT_LIST`/`AUDIT_TOKENS` (9 cells: HetSheaf × IEEE-CIS-G, oag-cs, oag-eng, ogbn-mag, H-Pokec, PDNS; H2SGNN IEEE-CIS-G; MAGNN LP ACM P–P, IMDB M–A); the old lines of those tokens are skipped in every other list (incl. the AI4 list and the MAGNN hold); `EXTRA_STARTS` 16 for HetSheaf H-Pokec/ogbn-mag and the two MAGNN LP cells. File pushed to TSUBAME; `--dry` showed exactly the 9 lines.
- List `h2snn-out/72d95b6…/cells_tuning_audit_a1a3_1216.txt`, 40 trials per line, fresh output and state dirs under that sha, finals 0–4 after each sweep. One t4_auto pass: **leg job 9840168** (9 tasks, gpu_1, ~34.6 points). Balance 1605.41 before.
- Not built: the 2026-12-30 cut-off gate (handled by hand at that date). Dashboard rows for these 9 cells still show the old values until the new sweeps score trials. Results of these cells are PRE-REVIEW code; v3b has not moved.

### 2026-12-17 18:15 — audit A1/A3 progress (7 h after the legs started)
- Leg 9840168 started 2026-12-17 11:02–11:07 (gpu_1 queue wait 16 h). Trials after ~7 h: H2SGNN IEEE 27, HetSheaf IEEE 13, oag-cs 21, oag-eng 20, ogbn-mag 5, H-Pokec 11, PDNS 40 (sweep done 14:44), MAGNN ACM P–P 2, IMDB M–A 39. Balance 1,460.57.
- Best validation so far (old campaign in brackets): HetSheaf IEEE val Macro-F1 0.775 (all-negative before), H2SGNN IEEE 0.761, HetSheaf oag-cs val acc 14.9 % (≤5.5 %), oag-eng 20.9 % (7 %), ogbn-mag 29.9 % (26 %), H-Pokec 67.4 %, PDNS 88.6 %; MAGNN IMDB M–A val AUROC 0.766 (was 0.99 on 1 of 40 trials), ACM P–P 0.816.
- Failures: HetSheaf H-Pokec 1, oag-cs 1, oag-eng 4, PDNS 3, all "AssertionError: non-finite activations" (`assert torch.all(torch.isfinite(x))` in HetSheaf forward); not rerun.
- Suite 21878 on 72d95b6: 1043 tests, 7 failures + 5 errors, all in `test_hgb_oracle` (no `link.dat.valid`) and `test_baselines` (`build_bundle` fails): the audit worktree had no `data/` link (ops error, not code). `data` symlinked; rerun of test_baselines, test_hgb_oracle, test_audit_a1, test_audit_a3 as lab job 21928. Header `git=72d95b6` confirmed.

### 2026-12-18 05:20 — mag-year / oag-chem omitted, Problem rows fixed, dashboard v19 (author)
- Author: "mag-year ทั้ง 15 cell และ oag-chem เราตัดสินใจจะไม่ทำแล้ว; ปัญหาค้างก็แก้ให้ถูกด้วย". `dash_status.py`: `OMITTED_1218 = {mag-year, oag-chem}` → the 25 deferred cells are N/A ("Omitted (author 2026-12-18)"); the 5 oag-chem published-config cells (GCN, GAT, R-GCN, HAN, H2G-former) stay Done. t4_auto already pauses both datasets.
- The 5 "Problem" rows (MAGNN NC, memory probe 9662393 of 2026-12-03, min grid point) are N/A (OOM, host memory), checked in the probe logs and qacct: ogbn-mag / oag-cs / oag-eng `MemoryError` for the meta-path instance array (4.86 / 2.83 / 1.21 TiB); IEEE-CIS-G and H-Pokec worker killed (-9) at maxrss 85.9 / 74.9 GB. PDNS passed the probe (already Done).
- MAGNN LP DBLP A–P (was "Not started" with a stale note): Stopped, "Held (author 2026-12-16) … audit card A3". `oot_cancelled.py` skips this held row (it would have turned it into OOT).
- Baseline rows now: Done 158, N/A 130, Published number 68, OOT 2 (NSD ogbn-mag, MAGNN LP PubMed), Running 1 (GAT H-Pokec finals, job 9848241; tuning 40 attempted, 30 scored, 10 epoch-limit), Stopped 1, Problem 0. Upload `run_status.json` → `datasets/cells` v19; sanitising grep 0. The 9 audit A1/A3 re-tunes (72d95b6) are not shown yet.

### 2026-12-18 11:20 — oag-chem column dropped; MAGNN LP DBLP A–P restarted (author), dashboard v20
- Author: "ตัด oag-chem ออกทั้งคอลัมน์". New ops step `drop_datasets.py` (last step of the dashboard refresh, after `oot_cancelled.py`) removes every oag-chem row: 16 rows (15 baselines incl. the 5 Done published-config cells GCN 5.70, GAT 2.08, R-GCN 9.28, HAN 2.99, H2G-former 14.68 Macro-F1, plus H2S-NN). Their run files stay on TSUBAME; nothing deleted. The paper .tex, spec and register are not ops files and were not touched.
- Author: "MAGNN LP DBLP A–P กรุณาเริ่มและรันใหม่". Added to the audit list `cells_tuning_audit_a1a3_1216.txt` (line copied from ACM P–P, dataset `dblp_ap`, 40 trials, fresh state/output under 72d95b6: no earlier state existed there) and to `AUDIT_TOKENS` in t4_auto (old 0b9873d line skipped; `EXTRA_STARTS` 30). The old 9 trials (old evaluation) are not reused. t4_auto pushed (md5 identical), `--dry`, then one pass: **leg job 9862714** (5 tasks: DBLP A–P + HetSheaf oag-cs, ogbn-mag, H-Pokec and MAGNN ACM P–P, whose leg 9840168 hit the 24 h limit at 11:02). Balance 1,456.59.
- Time estimate from the old DBLP A–P legs (old evaluation, same training): 2 trials per leg, about 8–12 h per trial; 40 trials need ~14–20 days of GPU time plus queue waits, so by the 2026-12-30 cut-off the sweep will likely hold ~15–25 trials (rule: finals from the best finished trials, footnote with the trial count).
- Dashboard: the DBLP A–P row is "Queued" with the restart note (`dash_status.py` `RESTART_1218`; hold lifted). Baseline rows now 345: Done 153, N/A 120, Published number 68, OOT 2, Running 1 (GAT H-Pokec finals), Queued 1. Upload → `datasets/cells` v20; sanitising grep 0.

### 2026-12-20 05:10 — dashboard v21: audit A1/A3 rows show trial counts (author: "update the table")
- `dash_status.py` (ops): for the 10 audit cells the progress comes from the 72d95b6 state files (scored + failed of 40), status Running, `result` empty, the old pre-fix result moved into the note. Before this the table showed the old values and DBLP A–P at 0/40.
- Trial counts at 2026-12-20 ~04:50: HetSheaf IEEE 37+3, oag-cs 38+2, oag-eng 34+6, ogbn-mag 15, H-Pokec 23+1, PDNS 37+3; H2SGNN IEEE 40; MAGNN LP IMDB M–A 40, ACM P–P 17, DBLP A–P 2. H-Pokec and ogbn-mag stalled since 12-19 14:18 (legs ended; t4_auto skips lines of a still-live list until job 9862714 ends). Balance ~1,314. Upload → `datasets/cells` v21; sanitising grep 0.

### 2026-12-21 11:45 — v7.2 GC (`exp/v72-gc-speed` c3f4943) + H100 Computational Cost re-run (9893952)
- **Canonical version notice:** `v7.2` (`18aef4d`, `ExplicitPathSheafEncoder` + WISP) confirmed frozen canonical; all post-`v7.2` branches/designs archived (pushed `design-docs` `695a1da`).
- **H100 Computational Cost re-run (`s56_v72fast_h2snn`, job 9893952, Done, exact `sec56_t4_v2` harness + `_unique_rows_lex` patch):**
  - `imdb` (`tuned_v72b`, 2,985,801 params): **0.3562 s/ep**, **2.14 GB** (before: 0.3527 s/ep, 2.14 GB; steady-state unchanged within noise, warm-up ep1 26.46 s vs 3.73 s).
  - `ogbn-mag` (`central_v72`, 161,194 params): **1.4629 s/ep**, **7.77 GB** (before: 1.4546 s/ep, 7.77 GB; steady-state unchanged within noise, **warm-up ep1 4.58 s vs 15.10 s, 3.3× faster**).
- **Lab GPU Graph Classification (`v7.2 + WISP + sheaf_gauge`, HetSheaf protocol, 500 epochs, patience 50, `bs=32 / eval=128`):**
  - **MUTAG (lab 22397, RTX 3090) — Done (60/60 trials + 5 final seeds 0–4):** Macro-F1 **80.87 ± 2.89**, Micro-F1 **82.00 ± 2.74**, ROC-AUC **92.50 ± 3.78** (best trial 49: `d=32, diag, L=4, 2b=1, r=16, l_max=3, lr=3.25e-4, wd=0.05`, 165,055 params; per-seed Macro-F1 `[84.00, 79.17, 78.02, 79.17, 84.00]`).
  - **ENZYMES (lab 22398, RTX 3090) — Running (12/60 trials):** top trial so far T11 `testF1=63.99` (`testAUC=86.28`), T10 `testF1=63.60` (`valF1=60.93`), T07 `testF1=63.34` (already above HetSheaf 62.36 in seed-0 tuning).
  - **PROTEINS (lab 22399, RTX A6000) — Running (13/60 trials):** top trial so far T08 `testF1=80.69` (`testAUC=84.61`, `valL=0.4474`, above HetSheaf 80.55 in seed-0 tuning), best val T12 `valF1=74.26` (`testF1=78.35`).
- Note: external web dashboard upload (`datasets/cells` v22) not executed here (no upload script/endpoint in this workspace); status recorded in this log.

### 2026-12-23 18:30 — audit A1/A3: 7 of 10 cells have new finals, dashboard v22
- Tuning at 12-23 ~18:00 (scored + failed of 40): HetSheaf IEEE 37+3, oag-cs 38+2, oag-eng 34+6, ogbn-mag 28, H-Pokec 39+1, PDNS 37+3; H2SGNN IEEE 40; MAGNN LP IMDB M–A 40, ACM P–P 39, DBLP A–P 4. Leg 9921134 (3 tasks: ogbn-mag, ACM P–P, DBLP A–P) queued since 12-23 05:30. Balance 1,270.19.
- New finals (5 seeds, test, from `final_seed?.json` on 72d95b6; mean ± population std; old value in brackets = paper Table 1 / dashboard before): HetSheaf IEEE Macro-F1 75.39 ± 1.86 (47.77), H2SGNN IEEE 72.47 ± 1.87 (47.54), HetSheaf H-Pokec 72.66 ± 0.49 (62.38), oag-cs 3.52 ± 0.16 (0.35), oag-eng 6.18 ± 0.54 (0.70), PDNS 86.98 ± 0.25 (Table 1: 90.02; the pre-audit run dir already showed 86.98 ± 0.28, so the 90.02 in the paper table matches no run output found here); MAGNN LP IMDB M–A random AUROC 75.19 ± 1.00 (81.50 ± 12.80, inflated by one seed).
- Flag: HetSheaf and H2SGNN on IEEE-CIS-G (75.4 / 72.5) now sit 11–14 points above every other model in Table 1 (best 61.44, H2S-NN 61.29); the other six tuned models still see the near-constant row-sum features (audit 2 open decision a/b/c).
- `dash_status.py`: new finals read from `experiments/baselines/<cell>/final_seed?.json` (status Done once 5 seeds exist); STILL_PRIOR note no longer overwrites audit rows. Upload → `datasets/cells` v22; sanitising grep 0. Results are pre-review code (v3b not moved).
