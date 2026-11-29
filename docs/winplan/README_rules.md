# Win-plan cards: shared rules for every coding agent (2026-11-29)

**Source:** `docs/win_plan_cards_2026-11-29.md` on design-docs (2fef22a), the ops draft for the author.

**Goal:** H2S-NN wins or ties every Table 1 cell before 2027-01-04.

**Your role:** you are a coding agent. You run diagnostics and candidate fixes on the lab. The model session and the author freeze model v4 on 2026-12-07 from your reports. You never adopt anything yourself.

## Hard rules
1. **Do not change:**
   - the spec, the pre-registration, the results;
   - `h2snn-out/`;
   - `v3b` or any other branch than your own;
   - `vendor/`;
   - other sessions' jobs or checkouts.

   Write only under:
   - your worktree;
   - your runs checkouts;
   - `/mnt/data/peeradon/h2snn-analysis/winplan_2026-11-29/<card>/`.
2. **Repo:**
   - The main checkout `/mnt/data/peeradon/h2snn` is not yours. Never check out, reset or stash there.
   - Create your worktree: `git -C /mnt/data/peeradon/h2snn worktree add /mnt/data/peeradon/h2snn-wp<x> -b wp-<x> fe2527744a22260ca2d5728a2f1ba3867ac37e3e`.
   - Copy vendor with `cp -a /mnt/data/peeradon/h2snn-runs/fe2527744a22260ca2d5728a2f1ba3867ac37e3e/H2S-NN/vendor/. <wt>/H2S-NN/vendor/`. Copy, never symlink.
   - Symlink data: `ln -s /mnt/data/peeradon/h2snn/H2S-NN/data <wt>/H2S-NN/data`.
   - Stage files by explicit path. Never use `git add -A`, rebase, reset, or a bare stash.
   - Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
   - Push your branch `wp-<x>` to origin.
3. **Where runs execute:** never from a working tree.
   - **Config-only variants** (no code change): run from the shared checkout `/mnt/data/peeradon/h2snn-runs/fe2527744a22260ca2d5728a2f1ba3867ac37e3e/H2S-NN`. It is the control code.
   - **Code variants:** commit, then `git -C /mnt/data/peeradon/h2snn worktree add --detach /mnt/data/peeradon/h2snn-runs/<full sha> <sha>`. Copy vendor and symlink data as in rule 2.
   - Never update a runs checkout in place. A new commit gets a new checkout.
   - Every job script:
     - prints `git rev-parse HEAD`, the host, the job id and the GPU name;
     - refuses to run if `git status --porcelain --untracked-files=no` is non-empty.
4. **Slurm (lab):**
   - Every sbatch sets `--partition=lab`, `--gres=gpu:1`, `--exclude=g3an01` (never the A6000), `--mem`, `--time` and `--cpus-per-task` (≤ 4).
   - Environment: `. ~/miniforge3/etc/profile.d/conda.sh && conda activate h2snn-b`.
   - Only about 2 GPUs are free until about 2026-12-02: a Titan RTX (24 GB) and a 2080 Ti (11 GB). The two 3090s may free up after that.
   - Several cards share these GPUs:
     - Pack many short runs into one job script (a loop over a run list, skipping finished runs, as in `/mnt/data/peeradon/h2snn-analysis/gapdiag_2026-11-25/run_diag.sbatch`).
     - Keep each job ≤ 12 h.
     - Never hold more than 1 running and 2 pending jobs at a time.
   - First measure peak GPU memory on one run. If it fits 11 GB, do not ask for a specific GPU type.
5. **Running H2S-NN at a fixed configuration:** `python scripts/train_h2snn.py --config <yaml>`.
   - Derive each config from the **control**: the selected final-seed `config.yaml` of the current result. Change only the fields of the variant, and validate with `TrainConfig.from_dict`.
   - Set `use_wandb: false`, `output_dir` under your analysis dir, and `exp_name = <cell>__<variant>__seed<s>`.
   - Template: `/mnt/data/peeradon/h2snn-analysis/gapdiag_2026-11-25/make_configs.py`.
   - Control configs (`final_seeds/<name>_tune_final_seed<s>_final_seed<s>/config.yaml`):

| Cell | Control config dir |
|---|---|
| ACM, DBLP, IMDB NC (current result = card 23 re-tune) | `/mnt/data/peeradon/h2snn-out/0b9873d0c19455c8df56fa152492188d8918b62d/experiments/h2snn/{acm,dblp,imdb}_h2snn_c23/final_seeds/` (seeds 0–2) |
| ACM P–P, IMDB M–A LP | `…/experiments/h2snn/h2snn_link_prediction_{acm_pp,imdb_ma}/final_seeds/` (seeds 0–4) |
| DBLP A–P LP, Freebase NC, IEEE-CIS-G NC (ran on TSUBAME; configs copied) | `/mnt/data/peeradon/h2snn-analysis/winplan_2026-11-29/inputs_t4/h2snn_{link_prediction_dblp_ap,node_classification_freebase,node_classification_ieee-cis-g}/final_seeds/` (seeds 0–4) |

   - In the copied TSUBAME configs `$WORK` / `$GS` are placeholders. Replace `output_dir`. Data paths resolve through `data/`.
   - Each final-seed dir also has `metrics.jsonl` (per epoch), `run.log` and `best_test_metrics.json`; the TSUBAME cells have the `final_seed<s>.json` records.
6. **Seeds and selection:**
   - One seed (0) per variant, and seed 1 to confirm a winner, unless the card says otherwise.
   - Select and recommend **on validation only**. Test goes in the report table, labelled as not used for selection.
7. **Code changes:**
   - Every new option is **off by default and bit-identical** at the default: the existing tests pass, and the control config gives the same result.
   - Only minimal tests: the ones the card lists. Run the full suite once at the end, on the lab: copy `scripts/slurm/run_tests.sbatch` and change its hard-coded path to your worktree (`--mem 32G`, `--time 3:00:00`).
   - The test runner is `python -m unittest` (pytest is not installed).
8. **Public repo:** do not write TSUBAME paths, logins, group names or keys anywhere. The lab paths above are fine.
9. **Report:** write `/mnt/data/peeradon/h2snn-analysis/winplan_2026-11-29/<card>/report.md`, and the same file as `docs/winplan_report_<card>.md` on your branch. It contains:
   - the variants;
   - a table of val / test per variant and seed;
   - GPU time per run and the GPU type;
   - peak memory where it is new;
   - the branch and the sha of any code;
   - a recommendation based on validation only.

   Keep it short.
10. **Two phases.** When you hand off in phase 1, give the job ids, the expected end time and what to run when they finish. The session then resumes you to analyse and write the report. Do not wait in a loop for hours. If you are resumed, read your analysis dir first.
