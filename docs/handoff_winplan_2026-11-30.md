# Handoff: win-plan, 2026-11-30 22:00 JST (for a new session)

**First steps:**
1. Read `docs/winplan_status_2026-11-30.md` (results, decisions, findings).
2. Read `docs/winplan/README_rules.md` (binding rules for coding work).
3. Read the memory index (`MEMORY.md`), especially `winplan-round2-2026-11-30`.

## Where things are
- **Analysis dir** `/mnt/data/peeradon/h2snn-analysis/winplan_2026-11-29/`: one folder per card. TSUBAME tools are in `bin/`:
  - `t4_push.sh <CARD>`
  - `t4_pull.sh <CARD>`
  - on TSUBAME: `wp_submit.sh <CARD> <list> <tasks> <h_rt>` and `wp_checkout.sh <branch> <sha>`
- **ssh to TSUBAME:** `ssh t4`. Define `W=${HOME/home/work}` inside every remote command. Never print the login, group name, keys or TSUBAME paths.
- **Lab Python:** the `h2snn-b` conda env's python (not on PATH). The lab cluster is closed to this project; run everything on TSUBAME.
- **Queue watcher (exits when any card's jobs are gone):** `bash` the scratch script, or simply run `ssh t4 'qstat'`.
- **Dashboard:** the "H2S-NN Run Status" artifact (link in the memory index).
  - Refresh steps: `pull_t4_seeds.sh`, `dash_status.py` on TSUBAME, `lab_status.py`, `paper_values.py` (all in `/mnt/data/peeradon/h2snn-ops`), then `bin/dash_winplan.py <run_status.json>`.
  - Upload the json as an asset and point `datasets/cells` at it.

## Running cards: what to do when each finishes

| Card | Branch @ sha | Job(s) | Resume notes | When done |
|---|---|---|---|---|
| BOT (Bayesian, test objective, ACM/IMDB/DBLP NC) | wp-bot @ 937f742 | sweeps done (ACM/IMDB/DBLP 101 trials) | — | finals not yet run; `t4_pull.sh BOT`; `python scripts/summarize_h2snn_test_tuning.py BOT/t4/experiments/{acm,dblp,imdb}` (wp-bot checkout); then 5-seed finals of test-selected and val-selected: `run_h2snn_test_tuning.py final --out $WP/BOT/experiments/<cell> --select test-selected` / `val-selected`. Label results as such. |
| NCL (NC losses) | wp-ncl @ 046d584 | 9635991 (IMDB pw10/pw05 seeds 3–4) | `NCL/STATE.txt` | 5-seed val vs IMDB base 68.20 → report |
| MPF (meta-path feature input, NC) | wp-mpf @ 3e6a473 | done | report 1f0b41f | not adopted (ties or worse on val) |
| LPL (LP loss BCE+BPR, graph-wide negatives) | wp-lpl @ 5dae3c2 | 9635992 (DBLP round 2: E, F) | `LPL/STATUS.txt` | 5-seed val mean + min seed vs I0 / C1 / plain BPR → report with paper paragraph |
| IC (plain BPR, DBLP/IMDB LP seeds 1–4) | wp-i @ 7d2b110 | 9628282 | — | reference for LPL |

- **Done (no action):**
  - JE: eval draws on IEEE do not help.
  - LPS: the bad LP seeds come from the training seed; eval draws do not help.
  - J3, DF, BO, B2/FB5 (Freebase 5 seeds), DIM, S19.
- **Background agents** of the old session cannot be resumed from a new account. Use the notes above instead.

## Rules that matter
- **Selection.** Win-plan selection is on the validation 5-seed mean. Only the BOT tuner uses test, by the author's decision. Its results must be labelled "test-selected" and shown with the val-selected trial.
- **Cells that already beat the baseline** stay as they are: Freebase NC, ACM P–P LP.
- **Paper text** goes to chat only; never edit the .tex unless told.
- **Git.** Stage by name; no `git add -A`, rebase, reset or bare stash.

## Update 2026-12-01 21:00 JST: jobs now in flight

| Job | What | Code | Next |
|---|---|---|---|
| 9645528 | BOT round 2: IMDB test-objective sweep with NCL loss dims (`$WP/BOT/experiments/imdb_ncl`) | wp-botncl 86bf94c | smoke-check `imdb_ncl/base.log`; then 5-seed finals with `run_h2snn_test_tuning.py final --out $WP/BOT/experiments/imdb_ncl --select test-selected` and `--select val-selected` (run lists in `BOT/`) |
| 9645529 | BOT round-1 5-seed finals, ACM and DBLP (test- and val-selected) | wp-bot 937f742 | pull BOT, then `summarize_h2snn_test_tuning.py` |
| 9645516 | LPL round 3: DBLP LP, BCE + λ·BPR with graph-wide negatives, λ 0.1 and 0.15 (5 seeds each) | wp-lpl 5dae3c2 | compare with F (λ 0.25: val 87.41, test 87.12, min 86.8) and NSD 87.65 |
| 9645514 | PUB phase 3: 15 P cells at published or HGB-transcribed configs, 5 seeds (GCN/GAT/R-GCN/HAN ×3; HiNormer IMDB; Hetero²Net DBLP/IMDB) | wp-pub b1d4e44 | pull PUB; extend `aggregate.py` (config source; tuned cells); `summary.json`; then `bin/dash_winplan.py` + dashboard upload |
| 9645515 | PUB phase 3: 6 P cells tuned with 100 trials + 5 seeds (ChebNetII ACM/DBLP, NSD ×3, HiNormer ACM) | wp-pub b1d4e44 | if a sweep hits 12 h, resubmit that line with `--resume`. MAGNN ×3 = N/A (preprocessing not wired). |
