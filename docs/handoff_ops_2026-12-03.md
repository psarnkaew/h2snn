# Ops handoff, 2026-12-03 (for a new ops session)

**Written for:** a new ops session that takes over the TSUBAME runs, baselines and the dashboard.

**Language:** talk to the author in Thai, short and plain. Cards, evidence and commits are in English. Deadline 2027-01-04.

## Read first
1. `docs/ops_summary_2026-12-02.md`: state, results, problems with their causes, and the decisions waiting.
2. `docs/ops_evidence/plan_change_2026-11-24.md` §13: the full log, newest last.
3. The memory index. Most relevant: `t4-auto-cron-2026-12-02`, `win-plan-cards-2026-11-29`, `spec-1-34-cutoff-2026-11-29`.
4. `docs/winplan_status_2026-11-30.md`: the win-plan (H2S-NN) status. Another session owns it.

## Who owns what
- **Ops (you):** TSUBAME runs of baselines, `t4_auto`, the dashboard (artifact Q9svL8vfunrG1CAY9UgfZs), points, the evidence log.
- **Model session:** spec, pre-registration, cards, and the win-plan V4 jobs. Messages to it go through the author. Ops never edits spec, pre-registration, results or the register.
- **Win-plan session:** its jobs are named `wp*` on TSUBAME. Ops does not cancel or resubmit them without the author.

## Rules that still apply
- Never put the TSUBAME login, group name, keys or W&B key into git, memory, logs or prompts. The repo is public: replace `/work/`, `/gs/`, `/home/`, `ut#####` and `tga-…` by placeholders. The dashboard is shared: keep it sanitized.
- Login node: nothing over 10 min and no frequent `qstat`.
- Git: stage by explicit path. Never `git add -A`, rebase, reset or a bare stash. Commit and push design docs at once.
- Never record author approval before it is given. Failures are reported, not auto-rerun. Minimal testing.
- Paper text goes to chat only. Never edit the .tex.
- Do not repeat the 40-vs-100 fairness concern.

## Where things are
- **Ops dir (lab):** `/mnt/data/peeradon/h2snn-ops`.
  - `t4_auto.py`: the lab copy must equal the TSUBAME copy (`$W/ops/t4_auto.py`). Pull the TSUBAME copy, compare, edit, push with `cat >`.
  - `t4_auto_once.sh`: run from the author's crontab every 30 min. Log: `t4_auto_driver.log`. Check it before you assume anything was submitted.
  - `paper_values.py`, `lab_status.py`, `pull_t4_seeds.sh`, `post_winplan.py`.
- **Dashboard refresh, in this order:**
  1. `pull_t4_seeds.sh`.
  2. `dash_status.py` on TSUBAME, then copy `rs_t4.json` back.
  3. `lab_status.py`.
  4. `paper_values.py`.
  5. Copy the result to `before_winplan.json`.
  6. `bin/dash_winplan.py` (in the win-plan analysis dir).
  7. `post_winplan.py before_winplan.json run_status.json`. This restores the card PUB rows to the paper value.
  8. Upload the json as an asset, then `ArtifactData update` of `datasets/cells` with `if_version`. Another session also writes there, so read the current version first.
- **Flags in `t4_auto.py`:**
  - `H2SNN_HOLD = True`: H2S-NN lists are held.
  - `H2SNN_FIRST = False`.
  - `PAUSED`: datasets that are not submitted (includes `h-pokec_uu` since 2026-12-02).

## State on 2026-12-03 00:05 JST
- **Points:** balance about 152. The deposit of about 1,500 is held by the V4 chain (win-plan). With the 300-point reserve, `t4_auto` WAITs and submits no baseline leg.
- **Running:** 1 baseline task (LastFM Hetero²Net LP).
- **Waiting:** about 10 baseline final-seed tasks (PDNS CSNN NC, LastFM CSNN LP).
- **Dashboard:** v54.
  - P cells show the paper value.
  - Large-graph link prediction is cut (author, 2026-12-02): H-Pokec U–U, ogbn-mag P–P and Freebase B–B. The rows are N/A with a note; their jobs are stopped and `h-pokec_uu` is in `PAUSED`.
  - Statuses: Done 152, N/A 103, Published number 68, Deferred 28, Not started 18, Queued 9, Problem 8, Stopped 6.
- **Tuning cut-off:** 2026-12-11 00:00 JST (spec 1.34). Cells below target are reported with their trial count; a cell with 0 scored trials gets "—".

## Open items
1. **Points vs V4.** Baselines cannot continue until V4 shrinks or points are added. This is the author's call with the model session.
2. **Large-graph LP is cut.** The model session must update spec and Table 2. Table 2 would report ACM, DBLP, IMDB, LastFM and PubMed. H2S-NN LastFM LP (9/100) and PubMed LP (not started) still have no result; they need points.
3. **H-Pokec NC.**
   - GAT and CSNN are on track for 40 trials.
   - NSD NC cannot finish one trial in 24 h; ops proposed to stop it, and the author has not answered yet.
4. **Card A / card 25** (`wp-a` 03230a8): needs a full suite on TSUBAME, then the author's approval. It fixes the euler d>3 trial failures.
5. **`exceeds_24h` cells, IEEE-CIS-G degenerate cells, MAGNN:** reported only; they need cards.
6. **H2S-NN GC (MUTAG, PROTEINS, ENZYMES):** not run. State is kept on TSUBAME. Needs the author's go and points.
7. **PSHGCN ACM seed 0 collapses** in card PUB's re-run. The paper value is used, so this only matters if the author wants the re-run numbers.
8. **BOT DBLP val-selected finals:** check whether they finished. DBLP 94.80 is test-selected and must be labelled so.
