# Ops summary, 2026-11-28 to 2026-12-02 (for the author)

**Written for:** the author, as one place to catch up on the ops side (TSUBAME runs, baselines, dashboard, problems, decisions).

**Details:** `docs/ops_evidence/plan_change_2026-11-24.md` §13.

**State as of 2026-12-02 23:45 JST.**

## 1. Situation now

### Points

- **Balance 152, deposit 1,526.**
- The deposit holds the win-plan **V4** job chain:
  - 9651430 has 29 tasks running.
  - 9656983–9656994 are about 12 jobs × 17 tasks × 12 h each, mostly held in the queue until earlier jobs end.
- The ops scheduler keeps a 300-point reserve for the v4 re-tune. Because of that it now waits:
  - no new baseline legs can be submitted;
  - the 7 H-Pokec legs need 26.9 points and the budget is −148.
- Ops usage so far, estimated from `qacct` at 0.16 points per gpu_1 hour: about **827 points** over 2,176 finished tasks.
  - baselines: about 540;
  - H2S-NN v3b: about 160;
  - win-plan: about 123 (finished jobs only).

### Queue

- **Running:** 1 baseline task (LastFM Hetero²Net LP).
- **Waiting:** 10 baseline final-seed tasks (PDNS CSNN NC, LastFM CSNN LP).
- **V4 (model session):** the rest of the group's 30-task quota.

### Automation

- `t4_auto` now runs from the author's crontab every 30 min (`t4_auto_once.sh`, reserve 300). The old looping driver died with Claude sessions twice; the second time, about 15 h passed with nothing submitted.

### Dashboard

Version 53, 2026-12-02 23:45.
- P cells show the paper value. The card PUB re-run values are kept only in the note, for information.
- The 8 win-plan rows are kept.

## 2. Results

### H2S-NN

Test Macro-F1, 5 seeds, TSUBAME H100.

| Cell | v3b | Best now | How | Best baseline (paper) | Baseline re-run under our protocol (card PUB, info only) |
|---|---|---|---|---|---|
| Freebase NC | 24.52 | **53.50** | structural meta-path input (card D) | HiNormer 52.26 | — |
| ACM P–P LP (AUROC) | 93.51 | **95.93** | BPR loss (card I) | NSD 95.77 | — |
| ACM NC | 93.30 | 93.52 (val-selected BOT) | Bayesian search / readout | H2SGNN 94.47 | H2SGNN 92.80, SeHGNN 93.13, PSHGCN 93.70 (4 seeds) |
| DBLP NC | 94.47 | 94.80 (**test-selected** BOT) | Bayesian search | PSHGCN 95.27 | H2SGNN 94.87, SeHGNN 94.58, PSHGCN 94.32 |
| IMDB NC | 65.78 | 66.64 | pos-weighted BCE (card NCL) | SeHGNN 67.11 | SeHGNN 67.56 |
| DBLP A–P LP | 85.53 | 87.12 | BCE + 0.25·BPR (card LPL) | NSD 87.65 | — |
| IMDB M–A LP | 70.55 | 70.64 | — | PSHGCN 78.86 | — |
| IEEE-CIS-G NC | 51.77 | 60.37 | focal / class-weight loss (card J) | R-GCN 61.20 | — |

- The BOT finals for DBLP val-selected were still running at the last check. DBLP's 94.80 comes from test selection and must be labelled as such.
- Hyperparameter search alone does not close the NC gaps: the best configuration is found by trial 25–75 and val and test agree. Only model or input changes moved a cell.

### Baselines

- **Coverage:** 247 baseline cells need a number in the tables. 203 have one (144 run by us, 59 copied from papers).
- **Recently finished:**
  - H-Pokec HetSheaf NC: 62.38 ± 0.40.
  - Freebase H2SGNN NC (card 24): 40.30 ± 17.06, with one bad seed.
  - The moved LP seeds (IMDB M–A for 5 methods, LastFM H2SGNN, DBLP A–P PSHGCN).
  - PDNS CSNN NC and LastFM CSNN LP: tuning done, seeds queued.
- **Close to done:** H-Pokec H2SGNN 36/40, OAG-CS HiNormer 31/40, ogbn-mag CSNN 24/40, ogbn-mag H2SGNN 19/40, H-Pokec ChebNetII 18/40, LastFM Hetero²Net ~30/40.
- **On track by the 12-11 cut-off:** H-Pokec GAT NC (7 trials in 24 h) and CSNN NC (9 in 24 h).

## 3. Problems found and their causes

- **H-Pokec GCN/GAT LP (and every H-Pokec U–U LP).**
  - The models do not crash. One LP epoch on the user–user graph takes about **3 hours** (W&B history: GCN epochs end at 6.5, 9.3, 13.7, 16.9, 20.0 and 22.2 h). GCN reached val AUROC 0.878 after 6 epochs.
  - The 24 h gpu_1 limit kills the trial, which W&B labels "crashed".
  - With the 500-epoch cap and patience 40, one trial needs at least about 40 epochs, i.e. 5 days or more.
  - Cause: an LP epoch passes over all training edges, with H2GB's CPU neighbour sampler on about 6 loader workers.
  - No per-epoch resume can fit 40 trials before the cut-off. Only a protocol change (fixed steps per epoch and a validation subset, as NC already uses) or dropping the row can fix it. That is a spec decision.
- **H-Pokec NC is slow (2–9 h per trial).**
  - Same CPU sampler.
  - Card A (dense one-hot → id lookup) gives the same values but only 1.19× speed.
  - Each epoch evaluates 64 subset batches against 32 training batches, and the final full val+test pass takes about 25 min.
- **Loader workers.** A gpu_1 task gets 8 CPU slots, so the hook gives about 6 workers; gpu_1 cannot give more. node_q gives 96 threads (46 workers) but is queued in the same all.q, needs a quarter node free, and costs 1.25× per hour. When checked (12-01 21:20), no node had a quarter free.
- **NSD/CSNN `euler` with d > 3 fails** (AssertionError) and costs a trial each time (CSNN H-Pokec NC lost 3 of 12). Card 25 fixes it on `wp-a` 03230a8, which is not merged: its full suite never ran after the lab closed.
- **`exceeds_24h` cells:**
  - a single trial does not fit 24 h: NSD on ogbn-mag, OAG-CS, OAG-Eng and H-Pokec NC; H-Pokec U–U LP for every method; H2S-NN PDNS (18/50);
  - HetSheaf PDNS seed 3 (10 tries) and ogbn-mag H2G-former seeds are killed at the limit.
- **IEEE-CIS-G HiNormer / H2SGNN / HetSheaf** always predict the majority class. This is a protocol issue, not a code bug.
- **MAGNN:** its own preprocessing is not wired for ACM/DBLP/IMDB, and the H2GB host-memory probe has not run. Not scheduled.
- **H2S-NN GC (MUTAG, PROTEINS, ENZYMES):**
  - never finished on the lab: MUTAG reached 6/100 at 2–14 h per trial on a 2080 Ti;
  - moved to TSUBAME on 12-01, then cancelled with the other H2S-NN work.
  - The state is kept on TSUBAME.
- **Priority:** TSUBAME lets a user lower job priority but not raise it. The baseline jobs set to −100 on 12-01 stay there.

## 4. What ops changed (chronological)

| When | Change |
|---|---|
| 11-28 | Card 24 merged by fast-forward (v3b = fe25277); Freebase H2SGNN rerun. Dashboard colour fix (P cells green). |
| 11-29 | H-Pokec rerun stopped; H2S-NN-first, then all H2S-NN v3b legs cancelled (author). Win-plan cards A–L written. |
| 12-01 21:10 | All holds released; driver restarted; lab cells moved to TSUBAME (LastFM, PubMed, GC; Hetero²Net LastFM resumed at 27/40). 9565207 released. |
| 12-01 21:30 | H2S-NN cancelled again (author): ops H2S-NN legs, LPL round 3, BOT round 2. BOT finals kept. Baseline priority −100. |
| 12-02 13:42 | Driver found dead; manual pass submitted the PDNS CSNN and LastFM CSNN seeds; cron installed by the author. |
| 12-02 23:45 | P cells back to paper values on the dashboard (`post_winplan.py`); dashboard v53. |

## 5. Decisions waiting for the author

1. **Points vs V4.** The V4 chain holds most of the deposit, so baselines cannot continue until V4 is reduced or points are added. This is for the author and the model session.
2. **Large-graph LP row** (H-Pokec U–U):
   - drop it;
   - report only the methods that finish, with "—" for the rest (spec 1.34);
   - or change the LP protocol (steps per epoch + validation subset).

   Switching to ogbn-mag P–P is not faster: it is also large, and all 13 of its cells are Deferred and never ran.
3. **H-Pokec NSD NC and the 4 homogeneous LP cells:** stop now (they cannot finish one trial in 24 h). Ops proposes "stop".
4. **Card A merge:** run its full suite on TSUBAME, then approve. That fixes the euler trial failures.
5. **H2S-NN GC row:** run on TSUBAME (about 350–450 points) or wait for v4.
6. **Deferred datasets** (53 cells): stay paused unless points allow.
