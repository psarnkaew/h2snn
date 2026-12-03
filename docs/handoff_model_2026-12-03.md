# Handoff: model session, H2S-NN v4 (2026-12-03)

**Written for:** the new Claude Code model session (another account) that continues this work.
**Read in this order:**
1. this file;
2. `docs/working_preferences.md`;
3. the memory index (MEMORY.md, entries from `v4-card-verification-2026-12-01` on);
4. the cards listed in §3.

## 1. Your role
You are the **model session** (design + spec owner) in the worktree `/mnt/data/peeradon/h2snn-design`, branch `design-docs`.
- **You own:** the spec (`docs/H2S-NN_methodology_spec.md`, now **1.35**), cards, reviews of coding-agent work, and the v4 freeze decision with the author.
- **You never:** write method code yourself, or move `v3b` without the author's approval.
- **The ops session** (TSUBAME campaign, baselines) is a separate Claude session. It messages you about spec wording. Answer on substance, but write spec text only after the author confirms in your own session.
- **Reply to the author in Thai,** short and plain, tables first. Cards and prompts are in English.

## 2. Binding decisions (author)
- **Validation selects everything.** Exception (author, 2026-12-02): finals also run the **test-selected** trial, always labelled "test-selected" and shown next to the val-selected one. Only val-selected numbers feed the decision rules and the gate.
- **Model v4 is ONE architecture for every dataset and task.** No per-dataset variants. Hyperparameters are tuned per cell.
- **Tuning protocol** (= `scripts/run_h2snn_wandb_tuning.py`):
  - one trial = seed 0 only;
  - 100 trials;
  - the best trial then runs seeds 0–4.

  Do not use multi-seed trials (an earlier mistake, corrected by the author).
- **Spec 1.35 AI1:** H2S-NN `d` ∈ {16, 32, 64, 128, 256} on every cell (= the baselines' HIDDEN grid).
- **Tuning cut-off:** 2026-12-11 00:00 JST (AH2).
- **"Best baseline" in our result tables = the best of OUR OWN runs** (tuned cells and card PUB re-runs, 5 seeds), not paper values (author, 2026-12-03). Whether the paper's Table 1 also switches from "P = paper value" is still open.
- **Labels as input:** allowed (11-29), not yet used in v4.

## Author decision 2026-12-03: structural input is part of the model
If `featureless_init: structural_d3` is adopted, it is **a component of H2S-NN itself**: the input encoder for featureless node types.
- **Every dataset and task:** HGB NC/LP, Freebase, H2GB (mini-batch included) and GC (a no-op where every type has features).
- **The paper** states it in the method section. It is not a per-dataset option, and it is not given to the baselines (they keep their own published inputs).
- **Consequences:**
  - the v4 freeze card must add mini-batch support (features computed once on the full training graph; the LP message graph only);
  - the fairness note becomes a method statement, not an open question;
  - an arm with `structural_d3` competes under the same §4 rule as every other arm.

## 3. Where the work is
- **Code:** branch `wp-v4`, worktree `/mnt/data/peeradon/h2snn-wpv4`, base v3b `fe25277`.
  - Options: `sheaf_stalk_dim` (V1), `geom_dropout` (V2), `featureless_init` / `featureless_anchor_weight` (V3), `num_solves` (V4b).
  - Off by default and bit-identical (same-node golden/mb0/state xcheck).
  - Tuner: `scripts/run_h2snn_v4_tuning.py`.
- **Cards** (`docs/winplan/`):
  - `card_V4.md`: Stage 1 (done; report `docs/winplan_report_V4.md` on wp-v4, and `docs/H2S-NN_v4_stage1_report.md`);
  - `card_V4_stage1b.md`: tuned comparison; read every dated section;
  - `card_V4_diag.md`: the current card (Phase 1 finals + resubmits + diagnostics A/C; Phase 2 structural input V4-S; Phase 3 report).
- **Analysis dir:** `/mnt/data/peeradon/h2snn-analysis/winplan_2026-11-29/V4/`.
  - **`STATE.txt` is the source of truth** for jobs, shas and next commands.
  - Sweeps: `tune4/`. Status: `python tune4/tune_status.py $WP/V4/tune4` on TSUBAME. Driver: `tune4/finals_and_report.sh status|finals [--force]|report|gate <ARM>`.
- **TSUBAME:** `ssh t4`; define `W=${HOME/home/work}` in every remote command. Never print the login, group or paths. The toolkit is in `/mnt/data/peeradon/h2snn-analysis/winplan_2026-11-29/bin/`, and the rules are in `docs/winplan/README_rules.md`.
  - Avoid long held job chains: they lock a point deposit, and that is why the V4 chain was cancelled on 12-03.
- **The coding agent** of the old session dies with that session. Start a new one (Agent tool, Opus) with the prompt in §6 when work remains.

## 4. Results so far
**Stage 1** (untuned, at v3b's config): no v4 arm beat v3b. V1 alone was worse on every cell.

**Stage 1b** (tuned; seed-0 test of the val-best trial; 2026-12-03 14:38):

| Cell | T-control (v3b re-tuned) | T-V4b | T-V1V4b | T-all (V1+V2+V3+V4b) | Best baseline, our runs |
|---|---|---|---|---|---|
| ACM | 92.62 | **94.10** | 93.76 | 93.39 (42/100 trials) | SeHGNN 93.13 (PUB) |
| DBLP | 94.26 | 93.86 | **94.87** | 93.68 | H2SGNN 94.87 (PUB) |
| IMDB | **65.59** | 63.66 | 64.49 | 64.82 | SeHGNN 67.56 (PUB) |
| IMDB M–A LP | 72.66 | 72.17 | 71.73 (55/99) | **75.25** | PSHGCN 78.86 (tuned) |

- These are single-seed values. Wait for the 5-seed finals.
- T-V2 and T-V3 were dropped before tuning (points).
- Also check the tuned baselines in Table 1 for anything above the PUB numbers.

**Diagnosis so far** (the author asked why the model does not improve):
1. The parts that move the numbers are generic: dropout, `d`, loss, input features. Sheaf-map changes tie: S2 ≈ full, and map rank has no effect.
2. A single low-pass solve may be the wrong bias for IMDB (heterophily) and LP.
3. The winners have levers we lack: SeHGNN's label propagation on IMDB; PSHGCN's width / distmult / strong weight decay on LP.
4. Validation noise is high: ACM has 181 validation nodes, and seed noise is ±1.5.

Points 1 and 4 were measured. Points 2 and 3 are inferred; diagnostics A and C test them.

## 5. Open items for the author
1. The paper's Table 1: our runs or paper values for the P cells.
2. Fairness of structural input (V4-S): the baselines do not get it.
3. Spec AI4 (IEEE-CIS-G: weighted CE [1, 5] for every tuned method, H2S-NN included). Agreed with ops in substance; waiting for the author's OK before it goes into the spec.
4. HetSheaf PDNS: 4 of 5 seeds with a footnote (agreed; no spec change).
5. NSD on the 5 large NC cells: paused. Card GS (GPU sampler) failed, so they will probably be "—" at the cut-off unless ops' card SI speed-up works.
6. `test_partO_reload`: a suite-only failure, to re-check before any merge of wp-v4.
7. v4 freeze: choose ONE arm by card V4 §4 (val-selected 5-seed finals vs T-control), then run the gate (`no_path_cells` / S2 / `endpoints`), then the author decides.

## 6. Prompt for a new coding agent (if the old one is gone)
```
You are the coding agent for H2S-NN cards V4 Stage 1b and V4-diag. Read, from design-docs (git -C /mnt/data/peeradon/h2snn fetch origin design-docs; git show origin/design-docs:<path>): docs/winplan/README_rules.md, docs/winplan/card_V4.md, docs/winplan/card_V4_stage1b.md (all dated sections), docs/winplan/card_V4_diag.md. Then read /mnt/data/peeradon/h2snn-analysis/winplan_2026-11-29/V4/STATE.txt: it lists the jobs, shas and next commands. Work in /mnt/data/peeradon/h2snn-wpv4 on branch wp-v4 only. TSUBAME: ssh t4, W=${HOME/home/work} inside every remote command, never print logins, groups or paths. Validation selects; test-selected finals are labelled; one architecture for every dataset. Short jobs only (no long held chains). Commit per unit, push wp-v4 only, update STATE.txt after every unit. Never touch v3b, the spec, vendor/ or ops jobs. Do not poll in loops: when waiting on jobs, hand off with job ids, expected end times and next commands. Stop and report on any default-path test difference, card ambiguity, or a gate STOP.
```

## 7. Update 2026-12-03 late (supersedes §5 items 3–5 and the §6 prompt's "Stage 1b only")
**Done since the first version of this file**
- **Spec 1.36** (design-docs c841375): AI4 (IEEE-CIS-G weighted CE [1, 5] for every tuned method, H2S-NN included, adopted after results); AI5 (HetSheaf PDNS seeds 0, 1, 2, 4 + footnote); AI6 (MAGNN N/A (OOM) on ogbn-mag, oag-cs, oag-eng, H-Pokec, IEEE-CIS-G NC); AI7 (**freeze = v3b `1feb7087b0f77cc65012dde5d36edc5756125da5`**, baselines-only diff). AI2 (GPU sampler) and AI3 (NSD large NC) were withdrawn. NSD on the 5 large NC cells is reopened by the ops session; AH2 still applies.
- **Author decisions** (in cards or memory):
  - T-V2 and T-V3 dropped before tuning (points);
  - T-V1V4b ACM stopped at 40/99 trials;
  - **"best baseline" in every table = the best of OUR OWN runs** (card PUB re-runs + tuned cells; ACM SeHGNN 93.13, DBLP H2SGNN 94.87, IMDB SeHGNN 67.56, IMDB M–A LP PSHGCN 78.86);
  - **if `structural_d3` (structural input for featureless node types) is adopted, it is part of H2S-NN on every dataset and task**, stated in the method, not given to the baselines; the freeze card must then add mini-batch support;
  - T-control stays as the §4/gate control, and the headline table also shows the best own baseline.
- **Points:** V4 used about 456 GPU-hours in 3 days (qacct: one gpu_1 task = slots 8 = 8 CPUs, 1 GPU; multiply wallclock by 1, not 8). At the 0.2 point/GPU-h rate the agent quoted (unverified) that is about 91 points. The ops baseline runs are the larger consumer (not measured). Avoid long held job chains: they lock a point deposit.

**Where V4 stands (check on TSUBAME; it will have moved)**
- Sweeps at their cap and with finals submitted (9666189, finished): T-control ×4, T-all DBLP/IMDB/IMDB M–A, T-V4b DBLP/IMDB/IMDB M–A, T-V1V4b DBLP.
- Resumed sweeps (9666191 → 9666192): T-all ACM, T-V4b ACM, T-V1V4b IMDB and IMDB M–A. Their finals still need `finals_and_report.sh finals` when they reach their cap, and `--force` at the cut-off (2026-12-11 00:00 JST).
- 9666235: finals of T-V1V4b ACM (stopped at 40/99, label it).
- 9666199 (finished, **not read yet**): diagnostics A (`no_path_cells`, S2) and C (`h0_only`, low fixed τ) on T-control's val-selected configs, seeds 0–4. The low-τ run uses `tau_init` 0.1 with `scalar_lr_scale` 1e-9, which also freezes g's bias, so use `h0_only` as the main smoothing test. Reading rule in card_V4_diag.md Phase 1 item 5.
- Structural arms T-controlS and T-allS (code `88c0e9be…` on wp-v4; check xcheck4 passed, job 9666223): sweeps created, jobs 9666227 → 9666229; T-controlS had 11, 19 and 33 trials on ACM, DBLP and IMDB at 20:46, T-allS none.
- Seed-0 test numbers (val-best trial) at 14:38: ACM T-V4b 94.10 and T-V1V4b 93.76 vs T-control 92.62; DBLP T-V1V4b 94.87 vs 94.26; IMDB T-control 65.59 best; IMDB M–A LP T-all 75.25 vs T-control 72.66. All single-seed: wait for the 5-seed finals.

**Next for you, in order**
1. Read `V4/STATE.txt`, run `finals_and_report.sh status`, check the queue.
2. Read diagnostics A and C (9666199). Report whether `no_path_cells`/S2 tie T-control and whether `h0_only` helps IMDB or LP.
3. Run finals for each sweep as it reaches its cap; at the cut-off use `--force`.
4. `finals_and_report.sh report`, then the §4 rule (control = T-control val-selected 5-seed finals, arms T-V4b, T-V1V4b, T-all, T-controlS, T-allS), then the gate only if a candidate exists.
5. Bring the author the table: per cell, val-selected and test-selected (labelled) 5-seed val/test, T-control, wave-C control, best own baseline with its source.
6. v4 freeze card (mini-batch support for structural_d3 if adopted; H2S-NN IEEE-CIS-G with weighted CE under AI4) only after the author picks the architecture.

**Still open for the author:** Table 1 in the paper (own runs vs paper values for the "P" cells); whether PSHGCN ACM seed 0 (collapse, 78.36 on 5 seeds, 93.70 on 4) counts; `test_partO_reload` suite-only failure before any wp-v4 merge.

## 8. Update 2026-12-04 (model session, new account)
- **Spec 1.37** (author "เห็นด้วย" 2026-12-04): AJ1 epoch time limit + cell status OOT (tuned baselines only; printed `OOT`, not ranked); AJ2 freeze = v3b `999ec89` (epoch-limit, suite 1,038 OK at 29e0317; src diff baselines + wandb_campaign only; H2S-NN model unchanged); AJ3 Hetero²Net IEEE-CIS-G BatchNorm failures stay failed trials (no grid change).
- **V4 state:** diagnostics A/C done (docs/winplan/v4_diag_report_2026-12-03.md; S2 "fires" only if "ties" tolerance ≥ 0.56, author to define; smoothing rule does not fire; no_path_cells worse everywhere, DBLP −5 is mostly early stopping). Interim table: docs/winplan/stage1b_interim_2026-12-03.md (not final). No §4 candidate yet.
- **Auto finals:** lab cron */30 → `V4/tune4/auto_finals_once.sh` (finals at cap; `--force` from 2026-12-11 00:00 JST; off 2026-12-14; marker `.finals_submitted` 36 h; never runs the gate). Stop: delete the line in `crontab -e`. Log `V4/tune4/auto_finals.log`.
- **Finals driver** uses sha 88c0e9b for T-controlS/T-allS and 21d560c for the other arms. stage1b_report.py now puts the S arms in §4.
- **Open for the author:** tolerance for "ties" (S2); Table 1 P cells (own runs vs paper values); PSHGCN ACM seed 0; `test_partO_reload` before any wp-v4 merge; points balance check with ops.
