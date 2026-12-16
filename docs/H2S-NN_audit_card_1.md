# Audit card 1 (A1): input normalisation for HetSheaf on H2GB and H2SGNN on IEEE-CIS-G

Status: **proposal, needs the author's go.** Source: `docs/H2S-NN_audit_report_2026-12-16.md` §2, §3. Base: v3b `1feb708`
(baselines-only change, H2S-NN unchanged). Do not start any run before the author approves the scope (option A, B or C).

## Why
- HetSheaf's HGB chain (`src/baselines/adapters/hetsheaf.py:211-221`) is applied to the whole H2GB graph (`:666-668`, `:772`).
  Its `NormalizeFeatures` (shift by the global minimum, divide by the row sum) removes almost all variation from H2GB's signed
  dense embeddings (oag-cs paper features: std / mean |x| 0.64 → 0.0026); a linear probe on the output predicts one class.
- On IEEE-CIS-G, H2GB's own transform (`vendor/H2GB/H2GB/loader/master_loader.py:764`) already leaves near-constant rows (all
  values in [1.6e-4, 4.4e-4]); H2SGNN and HetSheaf, which have no input normalisation, predict all-negative in 40 of 40 trials.
  Z-scoring the target features with training statistics makes both learn within 12 epochs (H2SGNN val-subset Macro-F1
  0.476 → 0.555, HetSheaf → 0.665; VERIFIED-RUN, report §2).

## Change (smallest)
1. `src/baselines/adapters/hetsheaf.py`: a chain for the H2GB datasets, `h2gb_chain()` = `Constant(node_types=None)`,
   `ToUndirected()`, their `RemoveSelfLoops()`, `RemoveDuplicatedEdges()` (no `NormalizeFeatures`); `their_chain_on_graph`
   uses it on the H2GB NC path (`fit_h2gb_node_classification`) and the H2GB large-LP path. The HGB chain (`hgb_nc_transform`)
   stays for ACM, DBLP, IMDB, Freebase and the HGB LP tasks.
2. `src/baselines/minibatch.py`: `standardise_target_features(data, target, dataset)` (train-mask mean and std per column,
   std floored at 1e-12 → 1; applied in place to `data[target].x` only) and a module constant
   `STANDARDISED_INPUT = {"ieee-cis-g": {"h2sgnn", "hetsheaf"}}`; called by those two adapters' H2GB NC paths right after
   `h2gb_graph(bundle)` (HetSheaf: before its chain). No other method or dataset changes.
3. The record gets `input_standardised: true|false` and HetSheaf's `chain: "h2gb"|"hgb"`.
4. Docstrings: H-4 note in `hetsheaf.py`'s module docstring; the reason, with the measured numbers of the report.

Do not change: the shared loops, H2GB's loader or transform, any other adapter, `vendor/`, `t4_auto.py`.

## Tests (minimal)
1. `tests/test_audit_a1.py`: on a tiny synthetic `HeteroData` with signed features, `h2gb_chain` keeps `x` unchanged on the
   original columns (plus the constant column) and the HGB chain still normalises; `standardise_target_features` gives
   train-column mean 0 / std 1 and touches no other type.
2. One CPU forward of each adapter's H2GB NC path on a 2-batch subsample is not required (minimal-testing rule); the first
   trial of each cell is the smoke test.
3. Ops, read-only, before the reruns: does H2S-NN's input encoder on IEEE-CIS-G rescale its input (LayerNorm/BatchNorm or
   `feature_normalization`)? If not, H2S-NN's IEEE-CIS-G cell has the same problem: report to the model session before any
   H2S-NN decision (no H2S-NN change in this card).

## Cells and cost
Per-epoch times measured in the diagnostics on `gpu_h` (half H100); epochs per run from the existing finals and trials.
GPU-hours are DERIVED; convert to points with the rate ops measures for `gpu_1` (I did not verify it).

| cell | now (accuracy / Macro-F1, 5 seeds) | s / epoch (diag) | typical epochs | one run |
|---|---|---|---|---|
| HetSheaf IEEE-CIS-G | 90.1 / 47.8 (all-negative) | ~2 | 50–150 | ≤ 0.2 h |
| H2SGNN IEEE-CIS-G | 90.6 / 47.5 (all-negative) | ~14 | 50–200 | ≤ 0.8 h |
| HetSheaf oag-cs | 4.9 / 0.4 | ~38 (B 32, 8 layers) | 150–300 | 1.5–3 h |
| HetSheaf oag-eng | 7.3 / 0.7 | ~35 (B 32, 7 layers; UNVERIFIED) | 100–250 | 1–2.5 h |
| HetSheaf ogbn-mag | 25.2 / 5.0 | UNVERIFIED | 150–350 | ~2–4 h |
| HetSheaf H-Pokec | 62.4 / 62.4 | UNVERIFIED | 250–450 | ~3–5 h |
| HetSheaf PDNS (4 seeds, AI5) | 91.2 / 90.0 | UNVERIFIED | 50–200 | ~1–2 h |

**Options for the author:**
- **A. Re-tune the two IEEE-CIS-G cells (40 trials + 5 finals) and rerun the 5 finals of the other HetSheaf cells at their
  selected configurations with the new chain (no re-tune).** IEEE: ~8 + ~35 GPU-h; HetSheaf large finals: 5 cells x 5 seeds x
  ~2–4 h ≈ 50–100 GPU-h. Total ≈ 95–145 GPU-h. Caveat for the table: the large-cell configurations were selected on the broken
  input (footnote "configuration selected before the input fix").
- **B. Re-tune everything (40 trials per cell).** ≈ 40 x (one run) per cell: IEEE ~43 GPU-h, HetSheaf large cells
  ≈ 5 x 40 x 2–4 h = 400–800 GPU-h. Does not fit the deadline with the current queue; not recommended.
- **C. No rerun.** Print "—" with the footnote "did not train under our adaptation (App. X)" for the 7 cells (report §6).

Recommendation: **A**, IEEE cells first (cheap, settle the column), then the HetSheaf finals; C for any cell not finished by
the date the author fixes for Table 1.

## Spec
Draft text in `docs/H2S-NN_audit_spec_draft_2026-12-16.md` (item 1). Not applied.
