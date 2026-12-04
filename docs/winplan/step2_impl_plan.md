# Step 2A — Pre-Code Implementation Plan (v4-lean, zero GPU, no code written)

**From:** Claude Code (Executor) · **To:** Orchestrator · **Date:** 2026-12-04
**Order:** `docs/winplan/next_order.md` · **Base:** `v3b` = `fe25277` · **Branch for Step 2B:** new `wp-v4-lean` from `fe25277`.
**Status:** nothing in `src/` or `scripts/` was edited; no GPU job. Obsolete job `9682461` is cancelled and the V4 auto-finals cron line is removed (done at the author's order, noted in `V4/STATE.txt`).
All line numbers refer to `fe25277` unless marked `wp-v4`.

> **Discrepancy first (rule 3).** `docs/H2S-NN_v4_lean_plan.md` §1 lists **3** components (label reuse; multi-scale readout with `α1, α2, α3` including a mid-band `x_mid = x* − Ŝx*`; unified featureless encoder) and no LP head change. `next_order.md` §1 lists **4** components (A LP head, B label reuse, C readout with **2** vectors `α_low, α_high`, D hybrid featureless). This plan follows `next_order.md` (the later, more specific file). Q1 asks you to confirm.

## 1. Files, classes, lines to touch

Every new key is off by default; an off value must give the exact `fe25277` forward, state dict and config fingerprint.

### Config (all components) — `src/configs/config.py`
| What | Where |
|---|---|
| New fields in `ModelConfig`: `lp_shared_head=False`, `use_label_reuse=False`, `label_mask_rate=0.5`, `multiscale_readout=False`, `featureless_init="embedding"`, `emb_dropout=0.0`, `emb_weight_decay=None` | dataclass ends at L1440 (`log_weight_range_stop`) |
| Validation: `label_mask_rate ∈ (0,1)`, `emb_dropout ∈ [0,1)`, `emb_weight_decay ≥ 0`, `featureless_init ∈ {embedding, hybrid_d3}`; `emb_dropout`/`emb_weight_decay` ≠ off only with `hybrid_d3` | `ModelConfig.__post_init__` L1442 |
| `from_dict` defaults (`raw.get(key, off)`) | L1499–1532 |
| Fingerprint: a `V4_LEAN_KEYS` tuple of `(path, off value)`, stripped in `without_default_pack_keys` exactly like `REGULARISATION_PACK_KEYS` (L1789, L1825), so existing run fingerprints do not change | L1789–1835 |
| Refusals (like `FULL_BATCH_NC_ONLY_KEYS`, L1795): `use_label_reuse` ≠ off with mini-batch NC, GC, LP is a **no-op on LP/GC** per order — I propose to *warn-ignore* on LP/GC and *refuse* on mini-batch NC; `hybrid_d3` refuses mini-batch/`scope_index` (wp-v4 pattern, `encode()` L726) and GC (no single message graph) | `build_*_model` / `encode()` |

### Component A — `lp_shared_head`
- `src/models/link_readout.py` `LinkPredictionReadout.__init__` (L38–58): new arg `shared_head: bool=False`. If True: `self.endpoint_projection = nn.Identity()` (no parameters), and `relation_matrices` is `torch.empty(R,d,d)` + `nn.init.xavier_normal_(…, gain=1.414)` — **the same call as `src/baselines/heads.py:45-46` on a `(R,d,d)` tensor, so fan computation is identical**. Off: untouched code path.
- Requires `input_dim == d`: refuse together with `ablation.ego_head` (2d) and arm `instance_features` (d+d). `h0_only_readout` is d, allowed.
- `src/models/h2snn_model.py` L506–520 (`LinkPredictionReadout(...)` construction): pass `shared_head=model_config.lp_shared_head`.
- `forward` (L60–70) needs no change (`Identity` returns `z`).
- NC/GC: key is a no-op (LP head only).

### Component B — `use_label_reuse` / `label_mask_rate` (full-batch NC only)
- `src/data/structures.py` `PreparedH2SData` (L75–110, slots dataclass): new field `label_input: torch.Tensor | None = None` (shape `[N_target, C]`, float); **also add it to `.to()` (L118–140), which lists fields explicitly**.
- `src/models/node_encoder.py` `TypeSpecificNodeEncoder`: new `label_dim: int=0`; if >0, `self.label_encoder = nn.Linear(label_dim, hidden, bias=False)` with `weight.zero_()`; `forward(..., label_rows: Tensor|None)`: for every type's `encoded` the sum is `encoded = LN(…) + q_t [+ W_label y]` before `self.activation` (L121–126). Only the **target type** rows receive a non-zero `y`; I implement by building a full `[N, C]` zero tensor `label_full` (`label_full[data.target_indices] = label_input`) in the model and passing `label_full[mask]` per type → no per-type code duplication.
- `src/models/h2snn_model.py`: ctor L430–440 passes `label_dim=num_classes if use_label_reuse and NC else 0`; `encode_nodes` (L652) and `encode()` (L726–745) gain optional `label_full`; `forward` (L934) builds `label_full` from `data.label_input` / `data.target_indices`. `ModelDims` needs `num_classes` (check `from_prepared_data` L118; the NC builder already knows `data.num_classes`).
- `src/trainers/trainer.py`:
  - `__init__`/`fit` (L136): if on, build the static **eval** tensor once: zeros `[N_target,C]`, rows of all `target_train_mask` nodes filled with their labels (one-hot for single-label, the float multi-hot for IMDB), and attach to `prepared_data` via `dataclasses.replace` **before** `build_eval_draws` (L99) so `_extra_eval_draws` (built with `replace(prepared_data, …)`) and `training_draw` (L123) inherit it.
  - `_train_epoch` (L265): draw `m = torch.rand(n_train) < label_mask_rate` (guard ≥ 1 masked node: force one random node if none), build `label_input` with `train[~m]` filled, `train[m]` + val + test zero; call `self.model(replace(data, label_input=…))`; pass loss mask = `train[m]` instead of `data.target_train_mask` to `_compute_metrics` (L363; its `target_mask` argument is a `[N_target]` bool, so I pass a new bool built from `m`).
  - `_eval_epoch` (L351), `averaged_eval_logits` (L321): unchanged — they receive `data` whose `label_input` is the eval tensor.
  - RNG: the mask draw uses a dedicated `torch.Generator(seed + epoch)` on the data device so the global RNG stream (and thus the off path) is not touched.
- LP/GC: no-op (the key is read only in the NC trainer/builder).

### Component C — `multiscale_readout`
- `src/models/h2snn_model.py`: ctor (near L506, where `representation_dim` is set): `self.alpha_low = nn.Parameter(torch.ones(d))`, `self.alpha_high = nn.Parameter(torch.zeros(d))` only when on (so off = identical state dict).
- `_encode_anchored` tail, L915–916: after `x_star = y_star[:num_nodes]`, if on: `x_high = (h0 − x_star) / tau_attached` and `x_star_rep = alpha_low * x_star + alpha_high * x_high`; `parts = [x_star_rep]` replaces `[x_star]` (`EncodedState.x_star` stays the raw `x*`, used by diagnostics and `last_solve_state`). One extra `d`-wide elementwise op, no solve, no matvec.
- Same `representation` goes to `readout` (NC L953), `link_readout` and `graph_readout`, so the key acts identically on NC/LP/GC.
- Refuse with `ablation.ego_head`, `h0_only_readout`, arm `instance_features` (they change what `parts` contains; Q3).
- Note: at init `z == x*` **bit-exactly** (`1·x* + 0·x_high` → same float because `0·x_high` is exactly 0 unless `x_high` is inf/NaN, and `x*·1.0` is exact); I will test `torch.equal`.

### Component D — `featureless_init="hybrid_d3"`, `emb_dropout`, `emb_weight_decay`
- **Reuse `wp-v4`, not copy-edit:** cherry-pick from `origin/wp-v4` the file `src/data/featureless_features.py` (pure function `structural_features(edge_index, edge_type, R, node_type, T)` → `[N, 2R+T+1]`, z-scored; unchanged, tested in `wp-v4:tests/test_v4_structural.py`) and the `set_structural_graph` / `_structural_inputs` cache logic (`wp-v4:h2snn_model.py` L775–790) — **only those two pieces**, not V1/V2/V3/V4b (order §header).
- `node_encoder.py`: new args `featureless_init`, `structural_dim`, `emb_dropout`. For a featureless type (`type_dim == 0`) under `hybrid_d3`:
  `encoded = LN_struct(Linear_struct(S[mask])) + dropout(LN_emb(Emb_t[local_id]), emb_dropout) + q_t` → GELU → encoder dropout. `LN_emb(Emb_t)` is the **existing** `identity_embeddings[t]` (`Embedding+LayerNorm`, L84–91); `Linear_struct+LN_struct` is the `wp-v4` `encoders[t]` for `structural_d3`. `encoder_dropout` is the existing `self.dropout` (L93, L126).
  `emb_dropout` is skipped at 0 (no RNG drawn) like `input_dropout`.
- `h2snn_model.py` ctor L423–440: **all-featureless graphs (Freebase, LastFM: `dims.in_channels == 0`) currently use a plain `nn.Embedding` (`identity_embedding`, L427) with no LayerNorm and no type embedding.** Under `hybrid_d3` they must go through `TypeSpecificNodeEncoder` (`wp-v4` L32–59 does this for `structural_d3`). This is the one place where `hybrid_d3` changes the Freebase architecture beyond the key itself (Q4).
- Structural graph: set in `encode()` (L726) before the encoder call, exactly where `wp-v4` does (L896): **NC** = `data.edge_index/edge_type` (the fact graph; NC has no held-out edges); **LP** = `data.edge_index/edge_type` of the `PreparedLinkPredData`, which `link_prediction_trainer.py:189–190` states is *built from training positives only*; val/test positives never enter. The cache is keyed on `edge_index.data_ptr()` so it is computed once per run on CPU (scipy), not per epoch; `resample_paths` redraws only `face_groups`, not `edge_index`. Test T4 below proves the LP no-leak property with a fixture.
- `emb_weight_decay`: see §2.

## 2. Parameter groups — `src/builders.py` `build_parameter_groups` (L46–55)

| Parameters | Group | Why |
|---|---|---|
| `alpha_low`, `alpha_high` | **scalar group**: add to `H2SNN.scalar_parameters()` (L640) → `lr × optim.scalar_lr_scale (=10)`, `weight_decay=0` | in the base group the default weight decay would pull `alpha_low` from 1 toward 0 and `alpha_high` is better unregularised; the scalar group is already the home of τ, `b` of g, `log w_f` (no decay). Cost: effective lr ×10 on the α's — **Q5** (alternative: a third no-decay group at base lr). |
| `Embedding.weight` of every `identity_embeddings[t]` (and nothing else) | **new third group** when `emb_weight_decay is not None`: `lr = optim.lr`, `weight_decay = emb_weight_decay` | order: "own group, base lr". Must be removed from `others` by id (as `scalar_ids` is). Off (`None`): not split, so the optimizer is bit-identical. |
| `LayerNorm` inside `identity_embeddings`, `Linear_struct`, `LN_struct`, `label_encoder` | base group (default decay) | not specified otherwise |

`build_optimizer` (L58+) and any code that assumes exactly two groups (resume, `A3.3 --resume` checkpoint of optimizer state) must be checked; a third group only exists when the key is set, so default checkpoints are unaffected.

## 3. `structural_d3` on LP and NC without duplication or leak

| Task | Graph passed to `structural_features` | Leak status |
|---|---|---|
| NC (ACM, DBLP, IMDB, Freebase) | fact graph `data.edge_index` | no held-out edges exist; label reuse does not touch it |
| LP (IMDB M–A, LastFM) | `PreparedLinkPredData.edge_index` = training positives only | val/test positives absent by construction (comment L189–190); verified by test T4 |
| IMDB M–A: `actor`/`keyword` | one relation each → D3 collapses to ≈ degree + constants; `emb` branch (`LN_emb(Emb_t)`, `emb_dropout`) is what keeps node identity | this is the point of D; a flag for Q6 is the width of `d` vs `emb_dropout` |

One shared function (the `wp-v4` helper) serves both; `encode()` is the single call site for NC, LP and GC-free, so no second copy.

## 4. Bit-identity and `tests/test_v4_lean.py` (minimal, per author's "minimal testing" rule; synthetic fixtures `td1_fixtures`/`partP_freebase_fixture`)

Bit-identity claim: with all seven keys off, (a) state-dict keys and shapes equal `fe25277`, (b) forward logits `torch.equal`, (c) `dataclass_to_dict`→fingerprint payload after `without_default_pack_keys` equals the `fe25277` payload. New code is guarded by `if flag:`; no new RNG draw when off.

| # | Test | Asserts |
|---|---|---|
| T1 | all-off identity | state-dict key set/shapes equal a model built from `fe25277` config; logits `torch.equal` on an NC fixture and an LP fixture; fingerprint payload unchanged |
| T2 | A | `lp_shared_head`: no `endpoint_projection` params; `relation_matrices` init stats equal `baselines.heads` init for the same seed (same call); `dot` and `distmult` score = `z_i·z_j` / `z_iᵀ W z_j` computed by hand; refuses `ego_head` |
| T3 | B leak-free | built `label_input`: rows of masked-train, val, test are exactly 0; unmasked-train rows equal their labels; loss mask ⊂ train and disjoint from the label rows; ≥ 1 masked node on a 2-node train set; mutating val/test labels changes eval `label_input` and eval logits by exactly 0.0; mutating a *masked* train node's label changes its input by 0 (no self-label leak) |
| T4 | D no-LP-leak | on an LP fixture, the structural features used equal `structural_features(train-positive graph)`; adding val/test positives to the held-out sets does not change them |
| T5 | C init + sanity | at init `representation == x*` (`torch.equal`); with `alpha_high` set to 1, `alpha_low` to 0: `z·τ ≈ h0 − x*`; and `‖(I+τŜ)x*−h0‖/‖h0‖` of the solved system ≤ solver tolerance (guards the Prop. 11 identity the readout relies on) |
| T6 | param groups | `alpha_*` in the scalar group only when C on; embedding weights in their own group with `emb_weight_decay` only when set; every parameter in exactly one group |

I will run only `tests/test_v4_lean.py` plus the existing off-path identity tests for the touched modules (`test_card23.py`, `test_anchored_solve.py`), not the full suite (ops runs the final suite on merge).

## 5. Edge cases, blockers, questions

| # | Question / risk | What I need |
|---|---|---|
| Q1 | Spec source: `next_order.md` (A,B,C-2-vectors,D) vs `H2S-NN_v4_lean_plan.md` (3 components, 3 α vectors with a mid-band `x_mid = x* − Ŝx*`). | Confirm: `next_order.md` governs; mid-band dropped (it needs an extra Ŝ matvec, forbidden by the C spec "zero extra matvecs"). |
| Q2 | **B: label enters `h0`**, and `h0` also feeds the map MLPs, the path gate `g` and the anchor (`geometry_inputs`/`path_inputs` return `h0`). So labels shape geometry and path weights, not only the node state. Also: at *training* time each node's `x*` mixes 50 % of its neighbours' labels; at eval 100 % (standard UniMP shift). | Confirm that this is intended (alternative: add the label term only to the anchor, not to the geometry input — larger change, not specced). |
| Q3 | **C: τ gradient.** `tau` in the tail (L916) is `.detach()`ed for `AnchoredState`. `x_high = (h0−x*)/τ` can use the attached `self.tau()` (τ then gets an extra gradient route) or the detached one. Also division by τ amplifies solver error `tol/τ` when τ is small; the order says "exact by Prop. 11" only for a converged solve (training uses the tolerance schedule). | Specify attached vs detached τ. I propose attached (τ is also in the scalar group) unless you object; T5 reports the measured residual so you can see the size of the noise. |
| Q4 | **D on all-featureless graphs (Freebase, LastFM)** switches from plain `nn.Embedding` (no LN, no `q_t`, no encoder dropout) to `TypeSpecificNodeEncoder`. That changes Freebase's baseline encoder even with `emb_dropout=0` — intended? Also: does the order's `LN_struct(W_struct(·))` + embedding branch apply to **featured** types too? I assume **no** (featured types unchanged). | Confirm both. |
| Q5 | α learning rate: scalar group ×10 lr, or base lr with no decay (extra group)? | Pick one. Default in this plan: scalar group. |
| Q6 | `emb_weight_decay`: only the `Embedding.weight`, or also the LayerNorm after it? Plan: `Embedding.weight` only. Note the LN after the embedding largely cancels weight-decay shrinkage in scale (it renormalises), so decay mostly changes direction drift; the effect may be small. | Confirm scope. |
| Q7 | B in multi-label IMDB: input is the multi-hot float, loss is BCE on masked train rows (same as now). B and `data.eval_draws>1`, `ema_decay`, `checkpoint_smoothing` (card-23 pack): all keep working because `label_input` rides on `prepared_data`. Train-split *metrics* (if logged on `target_train_mask` under eval) see their own label as input and will be optimistic; I will not log train accuracy for B runs unless you want it. | None unless you object. |
| Q8 | Mini-batch NC (large graphs, e.g. ogbn-mag, H-Pokec) and GC: B refused / ignored, D refused (wp-v4 pattern). The order says one unified model; these cells then run without B/D. | Confirm acceptable, or tell me to specify them. |
| Q9 | `wp-v4` also contains the leak test for `structural_d3` (`tests/test_v4_structural.py` L76–109); I will port the LP-no-leak assertion into T4 instead of cherry-picking the file. | — |

**Cost estimate for Step 2B coding:** 7 files touched (`config.py`, `structures.py`, `node_encoder.py`, `h2snn_model.py`, `link_readout.py`, `trainer.py`, `builders.py`) + 1 new helper file + 1 test file; no solver or kernel change.

**STOP.** Waiting for Orchestrator approval and answers to Q1–Q8 before any code.
