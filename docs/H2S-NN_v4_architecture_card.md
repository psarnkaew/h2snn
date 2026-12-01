# H2S-NN v4 Architectural Diagnostic & Redesign Card (Model Session Brief)

**Prepared:** 2026-12-01  
**Target Role:** **Model Session** (owns model architecture, mathematical soundness, methodology spec, pre-registration, model-change cards, coding-agent review, and v4 freeze; distinct from the **Ops Session**, which manages TSUBAME campaign execution and baseline reruns).  
**Base Code Commit:** `v3b` = `fe2527744a22260ca2d5728a2f1ba3867ac37e3e` (card 24, spec v1.34).  
**Working Branch (for coding agent):** `wp-v4` branched from `fe2527744a22260ca2d5728a2f1ba3867ac37e3e` in a new worktree `/mnt/data/peeradon/h2snn-wpv4`.  
**Execution:** TSUBAME `gpu_1` (H100) only — the lab cluster is closed to this project (`docs/winplan/README_rules.md`).

---

## 0. Scientific Integrity & Scope Guardrails (Binding)

1. **No test-set tuning (hard ban).** Selection, screening, and every design decision use **validation** only (multi-seed validation mean). Never use `BOT` (test-objective Bayesian tuning) or any test-selected configuration to pick variants or report results.
2. **No asymmetric protocol hacks.** Keep the shared evaluation protocol and shared LP head (`spec v1.22 W2`) unchanged in Stage 1 so every measured gain comes strictly from H2S-NN's encoder architecture. Do not introduce H2S-NN-only ensembling or test-set tweaks.
3. **Bit-identical defaults.** Every new config option must be **off by default** and bit-identical to `fe25277` (existing `test_v3b_golden.py`, `mb0` compares, and sweep fingerprints must remain unchanged).
4. **Core-thesis gate before scaling.** Do not launch 100-trial sweeps or full H2GB campaigns until the v4 candidate passes the **Stage 1 Ablation Gate** (`full` vs `no_path_cells`, `full` vs `S2` identity maps, `full` vs `endpoints`). If core components still fail to beat their controls after architectural repair, **stop and discuss with the author**.

---

## 1. Diagnosis: Why v3-B Hits a Hard Ceiling (First-Principles Summary)

Extensive tuning (>550 trials across win-plan cards + `BOT`) proved that hyperparameter search cannot move v3-B past its ceiling (`docs/winplan_status_2026-11-30.md` §3). Five coupled architectural bottlenecks explain all observed failure modes:

1. **Bottleneck A — $R_r R_r^\top = I_{d-4}$ cancellation on symmetric meta-paths (94–98% dead dimensions):**
   - In v1.25 TD-1, $F_{u \triangleleft e} = I$ and $F_{v \triangleleft e} = R_r \exp(U_r C_e U_r^\top)$ with fixed rank $m = 4$ ($U_r \in \mathbb{R}^{d \times 4}$, $C_e \in \mathfrak{so}(4)$).
   - On any symmetric 2-hop meta-path such as `P1 --author--> A7 --paper--> P9` (or `M-A-M`, `A-P-A`, `P-S-P`), the forward hop applies $R_r \exp(U_r C_{e_1} U_r^\top)$ and the reverse hop applies $\exp(-U_r C_{e_2} U_r^\top) R_r^\top$. On the $(d-4)$-dimensional orthogonal complement $U_r^\perp$, the relation frames cancel identically: $R_r I_{d-4} R_r^\top = I_{d-4}$.
   - For self-inverse relations ($\rho(r) = r$), $R_r = I$ already, so $d-4$ dimensions are exact identity maps even at 1 hop.
   - At $d \in \{64, 128, 256\}$, 93.8%–98.4% of the stalk has an identity transport on symmetric meta-paths. Card F's `k = 4` sheaf channels at `d = 256` still had block width `256/4 = 64` with `map_rank = 4`, so 93.75% of every block had an identity transport (verified on `wp-f` 9fa1cb2, 2026-12-01).
   - **Correction (model session, 2026-12-01, against evidence):** these dimensions are not "dead". They do relation-blind PPR smoothing, which suits homophilous cells such as ACM. The cancellation is a **hypothesis** for the heterophilous and LP cells, not an established cause:
     - Card H tried `map_rank` 8 and 16 (seed 0, TSUBAME, fe25277; val Macro-F1 vs the control re-run). The differences are within seed noise (±0.7 DBLP, ±1.5 IMDB):
       - ACM: 94.93 / 94.34 vs 94.39;
       - DBLP: 95.66 / 95.10 vs 94.80;
       - IMDB: 66.74 / 68.08 vs 67.76.
     - D3 (`S2` ≈ `full` on ACM) agrees with relation-blind smoothing being enough on ACM. It does not show that the maps fail where heterophily matters.
     - V1 is therefore tested as a hypothesis. Its expected gain is on IMDB NC and IMDB M–A LP, not on ACM.

2. **Bottleneck B — Heavy `encoder_dropout` (0.91–0.95) blinds the edge-map MLP and face scorer $g(\xi_f)$:**
   - In `node_encoder.py`, `encoder_dropout` is applied to $h_0$ to stop the linear anchor path from memorizing training labels (`ACM` best: 0.926, `DBLP`: 0.910, `IMDB`: 0.932; `docs/winplan/report_H_phase1.md`).
   - That **same 93%-zeroed $h_0$** is fed into $(C_e, a_e) = \text{MLP}([h_u, h_v, \zeta_r])$ and $g(\xi_f)$ (which concatenates $\ell + 1$ nodes' $h_0$). During training, both the sheaf geometry and the WISP face weights receive mostly dropout noise.

3. **Bottleneck C — Strong anchoring ($\lambda = 1$) conflicts with free `nn.Embedding` on featureless node types:**
   - Across all benchmarks, H2S-NN succeeds when both endpoints have raw features (`ACM P–P LP`: 95.93, win) and collapses when node types are featureless `nn.Embedding` tables:
     - `Freebase NC` (all featureless): 24.52 → **53.50 (+29.0, win)** once Card D replaced `nn.Embedding` with structural features.
     - `DBLP A–P LP` (`Author` featureless per `F17`): −1.8 behind NSD.
     - `IMDB M–A LP` (`Actor` featureless per `F17`): **−8.3 behind PSHGCN** (70.55 vs 78.86; train AUROC 0.96, val 0.68–0.70).
   - Cause: The anchor term $\frac{1}{2}\|x_v - h_v\|^2$ forces $x_v^\star$ to stay glued to $v$'s memorized `nn.Embedding` row instead of letting harmonic sheaf diffusion infer $v$'s representation inductively from its featured neighbors.

4. **Bottleneck D — Single linear low-pass solve (1-layer APPNP) with no interleaved nonlinearity and no high-pass path:**
   - $x^\star = (I + \tau \hat{S})^{-1} h_0$ is a single linear low-pass filter controlled by one global scalar $\tau$ (`spec v1.25` also removed `[x*, h0]` ego concatenation).
   - Unlike SeHGNN (separate per-hop/per-metapath projections + Semantic Transformer), PSHGCN/H2SGNN (signed polynomial filters), or H2G-former (multi-layer nonlinear attention), v3-B cannot perform nonlinear multi-hop relational composition or form high-pass contrast $h_0 - x^\star = \tau \hat{S} x^\star$. This causes both the HGB NC ceiling and severe H2GB underfitting (349–3,957 classes through a single linear solve + 128-dim MLP).

4b. **Evidence already in hand that bears on the repairs (model session, 2026-12-01; code read in the frozen checkout `h2snn-runs/fe25277…`):**
   - **The ego readout `[x*, h0]` already exists and has been tested.** It is `ablation.ego_head` (`h2snn_model.py:508, 915`) and card G's `readout_mode: concat` (`wp-g`). Card G, 3 seeds, val Macro-F1 against the 3-seed control (95.11 / 95.71 / 68.72; NCL base seeds 0–2, `docs/winplan_status_2026-11-30.md` §8): no gain.
     - ACM: 94.94 / 93.80 / 94.95;
     - DBLP: 94.36 / 93.48 / 93.57 (worse);
     - IMDB: 67.46 / 66.15 / 67.14 (worse).

     V4a is therefore not re-run on NC.
   - **Card F's channels are not V1.** On `wp-f`:
     - each block has its own `TD1NodeToEdgeSheaf` (its own `c_e`, so `a_e` differs per block);
     - the k systems are solved one after another;
     - the code refuses `arm != full` and `fact_maps_identity`, so the ablation gate cannot run on it.

     V1 needs a new block operator in a single solve.
   - **Card D's `structural_features()`** (`wp-d`, `src/data/featureless_features.py`; = D3) does not need a schema list. It is built only for graphs with no features on any type, only by the NC builder, and from the full edge set (LP would need the message graph). The "2-hop type visitation" part is D4 (meta-path pre-propagation), not D3.
   - **V3 maths, checked numerically:**
     - `∂L/∂h0 = Λμ`, with `Mμ = g`, matches finite differences to 2e-10.
     - On a graph with no features on any type, `Λ = λI`, so V3 only rescales τ to τ/λ: no new function.
     - In the same case the Jacobi-preconditioned condition number grows to about 2,000 at λ = 0.01 and τ = 12, so PCG would need more than `T_max = 100` iterations.
     - On a bipartite featured/featureless graph it stays ≤ 49.
     - The memorisation route on IMDB M–A is the per-node embedding row of `Actor`, not the anchor weight.
   - **Featureless types in the Stage 1 cells** (HGB `node.dat`, checked): ACM type 3 (term, 1,902 nodes); DBLP type 3 (venue, 20); IMDB type 3 (keyword, 7,971); IMDB M–A LP `Actor` (F17). V3 therefore changes something in every Stage 1 cell.
   - **Control `d`:** 128 on ACM/DBLP/IMDB NC (card 23) and 16 on IMDB M–A LP. Both are divisible by 4, so V1 with `d_s = 4` gives K = 32 and K = 4.

5. **Bottleneck E — Uniform WISP walk dilution (secondary; verify via ablation gate):**
   - Tuner pushes $r \to 8$ (lower edge) on all 3 HGB NC datasets (`report_H_phase1.md`), and `path_log_w_range` saturates at $\pm 10$. Once Bottlenecks A & B are repaired so $g(\xi_f)$ receives clean geometry inputs, we must re-test whether faces now beat `no_path_cells` and `endpoints`.

---

## 2. Candidate Architectural Repairs (V1–V4 + Diagnostic V5)

Every variant modifies only the specified component relative to `v3b` (`fe25277`) with config flags off by default.

### 2.0 Author decisions of 2026-12-01 (these supersede §§2–3 below where they differ)
The coding card is `docs/winplan/card_V4.md`.

| # | Decision |
|---|---|
| **One architecture** | Stage 1 is fact-finding only. **Model v4 is one architecture used unchanged on every dataset and task.** No variant is chosen per dataset. Stage 1 therefore selects a single switch set by a rule over all four cells, fixed before the results (card_V4 §5). |
| D1 | V1 frames are block-diagonal: `R_r = ⊕_c R_r^{(c)}`, with each `R_r^{(c)} = exp(skew(A_r^{(c)})) ∈ SO(4)`. There is no full-`d` FastHPP frame under V1. |
| D2 | V1 has one scale `c_e` per fact, shared by all K blocks (`a_e = c_e²`). There is one sheaf and **one** anchored solve on `[rows, d]`; the blocks are not looped as in Card F. |
| D3 | V1 (and V2–V4) support the gate arms `no_path_cells`, `S2` (`fact_maps_identity`) and `endpoints`. |
| D4 | V3 is split into two factors. V3a = `featureless_init: type_only` with `λ_fl = 1`. V3b = `type_only` + `λ_fl = 0.05`. λ is **fixed, never learned**. The anchor weights are normalised as `λ_t ← λ_t / max_s λ_s`. With at least one featured type this changes nothing. With no featured type at all, `Λ = I` and the solve is exactly v3b's, so there is no τ/λ duplication and no conditioning blow-up. This is one formula for every dataset, not a per-dataset switch. |
| D5 | The V4b mixing block is `h^{(1)} = LN(x^{\star(1)} + Dropout_{cls}(GELU(W_mix [x^{\star(1)}, h_anchor^{(0)}] + b_mix)))`. The residual is on `x*`, not on `h_clean`, so no undropped feature reaches the output. `Dropout_cls` uses the existing `classifier_dropout` (no new key). Layer 2 uses `h^{(1)}` both as its anchor input and as its geometry input. |
| D5′ | With `num_solves = 2` the readout is `x^{\star(2)}` alone, on NC and on LP (shared LP head unchanged). `readout_ego` is not added. |
| D6 | V4a (`[x*, h0]` readout) is not run on NC (card G). One config-only diagnostic runs on IMDB M–A LP using `ablation.ego_head: true` on fe25277. It is diagnostic only: by the one-architecture rule it could be adopted only on every task. |
| D7 | V5 is deferred (not in Stage 1). |
| D8 | Stage 1 uses only `type_only` (± `λ_fl = 0.05`) for featureless types. It removes the per-node `nn.Embedding` and uses fewer parameters than the baselines' HGB embedding (inductive), so it needs no fairness note beyond stating it. `structural_d3` is deferred to Stage 2. It is needed only for graphs with no features on any type (Freebase, LastFM). Its fairness with baselines is decided then. |
| Arms | Phase 1a adds `V1 + V4b`: V1's blocks are independent inside a solve, and V4b's `W_mix` is the cross-channel mixing. |
| Open for Stage 2 | Under the one-architecture rule, Freebase must use the same featureless-type input as every other dataset. Its current 53.50 comes from card D's structural meta-path input, not from `type_only`. Decide this before the v4 freeze. |

### V1: Full Block-Diagonal $\mathrm{SO}(d_s)$ Sheaf (`model.sheaf_stalk_dim`, default `None` = legacy full-$d$ TD-1)
- **Concrete example (`P1 --author--> A7 --paper--> P9`, $d = 64$, $d_s = 4$, $K = 16$ channels):**
  - Split each node/edge/face state into $K = d / d_s$ independent $d_s$-dimensional stalks: $x_v = (x_v^{(1)}, \dots, x_v^{(K)})$, $x_v^{(c)} \in \mathbb{R}^{d_s}$.
  - For each edge $e = (u \xrightarrow{r} v)$ and each channel $c \in \{1, \dots, K\}$:
    - $\rho(r) \neq r$:
      $$F_{u \triangleleft e}^{(c)} = I_{d_s}, \qquad F_{v \triangleleft e}^{(c)} = R_r^{(c)} \exp(C_e^{(c)}), \qquad R_r^{(c)} \in \mathrm{SO}(d_s),\; C_e^{(c)} \in \mathfrak{so}(d_s).$$
    - $\rho(r) = r$:
      $$F_{u \triangleleft e}^{(c)} = \exp(-C_e^{(c)} / 2), \qquad F_{v \triangleleft e}^{(c)} = \exp(+C_e^{(c)} / 2), \qquad C_e^{(c)}(u,v) = -C_e^{(c)}(v,u).$$
  - `R_r` has shape `[|R|, K, d_s, d_s]` (parameterized in $\mathrm{SO}(d_s)$ via skew-symmetric generators $\exp(A_r^{(c)})$ or FastHPP; with $d_s = 4$, $\exp(A_r^{(c)})$ requires only `6` params per `(r, c)` and exact 4×4 `matrix_exp`!).
  - Edge MLP outputs $K \cdot \binom{d_s}{2}$ skew-symmetric entries (zero-initialized last layer $\Rightarrow C_e = 0$ at init) plus scalar $c_e$ ($a_e = c_e^2$, shared across channels).
  - For $d_s = 4$: **100% of all $d$ dimensions** undergo edge-conditioned non-abelian $\mathrm{SO}(4)$ rotation — **zero dead $U_r^\perp$ subspace**.
- **Where it sits:** `src/models/sheaf_maps.py`, `src/models/map_operators.py`. `SheafEnergyOperator`, `EliminatedOperator`, `PathTransportOperator`, `FactCellTransport`, and `anchored_solve.py` remain mathematically unchanged because $F_{v \triangleleft e} = \bigoplus_{c=1}^K F_{v \triangleleft e}^{(c)} \in \mathrm{SO}(d)$ is still strictly orthogonal with scalar edge weight $a_e$!
- **Theory & Compute:**
  - Thm 1 (functoriality), Thm 3 (global sections), Thm 4 (class-separating sections — holds on every block), Thm 5 (uniqueness), Prop 10 ($\operatorname{cond}(I+\tau\hat{S}) \le 1+\tau$) all hold verbatim.
  - PCG matvec cost drops from $O((|E|+M) d^2)$ to $O((|E|+M) K d_s^2) = O((|E|+M) d \cdot d_s)$ — at $d = 128, d_s = 4$, **32× fewer FLOPs per operator apply**!
- **Values to test in Stage 1:** $d_s = 4$ (with $d \in \{64, 128\}$; check $d_s = 8$ only if $d_s = 4$ shows signal).

### V2: Decoupled Geometry Input `h_geom` vs Anchor Input `h_anchor` (`model.geom_dropout`, default `None` = same as `encoder_dropout`)
- **Concrete example (`ACM` with `encoder_dropout = 0.93`):**
  - `node_encoder.py` returns `h_clean = GELU(LN(W_t x_drop + b_t) + q_t)` (after `input_dropout` on raw features, before `encoder_dropout`).
  - `h_anchor = F.dropout(h_clean, p=encoder_dropout, training=self.training)` feeds **only** the solve RHS $P^\top h_{\text{anchor}}$ (forcing diffusion to rely on neighbors instead of memorizing raw features).
  - `h_geom = F.dropout(h_clean, p=geom_dropout, training=self.training)` feeds the edge-map MLP $(C_e, a_e)$ and the face scorer $g(\xi_f)$.
  - At eval time, `h_anchor == h_geom == h_clean` (zero train/eval mismatch).
- **Where it sits:** `src/models/node_encoder.py`, `src/models/h2snn_model.py`.
- **Theory:** Unchanged; zero new parameters.
- **Values to test in Stage 1:** `geom_dropout` $\in \{0.0, 0.2, 0.5\}$.

### V3: Featureless-Node Weak Anchor + Schema-Free Structural Init (`model.featureless_anchor_weight`, default `1.0`; `model.featureless_init`, default `"embedding"`)
- **Concrete example (`IMDB M–A LP`, where `Movie` has 3,489-dim features and `Actor` is featureless per `F17`):**
  - Replace the uniform anchor $\frac{1}{2}\|x - h_0\|^2$ with a per-type weighted anchor:
    $$\min_Y \frac{1}{2} \sum_{v \in V} \lambda_{\phi(v)} \|x_v - h_v\|^2 + \frac{\tau}{2} Y^\top \hat{L} Y, \qquad \lambda_t = \begin{cases} 1 & \text{if type } t \text{ has raw features,} \\ \lambda_{\text{fl}} > 0 & \text{if type } t \text{ is featureless.} \end{cases}$$
  - **Mathematical check (Thm 5 & Prop 10):**
    - With $\Lambda = \operatorname{diag}(\lambda_{\phi(v)})$ on the node block, the first-order optimality condition is $(P^\top \Lambda P + \tau \hat{L}) Y^\star = P^\top \Lambda h_0$.
    - Requiring $\lambda_{\text{fl}} > 0$ (strictly positive, e.g. $\lambda_{\text{fl}} \in \{0.01, 0.05\}$) guarantees $M = P^\top \Lambda P + \tau \hat{L} \succ 0$ even for **isolated / cold-start featureless nodes** ($D_v = 0$), where $\lambda_{\text{fl}} x_v^\star = \lambda_{\text{fl}} h_{0,v} \Rightarrow x_v^\star = h_{0,v}$ and the Jacobi-preconditioned diagonal is $\lambda_{\text{fl}} / \lambda_{\text{fl}} = 1$ (no division by zero, 1-step PCG convergence on isolated nodes).
    - On any connected featureless node (e.g., an `Actor` linked to training `Movie`s), $\lambda_{\text{fl}} \ll \tau$ turns the solve into **harmonic sheaf interpolation** from its featured neighbors rather than gluing $x^\star_{\text{actor}}$ to a memorized ID embedding!
    - Update `AnchoredSystem.apply` ($M Y = P^\top \Lambda P Y + \tau \hat{L} Y$), `AnchoredSystem.right_hand_side` ($b_v = \lambda_v h_{0,v}$), `AnchoredSystem.jacobi_inverse` ($J_v^{-1} = (\lambda_v + \tau d_v)^{-1}$), and `AnchoredSolve.backward` ($\partial \mathcal{L}/\partial h_{0,v} = \lambda_v \mu_v$ where $M \mu = g$ — verify by finite-difference gradcheck!).
  - **Input for featureless types (`featureless_init`):**
    - `"type_only"`: drop the $N_t \times d$ `nn.Embedding` memorization table completely; featureless nodes start from their learned type embedding $q_t$ (0 per-node parameters!).
    - `"structural_d3"`: schema-free structural features (no meta-path list!) computed once on the **training/message graph only** (leak-free!): `[normalized 1-hop incident-relation counts, log(1 + deg_r), normalized 2-hop node-type visitation counts]` $\to$ `Linear + LN + q_t`. Works on **both** partially featured graphs (`IMDB M–A LP`, `DBLP A–P LP`, `ACM NC`) and all-featureless graphs (`Freebase NC`, `LastFM LP`) without contradicting the paper's "no meta-path list needed" claim!
- **Where it sits:** `src/models/node_encoder.py`, `src/models/anchored_solve.py`, `src/models/h2snn_model.py`, and a leak-free structural feature helper on the message graph.
- **Values to test in Stage 1:**
  - `V3a`: `featureless_anchor_weight = 0.01`, `featureless_init = "type_only"` (partially featured graphs: `IMDB M–A LP`, `ACM NC`, `DBLP NC`, `IMDB NC`).
  - `V3b`: `featureless_anchor_weight = 0.05`, `featureless_init = "structural_d3"` (generalizes to all-featureless graphs too).

### V4: Stacked $L$-Layer Anchored Solves with Nonlinear Channel-Mixing + High-Pass Readout (`model.num_solves`, default `1`; `model.readout_ego`, default `False`)
- **Concrete example ($L = 2$ solves):**
  - Layer 1 solves $(P^\top \Lambda P + \tau^{(1)} \hat{L}^{(1)}) Y^{\star(1)} = P^\top \Lambda h_{\text{anchor}}^{(0)}$ to obtain $x^{\star(1)}$.
  - Nonlinear residual mixing block (restores Prop 11 high-pass $h^{(0)} - x^{\star(1)}$ and mixes all $K$ sheaf channels):
    $$h_{\text{clean}}^{(1)} = \operatorname{LN}\!\Bigl(h_{\text{clean}}^{(0)} + \operatorname{Dropout}\bigl(\operatorname{GELU}(W_{\text{mix}} [x^{\star(1)}, h_{\text{clean}}^{(0)}] + b_{\text{mix}})\bigr)\Bigr).$$
  - Layer 2 rebuilds edge maps $F^{(2)}$, edge weights $a_e^{(2)}$, and face weights $\beta_f^{(2)}$ from $h_{\text{geom}}^{(1)}$ on the **same WISP face draw** (no extra sampling), with its own learned scalar $\tau^{(2)} = e^{\theta_{\tau}^{(2)}}$, and solves $(P^\top \Lambda P + \tau^{(2)} \hat{L}^{(2)}) Y^{\star(2)} = P^\top \Lambda h_{\text{anchor}}^{(1)}$ for $x^{\star(2)}$.
  - Readout (`readout_ego = True`): task head receives $[x^{\star(L)}, h_{\text{clean}}^{(0)}]$ (or $[x^{\star(L)}, h_{\text{anchor}}^{(0)}]$ — Model Session to verify dropout placement so `h0` does not re-introduce ACM epoch-10 memorization!).
- **Where it sits:** `src/models/h2snn_model.py` (loop over `num_solves` modules; each solve uses `anchored_solve` independently, so autograd backpropagates cleanly through each implicit solve in sequence).
- **Theory & Compute:** Every layer preserves Thm 1–6 & Prop 10. With V1 (`d_s = 4`), 2 stacked solves are still much faster than 1 legacy full-$d$ solve.
- **Values to test in Stage 1:**
  - `V4a`: `num_solves = 1`, `readout_ego = True` (isolates ego/high-pass readout alone).
  - `V4b`: `num_solves = 2`, `readout_ego = True` (tests nonlinear multi-hop depth + channel mixing; especially coupled with V1).

### V5 (Diagnostic Probe Only — Not for v4 Adoption): Signed Diagonal Maps (`model.sheaf_map_probe: "diag_tanh"`)
- Replaces the orthogonal $\mathrm{SO}(d_s)$ transport on each edge with a **diagonal signed map** $F_{u \triangleleft e} = I$, $F_{v \triangleleft e} = \operatorname{diag}(\tanh(\text{MLP}([h_u, h_v, \zeta_r])))$ (or $O(4)$ allowing reflections $\det = -1$) with scalar edge weights $a_e$ (note: diagonal entries in $[-1, 1]$ break exact scalar diagonal $D_v I$ unless using $D_v = \operatorname{diag}(\dots)$ or pure sign/Householder reflection $O(d_s)$ with $\det = \pm 1$!).
- **Recommended exact-orthogonality version (zero change to $D_v I$ and solver!):** **`O(4)` via `exp(C_e)` + one learned Householder reflection** (or `block_o4`, keeping $F^\top F = I$ exact while allowing $\det = \pm 1$ sign flips!). Run ONLY as a 1-shot diagnostic on `IMDB NC` and `IMDB M–A LP` to separate "rank-4 cancellation" from "$\det=+1$ / orthogonality restriction".

---

## 3. Two-Stage Experimental Plan (Fast, Cheap, Falsifiable)

> **2026-12-01:** The Stage 1 arms, seeds, the pre-fixed one-architecture selection rule and the gate are in `docs/winplan/card_V4.md` §§4–6, which supersede the Phase 1a list below. V4a is not run on NC; `V1 + V4b` is added; the combined arm is built by the card's rule.

### Stage 1 — Fast Architectural Screen (Full-Batch Only, ~1–3 min/run on H100)
- **Datasets (4 cells):**
  1. `ACM NC` (low heterophily, strong overfit regime; checks that fixes don't regress or break regularization)
  2. `DBLP NC` (moderate/low heterophily, diffusion-active $\tau \approx 12$, slight −0.3 to −0.6 gap vs `PUB` baselines)
  3. `IMDB NC` (high heterophily multi-label, −0.9 gap vs `PUB` SeHGNN)
  4. `IMDB M–A LP` (bipartite cross-type LP with featureless `Actor`, largest gap at −8.3; uses shared LP head and BCE — no asymmetric LP loss)
- **Control:** Current frozen `v3b` (`fe25277`) best validation-selected config per cell (from `docs/winplan/README_rules.md` rule 5).
- **Protocol:**
  - Phase 1a (individual levers, **3 seeds: 0, 1, 2** per cell to survive seed noise): run Control, V1 (`d_s=4`), V2 (`geom_dropout=0.2`), V3a/V3b (especially `IMDB M–A LP` + NC), V4a, V4b, and `V1+V2+V3+V4` combined.
  - **Selection strictly on 3-seed validation mean** (report test alongside, clearly marked "not used for selection").
  - Also report **time per epoch (s)**, **peak GPU memory (GB)**, **PCG iterations**, and **$\|Q_e - I\|_F$** (verify maps are not collapsing to $I$!).
- **Phase 1b — Mandatory Core-Thesis Ablation Gate (before any sweep or Stage 2!):**
  - Take the **best validation-selected v4 candidate** from Phase 1a and run **5 seeds (1–5, paired)** on `ACM NC`, `DBLP NC`, `IMDB NC`, `IMDB M–A LP`:
    1. `v4_full`
    2. `v4_no_path_cells` (C2-cells: $\beta_f = 0$)
    3. `v4_S2` (C15: all edge maps $= I$)
    4. `v4_endpoints` (C2 kill rule: intermediate nodes hidden from $g$)
  - **Decision Gate:**
    - **PASS:** `v4_full` improves over v3-B control on validation AND shows positive paired gains over `v4_no_path_cells` / `v4_S2` on heterophilic cells (`IMDB NC`, `IMDB M–A LP`). Proceed to Stage 2.
    - **STOP & DISCUSS:** If `v4_full` improves over v3-B ONLY because of V3/V4 while `v4_no_path_cells` or `v4_S2` ties/beats `v4_full`, **stop and report to the author** — the face/sheaf mechanism itself must be rethought before tuning.

### Stage 2 — Mini-Batch / H2GB Underfitting Check (Winners Only)
- **Dataset:** `IEEE-CIS-G NC` (smallest H2GB mini-batch dataset, 154k nodes) — plus `DBLP A–P LP` (featureless `Author`) and `Freebase NC` (`V3b` schema-free structural D3) if Stage 1 passes.
- **Goal:** Verify that `V1 + V3 + V4` (with `minibatch_trainer.py` class-weighted CE + J1/J2 eval-patience + cosine warmup, matching baselines) breaks the H2GB mini-batch underfitting ceiling and scales faster than v3-B.

---

## 4. Required Unit & Correctness Tests (Before Any TSUBAME Run)

> **2026-12-01:** the binding test list is `docs/winplan/card_V4.md` §7. The `structural_d3` leak test moves to Stage 2, and `readout_ego` is dropped.

The coding agent writes `tests/test_v4_architecture.py` (minimal, fast, synthetic fixtures only — never touching real data):
1. **Bit-identity:** With all v4 options at default, forward outputs and gradients match `fe25277` bit-for-bit (`test_v3b_golden.py` and `mb0` pass unchanged).
2. **V1 (`block_so4`):**
   - Every block $F_{v \triangleleft e}^{(c)} \in \mathrm{SO}(d_s)$ ($F^\top F = I$, $\det = +1$ to $10^{-6}$).
   - Non-cancellation check: on a symmetric 2-hop path `u -> m -> v` with distinct $h_u \neq h_v$, $Q_1 Q_2 \neq I$ on **every** channel $c = 1 \dots K$.
   - Self-inverse orientation invariance ($\rho(r) = r$): swapping $(u, v)$ leaves $L$ identical.
   - Functoriality (Thm 1) and $\ker(E) = \ker(\delta_0)$ (Thm 3) hold numerically on a toy graph.
3. **V2 (`geom_dropout`):** In train mode with `encoder_dropout=0.9, geom_dropout=0.0`, `h_geom` has 0% zeros while `h_anchor` has ~90% zeros; in eval mode, `h_geom == h_anchor`.
4. **V3 (`featureless_anchor_weight` + `structural_d3`):**
   - Finite-difference `gradcheck` of `AnchoredSolve` backward with non-uniform $\lambda_v$ (`1.0` vs `0.01`) passes!
   - Isolated featureless node ($D_v = 0$, $\lambda_v = 0.01$) converges in PCG without NaN/Inf.
   - Leak check: `structural_d3` computed on LP training graph uses ZERO validation/test edges (mutation test: adding/removing held-out edges changes nothing).
5. **V4 (`num_solves=2`, `readout_ego=True`):**
   - Forward/backward finite, all parameters (both $\tau^{(1)}, \tau^{(2)}$, both layer maps, `W_mix`) receive non-zero gradients.
6. **Full `unittest` suite** passes on TSUBAME (1 CPU/GPU task, log saved to `$WP/V4/suite.log`).

---

## 5. Model Session Checklist (Before Dispatching Coding Agent)

> **Done 2026-12-01** (model session). Items 1–4 are answered in §1 item 4b and §2.0. Author approval was given on 2026-12-01.

Before handing the coding card to an agent on `wp-v4`:
1. Inspect the actual frozen `fe25277` files in `/mnt/data/peeradon/h2snn-runs/fe2527744a22260ca2d5728a2f1ba3867ac37e3e/H2S-NN/src/` (`sheaf_maps.py`, `map_operators.py`, `node_encoder.py`, `anchored_solve.py`, `h2snn_model.py`, `configs/config.py`) to verify exact class names, line numbers, and whether Card F's `wp-f` or Card D's `wp-d` already implemented any reusable pieces.
2. Verify the exact gradient formula for V3's weighted anchor $\Lambda$ in `AnchoredSolve.backward` (with $M = P^\top \Lambda P + \tau \hat{L}$ and RHS $P^\top \Lambda h_0$, check $\partial \mathcal{L}/\partial h_0 = \Lambda \mu_x$ where $M \mu = g$, and whether $\lambda_{\text{fl}}$ is fixed or learned).
3. Check V4's `readout_ego` dropout interaction on `ACM NC` (should `h0` entering `W_mix` / readout use `h_anchor` or a separate dropout so it doesn't recreate epoch-10 memorization?).
4. Present any refinements or open trade-offs to the author in Thai, get approval, then write the final coding-agent prompt and dispatch `wp-v4`.
