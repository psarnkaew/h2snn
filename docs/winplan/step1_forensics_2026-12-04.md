# Step 1 forensics (zero GPU, read-only), 2026-12-04

Order: `docs/H2S-NN_v4_lean_plan.md` §2 Step 1. Raw facts only: no conclusions, no proposals. Nothing in `src/` or `scripts/` was edited. No GPU job was submitted. Running jobs were left untouched (V4 agent job 9682461, queued 2026-12-04 18:20 JST before the role change, is still in the queue or running; the author decides about it).

Reading notes. "Val" and "test" are ROC-AUC ×100 unless marked. IMDB M–A LP means the movie–actor link-prediction cell. Sources are named per table (`V4/tune4/...` = analysis dir on TSUBAME; `h2snn-out/0b9873d…` = result dir of the baselines; code = `v3b`/`fe25277`). Anything I did not read or verify is marked "not verified".

---

## 1. T-all IMDB M–A LP against T-control IMDB M–A LP

### 1.1 Selected configuration (val-selected trial; the test-selected trial is the same trial in both arms)

Sources: `V4/tune4/<arm>/imdb_ma/results_v4.jsonl` (final record, `params`), seed-0 run `config.yaml`.

| Key | T-all (trial `t_s8m6siec`) | T-control (trial `stage1_control`) |
|---|---|---|
| `model.d` | 16 | 16 |
| `optim.lr` | 0.000370378 | 0.000177768 |
| `data.decoder_type` | dot | dot |
| `model.encoder_dropout` | 0.708178 | 0.294233 |
| `model.input_dropout` | 0.0 (not searched) | 0.0 (not searched) |
| `model.classifier_dropout` | 0.1 (fixed; no readout use on LP, see §3) | 0.1 (same) |
| `optim.weight_decay` | 0.1 | 0.01 |
| `data.wisp_max_length` (ℓ_max) | 3 | 2 |
| `data.wisp_walks_per_anchor` (r) | 32 | 64 |
| `model.geom_dropout` | None (searched value "off") | key absent (v3b config) |
| `model.featureless_anchor_weight` | 0.2 | key absent (v3b: 1.0 implicit) |
| `model.featureless_init` | `type_only` | key absent (v3b: per-node embedding) |
| `model.num_solves` | 2 | key absent (1) |
| `model.sheaf_stalk_dim` | 4 | key absent (TD-1) |
| epochs / patience / checkpoint metric | 500 / 40 / auroc | 500 / 40 / auroc |

Keys that differ between the two seed-0 `config.yaml` files (complete list): `data.wisp_max_length`, `data.wisp_walks_per_anchor`, `model.encoder_dropout`, `model.featureless_anchor_weight`, `model.featureless_init`, `model.num_solves`, `model.sheaf_stalk_dim`, `optim.lr`, `optim.weight_decay`. All other keys are equal (output and name keys excluded).

Facts about the T-control trial: `stage1_control` is the imported start trial (the wave-C seed-0 control run, d 16, lr 1.78e-4, wd 0.01), not a trial drawn by the sweep. It has the highest seed-0 val of the T-control sweep (val_mean1 0.7370).

### 1.2 Per-seed runs (seeds 0–4)

Source: each run's `best_test_metrics.json` and `metrics.jsonl`. Train AUROC is the field `train.auroc` of `metrics.jsonl` (the value logged for the epoch while training; I did not check whether dropout is active in that evaluation). "Stop" is the last epoch in `metrics.jsonl`. Seed 0 of T-all is trial run `imdb_ma__t_s8m6siec__seed0`; seed 0 of T-control is wave-C `imdb_ma__control__seed0`; seeds 1–4 are the finals runs.

**T-all**

| Seed | Best epoch | Stop epoch | Train AUROC @best | Train AUROC @stop | Val AUROC @best | Test AUROC | Train loss @best | Val loss @best |
|---|---|---|---|---|---|---|---|---|
| 0 | 219 | 259 | 0.9604 | 0.9612 | 0.7695 | 0.7525 | 0.2872 | 0.6490 |
| 1 | 60 | 100 | 0.9168 | 0.9252 | 0.7111 | 0.6990 | 0.4843 | 0.6301 |
| 2 | 155 | 195 | 0.9436 | 0.9509 | 0.7191 | 0.6987 | 0.3410 | 0.6886 |
| 3 | 146 | 186 | 0.9395 | 0.9520 | 0.7593 | 0.7466 | 0.3515 | 0.6181 |
| 4 | 186 | 226 | 0.9510 | 0.9522 | 0.6722 | 0.6645 | 0.3073 | 0.7931 |
| mean | – | – | 0.9423 | – | 0.7262 | 0.7123 | – | – |

**T-control**

| Seed | Best epoch | Stop epoch | Train AUROC @best | Train AUROC @stop | Val AUROC @best | Test AUROC | Train loss @best | Val loss @best |
|---|---|---|---|---|---|---|---|---|
| 0 | 160 | 200 | 0.8315 | 0.8393 | 0.7370 | 0.7266 | 0.5318 | 0.5970 |
| 1 | 283 | 323 | 0.8501 | 0.8633 | 0.6775 | 0.6682 | 0.4874 | 0.7044 |
| 2 | 171 | 211 | 0.8358 | 0.8506 | 0.7340 | 0.7214 | 0.5179 | 0.6025 |
| 3 | 150 | 190 | 0.8114 | 0.8213 | 0.7227 | 0.7054 | 0.5616 | 0.6105 |
| 4 | 214 | 254 | 0.8381 | 0.8437 | 0.7144 | 0.7052 | 0.5096 | 0.6262 |
| mean | – | – | 0.8334 | – | 0.7171 | 0.7054 | – | – |

Other facts from the same files:
- In every run of both tables, stop epoch = best epoch + 40 (patience 40); no run reached the 500-epoch cap.
- In both arms the highest val AUROC over all epochs equals the val AUROC at the best epoch (the checkpoint rule is the raw val AUROC for LP).
- T-all `metrics.jsonl` contains layer-2 solver keys (`tau_2`, `*_l2`), as expected for `num_solves: 2`.
- Seeds 0 and 3 of T-all have the two highest test values (75.25, 74.66); seeds 1, 2, 4 are 69.90, 69.87, 66.45. T-control test values are 66.82–72.66.
- Sweep records: T-all 100 trials, T-control 98 sweep trials + 1 import.

---

## 2. PSHGCN (78.86) and HetSheaf (77.56) on IMDB M–A LP

Sources: `h2snn-out/0b9873d…/experiments/baselines/pshgcn_link_prediction_imdb_ma/` (lab, TITAN RTX per the ops note; files `best_tuned_run0.json`, `final_seed0..4.json`, `final_seeds_summary.json`, `tuning_trials_run0.json`) and `…/hetsheaf_link_prediction_imdb_ma/` (TSUBAME; same file set). Code read: `src/baselines/adapters/pshgcn.py`, `_pshgcn_lp.py`, `hetsheaf.py`, `src/baselines/heads.py`, `src/baselines/training.py` at `v3b` 999ec89 (baseline adapters are identical to the code that produced the results only if no change touched them in between; not verified), and the vendor files `vendor/PSHGCN/hgb-lp/pshgcn.py`, `processing.py`, `vendor/Heterogeneous-Sheaf-Neural-Networks/.../sheaf_base.py`, `disc_models.py`.

### 2.1 Selected configs and finals

| | PSHGCN | HetSheaf |
|---|---|---|
| Sweep trial | `vague-sweep-21` | `zesty-sweep-19` |
| Trials recorded / failed | 40 / 0 | 40 / 0 |
| Hidden width | `emb_dim` 128 (per-type projection), `hidden` 256, `embed_dim` 256 (output embedding that the decoder scores) | `hidden_channels` 16, stalk `d` 2, 8 layers (`hidden_dim` = `hidden_channels` × `final_d` in `sheaf_base.py`; `final_d` is `d`, plus 1 if `add_lp`; whether `add_lp` is on here: not checked) |
| Decoder | distmult | distmult |
| lr / weight decay | lr 1.972e-4; `weight_decay` 0.8 (applied to `feat_project`, `lin1`, `lin2` and the head); propagation coefficients `prop_lr` 0.0139, `prop_wd` 0.001 | lr 9.862e-4; `weight_decay` 1e-4 (AdamW) |
| Dropout | `dropout` 0.4211 (after `lin1` + row normalisation); `input_drop` 0.3610 | `dropout` 0.0942; `input_dropout` 0.3072 |
| Other | `K` = 1 (one polynomial order), 7 polynomial terms, 6 relation keys | sheaf `general/attention_node_type` |
| Optimizer | AdamW | AdamW |
| LP batch (shared loop) | 8192 positives per step, 2 optimizer steps per epoch, 1:1 negatives, BCEWithLogits | the same loop and values |
| Epoch budget | 500 / patience 40 (shared) | the same |

Finals (test AUROC; val AUROC; best epoch / stop epoch):

| Seed | PSHGCN | HetSheaf |
|---|---|---|
| 0 | 82.02; 82.46; 114/154 | 78.11; 79.79; 24/64 |
| 1 | 80.01; 81.32; 181/221 | 77.49; 79.00; 12/52 |
| 2 | 82.48; 83.34; 160/200 | 77.82; 79.57; 15/55 |
| 3 | 68.35; 67.88; 34/74 | 76.83; 78.97; 4/44 |
| 4 | 81.42; 82.55; 91/131 | 77.57; 78.99; 11/51 |
| mean ± std | 78.86 ± 5.95 | 77.56 (std not computed here) |

PSHGCN seed 3 is 68.35 test (val 67.88, best epoch 34). Mean of the other four PSHGCN seeds: 81.48.

### 2.2 How each encodes the featureless `Actor` nodes and the 3,489-dim `Movie` features

(The input width 3,489 comes from the order text; I did not re-measure it.)

**PSHGCN** (`bundle.homogeneous(feats_type=0)`, comment `pshgcn.py:323-325` citing `hgb-lp/processing.py:18-24`): a type with real attributes uses them; a type without attributes uses an identity matrix (`torch.eye(n)`), so `Actor` has one-hot input of width n_actor. In the vendor model `feat_project` is one `nn.Linear(in_dim, emb_dim, bias=False)` per node type (`bns=False`), so the Actor projection is a per-node learned vector (n_actor × 128, no bias) and the Movie projection is Linear(3489 → 128). Then `input_drop` is applied to the **projected** output of every type, not to the raw input: `feature = self.input_drop(lin(feature))`. After concatenation: `lin1` (128 → 256) + ReLU, row-wise standardisation (`normalize`), `dropout`, signed learned-coefficient polynomial propagation (`K` = 1; a first pass then a transposed pass), `lin2` → 256. The adapter replaces the vendor decoder by a passthrough and scores with the shared head.

**HetSheaf** (`hgb_nc_transform`: `Constant(node_types=None)`, `ToUndirected`, `RemoveSelfLoops`, `NormalizeFeatures`, `RemoveDuplicatedEdges`, then `to_homogeneous()`): a type without `x` receives a one-column constant 1. On a toy `HeteroData` (one featured type of width 3, one featureless type) run with the installed PyG, the result was: featureless nodes → row `[1, 0, 0, 0]` after zero-padding, identical for every node of the type; the featured type gets the constant column appended. So in this pipeline every Actor node has the same input vector; there is no per-node embedding (toy check only; not run on IMDB M–A itself). The encoder is a single `nn.Linear(input_dim, hidden_dim)` on the padded homogeneous features, preceded by `F.dropout(x, p=input_dropout)` on the **raw** padded features (`disc_models.py:166`, in the branch `use_embedding`; I did not verify that branch is the one active for this sheaf class).

### 2.3 LP head: PSHGCN and HetSheaf against H2S-NN's `LinkPredictionReadout`

| | Baselines (`SharedLinkHead`, `src/baselines/heads.py`) | H2S-NN `LinkPredictionReadout` (`src/models/link_readout.py`, `fe25277`) |
|---|---|---|
| Endpoint transform before the decoder | none (the encoder's embedding is scored directly) | `Linear(d → d)` + GELU on each endpoint |
| `dot` | `(u * v).sum` | the same on the transformed endpoints |
| `distmult` | one `d × d` matrix per relation, `xavier_normal_` gain 1.414 (`heads.py`, mirrors HGB `GNN.py:14`); scored per relation | one `d × d` matrix per relation, initialised to the identity |
| Dropout inside the head | none | none |
| Loss, negatives, steps per epoch | BCEWithLogits, 1:1, ceil(P/8192) steps | `link_batch_size` 8192, `neg_sampling_ratio` 1, `resample_each_epoch` (from the sweep's `raw_base`); trainer not diffed against the baselines' loop |

So the two heads are not identical. I did not run or compare their training loops line by line.

---

## 3. H2S-NN LP tuning and training code (`fe25277`, unchanged to `999ec89` for `src/models`)

- **`input_dropout` wiring.** `ModelConfig.input_dropout` (default 0.0) is read by `TypeSpecificNodeEncoder` (`node_encoder.py:36-41, 113-114`): for each node type with features, `F.dropout(features, input_dropout, training=self.training)` is applied to the raw features before that type's encoder; skipped at 0. The encoder is built by the model for every task, so the dropout would act in LP if set. In the LP sweep it is **not a search key**: the space builder (`run_h2snn_wandb_tuning.py`, around `:404-411`) adds `input_dropout` only when `regularisation_pack` is on (card 23, NC cells); the `sweep_config` of T-control and T-all IMDB M–A has no `input_dropout`, and both seed-0 configs have `model.input_dropout: 0.0`.
- **LP search space actually used (T-control and T-all `sweep.json`, `sweep_config.parameters`):** `d` {16, 32, 64, 128, 256}; `lr` log-uniform 1e-4 to 1e-2; `weight_decay` {0, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 1e-2, 0.1, 0.8}; `wisp_max_length` {2, 3, 4, 5}; `wisp_walks_per_anchor` {8, 16, 32, 64}; `encoder_dropout` uniform 0–0.9; `decoder_type` {dot, distmult}. T-all adds `geom_dropout` {"off", 0, 0.2, 0.5, 0.8} and `featureless_anchor_weight` {1.0, 0.2, 0.05}. No `classifier_dropout` on LP (the code comment says it exists in the NC head only).
- **`d` range.** 16–256 in these sweeps (spec 1.35 AI1). Both selected trials are `d` = 16, the smallest value. (The earlier v3b LP space was {16, 32, 64}, per the code comment on `default_d_values`; not re-read.)
- **Dropout on the featureless type.** In `node_encoder.py` a featureless type reads a per-node `identity_embeddings[type]` row, adds the type embedding, applies GELU, and the whole `hidden` tensor then goes through one `self.dropout` (= `encoder_dropout`) for every type. There is no separate dropout or weight-decay group for the per-node embedding. Weight decay is the single `optim.weight_decay` for all parameter groups except the scalar group (not re-read).
- **`LinkPredictionReadout`**: no dropout (see §2.3). Its docstring states the dropout and hidden width belonged to the removed concat decoder.
- **Movie raw-feature encoder**: a per-type `Linear` + LayerNorm in the encoder (`self.encoders[node_type_id](features)`), preceded by the optional input dropout (0 here); the encoder dropout acts afterwards on the encoded output.

---

## 4. Questions and blockers for the Orchestrator before Step 2

1. **LP head parity.** The baselines score the raw encoder embedding with the decoder; H2S-NN applies `Linear + GELU` to each endpoint first, and its DistMult starts at the identity instead of xavier(1.414). Do you want Step 2's "LP fix" to include any change to `LinkPredictionReadout`? The plan names Components 1–3 only; I have not assumed anything.
2. **Where Component 3's embedding dropout acts on LP.** In `fe25277` the per-node embedding of a featureless type is dropped only through the single `encoder_dropout` after the sum with the type embedding. Component 3 as written needs a separate `Dropout(Emb_t[v], p=emb_dropout)` and an `emb_weight_decay` group: both are new keys. Please confirm they should be search keys (and their ranges) or fixed values.
3. **Scope of `input_dropout` for LP.** It exists and is wired, but is neither searched nor set in LP. The order asks whether it is "missing": the answer is that it is present and fixed at 0.0. If Step 2 should search it, the card-23 `regularisation_pack` condition currently ties it to NC cells and to `encoder_dropout`; changing that is a tuner change.
4. **T-control's M–A configuration** is the imported `stage1_control` trial (§1.1), so the T-control LP row is a wave-C seed-0 configuration, not a swept result. Do you want that noted in the Step 2 comparison tables?
5. **Running V4 job.** Job 9682461 (15 agent tasks: T-all ACM 2, T-allS ACM 4, DBLP 6, IMDB 2, IMDB M–A 1) was submitted before the role change and the lean plan marks T-all and T-controlS as stopped. I left it alone. It consumes GPU; the author decides whether to cancel it. The automatic finals runner (cron every 30 min) also continues to submit finals for V4 sweeps that reach their cap; same decision.
6. **Facts I could not verify.** (a) That `Movie` has 3,489 raw features in this pipeline (order text only). (b) HetSheaf's Actor input on IMDB M–A itself (toy PyG check only). (c) Whether `disc_models.py:166` (the `use_embedding` branch) is the active path for `general/attention_node_type`. (d) Whether baseline adapter code at 999ec89 equals the code at the time each result was produced. (e) Whether `train.auroc` is logged with dropout on.

STOP: waiting for the Orchestrator's Step 2 order.
