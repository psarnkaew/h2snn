# Card B: H2S-NN on Freebase NC, find the fault

Read `docs/winplan/README_rules.md` first. Branch `wp-b` (only if code is needed); analysis dir `…/winplan_2026-11-29/B/`.

## Facts (0b9873d, 100 trials, TSUBAME)
| | H2S-NN | Baselines |
|---|---|---|
| Macro-F1 | best val 0.298, test 0.241 (the 5-seed mean is 24.52) | GCN 27.8; best baseline HINormer 52.26 |
| Micro-F1 | about 38 | about 60 |

- **Val loss.** The best trial's val loss is 4.21 and the median trial's is 3.14. A uniform guess over 7 classes gives ln 7 = 1.95. So the model is confidently wrong.
- **Hyperparameters at the range edges.** The top 6 trials all have d = 16, the lowest value in the range. The best has lr 0.0098, near the top of the range.
- **Inputs.** All 8 types are featureless, with learned per-node embeddings.
- **Training.** Best epoch 63, stopped at 103. The card 23 pack was not applied.
- **Control config.** `inputs_t4/h2snn_node_classification_freebase/final_seeds/*seed0*/config.yaml`; the run is full batch.
  - Before running, measure the peak GPU memory on the lab.
  - If it does not fit the Titan RTX (24 GB), say so at once, with the measured or estimated size. Do not shrink the model silently.

## Runs (seed 0; seed 1 for the final fix)
- **B0.** Reproduce the control on the lab. Log train and val loss and macro/micro-F1 at every epoch. If the TSUBAME and lab numbers differ, say by how much.
- **B1.** The epoch at which train macro-F1 exceeds 0.95, or the maximum train F1 reached if it never does. Is this overfitting or a broken input?
- **B2. Bug check of the embedding path.** For each node type:
  - the gradient norm, and the relative change of its embedding weights over training. Are the non-target embeddings trained at all?
  - the init scale against the encoder's other inputs;
  - whether the embedding rows are indexed by the same global node id (`global_node_id`) in every scope: full graph, WISP scopes, the target set, train/val/test.

  Write a small check script; a unit test is not needed. Also check:
  - the label array and the class count against HGB Freebase;
  - that the split is the canonical one;
  - that unlabelled books are never in the loss.
- **B3.** Use HGB GCN's input path (one-hot followed by Linear, the same as an embedding, but with its init) as H2S-NN's input layer for featureless types. If this alone lifts the score, the fault is in our embedding path.
- **B4.** The control config with the card 23 pack's existing options turned on:
  - `input_dropout` and `encoder_dropout` at 0.5 and 0.8;
  - `checkpoint_smoothing: 5`, `eval_draws: 8`;
  - `ema_decay: 0.99`.

  This isolates "regularisation" from "fault".

## Deliver
- The cause, with evidence.
- The smallest fix: code on `wp-b`, off by default and bit-identical, or config only.
- Its val (and test) on seeds 0 and 1.

If the cause is a bug (wrong indices, untrained embeddings, wrong labels), stop the other runs, report it at once, and say which other cells could be affected.
