# Card D: featureless datasets, input encoding (Freebase first)

Read `docs/winplan/README_rules.md` and card B's report first. Branch `wp-d`.
- Start after card B reports.
- If B finds a bug, build on B's fix (rebase is not allowed: branch from `wp-b`'s commit and say so).

## Variants (seed 0; seed 1 for the best)
- **D1.** Embedding dropout 0.3, 0.5 and 0.8.
  - Add an embedding weight-decay group of its own: 0 or 1e-4, separate from the model's weight decay.
- **D2.** Embedding dim decoupled from the sheaf d: an embedding of 64 or 128, followed by a Linear to d.
- **D3.** Structural initial features in place of a random init, applied to every featureless type: the normalised counts of a node's neighbour types, plus log degree (optionally a short random-walk encoding), followed by a Linear.
  - This is a fixed input transform: compute it once per dataset and cache it under the analysis dir.
- **D4.** Pre-propagated meta-path features as an extra input, in the SeHGNN style: for each meta-path of the target type, the mean of the neighbours' D3 features, concatenated.
  - Report the gain, and how SeHGNN itself does this.
- **D5.** Labels as input, **only** if the published baseline numbers we compare against use them on Freebase.
  - Check SeHGNN's HGB Freebase setting and say what it uses.
  - If they do, propagate the training labels along meta-paths with the target node's own label masked.
  - If they do not, run D5 anyway but mark it **not adoptable**.

## Code
- Options off by default and bit-identical.
- Tests: one equality test that the default path is unchanged, and one shape test per new input.

## Deliver
Report:
- val (test) per variant;
- the preprocessing time;
- the extra parameters;
- for card L3: whether each input counts as "part of the model" or "preprocessing", and which baselines use similar inputs.
