# Card F: capacity (ACM, DBLP and IMDB NC)

Read `docs/winplan/README_rules.md` first. Branch `wp-f`.

**Facts:**
- The ceiling (best test over 100 trials) is within about 1 point of the best baseline: ACM 93.8 vs 94.47, DBLP 95.3 vs 95.27, IMDB 66.1 vs 67.11.
- In the gap analysis, d = 128 on IMDB gave +2.0 test, but validation did not show it.
- The controls are the card 23 configs, which already include d 128 in the space.

## Variants (seed 0, then seed 1 for the best)
- **F1.** d ∈ {64, 128}, with d_r (`r`) scaled in proportion.
- **F2.** Several sheaf channels: k ∈ {2, 4} independent stalk blocks of size d/k, each with its own maps, concatenated.
  - This is a model change. Keep the SO(d) and gauge argument per block, and state in the report what it does to Thm 1 (block-diagonal maps).
- **F3.** Classifier depth 2 → 3, hidden 128 → 256.
- **F4.** Input MLP: 2 layers with LayerNorm before the sheaf.

## Code
- Options off by default, bit-identical.
- Tests: the default is unchanged; F2 with k = 1 equals the current model.

## Deliver
Report:
- val (test);
- parameter counts;
- time per epoch.
