# Card H: sheaf components (NC)

Read `docs/winplan/README_rules.md` first. Branch `wp-h`.

## H1. Search-range edges (analysis first, no training)
- From the 100-trial sweeps, list each NC cell's best-trial parameters that sit at a range edge. Use the W&B sweeps or the tune dirs under `h2snn-out/…/experiments/h2snn/*_tune_run0_*`, for ACM, DBLP and IMDB (card 23 sweeps) and Freebase.
  - Freebase is already known: d at 16 (the lower edge), lr about 0.01 (the upper edge).
  - IEEE-CIS-G: ask the session for the trial list if it is not on the lab.
- Then run seed 0 just past each edge, for example Freebase d = 8, lr 0.02 / 0.03, `ℓ_max` or WISP walks above the range.

## H2. Restriction maps
- Check whether the learned maps collapse to identity: the distribution of ‖Q − I‖_F per fact at the best checkpoint, on ACM and Freebase.
- Check whether their learning rate is adequate: the parameter change of the map MLPs against the other parameters.
- Run the map family Householder vs Cayley vs fasthpp at the same d, only if the code already offers these; otherwise report what exists.

## H3. τ
- τ against epoch on ACM, IMDB and Freebase. Card 11 found that τ grows with lr.
- Variants: a lower bound on τ (for example τ ≥ 0.5), and a fixed τ schedule. Seed 0.

## Code
- Options off by default, bit-identical.
- One test per option.

## Deliver
- The edge table.
- Map and τ diagnostics.
- Val (test) per variant.
