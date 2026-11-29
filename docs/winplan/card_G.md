# Card G: multi-scale readout (NC)

Read `docs/winplan/README_rules.md` first. Branch `wp-g`.

**Cells:** ACM, IMDB, then Freebase and IEEE-CIS-G once cards B and J have measured them.

**Fact:** in the gap analysis, `h0_only` gave 86.0 on ACM against 89.07 for the full model. So the diffusion helps, and h0 carries information of its own.

## Variants
- **G1.** Jumping knowledge: concatenate, or attend over, h0 and the diffused state x* before the head (now: x* only).
- **G2.** A residual mix α·h0 + (1−α)·x* with α learned per node type (sigmoid of a scalar, init 0 → 0.5).
- **G3.** Meta-path / relation attention at the readout (semantic attention as in HAN or SeHGNN), over the per-relation contributions to x*.
  - State what "per-relation contribution" means for our single anchored solve before implementing it.
  - If it is not well defined, report that and skip G3.

## Code
- Options off by default, bit-identical.
- One shape/equality test per option.

## Deliver
Report:
- val (test);
- for G2, the learned α per type.
