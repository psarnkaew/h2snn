# Card H, phase 1 (2026-11-29): range edges, τ, maps

These are the analysis results only. Wave 1, TSUBAME job 9615006, was queued when this was written. The agent was not allowed to write the file, so the main session saved its hand-off here. The full scripts and outputs are in `/mnt/data/peeradon/h2snn-analysis/winplan_2026-11-29/H/`.

## H1. Range edges in the card-23 sweeps (100 trials per cell)
"Top-10 at edge" counts how many of the 10 best trials (by smoothed validation) sit at the same edge.

| Parameter (range) | ACM best | DBLP best | IMDB best |
|---|---|---|---|
| d {16..128} | **128 (upper edge; top-10 at edge 9/10)** | **128 (5/10)** | **128 (7/10)** |
| WISP walks r {8..64} | **8 (lower edge; 8/10)** | **8 (4/10)** | **8 (5/10)** |
| ℓ_max {2..5} | 3 | 4 | **5 (upper edge; 8/10)** |
| lr [1e-4, 3e-2] | **0.0197 (position 0.93)** | 0.0088 | 0.011 |
| encoder dropout [0, 0.99] | 0.926 | 0.910 | 0.932 |
| classifier dropout [0, 0.9] | 0.10 | **0.86** | **0.06** |
| weight decay | 1e-3 | 0 (lowest value) | 0 (lowest value; 9/10) |
| EMA | 0.9 | 0.9 | 0 (lowest value; 7/10) |

**Edges to cross:**
- d above 128, in all three cells;
- r below 8, in all three cells;
- ℓ_max above 5, on IMDB;
- lr above 0.02, on ACM.

**Fixed keys that may be levers:**
- `map_rank` 4.
- `scalar_lr_scale` 10.
- `tau_init` 1.
- `path_log_weight_bound` 10. On ACM seeds 0 and 1, the path log-weight range at the best epoch is 20.0, the tanh bound, so it is saturated.

## H3. τ (from the per-epoch logs)
- **τ at the best epoch (seeds 0/1/2):**

  | Cell | τ at the best epoch |
  |---|---|
  | ACM | 3.0 / 2.8 / 4.2 |
  | DBLP | 12.3 / 12.1 / 11.4 |
  | IMDB | 2.5 / 2.6 / 3.5 |

  τ rises all through training (DBLP reaches about 18 by epoch 80) and never collapses.
- **τ and the top trials.** The top-10 trials have a higher τ at their best epoch than the rest. The correlation between val and log τ is weak: 0.06 (ACM), 0.32 (DBLP), 0.17 (IMDB).
- **No lower bound.** A lower bound τ ≥ 0.5 would never bind, so it is not run.
- **Stand-ins for a fixed τ in wave 1.** Wave 1 uses config only:
  - `scalar_lr_scale` 1;
  - `scalar_lr_scale` 0.1 with `tau_init` set to τ at the best epoch.

## H2. Maps
- The code offers only fasthpp, a Householder-product frame with rank-4 rotations per fact. There is no Cayley or other map family to compare against.
- The ‖Q − I‖_F diagnostics run on TSUBAME, after the control re-runs.
- In the earlier gap analysis (D3), identity fact maps scored the same as the learned maps on ACM.

## Wave 1 (job 9615006: 41 runs, seed 0, config-only on fe25277)
- **Every cell:**
  - control (re-run);
  - d 256;
  - r 4 and r 2;
  - d 256 with r 4;
  - encoder dropout 0.97;
  - `scalar_lr_scale` 1;
  - `scalar_lr_scale` 0.1 + `tau_init`;
  - `tau_init` alone;
  - `map_rank` 8 and 16;
  - `path_log_weight_bound` 14.
- **ACM:** lr 0.035 and 0.05.
- **DBLP:** lr 0.02.
- **IMDB:** ℓ_max 6 and 7.
