# Card I: LP head (IMDB M–A, ACM P–P, DBLP A–P)

Read `docs/winplan/README_rules.md` first. Branch `wp-i`.
- Start after card C reports.
- Use C's stopping rule in every run here (I5).

**Fact:** the decoder is already tuned over {dot, distmult}. ACM and DBLP chose distmult; IMDB chose dot.

## Variants (seed 0, then seeds 0–4 for the best; IMDB first, the largest gap at 0.706 vs 0.789)
- **I1.** An MLP decoder on [h_u, h_v, h_u⊙h_v, |h_u−h_v|].
  - The tuner refuses `concat_mlp` (spec 1.22): implement it as a new `decoder_type`, off by default.
- **I2.** Negatives per positive: 1 → 5 and 10 (`neg_sampling_ratio` exists); and a mix of hard (2-hop) negatives, in training only. The validation and test negatives stay exactly as they are.
- **I3.** A BPR or margin loss against BCE.
- **I4.** Endpoint-type-specific projections before the decoder (movie and actor live in different spaces).

## Code
- Options off by default, bit-identical.
- One test per option.
- A test that the evaluation negatives are unchanged.

## Deliver
Report:
- val (test) per variant and seed;
- the cost per epoch.
