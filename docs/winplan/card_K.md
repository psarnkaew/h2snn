# Card K: ensembling check (analysis only; not for adoption)

Read `docs/winplan/README_rules.md` first. No branch and no training.

## Question
What would a 5-seed logit average give for H2S-NN on each lab cell? This tells the author how much of the gap is seed variance.

The cells are:
- ACM, DBLP and IMDB NC (card 23 seeds on the lab; seeds 3–4 are on TSUBAME, so use what the lab has and say how many seeds);
- ACM P–P and IMDB M–A LP.

## Method
- Load each final-seed best checkpoint: `final_seeds/*/checkpoints`.
- Compute test logits once per seed, in eval mode, on the lab GPU (a short job). Average the probabilities across the seeds, then score.
- For comparison, give the mean of the single-seed scores.

## Rule
Not for Table 1 unless every method gets the same treatment. State this in the report's first line.

## Deliver
A small table per cell: the single-seed mean ± std, and the ensemble score.
