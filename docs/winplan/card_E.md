# Card E: training recipe (NC)

Read `docs/winplan/README_rules.md` first. Branch `wp-e`.

**Cells:** ACM, IMDB, Freebase and IEEE-CIS-G NC, seed 0 each; seed 1 for winners.
- Freebase and IEEE-CIS-G are heavier. Run them after cards B and J have measured them, and reuse their memory and time numbers.
- On IEEE-CIS-G the trainer is the mini-batch one: coordinate with card J's branch (J2 implements the schedule there). Here, do E1 for the full-batch trainer only, unless J has not done it.

## Variants
- **E1.** Linear warmup (5% of epochs), then cosine decay, against a constant lr.
  - Check whether `optim.scheduler` already supports it; if not, add `scheduler: warmup_cosine`.
  - The default stays `none`.
- **E2.** Label smoothing 0.1.
- **E3.** The card 23 pack on Freebase, IEEE-CIS-G and the H2GB cells. So far it has been applied only to ACM, DBLP and IMDB. The pack:
  - `encoder_dropout` up to 0.95;
  - `input_dropout`;
  - `eval_draws: 8`;
  - `checkpoint_smoothing: 5`;
  - `ema_decay`.

  Here use fixed values: encoder dropout 0.8, smoothing 5, draws 8, EMA 0.99. Note that C5/C6 exist for the full-batch NC trainer only; say whether they apply in mini-batch.
- **E4.** Gradient clipping 1.0, and AdamW β2 = 0.99.

## Code
- Options off by default, bit-identical.
- One test per new option.

## Deliver
- A val (test) table, cells × variants.
- The recommended recipe, by validation.
