**Not for Table 1 unless every method gets the same treatment.** Seed ensembles are an analysis of seed variance only.

# Card K: seed-ensemble check (2026-11-29)

**What was done:** no training. Job **19394** (lab, TITAN RTX, 3 min 14 s, COMPLETED). It loaded each final-seed `best.pt` (the theta_ema weights when EMA was on). It ran one eval-mode forward per seed: for NC, the trainer's own K = 8 eval-draw average (`Trainer.averaged_eval_logits`, cold start); for LP, one encode. It saved the probabilities (softmax for ACM/DBLP, sigmoid for IMDB NC and LP), averaged them across seeds, and scored the average with the project's metric functions. The targets and pairs were checked to be identical across seeds.

- NC (ACM, DBLP, IMDB): card 23 code, checkout 528aa9b; **3 seeds (0-2)**, the seeds on the lab. Seeds 3-4 ran on TSUBAME and have no checkpoints here.
- LP (ACM P-P, IMDB M-A): control checkout fe25277; **5 seeds (0-4)**. Metric: test random set, AUROC and MRR (one relation, so macro = pooled).
- Reproduction: the NC singles match the recorded `best_test_metrics.json` exactly. The IMDB M-A singles match exactly. ACM P-P differs by up to 0.2 AUROC on seeds 0 and 4, because the recorded values used the training-time warm start. The table uses the re-computed singles, so both columns come from the same forwards.
- Peak GPU memory <= 1.5 GiB per cell. About 6-14 s per seed.
- Files: `ensemble.py`, `run_K.sbatch`, `<cell>.json` (all per-seed values), `logs/19394.log`.

## Results (%; mean ± std over seeds, ddof = 1; test not used for any selection)

| Cell | Seeds | Metric | Val single | Val ens. | Test single | **Test ens.** | Δ test |
|---|---|---|---|---|---|---|---|
| ACM NC | 3 | macro-F1 | 94.93 ± 1.46 | 95.48 | 93.32 ± 0.51 | **93.50** | +0.18 |
| | | micro-F1 | 95.03 ± 1.46 | 95.58 | 93.25 ± 0.53 | **93.44** | +0.19 |
| DBLP NC | 3 | macro-F1 | 94.36 ± 1.16 | 95.66 | 94.28 ± 0.11 | **94.58** | +0.30 |
| | | micro-F1 | 94.65 ± 1.09 | 95.88 | 94.72 ± 0.13 | **95.00** | +0.28 |
| IMDB NC | 3 | macro-F1 | 65.71 ± 0.66 | 66.77 | 65.58 ± 0.51 | **66.44** | +0.86 |
| | | micro-F1 | 67.61 ± 0.91 | 68.54 | 68.18 ± 0.22 | **68.90** | +0.72 |
| ACM P-P LP | 5 | AUROC | 93.01 ± 4.90 | 95.08 | 93.48 ± 4.85 | **95.51** | +2.03 |
| | | MRR | 96.67 ± 2.80 | 97.76 | 96.57 ± 2.04 | **96.78** | +0.21 |
| IMDB M-A LP | 5 | AUROC | 71.75 ± 2.52 | 72.65 | 70.55 ± 2.40 | **71.52** | +0.97 |
| | | MRR | 84.99 ± 1.52 | 85.47 | 84.21 ± 1.49 | **84.32** | +0.11 |

Per-seed test values:
- ACM NC macro-F1: 93.63 / 93.59 / 92.73.
- DBLP: 94.24 / 94.20 / 94.41.
- IMDB: 65.99 / 65.76 / 65.01.
- ACM P-P AUROC: 95.54 / **84.81** / 95.68 / 95.50 / 95.84.
- IMDB M-A AUROC: 72.76 / **66.59** / 72.09 / 70.63 / 70.68.

## Reading
- **NC: seed variance accounts for little of the gap.** The ensemble adds +0.2 (ACM), +0.3 (DBLP) and +0.7-0.9 (IMDB) F1 over the single-seed mean. The single-seed test std is already 0.1-0.5. The K = 8 eval-draw average (card 23 C4) already removes most of the within-model noise.
- **LP: most of the gain is the seed-1 collapse.** ACM P-P seed 1 scores 84.8 against about 95.6 for the other seeds. The ensemble (95.51) recovers that loss but does not beat the median seed (95.54). On IMDB M-A, seed 1 (66.6) also lags; the ensemble is +1.0 over the mean and 1.2 below the best seed. MRR gains are small (+0.1-0.2).
- **Recommendation (validation only):** the validation gains match the test gains in sign and order. Ensembling is not a Table 1 lever under the rule above. The lever it points to is LP seed stability: why seed 1 collapses on ACM P-P and IMDB M-A. That is outside card K, so it is reported here as a lead.
