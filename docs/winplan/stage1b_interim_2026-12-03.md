<!-- INTERIM snapshot 2026-12-03 23:40 JST of V4/tune4/stage1b_report.md (TSUBAME). NOT the final Stage 1b report: many sweeps have no finals yet; the table regenerates every 30 min. -->
# Card V4 Stage 1b results (validation-selected unless labelled; test never used for selection)

T-controlS / T-allS: structural input for featureless types is part of the model (author 2026-12-03); baselines keep their own inputs.

## acm

| row | val-selected: val / test (5 seeds) | test-selected (labelled): val / test | test gap (b)-(a) | trials |
|---|---|---|---|---|
| T-control | 95.34 / 93.10 | 94.79 / 93.60 (test-selected) | +0.49 | 98 |
| T-V4b | - / - | - / - (test-selected) | - | 92 |
| T-V1V4b | - / - | - / - (test-selected) | - | 39 (stopped at 40/99 trials (author, 2026-12-03)) |
| T-all | - / - | - / - (test-selected) | - | 68 |
| T-controlS | - / - | - / - (test-selected) | - | 41 |
| T-allS | - / - | - / - (test-selected) | - | 9 |
| wave-C control (untuned v3b) | 95.15 / 93.34 | - | - | - |
| best baseline test (our own runs): SeHGNN | 93.13 (PUB re-run, 5 seeds (status §9); best tuned cell H2G-former 90.99 (TSUBAME)) | | | |

## dblp

| row | val-selected: val / test (5 seeds) | test-selected (labelled): val / test | test gap (b)-(a) | trials |
|---|---|---|---|---|
| T-control | 95.06 / 94.37 | 95.10 / 94.53 (test-selected) | +0.16 | 98 |
| T-V4b | 95.05 / 94.25 | 94.77 / 94.75 (test-selected) | +0.50 | 98 |
| T-V1V4b | 95.14 / 94.79 | 94.49 / 94.76 (test-selected) | -0.03 | 98 |
| T-all | 95.29 / 94.24 | 94.41 / 94.83 (test-selected) | +0.59 | 100 |
| T-controlS | - / - | - / - (test-selected) | - | 54 |
| T-allS | - / - | - / - (test-selected) | - | 0 |
| wave-C control (untuned v3b) | 94.70 / 94.42 | - | - | - |
| best baseline test (our own runs): H2SGNN | 94.87 (PUB re-run, 5 seeds (status §9); best tuned cell H2G-former 93.40 (TSUBAME)) | | | |

## imdb

| row | val-selected: val / test (5 seeds) | test-selected (labelled): val / test | test gap (b)-(a) | trials |
|---|---|---|---|---|
| T-control | 65.96 / 64.51 | 65.96 / 64.51 (test-selected) | +0.00 | 98 |
| T-V4b | 64.70 / 63.39 | 65.07 / 64.04 (test-selected) | +0.65 | 98 |
| T-V1V4b | - / - | - / - (test-selected) | - | 98 |
| T-all | 60.74 / 61.55 | 60.74 / 61.55 (test-selected) | +0.00 | 100 |
| T-controlS | - / - | - / - (test-selected) | - | 100 |
| T-allS | - / - | - / - (test-selected) | - | 0 |
| wave-C control (untuned v3b) | 65.99 / 64.69 | - | - | - |
| best baseline test (our own runs): SeHGNN | 67.56 (PUB re-run, 5 seeds (status §9); best tuned cell H2G-former 64.50 (TSUBAME)) | | | |

## imdb_ma

| row | val-selected: val / test (5 seeds) | test-selected (labelled): val / test | test gap (b)-(a) | trials |
|---|---|---|---|---|
| T-control | 71.71 / 70.54 | 71.71 / 70.54 (test-selected) | +0.00 | 98 |
| T-V4b | 72.41 / 71.31 | 72.41 / 71.38 (test-selected) | +0.07 | 98 |
| T-V1V4b | - / - | - / - (test-selected) | - | 84 |
| T-all | 72.63 / 71.22 | 72.63 / 71.22 (test-selected) | +0.00 | 100 |
| T-controlS | - / - | - / - (test-selected) | - | 27 |
| T-allS | - / - | - / - (test-selected) | - | 0 |
| wave-C control (untuned v3b) | 71.71 / 70.54 | - | - | - |
| best baseline test (our own runs): PSHGCN | 78.86 (tuned cell, 5 seeds, ± 5.95 (lab TITAN RTX, run status); next HetSheaf 77.56) | | | |

## Dropped before tuning (author, 2026-12-02 late): Stage 1 seed-0 runs, control config, not tuned

| arm | acm val / test (Stage 1 run) | dblp val / test (Stage 1 run) | imdb val / test (Stage 1 run) | imdb_ma val / test (Stage 1 run) |
|---|---|---|---|---|
| T-V2 | V2_g0 93.56 / 92.64; V2_g02 95.27 / 93.51; V2_g05 94.30 / 94.12 | V2_g0 94.05 / 94.24; V2_g02 94.58 / 93.66; V2_g05 95.19 / 93.45 | V2_g0 61.79 / 59.92; V2_g02 65.70 / 63.15; V2_g05 66.20 / 65.47 | V2_g0 73.71 / 72.69; V2_g02 73.78 / 72.67; V2_g05 73.78 / 72.89 |
| T-V3 | V3a 94.37 / 93.30; V3b 94.94 / 93.18 | V3a 94.52 / 94.06; V3b 93.41 / 93.73 | V3a 65.48 / 65.56; V3b 67.06 / 64.65 | V3a 72.38 / 71.41; V3b 65.17 / 64.43 |

Baseline footnote: ACM PSHGCN (PUB re-run): 78.36 on 5 seeds; 93.70 on 4 seeds (seed 0 collapses). Kept out of 'best' until the author decides.

## §4 rule (control = T-control val-selected 5-seed finals; Δ vs wave-C control shown too)

| arm | Δ_acm | Δ_dblp | Δ_imdb | Δ_imdb_ma | S | eligible | Δwc_acm | Δwc_dblp | Δwc_imdb | Δwc_imdb_ma | S_wc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T-V4b | - | -0.02 | -1.26 | +0.70 | - | no: missing/failed finals | - | +0.35 | -1.29 | +0.70 | - |
| T-V1V4b | - | +0.07 | - | - | - | no: missing/failed finals | - | +0.44 | - | - | - |
| T-all | - | +0.22 | -5.22 | +0.92 | - | no: missing/failed finals | - | +0.59 | -5.24 | +0.92 | - |
| T-controlS | - | - | - | - | - | no: missing/failed finals | - | - | - | - | - |
| T-allS | - | - | - | - | - | no: missing/failed finals | - | - | - | - | - |

CANDIDATE: none (STOP & DISCUSS)

