# Draft spec text after the 2026-12-16 audit (NOT applied; for the author)

Proposed as a changes entry of the next spec version (1.38) in `docs/H2S-NN_methodology_spec.md`. Each item takes effect only
with the author's approval of its card. Evidence: `docs/H2S-NN_audit_report_2026-12-16.md`.

**(AK1, card 1) Input normalisation on H2GB for two baselines.** On the H2GB datasets, HetSheaf's preprocessing chain is
`Constant`, `ToUndirected`, `RemoveSelfLoops`, `RemoveDuplicatedEdges` without `NormalizeFeatures` (that transform, written
for HGB's non-negative bag-of-words features, removes almost all variation from H2GB's signed embeddings: std / mean |x| of
oag-cs papers 0.64 → 0.0026); HGB datasets keep the full chain. On IEEE-CIS-G, H2SGNN and HetSheaf receive the target
features standardised with training-set statistics (H2GB's transform leaves every row near-constant, and these two models
have no input normalisation; both predicted only the majority class in 40 of 40 trials). Cells: HetSheaf on every H2GB NC
dataset; H2SGNN IEEE-CIS-G. Configurations: [option A: IEEE re-tuned, other HetSheaf cells keep their selected
configuration, footnoted / option B: all re-tuned]. Stated in the appendix list of differences.

**(AK2, card 2) Early stopping waits for the first improvement.** On the H2GB NC datasets, for tuned baselines and H2S-NN: while
the best validation-subset evaluation is still the first evaluation, a run does not stop before epoch 200; after its first
improvement, patience 40 counts from the best evaluation as before. Reruns: final seeds whose best epoch is the first
evaluation (HiNormer oag-cs seeds 0, 2, 4; oag-eng seeds 1–4; any H2S-NN seed listed by ops).

**(AK3, card 3) MAGNN link prediction scored in mixed batches.** MAGNN's meta-path attention is a mean over the nodes of one
forward call; validation and test pairs are therefore scored with positives and negatives in the same randomly ordered
batches (as HGB's MAGNN test). The MAGNN LP numbers obtained with separate positive and negative batches are withdrawn
[option A: re-tuned / B: finals at the old configuration, footnoted / C: printed as "—" with a footnote].

**(AK4, table) Metric of the H2GB columns.** Table 1 prints H2GB's metric on the H2GB datasets: accuracy (ogbn-mag, mag-year,
oag-*, H-Pokec) and F1 of class 1 (IEEE-CIS-G, PDNS; derived from accuracy, Macro-F1 and the test class counts, or recomputed),
with Macro-F1 for every H2GB cell in the appendix. HGB columns keep Macro-F1. Selection is unchanged (validation-subset
Macro-F1). Reason: oag-cs has 3,514 venue classes (1,314 present in validation), where Macro-F1 is 2–9 % for every method.
