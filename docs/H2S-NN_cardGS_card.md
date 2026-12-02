# Card GS: GPU sampling for the H2GB node-classification baselines

**Written for:** the author, the model session (spec owner) and whoever reviews the code.
**Status:** draft, ops session, 2026-12-03. Author go: "cancel the queued large-graph NC jobs, implement GPU sampling, write the card, fast". Not merged. Spec unchanged.

## Why
- Large H2GB NC cells (ogbn-mag, oag-cs, oag-eng, IEEE-CIS-G, PDNS, H-Pokec) are slow, and several cannot finish one trial in the 24 h job limit.
- Measured: PDNS GCN spends about 24 s of a 28 s epoch in sampling (§13, job 9550269). Card A found H-Pokec CPU-sampler-bound (1.19× from its other change).
- `gpu_1` gives about 6 loader workers.
- Card 14 moved H2S-NN's own sampler to the GPU: 10.2× on mag-year, 12.4× on PDNS.
- The baselines still use H2GB's CPU sampler: PyG `HGTLoader`, which calls `torch_sparse.hgt_sample`.
- 2026-12-03 01:40: the queued large NC jobs were cancelled (9652239, 9656747, 9656748, 9658868), and the six datasets were added to `PAUSED` in `t4_auto`.

## What (branch `card-gpusample`, from `v3b` `fe25277`; commit `c4e4804`)
- `src/baselines/gpu_hgt_sampler.py`: `GpuHGTSampler`, a drop-in for PyG's `HGTSampler`.
  - It reproduces torch_sparse 0.6.18 `hgt_sample_cpu` on CUDA:
    - budget `+1/deg` per unsampled in-neighbour;
    - more than 50 in-neighbours: a uniform 50 of them and `+1/50` each;
    - per hop and type, `num_samples` drawn without replacement with probability ∝ budget² (Gumbel top-k; the C++ code uses `multinomial`, same distribution);
    - adjacency among the sampled nodes, with the same 50 cap;
    - the C++ edge-id quirk is kept.
  - Output goes back to the CPU, so features, `filter_hetero_data` and the batch format are unchanged.
  - The CSC lives on the GPU once per graph.
- `src/baselines/minibatch.py` `hgt_loader`: when `H2SNN_GPU_SAMPLER=1`, workers are set to 0 and the sampler is swapped. Default off, so the default path is bit-identical.
- `tests/test_gpu_hgt_sampler.py`: one test. On a small hetero graph with a >50-degree hub, the inclusion frequency of every node over 4,000 draws matches the CPU sampler within 0.04, plus structural checks. CUDA only.
- `scripts/tsubame/probe_gpu_sampler.py`: seconds per batch, mean nodes per type and edges per relation, and peak GPU memory, CPU (6 workers) vs GPU, on the real training loader.

## Protocol consequence
- Same sampling distribution, different random draws. A cell run with the GPU sampler is not bit-identical to the CPU runs.
- If adopted, the spec must say which cells use it. For example, every cell tuned after the switch, with the sampler named in the appendix.
- Cells already done stay on the CPU sampler. Mixing is a model-session/author decision.

## Steps
1. Probe job 9659662 (gpu_1, ≤2 h): the test, then CPU vs GPU on H-Pokec, ogbn-mag, PDNS at batch 256 (GCN fan-out).
2. If the GPU is clearly faster and the node/edge means match: one real trial of one cell in both modes, comparing epoch time and validation score.
3. Author + model session: spec text, which cells, then release the paused datasets.

## Decision rules (author delegated to ops + model session, 2026-12-03 night; model session reply)
1. **Pass:**
   - the inclusion-frequency test passes (every node within 0.04 over 4,000 draws);
   - GPU s/batch ≤ 1/3 of CPU (6 workers) on ≥ 2 of 3 datasets;
   - node counts per type and edge counts per relation within 5 % of CPU.
2. **If pass:** one paired CPU-vs-GPU trial (same config and seed) as a sanity check. It fails only if the epoch is not faster or validation differs by more than about 2 points. Both values are recorded. Then the unfinished large H2GB NC baseline sweeps continue with the GPU sampler; completed trials are kept.
3. **If fail:** unpause the six datasets on the CPU sampler.
4. **NSD** on ogbn-mag, oag-cs, oag-eng, PDNS and H-Pokec NC is **paused, not dropped** (author correction, 2026-12-03). PDNS is not given up either.
   - If the probe passes, NSD is checked with the GPU sampler on a cheap dataset against its old CPU runs. For example, IEEE-CIS-G, which has 5 completed CPU trials: rerun one of their configs, and compare epoch time and validation.
   - If NSD gets much faster, one NSD trial goes on one of the five large cells, to see whether a trial now fits 24 h. If it does, the five cells are reopened on the GPU sampler.
   - "N/A (compute)" (draft AI3) is used only if NSD still does not fit after this check.
- **Spec 1.36 (AI2 sampler, AI3 NSD):** drafted by the model session. It is written into the spec only after the author confirms in that session. Runs do not depend on it.

## Results (probe 9659662, H100, 16 cores, batch 256, GCN fan-out, 64 batches after 4 warm-up)

| Dataset | GPU s/batch | CPU 6 workers s/batch (mean / median) | GPU vs CPU | Nodes per type, max diff | Edges per relation, max diff | Peak GPU |
|---|---|---|---|---|---|---|
| H-Pokec | 1.008 | 0.098 / 0.009 | 10.3× slower | 1.9 % | 5.9 % (2 relations > 5 %, mean +2.8 %) | 0.61 GiB |
| ogbn-mag | 0.349 | 0.075 / 0.0003 | 4.7× slower | 0.1 % | 0.5 % | 0.38 GiB |
| PDNS | 0.162 | 0.026 / 0.007 | 6.1× slower | 0.0 % | 1.7 % | 0.61 GiB |

- The unit test did not run: `pytest` is not installed in `h2snn-b` on TSUBAME.
- **Verdict: fail (rule 1, speed).** The GPU sampler is 4.7–10× slower than the CPU sampler with 6 workers. It runs Python per hop and per type, with many small kernels and host syncs. The distribution matches on ogbn-mag and PDNS. H-Pokec is slightly high on edges (+2.8 % mean); not investigated, since the card stops here.
- **Main finding:** with 6 workers, sampling costs only 0.03–0.1 s per batch on average, and the median is about 0 because workers prefetch. Sampling is **not** the bottleneck of these trials. The time goes to model compute and evaluation. So neither GPU sampling nor more CPU (`node_q`) would shorten them much. (The old "24 of 28 s" PDNS figure was measured with 0 workers, before card 21.)
- **Action (rule 3, 2026-12-03 ~04:00):**
  - The six datasets are released on the CPU sampler.
  - NSD on the 5 large NC cells stays out (`NA_TOKENS`), for the author to decide. NSD H-Pokec task 9659598.3 was deleted.
  - Note: the 02:00 cron pass had already resubmitted the cancelled lines (9659595 PDNS CSNN seeds, 9659596, 9659597, 9659598). The `PAUSED` edit was not in effect for that pass; the cause is not established.
- Branch `card-gpusample` is kept, not merged. Nothing uses it.
