"""Card GS: the GPU HGT sampler matches torch_sparse's `hgt_sample` in distribution on a small heterogeneous graph
(inclusion frequency of every node over many draws) and returns a well-formed subgraph. CUDA only."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _graph():
    from torch_geometric.data import HeteroData

    g = torch.Generator().manual_seed(0)
    data = HeteroData()
    data["a"].num_nodes, data["b"].num_nodes = 40, 120
    ab = torch.stack([torch.randint(0, 40, (900,), generator=g), torch.randint(0, 120, (900,), generator=g)])
    ab = torch.unique(ab, dim=1)
    hub = torch.stack([torch.zeros(80, dtype=torch.long), torch.arange(80)])  # a0 -> 80 b nodes (> 50)
    ab = torch.unique(torch.cat([ab, hub], 1), dim=1)
    data["a", "to", "b"].edge_index = ab
    data["b", "rev", "a"].edge_index = ab.flip(0)
    return data


def _freq(sampler, seeds, runs):
    from torch_geometric.sampler import NodeSamplerInput

    counts = {"a": torch.zeros(40), "b": torch.zeros(120)}
    out = None
    for _ in range(runs):
        out = sampler.sample_from_nodes(NodeSamplerInput(input_id=None, node=seeds, input_type="a"))
        for t, v in out.node.items():
            counts[t][v.cpu()] += 1
    return {t: c / runs for t, c in counts.items()}, out


def test_inclusion_frequency_and_structure():
    from torch_geometric.sampler.hgt_sampler import HGTSampler

    from src.baselines.gpu_hgt_sampler import GpuHGTSampler

    data = _graph()
    sizes = {"a": [3, 3], "b": [6, 6]}
    cpu = HGTSampler(data, num_samples=sizes)
    gpu = GpuHGTSampler(cpu, torch.device("cuda"))
    gpu.set_num_nodes({"a": 40, "b": 120})
    seeds = torch.tensor([0, 5, 9])
    torch.manual_seed(0)
    f_cpu, _ = _freq(cpu, seeds, 4000)
    f_gpu, out = _freq(gpu, seeds, 4000)
    for t in ("a", "b"):
        assert (f_cpu[t] - f_gpu[t]).abs().max() < 0.04, t
    # structure: seeds first, edges only between sampled nodes, local indices in range
    assert torch.equal(out.node["a"][:3], seeds)
    for et, r in out.row.items():
        c = out.col[et]
        assert r.numel() == c.numel()
        if r.numel():
            assert int(r.max()) < out.node[et[0]].numel() and int(c.max()) < out.node[et[2]].numel()
