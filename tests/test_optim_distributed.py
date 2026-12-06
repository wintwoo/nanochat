"""
Distributed multi-chip parity test for MuonAdamW on TPU (tpu_dist) or CUDA (nccl).

Launch on TPU v6e-4:
    eval $(python3 -m torch.tpu.distributed | sed 's/^/export /')
    torchrun --standalone --nproc_per_node=$WORLD_SIZE tests/test_optim_distributed.py
"""

import torch
import torch.distributed as dist

from nanochat.common import autodetect_device_type, compute_cleanup, compute_init
from nanochat.optim import MuonAdamW


ADAMW_SMALL_SHAPE = (48,)       # numel < 1024 -> dist.all_reduce(AVG)
ADAMW_LARGE_SHAPE = (1024, 4)   # numel >= 1024, shape[0] % 4 == 0 -> reduce_scatter + all_gather
MUON_WIDE_SHAPE = (32, 64)      # K=3 params across 4 ranks (tests padding)
MUON_TALL_SHAPE = (64, 32)      # K=5 params across 4 ranks (tests >1 param/rank + padding)


def _cpu_randn(shape, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=gen, dtype=torch.float32)


def _make_model_params(device, seed=1337, offset=0.0):
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def make_p(shape):
        t = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05 + offset
        return torch.nn.Parameter(t.to(device))

    params = [make_p(ADAMW_SMALL_SHAPE), make_p(ADAMW_LARGE_SHAPE)]
    params += [make_p(MUON_WIDE_SHAPE) for _ in range(3)]
    params += [make_p(MUON_TALL_SHAPE) for _ in range(5)]
    groups = [
        dict(kind="adamw", params=params[0:1], lr=0.02, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.01),
        dict(kind="adamw", params=params[1:2], lr=0.02, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
        dict(kind="muon", params=params[2:5], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.0),
        dict(kind="muon", params=params[5:10], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.0),
    ]
    return params, groups


def _assert_all_ranks_equal(params, rank, world_size, device):
    for idx, p in enumerate(params):
        local_flat = p.detach().contiguous().view(1, -1)
        gathered = torch.empty((world_size, local_flat.numel()), dtype=local_flat.dtype, device=device)
        dist.all_gather_into_tensor(gathered, local_flat)
        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            torch.accelerator.synchronize()
        gathered_cpu = gathered.cpu()
        for r in range(1, world_size):
            assert torch.equal(gathered_cpu[0], gathered_cpu[r]), (
                f"Rank mismatch on param {idx} (shape={tuple(p.shape)}): "
                f"max diff={(gathered_cpu[0] - gathered_cpu[r]).abs().max().item()}"
            )


def test_distributed_adamw_matches_cpu_reference(rank, world_size, device):
    """4-rank sharded AdamW with per-rank distinct gradients matches CPU AdamW on the mean gradient."""
    hypers_small = dict(lr=0.01, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    hypers_large = dict(lr=0.01, betas=(0.85, 0.96), eps=1e-8, weight_decay=0.05)

    p_small_cpu = torch.nn.Parameter(_cpu_randn(ADAMW_SMALL_SHAPE, seed=101))
    p_large_cpu = torch.nn.Parameter(_cpu_randn(ADAMW_LARGE_SHAPE, seed=102))
    p_ve_cpu = [torch.nn.Parameter(_cpu_randn(ADAMW_LARGE_SHAPE, seed=110 + i)) for i in range(4)]

    p_small_dev = torch.nn.Parameter(p_small_cpu.detach().clone().to(device))
    p_large_dev = torch.nn.Parameter(p_large_cpu.detach().clone().to(device))
    p_ve_dev = [torch.nn.Parameter(p.detach().clone().to(device)) for p in p_ve_cpu]

    opt_dist = MuonAdamW([
        dict(kind="adamw", params=[p_small_dev], **hypers_small),
        dict(kind="adamw", params=[p_large_dev], **hypers_large),
        dict(kind="adamw", params=p_ve_dev, **hypers_large),
    ])
    opt_ref = torch.optim.AdamW([
        dict(params=[p_small_cpu], **hypers_small),
        dict(params=[p_large_cpu], **hypers_large),
        dict(params=p_ve_cpu, **hypers_large),
    ])

    for step in range(8):
        # Generate distinct gradients per rank; reference receives exact average across ranks
        small_grads = [_cpu_randn(ADAMW_SMALL_SHAPE, seed=1000 + step * 16 + r) for r in range(world_size)]
        large_grads = [_cpu_randn(ADAMW_LARGE_SHAPE, seed=2000 + step * 16 + r) for r in range(world_size)]
        ve_grads = [
            [_cpu_randn(ADAMW_LARGE_SHAPE, seed=3000 + i * 500 + step * 16 + r) for r in range(world_size)]
            for i in range(4)
        ]

        p_small_dev.grad = small_grads[rank].to(device)
        p_large_dev.grad = large_grads[rank].to(device)
        for i in range(4):
            p_ve_dev[i].grad = ve_grads[i][rank].to(device)
        opt_dist.step()

        p_small_cpu.grad = sum(small_grads) / world_size
        p_large_cpu.grad = sum(large_grads) / world_size
        for i in range(4):
            p_ve_cpu[i].grad = sum(ve_grads[i]) / world_size
        opt_ref.step()

    _assert_all_ranks_equal([p_small_dev, p_large_dev, *p_ve_dev], rank, world_size, device)
    torch.testing.assert_close(p_small_dev.detach().cpu(), p_small_cpu.detach(), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(p_large_dev.detach().cpu(), p_large_cpu.detach(), rtol=1e-4, atol=1e-5)
    for i in range(4):
        torch.testing.assert_close(p_ve_dev[i].detach().cpu(), p_ve_cpu[i].detach(), rtol=1e-4, atol=1e-5)
    if rank == 0:
        print("PASS: test_distributed_adamw_matches_cpu_reference", flush=True)


def test_distributed_muon_adamw_sync_and_zero_sum_noise(rank, world_size, device):
    """
    All 4 ranks optimize toward shared targets with huge zero-sum per-rank gradient noise.
    Only accurate cross-rank ReduceOp.AVG cancels the noise so all ranks stay bitwise identical
    and converge smoothly across both AdamW and padded Muon stacks.
    """
    target_params, _ = _make_model_params(device, seed=999, offset=0.0)
    targets = [p.detach().clone() for p in target_params]
    params, groups = _make_model_params(device, seed=999, offset=0.1)
    opt = MuonAdamW(groups)

    def distances():
        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            torch.accelerator.synchronize()
        return [(p.detach() - t).norm().item() for p, t in zip(params, targets)]

    initial = distances()
    # Deterministic zero-sum noise weights per rank (sums to 0 across even world_size)
    noise_sign = 1.0 if (rank % 2 == 0) else -1.0
    for step in range(25):
        for idx, (p, t) in enumerate(zip(params, targets)):
            # Pairwise cancelling noise: rank 0 cancels rank 1, rank 2 cancels rank 3
            pair_seed = 5000 + step * 100 + idx * 10 + (rank // 2)
            noise = (_cpu_randn(p.shape, seed=pair_seed) * 5.0 * noise_sign).to(device)
            p.grad = 2.0 * (p.detach() - t) + noise
        opt.step()

    _assert_all_ranks_equal(params, rank, world_size, device)
    final = distances()
    for idx, (d0, d1) in enumerate(zip(initial, final)):
        assert d1 < 0.5 * d0, f"rank {rank} param {idx} did not converge: {d0:.4f} -> {d1:.4f}"
        assert torch.isfinite(params[idx]).all(), f"rank {rank} param {idx} has non-finite values"
    if rank == 0:
        print(f"PASS: test_distributed_muon_adamw_sync_and_zero_sum_noise (world_size={world_size})", flush=True)


def main():
    device_type = autodetect_device_type()
    ddp, rank, local_rank, world_size, device = compute_init(device_type)
    assert ddp and world_size >= 2, f"Expected distributed run with world_size>=2, got world_size={world_size}"
    try:
        test_distributed_adamw_matches_cpu_reference(rank, world_size, device)
        test_distributed_muon_adamw_sync_and_zero_sum_noise(rank, world_size, device)
        dist.barrier()
        if rank == 0:
            print(f"ALL DISTRIBUTED OPTIMIZER TESTS PASSED (world_size={world_size}, device={device})", flush=True)
    finally:
        compute_cleanup()


if __name__ == "__main__":
    main()
