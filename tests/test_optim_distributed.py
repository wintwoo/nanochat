"""
Distributed multi-chip parity test for MuonAdamW on TPU (tpu_dist) or CUDA (nccl).

Launch on TPU v6e-4:
    eval $(python3 -m torch.tpu.distributed | sed 's/^/export /')
    torchrun --standalone --nproc_per_node=$WORLD_SIZE tests/test_optim_distributed.py
"""

import os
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
    prev_bf16 = os.environ.get("NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER")
    os.environ["NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER"] = "0"
    try:
        _test_distributed_adamw_matches_cpu_reference_impl(rank, world_size, device)
    finally:
        if prev_bf16 is None:
            os.environ.pop("NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER", None)
        else:
            os.environ["NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER"] = prev_bf16


def _test_distributed_adamw_matches_cpu_reference_impl(rank, world_size, device):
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
    prev_bf16 = os.environ.get("NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER")
    os.environ["NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER"] = "0"
    try:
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
    finally:
        if prev_bf16 is None:
            os.environ.pop("NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER", None)
        else:
            os.environ["NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER"] = prev_bf16


def _state_dict_to_cpu(sd):
    if isinstance(sd, torch.Tensor):
        return sd.detach().cpu().clone()
    if isinstance(sd, dict):
        return {k: _state_dict_to_cpu(v) for k, v in sd.items()}
    if isinstance(sd, list):
        return [_state_dict_to_cpu(v) for v in sd]
    return sd


def test_compiled_vs_eager_parity_and_checkpoint_compat(rank, world_size, device):
    """
    Verify WS5 compiled in-graph MuonAdamW (NANOCHAT_TPU_COMPILED_OPTIM=1) matches
    eager MuonAdamW (NANOCHAT_TPU_COMPILED_OPTIM=0) across AdamW + padded Muon groups
    and supports bidirectional optim_*_rank{r}.pt state_dict checkpoint resume.
    """
    if device.type != "tpu":
        return

    params_eager, groups_eager = _make_model_params(device, seed=2026, offset=0.05)
    params_comp, groups_comp = _make_model_params(device, seed=2026, offset=0.05)
    opt_eager = MuonAdamW(groups_eager)
    opt_comp = MuonAdamW(groups_comp)

    prev = os.environ.get("NANOCHAT_TPU_COMPILED_OPTIM")
    prev_bf16 = os.environ.get("NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER")
    prev_bkt = os.environ.get("NANOCHAT_TPU_MUON_BUCKET_SIZE")
    try:
        os.environ["NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER"] = "0"
        os.environ["NANOCHAT_TPU_MUON_BUCKET_SIZE"] = "0"
        # Phase 1: 4 steps eager vs compiled
        for step in range(4):
            grads = [(_cpu_randn(p.shape, seed=7000 + step * 100 + idx * 16 + rank) * 0.1).to(device)
                     for idx, p in enumerate(params_eager)]
            for p, g in zip(params_eager, grads):
                p.grad = g.clone()
            for p, g in zip(params_comp, grads):
                p.grad = g.clone()

            os.environ["NANOCHAT_TPU_COMPILED_OPTIM"] = "0"
            opt_eager.step()
            os.environ["NANOCHAT_TPU_COMPILED_OPTIM"] = "1"
            opt_comp.step()

        _assert_all_ranks_equal(params_comp, rank, world_size, device)
        torch.accelerator.synchronize()
        for idx, (pe, pc) in enumerate(zip(params_eager, params_comp)):
            torch.testing.assert_close(pc.detach().cpu(), pe.detach().cpu(), rtol=1e-4, atol=1e-5)

        # Phase 2: Verify state_dict schema/shapes match & test bidirectional resume
        sd_eager_cpu = _state_dict_to_cpu(opt_eager.state_dict())
        sd_comp_cpu = _state_dict_to_cpu(opt_comp.state_dict())
        assert set(sd_eager_cpu["state"].keys()) == set(sd_comp_cpu["state"].keys()), "state_dict keys mismatch"
        for k in sd_eager_cpu["state"]:
            se, sc = sd_eager_cpu["state"][k], sd_comp_cpu["state"][k]
            assert set(se.keys()) == set(sc.keys()), f"state[{k}] field mismatch: {se.keys()} vs {sc.keys()}"
            for f in se:
                if isinstance(se[f], torch.Tensor):
                    assert se[f].shape == sc[f].shape and se[f].dtype == sc[f].dtype, (
                        f"state[{k}][{f}] shape/dtype mismatch: {se[f].shape}/{se[f].dtype} vs {sc[f].shape}/{sc[f].dtype}"
                    )
                    torch.testing.assert_close(sc[f], se[f], rtol=1e-4, atol=1e-5)
                else:
                    assert se[f] == sc[f], f"state[{k}][{f}] scalar mismatch: {se[f]} vs {sc[f]}"

        # Resume compiled optimizer from eager checkpoint and eager optimizer from compiled checkpoint
        params_c_from_e, groups_c_from_e = _make_model_params(device, seed=2026, offset=0.05)
        for dst, src in zip(params_c_from_e, params_eager):
            dst.data.copy_(src.data)
        opt_c_from_e = MuonAdamW(groups_c_from_e)
        opt_c_from_e.load_state_dict(sd_eager_cpu)

        params_e_from_c, groups_e_from_c = _make_model_params(device, seed=2026, offset=0.05)
        for dst, src in zip(params_e_from_c, params_comp):
            dst.data.copy_(src.data)
        opt_e_from_c = MuonAdamW(groups_e_from_c)
        opt_e_from_c.load_state_dict(sd_comp_cpu)

        for step in range(4, 7):
            grads = [(_cpu_randn(p.shape, seed=7000 + step * 100 + idx * 16 + rank) * 0.1).to(device)
                     for idx, p in enumerate(params_c_from_e)]
            for p, g in zip(params_c_from_e, grads):
                p.grad = g.clone()
            for p, g in zip(params_e_from_c, grads):
                p.grad = g.clone()

            os.environ["NANOCHAT_TPU_COMPILED_OPTIM"] = "1"
            opt_c_from_e.step()
            os.environ["NANOCHAT_TPU_COMPILED_OPTIM"] = "0"
            opt_e_from_c.step()

        _assert_all_ranks_equal(params_c_from_e, rank, world_size, device)
        torch.accelerator.synchronize()
        for idx, (pe, pc) in enumerate(zip(params_e_from_c, params_c_from_e)):
            torch.testing.assert_close(pc.detach().cpu(), pe.detach().cpu(), rtol=1e-4, atol=1e-5)

        if rank == 0:
            print("PASS: test_compiled_vs_eager_parity_and_checkpoint_compat", flush=True)
    finally:
        for k, v in (
            ("NANOCHAT_TPU_COMPILED_OPTIM", prev),
            ("NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER", prev_bf16),
            ("NANOCHAT_TPU_MUON_BUCKET_SIZE", prev_bkt),
        ):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_bf16_muon_reduce_scatter_and_bucket_parity(rank, world_size, device):
    """
    Verify WS8 BF16 Muon reduce_scatter (NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER=1) and
    layer-bucketed Muon stacks (NANOCHAT_TPU_MUON_BUCKET_SIZE=world_size) maintain
    bitwise cross-rank equality, fp32 state_dict compatibility, and close parity vs fp32.
    """
    if device.type != "tpu":
        return

    # 1) BF16 Muon reduce_scatter vs FP32 compiled reference + checkpoint schema check
    params_fp32, groups_fp32 = _make_model_params(device, seed=3030, offset=0.05)
    params_bf16, groups_bf16 = _make_model_params(device, seed=3030, offset=0.05)
    opt_fp32 = MuonAdamW(groups_fp32)
    opt_bf16 = MuonAdamW(groups_bf16)

    prev_comp = os.environ.get("NANOCHAT_TPU_COMPILED_OPTIM")
    prev_bf16 = os.environ.get("NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER")
    prev_bkt = os.environ.get("NANOCHAT_TPU_MUON_BUCKET_SIZE")
    try:
        os.environ["NANOCHAT_TPU_COMPILED_OPTIM"] = "1"
        os.environ["NANOCHAT_TPU_MUON_BUCKET_SIZE"] = "0"
        for step in range(4):
            grads = [(_cpu_randn(p.shape, seed=8000 + step * 100 + idx * 16 + rank) * 0.1).to(device)
                     for idx, p in enumerate(params_fp32)]
            for p, g in zip(params_fp32, grads):
                p.grad = g.clone()
            for p, g in zip(params_bf16, grads):
                p.grad = g.clone()
            os.environ["NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER"] = "0"
            opt_fp32.step()
            os.environ["NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER"] = "1"
            opt_bf16.step()

        _assert_all_ranks_equal(params_bf16, rank, world_size, device)
        torch.accelerator.synchronize()
        for idx, (pf, pb) in enumerate(zip(params_fp32, params_bf16)):
            # AdamW params (0, 1) are untouched (exact); Muon params (2+) match within BF16 grad tolerance
            tol = (1e-4, 1e-5) if idx < 2 else (2e-2, 2e-3)
            torch.testing.assert_close(pb.detach().cpu(), pf.detach().cpu(), rtol=tol[0], atol=tol[1])

        sd_fp32 = _state_dict_to_cpu(opt_fp32.state_dict())
        sd_bf16 = _state_dict_to_cpu(opt_bf16.state_dict())
        assert set(sd_fp32["state"].keys()) == set(sd_bf16["state"].keys())
        for k in sd_fp32["state"]:
            for f, v in sd_fp32["state"][k].items():
                if isinstance(v, torch.Tensor):
                    assert sd_bf16["state"][k][f].shape == v.shape
                    assert sd_bf16["state"][k][f].dtype == v.dtype

        # 2) Bucketed Muon (k = 2 * world_size, bucket_size = world_size) vs unbucketed BF16
        k_bkt = 2 * world_size
        gen = torch.Generator(device="cpu").manual_seed(4040)
        base_tensors = [torch.randn((32, 64), generator=gen, dtype=torch.float32) * 0.05 for _ in range(k_bkt)]
        p_unbkt = [torch.nn.Parameter(t.clone().to(device)) for t in base_tensors]
        p_bkt = [torch.nn.Parameter(t.clone().to(device)) for t in base_tensors]
        opt_unbkt = MuonAdamW([dict(kind="muon", params=p_unbkt, lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.0)])
        opt_bkt = MuonAdamW([dict(kind="muon", params=p_bkt, lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.0)])

        os.environ["NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER"] = "1"
        for step in range(3):
            grads = [(_cpu_randn((32, 64), seed=9000 + step * 100 + idx * 16 + rank) * 0.1).to(device)
                     for idx in range(k_bkt)]
            for p, g in zip(p_unbkt, grads):
                p.grad = g.clone()
            for p, g in zip(p_bkt, grads):
                p.grad = g.clone()
            os.environ["NANOCHAT_TPU_MUON_BUCKET_SIZE"] = "0"
            opt_unbkt.step()
            os.environ["NANOCHAT_TPU_MUON_BUCKET_SIZE"] = str(world_size)
            opt_bkt.step()

        _assert_all_ranks_equal(p_bkt, rank, world_size, device)
        torch.accelerator.synchronize()
        assert opt_bkt.state[p_bkt[0]]["momentum_buffer"].detach().cpu().abs().sum().item() > 0, (
            "Bucketed Muon momentum_buffer was not updated in place"
        )
        for pu, pb in zip(p_unbkt, p_bkt):
            torch.testing.assert_close(pb.detach().cpu(), pu.detach().cpu(), rtol=2e-2, atol=2e-3)

        if rank == 0:
            print("PASS: test_bf16_muon_reduce_scatter_and_bucket_parity", flush=True)
    finally:
        for k, v in (
            ("NANOCHAT_TPU_COMPILED_OPTIM", prev_comp),
            ("NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER", prev_bf16),
            ("NANOCHAT_TPU_MUON_BUCKET_SIZE", prev_bkt),
        ):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_bf16_weights_sharded_master_parity_and_checkpoint(rank, world_size, device):
    """
    Verify WS11 (NANOCHAT_TPU_BF16_WEIGHTS=1):
    - BF16 Muon model weights + sharded 1/world_size FP32 master_params match FP32 baseline
    - 0.00e+00 cross-rank parameter equality across all ranks
    - All optimizer states (master_params, momentum_buffer, second_momentum_buffer) stay float32
    - Checkpoint save/resume preserves FP32 master_params (no silent BF16 downcast) and supports
      resuming legacy FP32 checkpoints into BF16-weight models
    """
    if device.type != "tpu":
        return

    def _make_bf16_muon_params(src_params):
        bf16_params = []
        for idx, p in enumerate(src_params):
            # AdamW params (idx < 2: scalars + lm_head) stay float32; Muon matrix params (idx >= 2) are bfloat16
            t = p.detach().clone().to(dtype=torch.bfloat16 if idx >= 2 else torch.float32)
            bf16_params.append(torch.nn.Parameter(t))
        groups = [
            dict(kind="adamw", params=bf16_params[0:1], lr=0.02, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=bf16_params[1:2], lr=0.02, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind="muon", params=bf16_params[2:5], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.01),
            dict(kind="muon", params=bf16_params[5:10], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.01),
        ]
        return bf16_params, groups

    params_fp32, groups_fp32 = _make_model_params(device, seed=5050, offset=0.05)
    # Match weight_decay=0.01 on Muon groups to exercise cautious weight decay on master_params
    for g in groups_fp32[2:]:
        g["weight_decay"] = 0.01
    params_bf16, groups_bf16 = _make_bf16_muon_params(params_fp32)
    params_bf16_eager, groups_bf16_eager = _make_bf16_muon_params(params_fp32)

    opt_fp32 = MuonAdamW(groups_fp32)
    opt_bf16 = MuonAdamW(groups_bf16)
    opt_bf16_eager = MuonAdamW(groups_bf16_eager)

    prev_comp = os.environ.get("NANOCHAT_TPU_COMPILED_OPTIM")
    prev_bf16_rs = os.environ.get("NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER")
    prev_bkt = os.environ.get("NANOCHAT_TPU_MUON_BUCKET_SIZE")
    try:
        os.environ["NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER"] = "1"
        os.environ["NANOCHAT_TPU_MUON_BUCKET_SIZE"] = "0"

        for step in range(5):
            grads_fp32 = [
                (_cpu_randn(p.shape, seed=11000 + step * 100 + idx * 16 + rank) * 0.1).to(device)
                for idx, p in enumerate(params_fp32)
            ]
            for p, g in zip(params_fp32, grads_fp32):
                p.grad = g.clone()
            grads_map_comp = {p: g.clone() for p, g in zip(params_bf16, grads_fp32)}
            grads_map_eager = {p: g.clone() for p, g in zip(params_bf16_eager, grads_fp32)}

            os.environ["NANOCHAT_TPU_COMPILED_OPTIM"] = "1"
            opt_fp32.step()
            opt_bf16.step(grads=grads_map_comp)
            os.environ["NANOCHAT_TPU_COMPILED_OPTIM"] = "0"
            opt_bf16_eager.step(grads=grads_map_eager)

        _assert_all_ranks_equal(params_bf16, rank, world_size, device)
        _assert_all_ranks_equal(params_bf16_eager, rank, world_size, device)
        torch.accelerator.synchronize()

        # Verify FP32 state dtypes & sharded master_params exist for all Muon groups
        for g in opt_bf16.param_groups:
            if g["kind"] == "muon":
                st = opt_bf16.state[g["params"][0]]
                assert "master_params" in st, "Missing sharded FP32 master_params in Muon state"
                for key in ("master_params", "momentum_buffer", "second_momentum_buffer"):
                    assert st[key].dtype == torch.float32, f"Expected float32 for {key}, got {st[key].dtype}"

        # Compare BF16-weights vs FP32 baseline and compiled vs eager BF16-weights
        for idx, (pf, pb, pbe) in enumerate(zip(params_fp32, params_bf16, params_bf16_eager)):
            if idx < 2:
                assert pb.dtype == torch.float32
                torch.testing.assert_close(pb.detach().cpu(), pf.detach().cpu(), rtol=1e-4, atol=1e-5)
            else:
                assert pb.dtype == torch.bfloat16
                torch.testing.assert_close(pb.detach().float().cpu(), pf.detach().cpu(), rtol=2e-2, atol=2e-3)
            torch.testing.assert_close(pb.detach().float().cpu(), pbe.detach().float().cpu(), rtol=2e-2, atol=2e-3)

        # Checkpoint save/resume test: CPU-staged state_dict -> fresh BF16-weight model + MuonAdamW
        sd_bf16_cpu = _state_dict_to_cpu(opt_bf16.state_dict())
        params_resumed, groups_resumed = _make_bf16_muon_params(params_bf16)
        opt_resumed = MuonAdamW(groups_resumed)
        opt_resumed.load_state_dict(sd_bf16_cpu)
        for g in opt_resumed.param_groups:
            if g["kind"] == "muon":
                st = opt_resumed.state[g["params"][0]]
                assert "master_params" in st, "master_params lost after load_state_dict"
                for key in ("master_params", "momentum_buffer", "second_momentum_buffer"):
                    assert st[key].dtype == torch.float32, f"load_state_dict downcast {key} to {st[key].dtype}"

        os.environ["NANOCHAT_TPU_COMPILED_OPTIM"] = "1"
        for step in range(5, 8):
            grads_fp32 = [
                (_cpu_randn(p.shape, seed=11000 + step * 100 + idx * 16 + rank) * 0.1).to(device)
                for idx, p in enumerate(params_bf16)
            ]
            opt_bf16.step(grads={p: g.clone() for p, g in zip(params_bf16, grads_fp32)})
            opt_resumed.step(grads={p: g.clone() for p, g in zip(params_resumed, grads_fp32)})

        _assert_all_ranks_equal(params_resumed, rank, world_size, device)
        torch.accelerator.synchronize()
        for pb, pr in zip(params_bf16, params_resumed):
            assert torch.equal(pb.detach().cpu(), pr.detach().cpu()), "Resumed BF16-weight optimizer diverged"

        # Legacy FP32 checkpoint resume into BF16-weight model
        sd_fp32_cpu = _state_dict_to_cpu(opt_fp32.state_dict())
        params_from_legacy, groups_from_legacy = _make_bf16_muon_params(params_fp32)
        opt_from_legacy = MuonAdamW(groups_from_legacy)
        opt_from_legacy.load_state_dict(sd_fp32_cpu)
        opt_from_legacy.seed_muon_master_params(
            {id(p_new): p_old.detach().cpu() for p_new, p_old in zip(params_from_legacy, params_fp32)},
            rank, world_size,
        )
        for g in opt_from_legacy.param_groups:
            if g["kind"] == "muon":
                st = opt_from_legacy.state[g["params"][0]]
                for key in ("master_params", "momentum_buffer", "second_momentum_buffer"):
                    assert st[key].dtype == torch.float32, f"Legacy resume {key} dtype is {st[key].dtype}"
        grads_step5 = [
            (_cpu_randn(p.shape, seed=11500 + idx * 16 + rank) * 0.1).to(device)
            for idx, p in enumerate(params_from_legacy)
        ]
        opt_from_legacy.step(grads={p: g.clone() for p, g in zip(params_from_legacy, grads_step5)})
        _assert_all_ranks_equal(params_from_legacy, rank, world_size, device)

        if rank == 0:
            print("PASS: test_bf16_weights_sharded_master_parity_and_checkpoint", flush=True)
    finally:
        for k, v in (
            ("NANOCHAT_TPU_COMPILED_OPTIM", prev_comp),
            ("NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER", prev_bf16_rs),
            ("NANOCHAT_TPU_MUON_BUCKET_SIZE", prev_bkt),
        ):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main():
    device_type = autodetect_device_type()
    ddp, rank, local_rank, world_size, device = compute_init(device_type)
    assert ddp and world_size >= 2, f"Expected distributed run with world_size>=2, got world_size={world_size}"
    try:
        test_distributed_adamw_matches_cpu_reference(rank, world_size, device)
        test_distributed_muon_adamw_sync_and_zero_sum_noise(rank, world_size, device)
        test_compiled_vs_eager_parity_and_checkpoint_compat(rank, world_size, device)
        test_bf16_muon_reduce_scatter_and_bucket_parity(rank, world_size, device)
        test_bf16_weights_sharded_master_parity_and_checkpoint(rank, world_size, device)
        dist.barrier()
        if rank == 0:
            print(f"ALL DISTRIBUTED OPTIMIZER TESTS PASSED (world_size={world_size}, device={device})", flush=True)
    finally:
        compute_cleanup()


if __name__ == "__main__":
    main()
