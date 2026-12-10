"""
A nice and efficient mixed AdamW/Muon Combined Optimizer.
Usually the embeddings and scalars go into AdamW, and the matrix parameters go into Muon.
The same class handles both single GPU and distributed training: when there is no
multi-rank process group, the communication ops are simply skipped and every rank
(i.e. the only rank) owns all of the parameters.

Adapted from: https://github.com/KellerJordan/modded-nanogpt
Further contributions from @karpathy and @chrisjmccormick.
"""

import os
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch import Tensor
from nanochat.common import COMPUTE_DTYPE, _is_tpu_available

_COMPILE_BACKEND = "tpu" if _is_tpu_available() else "inductor"


def _spmd_safe_decorator(fn):
    """Wrap fn with torch.tpu.distributed.spmd_safe when available on TPU."""
    if _is_tpu_available() and hasattr(torch, "tpu") and hasattr(torch.tpu, "distributed") and hasattr(torch.tpu.distributed, "spmd_safe"):
        return torch.tpu.distributed.spmd_safe(fn)
    return fn

# -----------------------------------------------------------------------------
"""
Good old AdamW optimizer, fused kernel.
https://arxiv.org/abs/1711.05101
"""

def _adamw_step_impl(
    p: Tensor,              # (32768, 768) or (K, rank_size, 768) - parameter tensor
    grad: Tensor,           # same shape as p - gradient
    exp_avg: Tensor,        # same shape as p - first moment
    exp_avg_sq: Tensor,     # same shape as p - second moment
    hparams_t: Tensor,      # (6,) float32 - [step, lr, beta1, beta2, eps, wd]
    write_back_p: bool = True,
) -> Tensor:
    """
    Fused AdamW step: weight_decay -> momentum_update -> bias_correction -> param_update.
    Mutates exp_avg and exp_avg_sq in place; mutates p in place when write_back_p=True
    and returns the updated parameter tensor (in p.dtype).
    """
    step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t = hparams_t.unbind(0)
    # Some params (wte, value_embeds) are stored in bf16, so do the math in fp32 and
    # cast back at the end. MPS errors on mixed-dtype ops (CUDA promotes them), and
    # scalar arithmetic like 1 - beta2 loses all precision in bf16. compile fuses the casts.
    p32 = p.float()
    exp_avg32 = exp_avg.float()
    exp_avg_sq32 = exp_avg_sq.float()
    grad32 = grad.float()
    # Weight decay (decoupled, applied before the update)
    p32.mul_(1 - lr_t * wd_t)
    # Update running averages (lerp_ is cleaner and fuses well)
    exp_avg32.lerp_(grad32, 1 - beta1_t)
    exp_avg_sq32.lerp_(grad32.square(), 1 - beta2_t)
    # Bias corrections
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    # Compute update and apply
    denom = (exp_avg_sq32 / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p32.add_(exp_avg32 / denom, alpha=-step_size)
    # Write back (no-ops in the common case where everything is already fp32)
    exp_avg.copy_(exp_avg32)
    exp_avg_sq.copy_(exp_avg_sq32)
    if write_back_p:
        p.copy_(p32)
        return p
    return p32.to(p.dtype)


@torch.compile(backend=_COMPILE_BACKEND, dynamic=False, fullgraph=True)
def adamw_step_fused(
    p: Tensor,              # (32768, 768) or (K, rank_size, 768) - parameter tensor
    grad: Tensor,           # same shape as p - gradient
    exp_avg: Tensor,        # same shape as p - first moment
    exp_avg_sq: Tensor,     # same shape as p - second moment
    hparams_t: Tensor,      # (6,) float32 - [step, lr, beta1, beta2, eps, wd]
) -> None:
    """
    Fused AdamW step: weight_decay -> momentum_update -> bias_correction -> param_update
    All in one compiled graph to eliminate Python overhead between ops.
    The packed 1-D hparams tensor avoids recompilation and eliminates per-scalar .fill_() launches.
    """
    _adamw_step_impl(p, grad, exp_avg, exp_avg_sq, hparams_t, write_back_p=True)

# -----------------------------------------------------------------------------
"""
Muon optimizer adapted and simplified from modded-nanogpt.
https://github.com/KellerJordan/modded-nanogpt

Background:
Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
zero even beyond the point where the iteration no longer converges all the way to one everywhere
on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
performance at all relative to UV^T, where USV^T = G is the SVD.

Here, an alternative to Newton-Schulz iteration with potentially better convergence properties:
Polar Express Sign Method for orthogonalization.
https://arxiv.org/pdf/2505.16932
by Noah Amsel, David Persson, Christopher Musco, Robert M. Gower.

NorMuon variance reduction: per-neuron/column adaptive learning rate that normalizes
update scales after orthogonalization (Muon's output has non-uniform scales across neurons).
https://arxiv.org/pdf/2510.05491

Two more (very) slight and optional improvements:
1) MuonEq row equilibration: rescale each row to the mean row norm so the spectrum
entering orthogonalization is better conditioned (https://arxiv.org/abs/2603.28254)
2) Muon+ renormalization: snap the Frobenius norm to sqrt(min(m, n)), the norm of an exactly
semi-orthogonal matrix, correcting for under-convergence of the polar iteration (https://arxiv.org/abs/2602.21545)

Some of the changes in nanochat implementation:
- Uses a simpler, more general approach to parameter grouping and stacking
- Uses a single fused kernel for the momentum -> polar_express -> variance_reduction -> update step
- Makes no assumptions about model architecture (e.g. that attention weights are fused into QKVO format)
"""

# Coefficients for Polar Express (computed for num_iters=5, safety_factor=2e-2, cushion=2)
# From https://arxiv.org/pdf/2505.16932
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def _muon_step_impl(
    stacked_grads: Tensor,          # (12, 768, 3072) - stacked gradients
    stacked_params: Tensor,         # (12, 768, 3072) - stacked parameters
    momentum_buffer: Tensor,        # (12, 768, 3072) - first moment buffer
    second_momentum_buffer: Tensor, # (12, 768, 1) or (12, 1, 3072) - factored second moment
    hparams_t: Tensor,              # (4,) float32 - [momentum, lr, wd, beta2]
    ns_steps: int,                  # 5 - number of Newton-Schulz/Polar Express iterations
    red_dim: int,                   # -1 or -2 - reduction dimension for variance
) -> Tensor:
    """
    Fused Muon step: momentum -> polar_express -> variance_reduction -> cautious_update.
    Mutates momentum_buffer, second_momentum_buffer, and stacked_params in place,
    and returns stacked_params.
    """
    momentum_t, lr_t, wd_t, beta2_t = hparams_t.unbind(0)

    # Nesterov momentum
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)

    # Cast to bf16 for speed when available; skip cast otherwise (fp16 is unstable here due to limited exponent range)
    X = g.bfloat16() if COMPUTE_DTYPE == torch.bfloat16 else g

    # MuonEq row equilibration: rescale each row to the mean row norm so the spectrum entering orthogonalization is better conditioned
    target = X.float().norm(dim=(-2, -1), keepdim=True) / (X.size(-2) ** 0.5)
    row_norm = X.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    X = X * (target / row_norm).to(X.dtype)

    # Polar Express orthogonalization: replace each update with the nearest orthogonal matrix
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    if g.size(-2) > g.size(-1): # Tall matrix
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else: # Wide matrix (original math)
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    # Cast back to the param dtype (MPS errors on the mixed-dtype ops below when X is bf16)
    g = X.to(stacked_params.dtype)

    # Muon+ renormalization: snap Frobenius norm to sqrt(min(m, n))
    target_norm = min(g.size(-2), g.size(-1)) ** 0.5
    current_norm = g.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    g = g * (target_norm / current_norm).to(g.dtype)

    # Variance reduction
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)

    # Cautious weight decay + parameter update
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)
    return stacked_params


@torch.compile(backend=_COMPILE_BACKEND, dynamic=False, fullgraph=True)
def muon_step_fused(
    stacked_grads: Tensor,          # (12, 768, 3072) - stacked gradients
    stacked_params: Tensor,         # (12, 768, 3072) - stacked parameters
    momentum_buffer: Tensor,        # (12, 768, 3072) - first moment buffer
    second_momentum_buffer: Tensor, # (12, 768, 1) or (12, 1, 3072) - factored second moment
    hparams_t: Tensor,              # (4,) float32 - [momentum, lr, wd, beta2]
    ns_steps: int,                  # 5 - number of Newton-Schulz/Polar Express iterations
    red_dim: int,                   # -1 or -2 - reduction dimension for variance
) -> None:
    """
    Fused Muon step: momentum -> polar_express -> variance_reduction -> cautious_update
    All in one compiled graph to eliminate Python overhead between ops.
    The packed 1-D hparams tensor avoids recompilation and eliminates per-scalar .fill_() launches.
    """
    _muon_step_impl(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer, hparams_t, ns_steps, red_dim)

# -----------------------------------------------------------------------------

class MuonAdamW(torch.optim.Optimizer):
    """
    Combined optimizer: Muon for 2D matrix params, AdamW for others.

    AdamW - Fused AdamW optimizer step.

    Muon - MomentUm Orthogonalized by Newton-schulz
    https://kellerjordan.github.io/posts/muon/

    Muon internally runs standard SGD-momentum, and then performs an orthogonalization post-
    processing step, in which each 2D parameter's update is replaced with the nearest orthogonal
    matrix. To efficiently orthogonalize each update, we use a Newton-Schulz iteration, which has
    the advantage that it can be stably run in bfloat16 on the GPU.

    Some warnings:
    - The Muon optimizer should not be used for the embedding layer, the final fully connected layer,
    or any {0,1}-D parameters; those should all be optimized by a standard method (e.g., AdamW).
    - To use it with 4D convolutional filters, it works well to just flatten their last 3 dimensions.

    The same class covers single GPU and distributed training. In the distributed setting
    (a multi-rank process group is initialized), gradients are synchronized here in the
    optimizer (nanochat does not use DDP) and optimizer states are sharded across ranks
    (ZeRO-2 style). On a single rank, all communication is skipped and the rank owns all
    parameters, so the sharded code paths degenerate to plain full-tensor updates.

    Design Goals:
    - Overlap communication with computation (async ops)
    - Minimize memory by sharding optimizer states across ranks (ZeRO-2 style)
    - Batch small tensors into single comm ops where possible

    Communication Pattern (3-phase async):
    We use a 3-phase structure to maximize overlap between communication and compute:

        Phase 1: Launch all async reduce ops
            - Kick off all reduce_scatter/all_reduce operations
            - Don't wait - let them run in background while we continue

        Phase 2: Wait for reduces, compute updates, launch gathers
            - For each group: wait for its reduce, compute the update, launch gather
            - By processing groups in order, earlier gathers run while later computes happen

        Phase 3: Wait for gathers, copy back
            - Wait for all gathers to complete
            - Copy updated params back to original tensors (Muon only)

    AdamW Communication (ZeRO-2 style):
    - Small params (<1024 elements): all_reduce gradients, update full param on each rank.
      Optimizer state is replicated but these params are tiny (scalars, biases).
    - Large params: reduce_scatter gradients so each rank gets 1/N of the grad, update
      only that slice, then all_gather the updated slices. Optimizer state (exp_avg,
      exp_avg_sq) is sharded - each rank only stores state for its slice.
      Requires param.shape[0] divisible by world_size.

    Muon Communication (stacked + chunked):
    - All params in a Muon group must have the same shape (caller's responsibility).
    - Stack all K params into a single (K, *shape) tensor for efficient comm.
    - Divide K params across N ranks: each rank "owns" ceil(K/N) params.
    - reduce_scatter the stacked grads so each rank gets its chunk.
    - Each rank computes Muon update only for params it owns.
    - all_gather the updated params back to all ranks.
    - Optimizer state (momentum_buffer, second_momentum_buffer) is sharded by chunk.
    - Padding: if K doesn't divide evenly, we zero-pad to (ceil(K/N) * N) for comm,
      then ignore the padding when copying back.

    Buffer Reuse:
    - For Muon, we allocate stacked_grads for reduce_scatter input, then reuse the
      same buffer as the output for all_gather (stacked_params). This saves memory
      since we don't need both buffers simultaneously.

    Arguments:
        param_groups: List of dicts, each containing:
            - 'params': List of parameters
            - 'kind': 'adamw' or 'muon'
            - For AdamW groups: 'lr', 'betas', 'eps', 'weight_decay'
            - For Muon groups: 'lr', 'momentum', 'ns_steps', 'beta2', 'weight_decay'
    """
    def __init__(self, param_groups: list[dict]):
        super().__init__(param_groups, defaults={})
        first_param = next((p for g in param_groups for p in g.get("params", [])), None)
        self._is_tpu = first_param is not None and first_param.device.type == "tpu"
        self._scalar_device = first_param.device if self._is_tpu else "cpu"
        # Single packed (num_groups, 6) hyperparameter buffer copied once per step (eliminates 94x eager .fill_() / per-param H2D syncs)
        self._hparams_cpu = torch.zeros((max(1, len(param_groups)), 6), dtype=torch.float32)
        self._hparams_dev = torch.zeros((max(1, len(param_groups)), 6), dtype=torch.float32, device=self._scalar_device)
        self._step_count = 0
        self._rank_t = None
        self._compiled_tpu_steps: dict[int, tuple] = {}

    def _use_compiled_tpu_step(self) -> bool:
        return (
            self._is_tpu
            and os.environ.get("NANOCHAT_TPU_COMPILED_OPTIM", "1").strip().lower() not in ("0", "false", "no", "off")
        )

    def _use_tpu_bf16_muon_reduce_scatter(self) -> bool:
        return (
            self._is_tpu
            and COMPUTE_DTYPE == torch.bfloat16
            and os.environ.get("NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER", "1").strip().lower() not in ("0", "false", "no", "off")
        )

    def _get_tpu_muon_bucket_size(self) -> int:
        raw = os.environ.get("NANOCHAT_TPU_MUON_BUCKET_SIZE", "0").strip()
        if not raw:
            return 0
        val = int(raw)
        assert val >= 0, f"NANOCHAT_TPU_MUON_BUCKET_SIZE must be >= 0, got {val}"
        return val

    def _get_muon_bucket_layout(self, k: int, world_size: int):
        """Return (bucket_size, num_buckets, bucket_chunk_size) if layer bucketing applies, else None."""
        bucket_size = self._get_tpu_muon_bucket_size()
        if (
            world_size > 1
            and bucket_size > 0
            and bucket_size % world_size == 0
            and k % bucket_size == 0
            and bucket_size < k
        ):
            return bucket_size, k // bucket_size, bucket_size // world_size
        return None

    def _init_muon_master_params(self, params: list[Tensor], rank: int, world_size: int, fp32_source: dict[int, Tensor] | None = None) -> Tensor:
        """Allocate and populate this rank's sharded FP32 master_params for a BF16 Muon group."""
        p0 = params[0]
        k = len(params)
        shape, device = p0.shape, p0.device
        chunk_size = k if world_size == 1 else (k + world_size - 1) // world_size
        master = torch.zeros(chunk_size, *shape, dtype=torch.float32, device=device)

        def _src_fp32(p: Tensor) -> Tensor:
            if fp32_source is not None and id(p) in fp32_source:
                return fp32_source[id(p)].detach().to(device=device, dtype=torch.float32)
            return p.detach().to(dtype=torch.float32)

        bkt_layout = self._get_muon_bucket_layout(k, world_size)
        if bkt_layout is not None:
            bucket_size, num_buckets, b_chunk = bkt_layout
            for b in range(num_buckets):
                b_start = (num_buckets - 1 - b) * bucket_size
                b_params = params[b_start:b_start + bucket_size]
                owned_start = rank * b_chunk
                for i in range(b_chunk):
                    master[b * b_chunk + i].copy_(_src_fp32(b_params[owned_start + i]))
        else:
            start_idx = rank * chunk_size
            num_owned = min(chunk_size, max(0, k - start_idx))
            for i in range(num_owned):
                master[i].copy_(_src_fp32(params[start_idx + i]))
        return master

    def seed_muon_master_params(self, fp32_source: dict[int, Tensor], rank: int, world_size: int) -> None:
        """Populate missing sharded FP32 master_params from exact FP32 source tensors (e.g. legacy checkpoint resume)."""
        for group in self.param_groups:
            if group["kind"] == "muon" and group["params"]:
                params = group["params"]
                p0 = params[0]
                if p0.dtype != torch.float32:
                    state = self.state[p0]
                    if "master_params" not in state:
                        state["master_params"] = self._init_muon_master_params(params, rank, world_size, fp32_source=fp32_source)

    def load_state_dict(self, state_dict):
        """Load optimizer state while preserving FP32 dtypes for Muon master_params and moments."""
        # PyTorch's default Optimizer.load_state_dict casts all floating-point state tensors
        # to param.dtype, which would silently downcast FP32 master_params / moments to bfloat16
        # when model weights are stored in bfloat16 (WS11).
        saved_muon_fp32: dict[Tensor, dict[str, Tensor]] = {}
        id_to_param: dict[int, tuple[Tensor, str]] = {}
        idx = 0
        for group in self.param_groups:
            kind = group.get("kind", "")
            for p in group["params"]:
                id_to_param[idx] = (p, kind)
                idx += 1
        raw_state = state_dict.get("state", {})
        for pid, st in raw_state.items():
            if pid in id_to_param:
                p, kind = id_to_param[pid]
                if kind == "muon":
                    fp32_fields = {
                        k: v for k, v in st.items()
                        if isinstance(v, torch.Tensor) and v.dtype == torch.float32
                    }
                    if fp32_fields:
                        saved_muon_fp32[p] = fp32_fields
        super().load_state_dict(state_dict)
        for p, fp32_fields in saved_muon_fp32.items():
            if p in self.state:
                for k, orig_t in fp32_fields.items():
                    self.state[p][k] = orig_t.detach().to(device=p.device, dtype=torch.float32)
        # Drop unused master_params when loading a BF16-weight checkpoint into an FP32-weight model
        for group in self.param_groups:
            if group.get("kind") == "muon" and group["params"]:
                p0 = group["params"][0]
                if p0.dtype == torch.float32 and p0 in self.state and "master_params" in self.state[p0]:
                    del self.state[p0]["master_params"]

    def _ensure_state_initialized(self, rank: int, world_size: int) -> None:
        """Ensure all AdamW and Muon state tensors exist with exact sharded shapes."""
        for group in self.param_groups:
            kind = group['kind']
            if kind == 'adamw':
                for p in group['params']:
                    state = self.state[p]
                    if not state:
                        is_small = (world_size == 1) or (p.numel() < 1024)
                        if is_small:
                            p_slice = p
                        else:
                            assert p.shape[0] % world_size == 0, (
                                f"AdamW reduce_scatter requires shape[0] ({p.shape[0]}) divisible by world_size ({world_size})"
                            )
                            rank_size = p.shape[0] // world_size
                            p_slice = p[rank * rank_size:(rank + 1) * rank_size]
                        state['step'] = 0
                        state['exp_avg'] = torch.zeros_like(p_slice)
                        state['exp_avg_sq'] = torch.zeros_like(p_slice)
            elif kind == 'muon':
                params = group['params']
                p0 = params[0]
                shape, device = p0.shape, p0.device
                use_master = p0.dtype != torch.float32
                state_dtype = torch.float32 if use_master else p0.dtype
                chunk_size = len(params) if world_size == 1 else (len(params) + world_size - 1) // world_size
                state = self.state[p0]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros(chunk_size, *shape, dtype=state_dtype, device=device)
                if "second_momentum_buffer" not in state:
                    state_shape = (chunk_size, shape[-2], 1) if shape[-2] >= shape[-1] else (chunk_size, 1, shape[-1])
                    state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=state_dtype, device=device)
                if use_master and "master_params" not in state:
                    state["master_params"] = self._init_muon_master_params(params, rank, world_size)
            else:
                raise ValueError(f"Unknown optimizer kind: {kind}")

    def _pack_hparams(self, increment_adamw_steps: bool = False) -> Tensor:
        """Pack all group hyperparameters on CPU and perform ONE H2D transfer."""
        self._step_count += 1
        if len(self.param_groups) > self._hparams_cpu.size(0):
            self._hparams_cpu = torch.zeros((len(self.param_groups), 6), dtype=torch.float32)
            self._hparams_dev = torch.zeros((len(self.param_groups), 6), dtype=torch.float32, device=self._scalar_device)
        for g_idx, group in enumerate(self.param_groups):
            if group['kind'] == 'adamw':
                p0 = group['params'][0]
                next_step = self.state[p0].get('step', 0) + 1 if self.state[p0] else 1
                self._hparams_cpu[g_idx, 0] = next_step
                self._hparams_cpu[g_idx, 1] = group['lr']
                self._hparams_cpu[g_idx, 2] = group['betas'][0]
                self._hparams_cpu[g_idx, 3] = group['betas'][1]
                self._hparams_cpu[g_idx, 4] = group['eps']
                self._hparams_cpu[g_idx, 5] = group['weight_decay']
                if increment_adamw_steps:
                    for p in group['params']:
                        self.state[p]['step'] += 1
            elif group['kind'] == 'muon':
                shape = group['params'][0].shape
                scaled_lr = group['lr'] * max(1.0, shape[-2] / shape[-1])**0.5
                self._hparams_cpu[g_idx, 0] = group['momentum']
                self._hparams_cpu[g_idx, 1] = scaled_lr
                self._hparams_cpu[g_idx, 2] = group['weight_decay']
                self._hparams_cpu[g_idx, 3] = group['beta2']
        self._hparams_dev.copy_(self._hparams_cpu)
        return self._hparams_dev

    def _build_tpu_step_spec(self, world_size: int) -> list[dict]:
        """Build static group layout metadata for compiled in-graph TPU step."""
        specs: list[dict] = []
        p_idx = 0
        s_idx = 0
        for g_idx, group in enumerate(self.param_groups):
            kind = group['kind']
            if kind == 'adamw':
                entries = []
                for p in group['params']:
                    is_small = (world_size == 1) or (p.numel() < 1024)
                    if not is_small:
                        assert p.shape[0] % world_size == 0, (
                            f"AdamW reduce_scatter requires shape[0] ({p.shape[0]}) divisible by world_size ({world_size})"
                        )
                    rank_size = p.shape[0] if is_small else (p.shape[0] // world_size)
                    entries.append((p_idx, s_idx, is_small, rank_size))
                    p_idx += 1
                    s_idx += 2
                specs.append(dict(kind='adamw', g_idx=g_idx, entries=tuple(entries)))
            elif kind == 'muon':
                params = group['params']
                k = len(params)
                p_indices = tuple(range(p_idx, p_idx + k))
                p_idx += k
                shape = tuple(params[0].shape)
                chunk_size = k if world_size == 1 else (k + world_size - 1) // world_size
                padded_num_params = chunk_size * world_size
                red_dim = -1 if shape[-2] >= shape[-1] else -2
                bf16_rs = self._use_tpu_bf16_muon_reduce_scatter() and world_size > 1
                has_master = params[0].dtype != torch.float32
                param_dtype = params[0].dtype
                bkt_layout = self._get_muon_bucket_layout(k, world_size)
                if bkt_layout is not None:
                    bucket_size, num_buckets, bucket_chunk_size = bkt_layout
                    # Reverse layer order so later layers' reduce_scatter can launch first during backward
                    buckets = tuple(
                        (
                            p_indices[(num_buckets - 1 - b) * bucket_size:(num_buckets - b) * bucket_size],
                            b * bucket_chunk_size,
                            bucket_chunk_size,
                        )
                        for b in range(num_buckets)
                    )
                else:
                    buckets = None
                specs.append(dict(
                    kind='muon',
                    g_idx=g_idx,
                    p_indices=p_indices,
                    s_idx=s_idx,
                    k=k,
                    chunk_size=chunk_size,
                    padded_num_params=padded_num_params,
                    shape=shape,
                    ns_steps=int(group['ns_steps']),
                    red_dim=red_dim,
                    bf16_reduce_scatter=bf16_rs,
                    has_master_params=has_master,
                    param_dtype=param_dtype,
                    buckets=buckets,
                ))
                s_idx += 3 if has_master else 2
            else:
                raise ValueError(f"Unknown optimizer kind: {kind}")
        return specs

    def get_tpu_step_flat_tensors(self, rank: int, world_size: int) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...], Tensor | None]:
        """Return (flat_params, flat_states, rank_t) aligned with _build_tpu_step_spec(world_size)."""
        self._ensure_state_initialized(rank, world_size)
        flat_params: list[Tensor] = []
        flat_states: list[Tensor] = []
        for group in self.param_groups:
            kind = group['kind']
            if kind == 'adamw':
                for p in group['params']:
                    flat_params.append(p)
                    st = self.state[p]
                    flat_states.append(st['exp_avg'])
                    flat_states.append(st['exp_avg_sq'])
            elif kind == 'muon':
                params = group['params']
                flat_params.extend(params)
                st = self.state[params[0]]
                flat_states.append(st['momentum_buffer'])
                flat_states.append(st['second_momentum_buffer'])
                if params[0].dtype != torch.float32:
                    flat_states.append(st['master_params'])
        if world_size > 1:
            if self._rank_t is None:
                self._rank_t = torch.tensor([rank], dtype=torch.int64, device=self._scalar_device)
            rank_t = self._rank_t
        else:
            rank_t = None
        return tuple(flat_params), tuple(flat_states), rank_t

    @staticmethod
    def _run_tpu_step_in_graph(
        flat_params: tuple[Tensor, ...],
        flat_grads: tuple[Tensor, ...],
        flat_states: tuple[Tensor, ...],
        hparams_dev: Tensor,
        rank_t: Tensor | None,
        specs: list[dict],
        world_size: int,
        pg,
    ) -> None:
        """
        Pure in-graph 3-phase MuonAdamW step using torch.distributed._functional_collectives.
        100% SPMD-identical across ranks (uses rank_t tensor indexing and zero-padded Muon chunks)
        so torch.tpu.distributed.spmd_safe fuses all collectives and math into a single XLA graph.
        """
        # Phase 1: Issue all reduce ops (all_reduce / reduce_scatter_tensor) first
        # so XLA can coalesce compatible collectives and schedule them asynchronously.
        reduced_grads: list = []
        for spec in specs:
            if spec['kind'] == 'adamw':
                group_reduced = []
                for p_idx, _s_idx, is_small, _rank_size in spec['entries']:
                    g = flat_grads[p_idx]
                    if world_size == 1:
                        group_reduced.append(g)
                    elif is_small:
                        group_reduced.append(funcol.all_reduce(g, "avg", group=pg))
                    else:
                        group_reduced.append(funcol.reduce_scatter_tensor(g, "avg", scatter_dim=0, group=pg))
                reduced_grads.append(group_reduced)
            else:
                bf16_rs = spec.get('bf16_reduce_scatter', False) and world_size > 1
                buckets = spec.get('buckets')
                if buckets is not None:
                    bucket_reds = []
                    for b_indices, _mom_off, _b_chunk in buckets:
                        b_stack = torch.stack([
                            flat_grads[i].to(torch.bfloat16) if bf16_rs else flat_grads[i]
                            for i in b_indices
                        ])
                        bucket_reds.append(
                            funcol.reduce_scatter_tensor(b_stack, "avg", scatter_dim=0, group=pg)
                        )
                    reduced_grads.append(bucket_reds)
                else:
                    p_indices = spec['p_indices']
                    k = spec['k']
                    padded_n = spec['padded_num_params']
                    grad_stack = torch.stack([
                        flat_grads[i].to(torch.bfloat16) if bf16_rs else flat_grads[i]
                        for i in p_indices
                    ])
                    if world_size == 1:
                        reduced_grads.append(grad_stack)
                    else:
                        if k < padded_n:
                            pad_g = torch.zeros(
                                (padded_n - k, *spec['shape']),
                                dtype=grad_stack.dtype,
                                device=grad_stack.device,
                            )
                            stacked_grads = torch.cat([grad_stack, pad_g], dim=0)
                        else:
                            stacked_grads = grad_stack
                        reduced_grads.append(
                            funcol.reduce_scatter_tensor(stacked_grads, "avg", scatter_dim=0, group=pg)
                        )

        # Phase 2: Compute all AdamW & Muon updates and issue all all_gather_tensor ops
        writebacks: list[tuple[list[Tensor] | Tensor, Tensor, bool]] = []
        for spec, red in zip(specs, reduced_grads):
            g_idx = spec['g_idx']
            if spec['kind'] == 'adamw':
                hp = hparams_dev[g_idx]
                for (p_idx, s_idx, is_small, rank_size), grad_slice in zip(spec['entries'], red):
                    p = flat_params[p_idx]
                    exp_avg = flat_states[s_idx]
                    exp_avg_sq = flat_states[s_idx + 1]
                    if is_small:
                        _adamw_step_impl(p, grad_slice, exp_avg, exp_avg_sq, hp, write_back_p=True)
                    else:
                        p_slice = p.view(world_size, rank_size, *p.shape[1:]).index_select(0, rank_t).squeeze(0)
                        p_slice_new = _adamw_step_impl(p_slice, grad_slice, exp_avg, exp_avg_sq, hp, write_back_p=False)
                        p_full = funcol.all_gather_tensor(p_slice_new, gather_dim=0, group=pg)
                        writebacks.append((p, p_full, False))
            else:
                s_idx = spec['s_idx']
                shape = spec['shape']
                hp = hparams_dev[g_idx, :4]
                mom_buf = flat_states[s_idx]
                sec_mom_buf = flat_states[s_idx + 1]
                has_master = spec.get('has_master_params', False)
                param_dtype = spec.get('param_dtype', mom_buf.dtype)
                master_params = flat_states[s_idx + 2] if has_master else None
                buckets = spec.get('buckets')

                if buckets is not None:
                    for (b_indices, mom_off, b_chunk), b_red in zip(buckets, red):
                        b_params = [flat_params[i] for i in b_indices]
                        b_red_fp = b_red.to(mom_buf.dtype) if b_red.dtype != mom_buf.dtype else b_red
                        if has_master:
                            b_master = master_params[mom_off:mom_off + b_chunk]
                            b_updated_master = _muon_step_impl(
                                b_red_fp, b_master,
                                mom_buf[mom_off:mom_off + b_chunk],
                                sec_mom_buf[mom_off:mom_off + b_chunk],
                                hp, spec['ns_steps'], spec['red_dim'],
                            )
                            b_updated = b_updated_master.to(param_dtype)
                        else:
                            b_param_stack = torch.stack(b_params)
                            b_owned = b_param_stack.view(world_size, b_chunk, *shape).index_select(0, rank_t).squeeze(0)
                            b_updated = _muon_step_impl(
                                b_red_fp, b_owned,
                                mom_buf[mom_off:mom_off + b_chunk],
                                sec_mom_buf[mom_off:mom_off + b_chunk],
                                hp, spec['ns_steps'], spec['red_dim'],
                            )
                        b_out = funcol.all_gather_tensor(b_updated, gather_dim=0, group=pg)
                        writebacks.append((b_params, b_out, True))
                else:
                    p_indices = spec['p_indices']
                    k = spec['k']
                    chunk_size = spec['chunk_size']
                    padded_n = spec['padded_num_params']
                    group_params = [flat_params[i] for i in p_indices]
                    red_fp = red.to(mom_buf.dtype) if red.dtype != mom_buf.dtype else red

                    if has_master:
                        # WS11: Update sharded FP32 master_params in-place, then cast once to BF16 before all_gather.
                        updated_master = _muon_step_impl(
                            red_fp, master_params, mom_buf, sec_mom_buf,
                            hp, spec['ns_steps'], spec['red_dim'],
                        )
                        updated_owned = updated_master.to(param_dtype)
                    else:
                        param_stack = torch.stack(group_params)
                        if world_size == 1:
                            stacked_owned = param_stack
                        else:
                            if k < padded_n:
                                pad_p = torch.zeros(
                                    (padded_n - k, *shape),
                                    dtype=param_stack.dtype,
                                    device=param_stack.device,
                                )
                                stacked_params_in = torch.cat([param_stack, pad_p], dim=0)
                            else:
                                stacked_params_in = param_stack
                            stacked_owned = stacked_params_in.view(world_size, chunk_size, *shape).index_select(0, rank_t).squeeze(0)

                        updated_owned = _muon_step_impl(
                            red_fp, stacked_owned, mom_buf, sec_mom_buf,
                            hp, spec['ns_steps'], spec['red_dim'],
                        )
                    if world_size == 1:
                        writebacks.append((group_params, updated_owned, True))
                    else:
                        stacked_params_out = funcol.all_gather_tensor(updated_owned, gather_dim=0, group=pg)
                        writebacks.append((group_params, stacked_params_out[:k], True))

        # Phase 3: Write back all gathered / updated parameters in place
        for dst, src, is_muon_stack in writebacks:
            if is_muon_stack:
                for p, u in zip(dst, src.unbind(0)):
                    p.copy_(u)
            else:
                dst.copy_(src)

    def _get_or_build_compiled_tpu_step(self, world_size: int):
        muon_dtypes = tuple(g['params'][0].dtype for g in self.param_groups if g['kind'] == 'muon' and g['params'])
        cache_key = (
            world_size,
            self._use_tpu_bf16_muon_reduce_scatter(),
            self._get_tpu_muon_bucket_size(),
            muon_dtypes,
        )
        cached = self._compiled_tpu_steps.get(cache_key)
        if cached is not None:
            return cached
        specs = self._build_tpu_step_spec(world_size)
        pg = dist.group.WORLD if world_size > 1 else None

        def _step_fn(flat_params, flat_grads, flat_states, hparams_dev, rank_t):
            MuonAdamW._run_tpu_step_in_graph(
                flat_params, flat_grads, flat_states, hparams_dev, rank_t, specs, world_size, pg,
            )

        if world_size > 1:
            _step_fn = _spmd_safe_decorator(_step_fn)
        compiled = torch.compile(_step_fn, backend="tpu", dynamic=False, fullgraph=True)
        self._compiled_tpu_steps[cache_key] = (compiled, specs)
        return compiled, specs

    def _reduce_adamw(self, group: dict, world_size: int, grads: dict[Tensor, Tensor] | None = None) -> dict:
        """Launch async reduce ops for AdamW group. Returns info dict with per-param infos."""
        param_infos = {}
        for p in group['params']:
            grad = grads[p] if grads is not None else p.grad
            if world_size == 1:
                # Single rank: no communication, update the full param in place
                param_infos[p] = dict(future=None, grad_slice=grad, is_small=True)
            elif p.numel() < 1024:
                # Small params: all_reduce (no scatter/gather needed)
                future = dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True)
                param_infos[p] = dict(future=future, grad_slice=grad, is_small=True)
            else:
                # Large params: reduce_scatter
                assert grad.shape[0] % world_size == 0, f"AdamW reduce_scatter requires shape[0] ({grad.shape[0]}) divisible by world_size ({world_size})"
                rank_size = grad.shape[0] // world_size
                grad_slice = torch.empty_like(grad[:rank_size])
                future = dist.reduce_scatter_tensor(grad_slice, grad, op=dist.ReduceOp.AVG, async_op=True)
                param_infos[p] = dict(future=future, grad_slice=grad_slice, is_small=False)
        return dict(param_infos=param_infos)

    def _reduce_muon(self, group: dict, world_size: int, grads: dict[Tensor, Tensor] | None = None) -> dict:
        """Launch async reduce op for Muon group. Returns info dict."""
        params = group['params']
        grad_list = [grads[p] if grads is not None else p.grad for p in params]
        if world_size == 1:
            # Single rank: this rank owns all params, the stacked grads are the "chunk"
            grad_chunk = torch.stack(grad_list)
            return dict(future=None, grad_chunk=grad_chunk, stacked_grads=None, chunk_size=len(params))
        chunk_size = (len(params) + world_size - 1) // world_size
        padded_num_params = chunk_size * world_size
        p = params[0]
        shape, device = p.shape, p.device
        grad_dtype = grad_list[0].dtype

        # Stack grads; avoid redundant second allocation + copy when already evenly divisible by world_size
        grad_stack = torch.stack(grad_list)
        if len(params) == padded_num_params:
            stacked_grads = grad_stack
        else:
            stacked_grads = torch.empty(padded_num_params, *shape, dtype=grad_dtype, device=device)
            stacked_grads[:len(params)].copy_(grad_stack)
            stacked_grads[len(params):].zero_()

        # Reduce_scatter to get this rank's chunk
        grad_chunk = torch.empty(chunk_size, *shape, dtype=grad_dtype, device=device)
        future = dist.reduce_scatter_tensor(grad_chunk, stacked_grads, op=dist.ReduceOp.AVG, async_op=True)

        return dict(future=future, grad_chunk=grad_chunk, stacked_grads=stacked_grads, chunk_size=chunk_size)

    def _compute_adamw(self, group: dict, info: dict, gather_list: list, rank: int, world_size: int, hparams_t: Tensor) -> None:
        """Wait for reduce, compute AdamW updates, launch gathers for large params."""
        param_infos = info['param_infos']
        for p in group['params']:
            pinfo = param_infos[p]
            if pinfo['future'] is not None:
                pinfo['future'].wait()
            grad_slice = pinfo['grad_slice']
            state = self.state[p]

            # For small params, operate on full param; for large, operate on slice
            if pinfo['is_small']:
                p_slice = p
            else:
                rank_size = p.shape[0] // world_size
                p_slice = p[rank * rank_size:(rank + 1) * rank_size]

            # State init
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p_slice)
                state['exp_avg_sq'] = torch.zeros_like(p_slice)
            state['step'] += 1

            adamw_step_fused(p_slice, grad_slice, state['exp_avg'], state['exp_avg_sq'], hparams_t)

            # Large params need all_gather
            if not pinfo['is_small']:
                future = dist.all_gather_into_tensor(p, p_slice, async_op=True)
                gather_list.append(dict(future=future, params=None))

    def _compute_muon(self, group: dict, info: dict, gather_list: list, rank: int, hparams_t: Tensor) -> None:
        """Wait for reduce, compute Muon updates, launch gather."""
        if info['future'] is not None:
            info['future'].wait()
        params = group['params']
        chunk_size = info['chunk_size']
        grad_chunk = info['grad_chunk']
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype

        # How many params does this rank own?
        start_idx = rank * chunk_size
        num_owned = min(chunk_size, max(0, len(params) - start_idx))

        # Get or create group-level state
        use_master = dtype != torch.float32
        state_dtype = torch.float32 if use_master else dtype
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(chunk_size, *shape, dtype=state_dtype, device=device)
        if "second_momentum_buffer" not in state:
            state_shape = (chunk_size, shape[-2], 1) if shape[-2] >= shape[-1] else (chunk_size, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=state_dtype, device=device)
        if use_master and "master_params" not in state:
            master = torch.zeros(chunk_size, *shape, dtype=torch.float32, device=device)
            for i in range(num_owned):
                master[i].copy_(params[start_idx + i].detach().to(dtype=torch.float32))
            state["master_params"] = master
        red_dim = -1 if shape[-2] >= shape[-1] else -2

        stacked_owned = None
        if num_owned > 0:
            if use_master:
                g_owned = grad_chunk[:num_owned].to(dtype=torch.float32)
                muon_step_fused(
                    g_owned, state["master_params"][:num_owned],
                    state["momentum_buffer"][:num_owned], state["second_momentum_buffer"][:num_owned],
                    hparams_t, group["ns_steps"], red_dim,
                )
                stacked_owned = state["master_params"][:num_owned].to(dtype=dtype)
            else:
                owned_params = [params[start_idx + i] for i in range(num_owned)]
                stacked_owned = torch.stack(owned_params)

                muon_step_fused(
                    grad_chunk[:num_owned].to(dtype=dtype), stacked_owned,
                    state["momentum_buffer"][:num_owned], state["second_momentum_buffer"][:num_owned],
                    hparams_t, group["ns_steps"], red_dim,
                )

        if info['stacked_grads'] is None:
            # Single rank: no gather needed, the updated stack maps directly onto the params
            gather_list.append(dict(future=None, stacked_params=stacked_owned, params=params))
            return

        # Build the input buffer for all_gather; avoid copy when this rank owns a full chunk
        if num_owned == chunk_size:
            updated_params = stacked_owned
        else:
            updated_params = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
            if num_owned > 0:
                updated_params[:num_owned].copy_(stacked_owned)
            updated_params[num_owned:].zero_()

        # Reuse stacked_grads buffer for all_gather output when dtype matches; otherwise allocate in param dtype
        stacked_params = info["stacked_grads"]
        if stacked_params.dtype != dtype:
            stacked_params = torch.empty(stacked_params.shape, dtype=dtype, device=device)
        future = dist.all_gather_into_tensor(stacked_params, updated_params, async_op=True)
        gather_list.append(dict(future=future, stacked_params=stacked_params, params=params))

    def _finish_gathers(self, gather_list: list) -> None:
        """Wait for all gathers and copy Muon params back."""
        for info in gather_list:
            if info["future"] is not None:
                info["future"].wait()
            if info["params"] is not None:
                # Muon: copy from stacked buffer back to individual params
                unstacked = list(info["stacked_params"][:len(info["params"])].unbind(0))
                try:
                    torch._foreach_copy_(info["params"], unstacked)
                except Exception:
                    for dst, src in zip(info["params"], unstacked):
                        dst.copy_(src)

    @torch.no_grad()
    def step(self, grads: dict[Tensor, Tensor] | None = None):
        # On a single rank (no multi-rank process group), all communication is skipped
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = 0
            world_size = 1

        if self._use_compiled_tpu_step():
            flat_params, flat_states, rank_t = self.get_tpu_step_flat_tensors(rank, world_size)
            flat_grads = tuple(grads[p] if grads is not None else p.grad for p in flat_params)
            hparams_dev = self._pack_hparams(increment_adamw_steps=True)
            compiled_step, _specs = self._get_or_build_compiled_tpu_step(world_size)
            compiled_step(flat_params, flat_grads, flat_states, hparams_dev, rank_t)
            return

        # Pack all group hyperparameters on CPU and perform ONE H2D transfer per step
        self._pack_hparams(increment_adamw_steps=False)

        # Phase 1: launch all async reduce ops
        reduce_infos: list[dict] = []
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                reduce_infos.append(self._reduce_adamw(group, world_size, grads=grads))
            elif group['kind'] == 'muon':
                reduce_infos.append(self._reduce_muon(group, world_size, grads=grads))
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

        # Phase 2: wait for reduces, compute updates, launch gathers
        gather_list: list[dict] = []
        for g_idx, (group, info) in enumerate(zip(self.param_groups, reduce_infos)):
            if group['kind'] == 'adamw':
                self._compute_adamw(group, info, gather_list, rank, world_size, self._hparams_dev[g_idx])
            elif group['kind'] == 'muon':
                self._compute_muon(group, info, gather_list, rank, self._hparams_dev[g_idx, :4])
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

        # Phase 3: wait for gathers, copy back
        self._finish_gathers(gather_list)
