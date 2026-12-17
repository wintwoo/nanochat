"""
Token-chunked lm_head linear projection + logit softcap + cross-entropy loss.

Eliminates full-batch [B*T, vocab_size] fp32 logit materialization during training
and evaluation (e.g. 14 GiB at d12 bs=16 and compile-time OOM at d24 bs=8 on 32 GiB
TPU v6e).

On Cloud TPU (torch_tpu), forward and backward execute via `jax.lax.scan` inside
`@torch.tpu.pallas.jax_op` custom ops so OpenXLA emits a single O(1)-memory `while`
loop regardless of the number of chunks. Forward saves per-token `logsumexp` (shape
`(N,)` fp32) so backward computes `probs = exp(capped_logits - lse)` purely
elementwise with zero vocab-axis reductions.

Controlled by `NANOCHAT_CHUNKED_CE_SIZE`:
  - Unset: defaults to `2048` on TPU, `0` (disabled) on CPU/CUDA.
  - `0`: disables chunked CE everywhere (uses baseline unchunked path).
  - Positive int `C`: enables chunked CE with token chunk size `C`.
"""

import os
import torch
import torch.nn.functional as F


DEFAULT_TPU_CHUNK_SIZE = 2048

_TPU_CHUNKED_CE_FWD_OP = None
_TPU_CHUNKED_CE_BWD_OP = None
_TPU_PALLAS_CE_FWD_OP = None
_TPU_PALLAS_CE_BWD_OP = None


def _use_tpu_pallas_ce() -> bool:
    return os.environ.get("NANOCHAT_TPU_PALLAS_CE", "1").strip().lower() not in ("0", "false", "no", "off")


def _can_use_tpu_pallas_ce(x_flat: torch.Tensor, vocab_size: int) -> bool:
    if not _use_tpu_pallas_ce() or x_flat.device.type != "tpu" or not _has_tpu_jax_op():
        return False
    if x_flat.dtype != torch.bfloat16 or x_flat.ndim != 2:
        return False
    N, D = x_flat.shape
    return N >= 1024 and (N % 1024) == 0 and (D % 128) == 0 and vocab_size >= 1024 and (vocab_size % 1024) == 0


def _has_tpu_jax_op() -> bool:
    return hasattr(torch, "tpu") and hasattr(torch.tpu, "pallas") and hasattr(torch.tpu.pallas, "jax_op")


def get_chunked_ce_size(device_type: str) -> int:
    """Return configured token chunk size for chunked linear cross-entropy (0 = disabled)."""
    env_val = os.environ.get("NANOCHAT_CHUNKED_CE_SIZE")
    if env_val is not None and env_val.strip() != "":
        val = int(env_val.strip())
        assert val >= 0, f"NANOCHAT_CHUNKED_CE_SIZE must be >= 0, got {val}"
        return val
    if device_type == "tpu":
        return DEFAULT_TPU_CHUNK_SIZE
    return 0


def _resolve_scan_chunk_size(num_tokens: int, chunk_size: int) -> int:
    """Return a chunk size <= chunk_size that evenly divides num_tokens for jax.lax.scan, or 0."""
    if chunk_size <= 0 or num_tokens <= chunk_size:
        return 0
    if num_tokens % chunk_size == 0:
        return chunk_size
    c = chunk_size
    while c >= 128:
        if num_tokens % c == 0:
            return c
        c //= 2
    return 0


def warmup_tpu_chunked_ce_ops():
    """Register TPU jax.lax.scan and Pallas chunked CE custom ops outside torch.compile tracing."""
    if _has_tpu_jax_op():
        _get_tpu_chunked_ce_fwd_op()
        _get_tpu_chunked_ce_bwd_op()
        if _use_tpu_pallas_ce():
            _get_tpu_pallas_ce_fwd_op()
            _get_tpu_pallas_ce_bwd_op()


def _get_tpu_pallas_ce_fwd_op():
    global _TPU_PALLAS_CE_FWD_OP
    if _TPU_PALLAS_CE_FWD_OP is not None:
        return _TPU_PALLAS_CE_FWD_OP
    import jax
    from nanochat.tpu_chunked_ce import pallas_chunked_ce_fwd

    @torch.tpu.pallas.jax_op("nanochat::pallas_lm_head_ce_fwd")
    def _pallas_ce_fwd(
        x: jax.Array,
        w_act: jax.Array,
        targets: jax.Array,
        *,
        softcap: float = 15.0,
    ) -> tuple[jax.Array, jax.Array]:
        return pallas_chunked_ce_fwd(x, w_act, targets, softcap=softcap)

    _TPU_PALLAS_CE_FWD_OP = _pallas_ce_fwd
    return _TPU_PALLAS_CE_FWD_OP


def _get_tpu_pallas_ce_bwd_op():
    global _TPU_PALLAS_CE_BWD_OP
    if _TPU_PALLAS_CE_BWD_OP is not None:
        return _TPU_PALLAS_CE_BWD_OP
    import jax
    from nanochat.tpu_chunked_ce import pallas_chunked_ce_bwd

    @torch.tpu.pallas.jax_op("nanochat::pallas_lm_head_ce_bwd")
    def _pallas_ce_bwd(
        x: jax.Array,
        w_act: jax.Array,
        targets: jax.Array,
        lse: jax.Array,
        scale: jax.Array,
        *,
        softcap: float = 15.0,
    ) -> tuple[jax.Array, jax.Array]:
        return pallas_chunked_ce_bwd(x, w_act, targets, lse, scale, softcap=softcap)

    _TPU_PALLAS_CE_BWD_OP = _pallas_ce_bwd
    return _TPU_PALLAS_CE_BWD_OP


def _get_tpu_chunked_ce_fwd_op():
    global _TPU_CHUNKED_CE_FWD_OP
    if _TPU_CHUNKED_CE_FWD_OP is not None:
        return _TPU_CHUNKED_CE_FWD_OP
    import jax
    import jax.numpy as jnp

    @torch.tpu.pallas.jax_op("nanochat::chunked_lm_head_ce_fwd")
    def _tpu_chunked_ce_fwd(
        x: jax.Array,
        w_act: jax.Array,
        targets: jax.Array,
        *,
        softcap: float = 15.0,
        chunk_size: int = DEFAULT_TPU_CHUNK_SIZE,
    ) -> tuple[jax.Array, jax.Array]:
        N, D = x.shape
        num_chunks = N // chunk_size
        x_chunks = x.reshape(num_chunks, chunk_size, D)
        t_chunks = targets.reshape(num_chunks, chunk_size)
        w_t = w_act.T  # (D, V)

        def step_fn(carry, xs):
            x_c, t_c = xs
            logits = jnp.matmul(x_c, w_t, preferred_element_type=jnp.float32)
            logits = softcap * jnp.tanh(logits / softcap)
            max_logits = jnp.max(logits, axis=-1)
            lse = max_logits + jnp.log(jnp.sum(jnp.exp(logits - max_logits[:, None]), axis=-1))
            valid = t_c != -1
            t_safe = jnp.where(valid, t_c, 0)
            target_logit = jnp.take_along_axis(logits, t_safe[:, None], axis=-1).squeeze(-1)
            loss_c = jnp.where(valid, lse - target_logit, 0.0)
            return carry, (loss_c, lse)

        _, (losses_chunks, lse_chunks) = jax.lax.scan(step_fn, None, (x_chunks, t_chunks))
        return losses_chunks.reshape(N), lse_chunks.reshape(N)

    _TPU_CHUNKED_CE_FWD_OP = _tpu_chunked_ce_fwd
    return _TPU_CHUNKED_CE_FWD_OP


def _get_tpu_chunked_ce_bwd_op():
    global _TPU_CHUNKED_CE_BWD_OP
    if _TPU_CHUNKED_CE_BWD_OP is not None:
        return _TPU_CHUNKED_CE_BWD_OP
    import jax
    import jax.numpy as jnp

    @torch.tpu.pallas.jax_op("nanochat::chunked_lm_head_ce_bwd")
    def _tpu_chunked_ce_bwd(
        x: jax.Array,
        w_act: jax.Array,
        targets: jax.Array,
        lse: jax.Array,
        scale: jax.Array,
        *,
        softcap: float = 15.0,
        chunk_size: int = DEFAULT_TPU_CHUNK_SIZE,
    ) -> tuple[jax.Array, jax.Array]:
        N, D = x.shape
        V = w_act.shape[0]
        num_chunks = N // chunk_size
        x_chunks = x.reshape(num_chunks, chunk_size, D)
        t_chunks = targets.reshape(num_chunks, chunk_size)
        lse_chunks = lse.reshape(num_chunks, chunk_size)
        scale_chunks = scale.reshape(num_chunks, chunk_size)
        w_t = w_act.T  # (D, V)
        vocab_idx = jnp.arange(V, dtype=t_chunks.dtype)[None, :]  # (1, V)
        act_dtype = x.dtype

        def step_fn(dw_accum, xs):
            x_c, t_c, lse_c, scale_c = xs
            raw = jnp.matmul(x_c, w_t, preferred_element_type=jnp.float32)
            tanh_val = jnp.tanh(raw / softcap)
            capped = softcap * tanh_val
            probs = jnp.exp(capped - lse_c[:, None])
            valid = t_c != -1
            t_safe = jnp.where(valid, t_c, 0)
            one_hot = (vocab_idx == t_safe[:, None]).astype(jnp.float32)
            d_raw = (probs - one_hot) * (1.0 - tanh_val * tanh_val) * scale_c[:, None]
            d_raw_act = d_raw.astype(act_dtype)
            dx_c = jnp.matmul(d_raw_act, w_act, preferred_element_type=jnp.float32).astype(act_dtype)
            dw_c = jnp.matmul(d_raw_act.T, x_c, preferred_element_type=jnp.float32)
            return dw_accum + dw_c, dx_c

        dw_init = jnp.zeros((V, D), dtype=jnp.float32)
        dw, dx_chunks = jax.lax.scan(
            step_fn, dw_init, (x_chunks, t_chunks, lse_chunks, scale_chunks)
        )
        return dx_chunks.reshape(N, D), dw

    _TPU_CHUNKED_CE_BWD_OP = _tpu_chunked_ce_bwd
    return _TPU_CHUNKED_CE_BWD_OP


def _pytorch_chunked_ce_fwd(
    x: torch.Tensor,
    w_act: torch.Tensor,
    targets: torch.Tensor,
    softcap: float,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N = x.size(0)
    losses = []
    lses = []
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        x_c = x[start:end]
        t_c = targets[start:end]
        logits = F.linear(x_c, w_act).float()
        logits = softcap * torch.tanh(logits / softcap)
        lse = torch.logsumexp(logits, dim=-1)
        valid = t_c != -1
        t_safe = torch.where(valid, t_c, torch.zeros_like(t_c))
        target_logit = logits.gather(1, t_safe.unsqueeze(1)).squeeze(1)
        loss_c = torch.where(valid, lse - target_logit, torch.zeros_like(lse))
        losses.append(loss_c)
        lses.append(lse)
    return torch.cat(losses, dim=0), torch.cat(lses, dim=0)


def _pytorch_chunked_ce_bwd(
    x: torch.Tensor,
    w_act: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    scale: torch.Tensor,
    softcap: float,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, D = x.shape
    V = w_act.size(0)
    dx_chunks = []
    dw = torch.zeros((V, D), dtype=torch.float32, device=x.device)
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        x_c = x[start:end]
        t_c = targets[start:end]
        lse_c = lse[start:end]
        scale_c = scale[start:end]
        raw = F.linear(x_c, w_act).float()
        tanh_val = torch.tanh(raw / softcap)
        capped = softcap * tanh_val
        probs = torch.exp(capped - lse_c.unsqueeze(1))
        valid = t_c != -1
        t_safe = torch.where(valid, t_c, torch.zeros_like(t_c))
        one_hot = F.one_hot(t_safe, num_classes=V).to(torch.float32)
        d_raw = (probs - one_hot) * (1.0 - tanh_val * tanh_val) * scale_c.unsqueeze(1)
        d_raw_act = d_raw.to(x.dtype)
        dx_chunks.append(d_raw_act @ w_act)
        dw = dw + (d_raw_act.t() @ x_c).float()
    return torch.cat(dx_chunks, dim=0), dw


class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_flat, weight, targets_flat, vocab_size, softcap, chunk_size, reduction):
        padded_v = weight.size(0)
        w_act = (weight[:vocab_size] if vocab_size < padded_v else weight).to(dtype=x_flat.dtype)
        use_tpu_pallas = _can_use_tpu_pallas_ce(x_flat, vocab_size)
        use_tpu_scan = (
            not use_tpu_pallas
            and x_flat.device.type == "tpu"
            and _has_tpu_jax_op()
            and _resolve_scan_chunk_size(x_flat.size(0), chunk_size) > 0
        )
        if use_tpu_pallas:
            eff_chunk = chunk_size
            t_i32 = targets_flat.to(torch.int32)
            fwd_op = _get_tpu_pallas_ce_fwd_op()
            losses, lse = fwd_op(x_flat.contiguous(), w_act.contiguous(), t_i32.contiguous(), softcap=float(softcap))
        elif use_tpu_scan:
            eff_chunk = _resolve_scan_chunk_size(x_flat.size(0), chunk_size)
            t_i32 = targets_flat.to(torch.int32)
            fwd_op = _get_tpu_chunked_ce_fwd_op()
            losses, lse = fwd_op(x_flat, w_act, t_i32, softcap=float(softcap), chunk_size=eff_chunk)
        else:
            eff_chunk = chunk_size
            losses, lse = _pytorch_chunked_ce_fwd(x_flat, w_act, targets_flat, float(softcap), eff_chunk)

        # Save w_act directly (lm_head is the last fwd / first bwd op, so reusing w_act
        # adds zero peak HBM while avoiding a redundant f32->bf16 cast in backward).
        ctx.save_for_backward(x_flat, w_act, targets_flat, lse)
        ctx.padded_v = padded_v
        ctx.weight_dtype = weight.dtype
        ctx.vocab_size = vocab_size
        ctx.softcap = float(softcap)
        ctx.chunk_size = eff_chunk
        ctx.reduction = reduction
        ctx.use_tpu_pallas = use_tpu_pallas
        ctx.use_tpu_scan = use_tpu_scan

        if reduction == "mean":
            valid_count = (targets_flat != -1).sum().to(torch.float32)
            return torch.where(
                valid_count > 0,
                losses.sum() / valid_count.clamp(min=1.0),
                torch.zeros_like(valid_count),
            )
        if reduction == "none":
            return losses
        raise ValueError(f"Unsupported loss_reduction: {reduction!r}")

    @staticmethod
    def backward(ctx, grad_output):
        x_flat, w_act, targets_flat, lse = ctx.saved_tensors
        vocab_size = ctx.vocab_size
        padded_v = ctx.padded_v

        valid = targets_flat != -1
        valid_f = valid.to(torch.float32)
        if ctx.reduction == "mean":
            valid_count = valid_f.sum()
            inv_valid = torch.where(
                valid_count > 0,
                grad_output.to(torch.float32) / valid_count.clamp(min=1.0),
                torch.zeros_like(valid_count),
            )
            scale = valid_f * inv_valid
        else:
            scale = valid_f * grad_output.to(torch.float32)

        if ctx.use_tpu_pallas:
            t_i32 = targets_flat.to(torch.int32)
            bwd_op = _get_tpu_pallas_ce_bwd_op()
            dx, dw = bwd_op(
                x_flat.contiguous(),
                w_act.contiguous(),
                t_i32.contiguous(),
                lse.contiguous(),
                scale.contiguous(),
                softcap=ctx.softcap,
            )
        elif ctx.use_tpu_scan:
            t_i32 = targets_flat.to(torch.int32)
            bwd_op = _get_tpu_chunked_ce_bwd_op()
            dx, dw = bwd_op(
                x_flat,
                w_act,
                t_i32,
                lse,
                scale,
                softcap=ctx.softcap,
                chunk_size=ctx.chunk_size,
            )
        else:
            dx, dw = _pytorch_chunked_ce_bwd(
                x_flat,
                w_act,
                targets_flat,
                lse,
                scale,
                ctx.softcap,
                ctx.chunk_size,
            )

        dw = dw.to(dtype=ctx.weight_dtype)
        if vocab_size < padded_v:
            dw = F.pad(dw, (0, 0, 0, padded_v - vocab_size))

        return dx, dw, None, None, None, None, None


def chunked_linear_cross_entropy(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    vocab_size: int,
    softcap: float = 15.0,
    chunk_size: int = DEFAULT_TPU_CHUNK_SIZE,
    loss_reduction: str = "mean",
) -> torch.Tensor:
    """
    Compute softcapped linear projection + cross-entropy loss in token chunks.

    Args:
        x: Hidden states of shape `(..., D)` in compute dtype (e.g. bfloat16).
        weight: `lm_head.weight` of shape `(padded_vocab_size, D)`.
        targets: Target token IDs of shape `(...)` (flattened to `(N,)`), with `-1` ignored.
        vocab_size: Unpadded vocabulary size (`<= padded_vocab_size`).
        softcap: Logit softcap value (`softcap * tanh(logits / softcap)`).
        chunk_size: Number of tokens per chunk.
        loss_reduction: `'mean'` (returns scalar) or `'none'` (returns shape `(N,)`).
    """
    x_flat = x.reshape(-1, x.size(-1))
    targets_flat = targets.reshape(-1)
    return _ChunkedLinearCrossEntropyFn.apply(
        x_flat,
        weight,
        targets_flat,
        vocab_size,
        float(softcap),
        int(chunk_size),
        loss_reduction,
    )
