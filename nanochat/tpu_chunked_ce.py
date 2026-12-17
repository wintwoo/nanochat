"""Custom Pallas TPU fused linear + logit softcap + online-softmax cross-entropy (fwd + bwd).

Eliminates HBM materialization of `[chunk_size, vocab_size]` FP32 logits (`268 MB` per
chunk) and `d_raw` (`134 MB`), eliminates `num_chunks` HBM read-modify-writes of
`dw_accum` (`[V, D]` FP32), and eliminates `multiply_convert_fusion` VREG spilling.

Requirements (caller falls back to `jax.lax.scan` outside these bounds):
- `x`: `(N, D)` `bfloat16`, `N >= 1024`, `N % 1024 == 0`, `D % 128 == 0`
- `w`: `(V, D)` `bfloat16`, `V >= 1024`, `V % 1024 == 0`
- `targets`: `(N,)` `int32` (`-1` for ignored positions)

All entry points have zero eager TPU allocations at import or trace time and zero
closed-over constant arrays, so callers can wrap them in `@torch.tpu.pallas.jax_op`
outside `torch.compile`.
"""

import functools
import math

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

_LOG2E = 1.0 / math.log(2.0)
_LN2 = math.log(2.0)
_BN = 1024  # BN // 128 == 8 -> exact (8, 128) sublane/lane tile for 1D vectors


def _pick_bv_fwd(vocab_size: int) -> int:
    return 1024 if (vocab_size % 1024 == 0) else 512


def _pick_bv_bwd(vocab_size: int, head_d: int) -> int:
    # BV=2048 with sub_v=512 halves dx HBM accumulation passes (16 vs 32) on d12/d24
    # while fitting comfortably within 96 MiB VMEM; keep BV=1024 for D > 1536 (d32).
    if vocab_size % 2048 == 0 and head_d <= 1536:
        return 2048
    return 1024 if (vocab_size % 1024 == 0) else 512


def _ce_fwd_kernel(
    x_ref,
    w_ref,
    t_ref,
    loss_ref,
    lse_ref,
    m_acc_ref,
    l_acc_ref,
    t_logit_acc_ref,
    *,
    bn: int,
    bv: int,
    n_v_blocks: int,
    softcap: float,
):
    v_idx = pl.program_id(1)
    x_tile = x_ref[...]  # (bn, D) bf16
    w_tile = w_ref[...]  # (bv, D) bf16
    t_2d = t_ref[...]  # (bn // 128, 128) int32
    t_col = t_2d.reshape(bn, 1)  # (bn, 1) int32

    # Compute (bn, bv) logits in f32 on MXU
    raw = jax.lax.dot_general(
        x_tile,
        w_tile,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    inv_cap = 1.0 / softcap
    capped = softcap * jnp.tanh(raw * inv_cap)

    # Row-wise max and exp2 sum over this vocab tile
    m_cur = jnp.max(capped, axis=1, keepdims=True)  # (bn, 1) f32
    l_cur = jnp.sum(jnp.exp2((capped - m_cur) * _LOG2E), axis=1, keepdims=True)  # (bn, 1) f32

    # Extract target logit if target falls in [v0, v0 + bv); -1 never matches v_ids >= 0
    v0 = v_idx * bv
    v_ids = v0 + jax.lax.broadcasted_iota(jnp.int32, (bn, bv), 1)
    t_logit_cur = jnp.sum(jnp.where(v_ids == t_col, capped, 0.0), axis=1, keepdims=True)

    m_cur_2d = m_cur.reshape(bn // 128, 128)
    l_cur_2d = l_cur.reshape(bn // 128, 128)
    t_cur_2d = t_logit_cur.reshape(bn // 128, 128)

    @pl.when(v_idx == 0)
    def _init():
        m_acc_ref[...] = m_cur_2d
        l_acc_ref[...] = l_cur_2d
        t_logit_acc_ref[...] = t_cur_2d

    @pl.when(v_idx > 0)
    def _update():
        m_prev = m_acc_ref[...]
        l_prev = l_acc_ref[...]
        m_new = jnp.maximum(m_prev, m_cur_2d)
        l_new = (
            l_prev * jnp.exp2((m_prev - m_new) * _LOG2E)
            + l_cur_2d * jnp.exp2((m_cur_2d - m_new) * _LOG2E)
        )
        m_acc_ref[...] = m_new
        l_acc_ref[...] = l_new
        t_logit_acc_ref[...] = t_logit_acc_ref[...] + t_cur_2d

    @pl.when(v_idx == n_v_blocks - 1)
    def _finalize():
        lse_2d = m_acc_ref[...] + jnp.log2(l_acc_ref[...]) * _LN2
        loss_2d = jnp.where(t_2d != -1, lse_2d - t_logit_acc_ref[...], 0.0)
        lse_ref[...] = lse_2d
        loss_ref[...] = loss_2d


def _ce_bwd_kernel(
    x_ref,
    w_ref,
    t_ref,
    lse_ref,
    scale_ref,
    dx_in_ref,
    dx_out_ref,
    dw_out_ref,
    dw_acc_ref,
    *,
    bn: int,
    bv: int,
    n_n_blocks: int,
    softcap: float,
):
    v_idx = pl.program_id(0)
    n_idx = pl.program_id(1)

    x_tile = x_ref[...]  # (bn, D) bf16
    w_tile = w_ref[...]  # (bv, D) bf16
    t_col = t_ref[...].reshape(bn, 1)  # (bn, 1) int32
    lse_col = lse_ref[...].reshape(bn, 1)  # (bn, 1) f32
    scale_col = scale_ref[...].reshape(bn, 1)  # (bn, 1) f32

    inv_cap = 1.0 / softcap
    v0 = v_idx * bv

    # Process bv in sub-tiles of 512 to cap peak VMEM for (bn, 512) f32 intermediates at 2 MiB
    sub_v = 512
    n_sub = bv // sub_v

    dx_cur = jnp.zeros((bn, x_tile.shape[1]), dtype=jnp.float32)

    @pl.when(n_idx == 0)
    def _zero_dw():
        dw_acc_ref[...] = jnp.zeros_like(dw_acc_ref)

    for s in range(n_sub):
        s0 = s * sub_v
        s1 = s0 + sub_v
        w_sub = w_tile[s0:s1, :]  # (1024, D) bf16
        raw = jax.lax.dot_general(
            x_tile,
            w_sub,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        tanh_val = jnp.tanh(raw * inv_cap)
        capped = softcap * tanh_val
        probs = jnp.exp2((capped - lse_col) * _LOG2E)
        v_ids = (v0 + s0) + jax.lax.broadcasted_iota(jnp.int32, (bn, sub_v), 1)
        one_hot = (v_ids == t_col).astype(jnp.float32)
        d_raw = (probs - one_hot) * (1.0 - tanh_val * tanh_val) * scale_col
        d_raw_bf16 = d_raw.astype(jnp.bfloat16)

        dx_cur = dx_cur + jax.lax.dot_general(
            d_raw_bf16,
            w_sub,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        dw_sub = jax.lax.dot_general(
            d_raw_bf16,
            x_tile,
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        dw_acc_ref[s0:s1, :] = dw_acc_ref[s0:s1, :] + dw_sub

    @pl.when(v_idx == 0)
    def _write_dx_first():
        dx_out_ref[...] = dx_cur

    @pl.when(v_idx > 0)
    def _write_dx_accum():
        dx_out_ref[...] = dx_in_ref[...] + dx_cur

    @pl.when(n_idx == n_n_blocks - 1)
    def _write_dw():
        dw_out_ref[...] = dw_acc_ref[...]


def pallas_chunked_ce_fwd(
    x: jax.Array,
    w_act: jax.Array,
    targets: jax.Array,
    *,
    softcap: float = 15.0,
) -> tuple[jax.Array, jax.Array]:
    """Fused Pallas forward returning `(losses, lse)` of shape `(N,)` float32."""
    N, D = x.shape
    V = w_act.shape[0]
    bn = _BN
    bv = _pick_bv_fwd(V)
    assert N % bn == 0 and V % bv == 0 and D % 128 == 0
    n_n_blocks = N // bn
    n_v_blocks = V // bv
    t_2d = targets.reshape(N // 128, 128)
    t_rows_per_block = bn // 128  # 8

    losses_2d, lse_2d = pl.pallas_call(
        functools.partial(
            _ce_fwd_kernel,
            bn=bn,
            bv=bv,
            n_v_blocks=n_v_blocks,
            softcap=float(softcap),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(n_n_blocks, n_v_blocks),
            in_specs=[
                pl.BlockSpec((bn, D), lambda n, v: (n, 0)),
                pl.BlockSpec((bv, D), lambda n, v: (v, 0)),
                pl.BlockSpec((t_rows_per_block, 128), lambda n, v: (n, 0)),
            ],
            out_specs=[
                pl.BlockSpec((t_rows_per_block, 128), lambda n, v: (n, 0)),
                pl.BlockSpec((t_rows_per_block, 128), lambda n, v: (n, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((t_rows_per_block, 128), jnp.float32),
                pltpu.VMEM((t_rows_per_block, 128), jnp.float32),
                pltpu.VMEM((t_rows_per_block, 128), jnp.float32),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((N // 128, 128), jnp.float32),
            jax.ShapeDtypeStruct((N // 128, 128), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=64 * 1024 * 1024,
        ),
    )(x, w_act, t_2d)

    return losses_2d.reshape(N), lse_2d.reshape(N)


def pallas_chunked_ce_bwd(
    x: jax.Array,
    w_act: jax.Array,
    targets: jax.Array,
    lse: jax.Array,
    scale: jax.Array,
    *,
    softcap: float = 15.0,
) -> tuple[jax.Array, jax.Array]:
    """Fused Pallas backward returning `(dx, dw)` with `dx` bf16 `(N, D)` and `dw` f32 `(V, D)`."""
    N, D = x.shape
    V = w_act.shape[0]
    bn = _BN
    bv = _pick_bv_bwd(V, D)
    assert N % bn == 0 and V % bv == 0 and D % 128 == 0
    n_n_blocks = N // bn
    n_v_blocks = V // bv
    t_rows_per_block = bn // 128  # 8

    t_2d = targets.reshape(N // 128, 128)
    lse_2d = lse.reshape(N // 128, 128)
    scale_2d = scale.reshape(N // 128, 128)
    dx_init = jnp.zeros((N, D), dtype=jnp.float32)

    dx_f32, dw_f32 = pl.pallas_call(
        functools.partial(
            _ce_bwd_kernel,
            bn=bn,
            bv=bv,
            n_n_blocks=n_n_blocks,
            softcap=float(softcap),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(n_v_blocks, n_n_blocks),
            in_specs=[
                pl.BlockSpec((bn, D), lambda v, n: (n, 0)),
                pl.BlockSpec((bv, D), lambda v, n: (v, 0)),
                pl.BlockSpec((t_rows_per_block, 128), lambda v, n: (n, 0)),
                pl.BlockSpec((t_rows_per_block, 128), lambda v, n: (n, 0)),
                pl.BlockSpec((t_rows_per_block, 128), lambda v, n: (n, 0)),
                pl.BlockSpec((bn, D), lambda v, n: (n, 0)),
            ],
            out_specs=[
                pl.BlockSpec((bn, D), lambda v, n: (n, 0)),
                pl.BlockSpec((bv, D), lambda v, n: (v, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((bv, D), jnp.float32),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((N, D), jnp.float32),
            jax.ShapeDtypeStruct((V, D), jnp.float32),
        ],
        input_output_aliases={5: 0},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=96 * 1024 * 1024,
        ),
    )(x, w_act, t_2d, lse_2d, scale_2d, dx_init)

    return dx_f32.astype(x.dtype), dw_f32
