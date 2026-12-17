"""Custom Pallas TPU fused 3D RoPE + QK-RMSNorm + scale kernel (fwd + bwd).

Operates natively on 3D `(B, T, H * 128)` `bfloat16` tensors with `head_dim == 128`
and `T % 128 == 0`, eliminating all 4D `(B, T, H, 128)` sublane-padding retiles
(e.g. `H=12 -> 16` on `d24`, `H=6 -> 8` on `d12`) and half-lane `(..., 64)` RoPE
VPU splits.

Key mathematical property:
    Because RoPE is an orthogonal rotation (`||RoPE(x)||_2 == ||x||_2`),
    `y = scale * rms_norm(RoPE(x))` satisfies `u_hat = y / scale = rstd * RoPE(x)`.
    Therefore backward reuses `y` (already saved by attention) + tiny `rstd`
    (`(B, H_pad, T)` f32) instead of saving pre-RoPE `q`/`k`, saving ~1.2 GiB HBM
    activations per micro-step on `d24` while remaining algebraically exact even
    with non-zero `eps`.

All entry points have zero eager TPU allocations at import or trace time and
zero closed-over constant arrays, so callers can wrap them in
`@torch.tpu.pallas.jax_op` outside `torch.compile`.
"""

import functools

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

HEAD_DIM = 128
_F32_EPS = float(jnp.finfo(jnp.float32).eps)


def _pick_bt(seq_len: int) -> int:
    assert seq_len > 0 and seq_len % 128 == 0, f"seq_len must be a positive multiple of 128, got {seq_len}"
    return 256 if (seq_len % 256 == 0) else 128


def _pad_heads_8(n_heads: int) -> int:
    return ((n_heads + 7) // 8) * 8


def _rope_rmsnorm_fwd_kernel(
    x_ref,
    cos_ref,
    sin_ref,
    out_ref,
    rstd_ref,
    *,
    n_heads: int,
    h_pad: int,
    bt: int,
    scale: float,
):
    x_tile = x_ref[0]  # (bt, n_heads * 128) bf16
    c_f32 = cos_ref[0].astype(jnp.float32)  # (bt, 128) f32
    s_f32 = sin_ref[0].astype(jnp.float32)  # (bt, 128) f32

    rstd_rows = []
    for h in range(n_heads):
        c0 = h * HEAD_DIM
        c1 = c0 + HEAD_DIM
        xh = x_tile[:, c0:c1]  # (bt, 128) bf16
        xh_rot = pltpu.roll(xh, HEAD_DIM // 2, axis=1)  # [x2, x1] in-register
        u_f32 = xh.astype(jnp.float32) * c_f32 + xh_rot.astype(jnp.float32) * s_f32
        mean_sq = jnp.sum(u_f32 * u_f32, axis=1, keepdims=True) * (1.0 / HEAD_DIM)
        rstd_col = jax.lax.rsqrt(mean_sq + _F32_EPS)  # (bt, 1) f32
        yh = (u_f32 * (rstd_col * scale)).astype(jnp.bfloat16)
        out_ref[0, :, c0:c1] = yh
        rstd_rows.append(rstd_col.T)  # (1, bt) f32

    if h_pad > n_heads:
        rstd_rows.append(jnp.zeros((h_pad - n_heads, bt), dtype=jnp.float32))
    rstd_ref[0, :, :] = jnp.concatenate(rstd_rows, axis=0)


def _rope_rmsnorm_bwd_kernel(
    dy_ref,
    y_ref,
    rstd_ref,
    cos_ref,
    sin_ref,
    dx_ref,
    *,
    n_heads: int,
    scale: float,
):
    dy_tile = dy_ref[0]  # (bt, n_heads * 128) bf16
    y_tile = y_ref[0]  # (bt, n_heads * 128) bf16
    rstd_tile = rstd_ref[0]  # (h_pad, bt) f32
    c_f32 = cos_ref[0].astype(jnp.float32)  # (bt, 128) f32
    s_f32 = sin_ref[0].astype(jnp.float32)  # (bt, 128) f32
    inv_scale = 1.0 / scale

    for h in range(n_heads):
        c0 = h * HEAD_DIM
        c1 = c0 + HEAD_DIM
        dyh = dy_tile[:, c0:c1].astype(jnp.float32)  # (bt, 128) f32
        u_hat = y_tile[:, c0:c1].astype(jnp.float32) * inv_scale  # (bt, 128) f32
        dot_mean = jnp.sum(dyh * u_hat, axis=1, keepdims=True) * (1.0 / HEAD_DIM)
        rstd_col = rstd_tile[h : h + 1, :].T  # (bt, 1) f32
        du = (rstd_col * scale) * (dyh - dot_mean * u_hat)
        du_rot = pltpu.roll(du, HEAD_DIM // 2, axis=1)
        dxh = (du * c_f32 - du_rot * s_f32).astype(jnp.bfloat16)
        dx_ref[0, :, c0:c1] = dxh


def rope_rmsnorm_fwd(
    x: jax.Array,
    cos_full: jax.Array,
    sin_signed: jax.Array,
    *,
    n_heads: int,
    scale: float = 1.2,
) -> tuple[jax.Array, jax.Array]:
    """Fused 3D RoPE + QK-RMSNorm + scale forward.

    Args:
        x: `(B, T, H * 128)` `bfloat16`
        cos_full: `(1, T, 128)` `bfloat16` (`[cos, cos]`)
        sin_signed: `(1, T, 128)` `bfloat16` (`[sin, -sin]`)
        n_heads: number of heads `H`
        scale: post-norm scalar multiplier (default `1.2`)

    Returns:
        `(y, rstd)` with `y` `(B, T, H * 128)` `bfloat16` and `rstd` `(B, H_pad, T)` `float32`.
    """
    B, T, C = x.shape
    assert C == n_heads * HEAD_DIM, f"Expected C == n_heads * 128, got C={C}, n_heads={n_heads}"
    assert cos_full.shape == (1, T, HEAD_DIM) and sin_signed.shape == (1, T, HEAD_DIM)
    bt = _pick_bt(T)
    h_pad = _pad_heads_8(n_heads)
    grid = (B, T // bt)

    return pl.pallas_call(
        functools.partial(
            _rope_rmsnorm_fwd_kernel,
            n_heads=n_heads,
            h_pad=h_pad,
            bt=bt,
            scale=float(scale),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=grid,
            in_specs=[
                pl.BlockSpec((1, bt, C), lambda b, tb: (b, tb, 0)),
                pl.BlockSpec((1, bt, HEAD_DIM), lambda b, tb: (0, tb, 0)),
                pl.BlockSpec((1, bt, HEAD_DIM), lambda b, tb: (0, tb, 0)),
            ],
            out_specs=[
                pl.BlockSpec((1, bt, C), lambda b, tb: (b, tb, 0)),
                pl.BlockSpec((1, h_pad, bt), lambda b, tb: (b, 0, tb)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((B, T, C), jnp.bfloat16),
            jax.ShapeDtypeStruct((B, h_pad, T), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
    )(x, cos_full, sin_signed)


def rope_rmsnorm_bwd(
    dy: jax.Array,
    y: jax.Array,
    rstd: jax.Array,
    cos_full: jax.Array,
    sin_signed: jax.Array,
    *,
    n_heads: int,
    scale: float = 1.2,
) -> jax.Array:
    """Fused 3D RoPE + QK-RMSNorm + scale backward.

    Args:
        dy: `(B, T, H * 128)` `bfloat16`
        y: `(B, T, H * 128)` `bfloat16` (forward output, shared with attention saved tensors)
        rstd: `(B, H_pad, T)` `float32`
        cos_full: `(1, T, 128)` `bfloat16`
        sin_signed: `(1, T, 128)` `bfloat16`
        n_heads: number of heads `H`
        scale: post-norm scalar multiplier (default `1.2`)

    Returns:
        `dx`: `(B, T, H * 128)` `bfloat16`
    """
    B, T, C = dy.shape
    assert C == n_heads * HEAD_DIM, f"Expected C == n_heads * 128, got C={C}, n_heads={n_heads}"
    bt = _pick_bt(T)
    h_pad = _pad_heads_8(n_heads)
    grid = (B, T // bt)

    return pl.pallas_call(
        functools.partial(
            _rope_rmsnorm_bwd_kernel,
            n_heads=n_heads,
            scale=float(scale),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=grid,
            in_specs=[
                pl.BlockSpec((1, bt, C), lambda b, tb: (b, tb, 0)),
                pl.BlockSpec((1, bt, C), lambda b, tb: (b, tb, 0)),
                pl.BlockSpec((1, h_pad, bt), lambda b, tb: (b, 0, tb)),
                pl.BlockSpec((1, bt, HEAD_DIM), lambda b, tb: (0, tb, 0)),
                pl.BlockSpec((1, bt, HEAD_DIM), lambda b, tb: (0, tb, 0)),
            ],
            out_specs=pl.BlockSpec((1, bt, C), lambda b, tb: (b, tb, 0)),
        ),
        out_shape=jax.ShapeDtypeStruct((B, T, C), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
    )(dy, y, rstd, cos_full, sin_signed)
