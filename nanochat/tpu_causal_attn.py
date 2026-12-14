"""Custom Pallas TPU causal multi-head attention (fwd + bwd) for full-context L layers.

Tuned on Cloud TPU v6e (Trillium) for `bfloat16` inputs of shape `(B, H, T, 128)` with
`128 <= T <= 2048` and `T % 128 == 0` (no sliding window, MHA `Hq == Hkv`).
Exports pure-JAX/Pallas `attn_fwd` and `attn_bwd` with zero eager TPU allocations at
import or trace time and zero closed-over constant arrays, so callers can wrap them in
`@torch.tpu.pallas.jax_op` outside `torch.compile`.

Key design points (from `tpu-kernel-development` slot `k02` iter 4):
- Whole-head `(1, hp, T, D)` bf16 double-buffered VMEM staging over grid `(B, H // hp)`
  (`hp` divides `H`, capped at `3` in fwd and `2` in bwd; fits default 32 MiB scoped VMEM).
- Single-shot `256`-wide causal row-strips (fwd, `56.25%` live, pyramid order) and
  column-strips (bwd, `56.25%` live, ascending order), avoiding online-softmax rescaling
  and multi-slab HBM `dQ` reductions.
- Transposed-output MXU matmuls with non-transposed RHS `(((1,), (0,)),)`, explicit
  `ds_t_sc` VMEM scratch to avoid fused-RHS transpose lowering, and lane-native
  `(T // 128, 128)` log2-LSE packing/unpacking.
- Exact per-row max softmax stability, MXU-augmented `[V^T; ones(16, T)]` fusing the
  forward denominator sum into `V^T @ P^T`, unbiased `f32 -> bf16` operand pre-scaling by
  `log2(e) / sqrt(D)` (`q` in fwd, `k` in bwd), early `s -> exp2 -> p_bf16` compression,
  bitwise `bf16` post-`exp2` diagonal masking in bwd, and exact causal `pl.CostEstimate`.
"""

import functools
import math

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

MAX_SEQ_LEN = 2048
_MASK_VALUE = -1e30
_VAUG_ROWS = 16  # 16-aligned bf16 ones rows appended to V^T for MXU-fused denominator sum.
_FWD_TARGET_HP = 3
_BWD_TARGET_HP = 2
_DEFAULT_STRIP = 256


def _pick_hp(n_heads: int, target_hp: int) -> int:
    """Return the largest divisor of `n_heads` in `[1, min(target_hp, n_heads)]`."""
    for h in range(min(target_hp, n_heads), 0, -1):
        if n_heads % h == 0:
            return h
    return 1


def _pick_strip_b(seq_len: int) -> int:
    """Choose a `(8, 128)`-aligned causal strip width dividing `seq_len`."""
    assert seq_len > 0 and seq_len % 128 == 0, f"seq_len must be a positive multiple of 128, got {seq_len}"
    return _DEFAULT_STRIP if seq_len % _DEFAULT_STRIP == 0 else 128


def _pyramid_order(n: int) -> list[int]:
    """Return strip permutation `evens + reversed(odds)`."""
    return list(range(0, n, 2)) + list(range(1, n, 2))[::-1]


def _causal_strip_cost(
    batch_size: int,
    n_heads: int,
    seq_len: int,
    head_dim: int,
    strip_b: int,
    *,
    is_bwd: bool,
) -> pl.CostEstimate:
    """Compute exact live-tile `pl.CostEstimate` for causal strip attention."""
    n_strips = seq_len // strip_b
    n_pairs = batch_size * n_heads * (n_strips * (n_strips + 1) // 2) * strip_b * strip_b
    tensor_bytes = batch_size * n_heads * seq_len * head_dim * 2
    lse_bytes = batch_size * n_heads * seq_len * 4
    if is_bwd:
        return pl.CostEstimate(
            flops=10 * n_pairs * head_dim,
            transcendentals=n_pairs,
            bytes_accessed=8 * tensor_bytes + lse_bytes,
        )
    return pl.CostEstimate(
        flops=4 * n_pairs * head_dim,
        transcendentals=n_pairs + 2 * batch_size * n_heads * seq_len,
        bytes_accessed=4 * tensor_bytes + lse_bytes,
    )


def _mask_fwd_diag(s_t: jax.Array, q0: int, klen: int, strip_b: int) -> jax.Array:
    """Mask only the trailing `(strip_b, strip_b)` diagonal block of `S^T`."""
    q_idx = jax.lax.broadcasted_iota(jnp.int32, (strip_b, strip_b), 1)
    k_idx = jax.lax.broadcasted_iota(jnp.int32, (strip_b, strip_b), 0)
    return jnp.where(q_idx >= k_idx, s_t[q0:klen, :], _MASK_VALUE)


def _mask_bwd_bf16_diag(p_bf16: jax.Array, qlen: int, strip_b: int) -> jax.Array:
    """Bitwise-mask the leading `(strip_b, strip_b)` diagonal block of `bf16` `P` to 0."""
    q_idx = jax.lax.broadcasted_iota(jnp.int32, (strip_b, strip_b), 0)
    k_idx = jax.lax.broadcasted_iota(jnp.int32, (strip_b, strip_b), 1)
    # Bitwise select guarantees exact 0.0 on upper triangle even if unmasked exp2 overflowed.
    p_diag = jnp.where(q_idx >= k_idx, p_bf16[0:strip_b, :], jnp.bfloat16(0.0))
    return p_diag if qlen == strip_b else jnp.concatenate([p_diag, p_bf16[strip_b:qlen, :]], axis=0)


def _fwd_kernel(
    q_ref,
    k_ref,
    v_ref,
    o_ref,
    lse_ref,
    *,
    hp: int,
    seq_len: int,
    head_dim: int,
    strip_b: int,
    scale_log2e: float,
):
    n_lse_rows = seq_len // 128
    n_strips = seq_len // strip_b
    idx_order = _pyramid_order(n_strips)
    ones_rows = jnp.ones((_VAUG_ROWS, seq_len), jnp.bfloat16)

    for hi in range(hp):
        v_t = jnp.transpose(v_ref[0, hi, :, :])
        v_t_mat = jnp.concatenate([v_t, ones_rows], axis=0)

        s_list = []
        for si in idx_order:
            q0 = si * strip_b
            klen = q0 + strip_b
            k_tile = k_ref[0, hi, 0:klen, :]
            q_tile = (q_ref[0, hi, q0:klen, :].astype(jnp.float32) * scale_log2e).astype(jnp.bfloat16)
            s_t = jax.lax.dot_general(
                k_tile,
                q_tile,
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            s_diag = _mask_fwd_diag(s_t, q0, klen, strip_b)
            s_t = s_diag if q0 == 0 else jnp.concatenate([s_t[0:q0, :], s_diag], axis=0)
            s_list.append(s_t)

        sm_list = []
        for s_t in s_list:
            m_row = jnp.max(s_t, axis=0, keepdims=True)
            p_bf16 = jnp.exp2(s_t - m_row).astype(jnp.bfloat16)
            sm_list.append((p_bf16, m_row))

        o_slots = [None] * n_strips
        lse_chunks = [None] * n_lse_rows
        for si, (p_bf16, m_row) in zip(idx_order, sm_list):
            q0 = si * strip_b
            klen = q0 + strip_b
            o_all = jax.lax.dot_general(
                v_t_mat[:, 0:klen],
                p_bf16,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            o_t = o_all[0:head_dim, :]
            l_row = o_all[head_dim : head_dim + 1, :]
            o_slots[si] = (o_t * jax.lax.reciprocal(l_row)).astype(jnp.bfloat16).T
            lse_row = m_row + jnp.log2(l_row)
            r0 = q0 // 128
            for r in range(strip_b // 128):
                lse_chunks[r0 + r] = lse_row[:, r * 128 : (r + 1) * 128]

        for si in range(n_strips):
            q0 = si * strip_b
            o_ref[0, hi, q0 : q0 + strip_b, :] = o_slots[si]
        lse_ref[0, hi, :, :] = jnp.concatenate(lse_chunks, axis=0)


def _bwd_kernel(
    q_ref,
    k_ref,
    v_ref,
    o_ref,
    do_ref,
    lse_ref,
    dq_ref,
    dk_ref,
    dv_ref,
    q_t_sc,
    k_t_sc,
    do_t_sc,
    dq_t_acc,
    ds_t_sc,
    *,
    hp: int,
    seq_len: int,
    strip_b: int,
    inv_sqrt_d: float,
    scale_log2e: float,
):
    n_strips = seq_len // strip_b
    n_lse_rows = seq_len // 128
    # Per-head SSA caches read only from indexed input refs so bridged lookahead never aliases scratches.
    lse_cache = {}

    def _get_lse(hi: int) -> jax.Array:
        if hi not in lse_cache:
            lse_t = jnp.transpose(lse_ref[0, hi, :, :])
            lse_cache[hi] = jnp.concatenate([lse_t[:, r : r + 1] for r in range(n_lse_rows)], axis=0)
        return lse_cache[hi]

    def _stage_sdp(hi: int, k0: int) -> tuple[jax.Array, jax.Array]:
        qlen = seq_len - k0
        q_tile = q_ref[0, hi, k0:seq_len, :]
        k_tile = (k_ref[0, hi, k0 : k0 + strip_b, :].astype(jnp.float32) * scale_log2e).astype(jnp.bfloat16)
        s = jax.lax.dot_general(
            q_tile, k_tile, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        do_tile = do_ref[0, hi, k0:seq_len, :]
        v_tile = v_ref[0, hi, k0 : k0 + strip_b, :]
        lse_q = _get_lse(hi)[k0:seq_len, :]
        p_bf16 = _mask_bwd_bf16_diag(jnp.exp2(s - lse_q).astype(jnp.bfloat16), qlen, strip_b)
        dp = jax.lax.dot_general(
            do_tile, v_tile, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        return p_bf16, dp

    def _prepare_head(hi: int) -> jax.Array:
        q_t_sc[...] = jnp.transpose(q_ref[0, hi, :, :])
        k_t_sc[...] = jnp.transpose(k_ref[0, hi, :, :])
        do_t_sc[...] = jnp.transpose(do_ref[0, hi, :, :])
        _get_lse(hi)
        return jnp.sum(
            o_ref[0, hi, :, :].astype(jnp.float32) * do_ref[0, hi, :, :].astype(jnp.float32),
            axis=1,
            keepdims=True,
        )

    def _stage_consume(hi: int, ki: int, k0: int, p_bf16: jax.Array, dp: jax.Array, di_full: jax.Array):
        qlen = seq_len - k0
        k_t_tile = k_t_sc[:, k0 : k0 + strip_b]
        do_t_tile = do_t_sc[:, k0:seq_len]
        q_t_tile = q_t_sc[:, k0:seq_len]
        di_q = di_full[k0:seq_len, :]
        ds_bf16 = (p_bf16.astype(jnp.float32) * (dp - di_q)).astype(jnp.bfloat16)

        # Store ds^T into explicit VMEM scratch before matmuls to avoid fused-RHS transpose lowering.
        ds_t_sc[0:strip_b, 0:qlen] = jnp.transpose(ds_bf16)
        dv_t = jax.lax.dot_general(
            do_t_tile, p_bf16, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        dk_t = jax.lax.dot_general(
            q_t_tile, ds_bf16, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        dq_delta = jax.lax.dot_general(
            k_t_tile, ds_t_sc[0:strip_b, 0:qlen], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        dv_ref[0, hi, k0 : k0 + strip_b, :] = dv_t.astype(jnp.bfloat16).T
        dk_ref[0, hi, k0 : k0 + strip_b, :] = (dk_t * inv_sqrt_d).astype(jnp.bfloat16).T

        # Ascending column-strip order: ki == 0 initializes every row; [k0, k0 + strip_b) is always final.
        diag_sub = dq_delta[:, 0:strip_b]
        diag_cur = diag_sub if ki == 0 else (dq_t_acc[:, k0 : k0 + strip_b] + diag_sub)
        dq_ref[0, hi, k0 : k0 + strip_b, :] = (diag_cur * inv_sqrt_d).astype(jnp.bfloat16).T
        if qlen > strip_b:
            tail_sub = dq_delta[:, strip_b:qlen]
            dq_t_acc[:, k0 + strip_b : seq_len] = (
                tail_sub if ki == 0 else (dq_t_acc[:, k0 + strip_b : seq_len] + tail_sub)
            )

    items = [(hi, ki, ki * strip_b) for hi in range(hp) for ki in range(n_strips)]
    n_items = len(items)
    look = min(1, n_items - 1)
    prepared_hi = -1
    di_full = None
    sdp_q: list[tuple[jax.Array, jax.Array] | None] = [_stage_sdp(items[i][0], items[i][2]) for i in range(look)]
    for i, (hi, ki, k0) in enumerate(items):
        if i + look < n_items:
            sdp_q.append(_stage_sdp(items[i + look][0], items[i + look][2]))
        p_bf16, dp = sdp_q[i]
        sdp_q[i] = None
        if hi != prepared_hi:
            prepared_hi = hi
            di_full = _prepare_head(hi)
        _stage_consume(hi, ki, k0, p_bf16, dp, di_full)


def attn_fwd(q: jax.Array, k: jax.Array, v: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Forward causal attention: `(B, H, T, D)` bf16 -> `(out (B, H, T, D) bf16, lse (B, H, T) f32)`."""
    batch_size, n_heads, seq_len, head_dim = q.shape
    assert head_dim % 128 == 0 and seq_len <= MAX_SEQ_LEN, (seq_len, head_dim)
    strip_b = _pick_strip_b(seq_len)
    hp = _pick_hp(n_heads, _FWD_TARGET_HP)
    lse_rows = seq_len // 128
    scale_log2e = float(math.log2(math.e) / math.sqrt(head_dim))

    qkv_spec = pl.BlockSpec((1, hp, seq_len, head_dim), lambda b, h: (b, h, 0, 0))
    lse_spec = pl.BlockSpec((1, hp, lse_rows, 128), lambda b, h: (b, h, 0, 0))
    out, lse_4d = pl.pallas_call(
        functools.partial(
            _fwd_kernel,
            hp=hp,
            seq_len=seq_len,
            head_dim=head_dim,
            strip_b=strip_b,
            scale_log2e=scale_log2e,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(batch_size, n_heads // hp),
            in_specs=(qkv_spec, qkv_spec, qkv_spec),
            out_specs=(qkv_spec, lse_spec),
        ),
        out_shape=(
            jax.ShapeDtypeStruct((batch_size, n_heads, seq_len, head_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((batch_size, n_heads, lse_rows, 128), jnp.float32),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
        cost_estimate=_causal_strip_cost(batch_size, n_heads, seq_len, head_dim, strip_b, is_bwd=False),
        name="causal_attn_fwd",
        debug=False,
    )(q, k, v)
    return out, lse_4d.reshape((batch_size, n_heads, seq_len))


def attn_bwd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    out: jax.Array,
    lse: jax.Array,
    do: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Backward causal attention: returns `(dq, dk, dv)` in `(B, H, T, D)` bf16."""
    batch_size, n_heads, seq_len, head_dim = q.shape
    assert head_dim % 128 == 0 and seq_len <= MAX_SEQ_LEN, (seq_len, head_dim)
    strip_b = _pick_strip_b(seq_len)
    hp = _pick_hp(n_heads, _BWD_TARGET_HP)
    lse_rows = seq_len // 128
    inv_sqrt_d = float(1.0 / math.sqrt(head_dim))
    scale_log2e = float(math.log2(math.e) * inv_sqrt_d)
    lse_4d = lse.reshape((batch_size, n_heads, lse_rows, 128))

    qkv_spec = pl.BlockSpec((1, hp, seq_len, head_dim), lambda b, h: (b, h, 0, 0))
    lse_spec = pl.BlockSpec((1, hp, lse_rows, 128), lambda b, h: (b, h, 0, 0))
    scratches = (
        pltpu.VMEM((head_dim, seq_len), jnp.bfloat16),
        pltpu.VMEM((head_dim, seq_len), jnp.bfloat16),
        pltpu.VMEM((head_dim, seq_len), jnp.bfloat16),
        pltpu.VMEM((head_dim, seq_len), jnp.float32),
        pltpu.VMEM((strip_b, seq_len), jnp.bfloat16),
    )
    return pl.pallas_call(
        functools.partial(
            _bwd_kernel,
            hp=hp,
            seq_len=seq_len,
            strip_b=strip_b,
            inv_sqrt_d=inv_sqrt_d,
            scale_log2e=scale_log2e,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(batch_size, n_heads // hp),
            in_specs=(qkv_spec, qkv_spec, qkv_spec, qkv_spec, qkv_spec, lse_spec),
            out_specs=(qkv_spec, qkv_spec, qkv_spec),
            scratch_shapes=scratches,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((batch_size, n_heads, seq_len, head_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((batch_size, n_heads, seq_len, head_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((batch_size, n_heads, seq_len, head_dim), jnp.bfloat16),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
        cost_estimate=_causal_strip_cost(batch_size, n_heads, seq_len, head_dim, strip_b, is_bwd=True),
        name="causal_attn_bwd",
        debug=False,
    )(q, k, v, out, do, lse_4d)
