"""
Unified Flash Attention interface with automatic FA3 / TPU Splash / Pallas Paged / SDPA switching.

Exports `flash_attn` module that matches the FA3 API, automatically selecting:
- Flash Attention 3 on compatible NVIDIA CUDA GPUs (Hopper/Ampere/Ada, bf16)
- Pallas Splash Attention (`torch.tpu.ops.splash_sdpa`) on Cloud TPU for aligned training/prefill
- Static-shape KV-cache decode (with feature-flagged Pallas `ragged_paged_attention`, default ON,
  or static-shape masked SDPA fallback) on Cloud TPU
- PyTorch SDPA fallback on other GPUs, MPS, and CPU

Usage (drop-in replacement for FA3):
    from nanochat.flash_attention import flash_attn

    # Training (no KV cache)
    y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)

    # Inference (with KV cache)
    y = flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, ...)
"""
import math
import os
import torch
import torch.nn.functional as F

from nanochat.common import _is_tpu_available


# =============================================================================
# Detection: Try to load FA3 on CUDA GPUs, Splash / Paged Attention on Cloud TPU
# =============================================================================
def _load_flash_attention_3():
    """Try to load Flash Attention 3."""
    if not torch.cuda.is_available():
        return None
    try:
        major, _ = torch.cuda.get_device_capability()
        # FA3 kernels are currently compiled for Hopper (sm90), Ada (sm89) and Ampere (sm80/sm86)
        # Blackwell (sm100) needs SDPA fallback until FA3 is recompiled or FA4 is released
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        from kernels import get_kernel, has_kernel
        # The varunneal kernel obtains better results for H100/Hopper
        if major == 9:
            hf_kernel = "varunneal/flash-attention-3"
            return get_kernel(hf_kernel).flash_attn_interface
        else:
            hf_kernel = "kernels-community/flash-attn3"
            if has_kernel(hf_kernel):
                return get_kernel(hf_kernel).flash_attn_interface
            else:
                return None

    except Exception:
        return None


def _load_tpu_splash_sdpa():
    """Try to load TorchTPU's built-in Pallas Splash Attention op."""
    if not _is_tpu_available():
        return None
    try:
        return torch.tpu.ops.splash_sdpa
    except Exception:
        return None


def _check_tpu_paged_attention():
    """Check whether JAX Pallas ragged_paged_attention + torch.tpu.pallas.jax_op are available."""
    if not _is_tpu_available():
        return False
    try:
        import jax  # noqa: F401
        from jax.experimental.pallas.ops.tpu import ragged_paged_attention  # noqa: F401
        return hasattr(torch.tpu, "pallas") and hasattr(torch.tpu.pallas, "jax_op")
    except Exception:
        return False


def _check_tpu_causal_attn():
    """Check whether JAX Pallas TPU + torch.tpu.pallas.jax_op are available for custom causal attn."""
    if not _is_tpu_available():
        return False
    try:
        import jax  # noqa: F401
        from jax.experimental import pallas as pl  # noqa: F401
        from jax.experimental.pallas import tpu as pltpu  # noqa: F401
        return hasattr(torch.tpu, "pallas") and hasattr(torch.tpu.pallas, "jax_op")
    except Exception:
        return False


_fa3 = _load_flash_attention_3()
HAS_FA3 = _fa3 is not None

_splash_sdpa = _load_tpu_splash_sdpa()
HAS_SPLASH = _splash_sdpa is not None

HAS_PAGED_ATTN = _check_tpu_paged_attention()
HAS_TPU_CAUSAL_ATTN = _check_tpu_causal_attn()

# Override for testing/benchmarking: set to 'fa3', 'pallas', 'splash', 'sdpa', or None (auto)
_env_override = os.environ.get("NANOCHAT_ATTENTION_IMPL", "").strip().lower() or None
_override_impl = _env_override if _env_override in ("fa3", "pallas", "splash", "sdpa") else None


def _optional_int_env(name: str, default: int | None = None) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _optional_bool_env(name: str, default: bool | None = None) -> bool | None:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw!r}")


# Tunable Splash Attention block sizes & backward mode
# Unprefixed NANOCHAT_SPLASH_* apply to all layers; NANOCHAT_SPLASH_S_* override sliding-window S layers.
SPLASH_BLOCK_Q = _optional_int_env("NANOCHAT_SPLASH_BLOCK_Q")
SPLASH_BLOCK_KV = _optional_int_env("NANOCHAT_SPLASH_BLOCK_KV")
SPLASH_BLOCK_KV_COMPUTE = _optional_int_env("NANOCHAT_SPLASH_BLOCK_KV_COMPUTE")
SPLASH_BLOCK_DKV = _optional_int_env("NANOCHAT_SPLASH_BLOCK_DKV")
SPLASH_BLOCK_Q_DKV = _optional_int_env("NANOCHAT_SPLASH_BLOCK_Q_DKV")
SPLASH_BLOCK_KV_DKV = _optional_int_env("NANOCHAT_SPLASH_BLOCK_KV_DKV")
SPLASH_BLOCK_KV_DKV_COMPUTE = _optional_int_env("NANOCHAT_SPLASH_BLOCK_KV_DKV_COMPUTE")
SPLASH_BLOCK_Q_DQ = _optional_int_env("NANOCHAT_SPLASH_BLOCK_Q_DQ")
SPLASH_BLOCK_KV_DQ = _optional_int_env("NANOCHAT_SPLASH_BLOCK_KV_DQ")
SPLASH_FUSED_BWD = _optional_bool_env("NANOCHAT_SPLASH_FUSED_BWD")
SPLASH_VMAP_BWD = _optional_bool_env("NANOCHAT_SPLASH_VMAP_BWD")

SPLASH_S_BLOCK_Q = _optional_int_env("NANOCHAT_SPLASH_S_BLOCK_Q")
SPLASH_S_BLOCK_KV = _optional_int_env("NANOCHAT_SPLASH_S_BLOCK_KV")
SPLASH_S_BLOCK_KV_COMPUTE = _optional_int_env("NANOCHAT_SPLASH_S_BLOCK_KV_COMPUTE")
SPLASH_S_BLOCK_DKV = _optional_int_env("NANOCHAT_SPLASH_S_BLOCK_DKV")
SPLASH_S_BLOCK_Q_DKV = _optional_int_env("NANOCHAT_SPLASH_S_BLOCK_Q_DKV")
SPLASH_S_BLOCK_KV_DKV = _optional_int_env("NANOCHAT_SPLASH_S_BLOCK_KV_DKV")
SPLASH_S_BLOCK_KV_DKV_COMPUTE = _optional_int_env("NANOCHAT_SPLASH_S_BLOCK_KV_DKV_COMPUTE")
SPLASH_S_BLOCK_Q_DQ = _optional_int_env("NANOCHAT_SPLASH_S_BLOCK_Q_DQ")
SPLASH_S_BLOCK_KV_DQ = _optional_int_env("NANOCHAT_SPLASH_S_BLOCK_KV_DQ")
SPLASH_S_FUSED_BWD = _optional_bool_env("NANOCHAT_SPLASH_S_FUSED_BWD")


def _resolve_use_fa3():
    """Decide once whether to use FA3, based on availability, override, and dtype."""
    if _override_impl == 'fa3':
        assert HAS_FA3, "Cannot override to FA3: not available on this hardware"
        return True
    if _override_impl in ('sdpa', 'splash', 'pallas'):
        return False
    if HAS_FA3:
        # FA3 Hopper kernels only support bf16 and fp8; fp16/fp32 must use SDPA fallback
        from nanochat.common import COMPUTE_DTYPE
        if COMPUTE_DTYPE == torch.bfloat16:
            return True
        return False
    return False


def _resolve_use_tpu_causal_attn():
    """Decide whether to use the custom TPU Pallas causal attention kernel for full-context L layers."""
    if _override_impl == 'pallas':
        assert HAS_TPU_CAUSAL_ATTN, "Cannot override to pallas: torch.tpu.pallas.jax_op / JAX Pallas not available"
        return True
    if _override_impl in ('sdpa', 'fa3', 'splash'):
        return False
    if HAS_TPU_CAUSAL_ATTN:
        enabled = _optional_bool_env("NANOCHAT_TPU_CAUSAL_ATTN", True)
        if not enabled:
            return False
        from nanochat.common import COMPUTE_DTYPE
        return COMPUTE_DTYPE == torch.bfloat16
    return False


def _resolve_use_splash():
    """Decide whether to use TPU Pallas Splash Attention for training."""
    if _override_impl == 'splash':
        assert HAS_SPLASH, "Cannot override to splash: torch.tpu.ops.splash_sdpa not available"
        return True
    if _override_impl in ('sdpa', 'fa3', 'pallas'):
        return False
    if HAS_SPLASH:
        from nanochat.common import COMPUTE_DTYPE
        return COMPUTE_DTYPE == torch.bfloat16
    return False


USE_FA3 = _resolve_use_fa3()
USE_TPU_CAUSAL_ATTN = _resolve_use_tpu_causal_attn()
USE_SPLASH = _resolve_use_splash()


# =============================================================================
# TPU Pallas Ragged Paged Attention & Donated KV-Cache helpers
# =============================================================================
DEFAULT_PAGE_SIZE = 128
_TPU_RPA_OP = None
_TPU_RPA_UPDATE_OP = None
_TPU_KV_UPDATE_OP = None


def rpa_padded_kv_heads(num_kv_heads: int) -> int:
    """Return smallest KV head count where 2 * num_kv_heads is XLA-tileable in bf16."""
    if num_kv_heads in (1, 2, 4):
        return num_kv_heads
    return ((num_kv_heads + 7) // 8) * 8


def _tpu_rpa_num_kv_pages_per_block(pages_per_seq: int, page_size: int, window: int, T_max: int) -> int:
    """Choose KV pages per Pallas RPA block (4 pages = 512 tokens empirically optimal on v6e)."""
    if 0 <= window < T_max:
        win_pages = max(1, (window + page_size - 1) // page_size)
        return min(pages_per_seq, min(4, win_pages))
    return min(pages_per_seq, 4)


def can_use_tpu_paged_attention(
    head_dim: int,
    seq_len: int,
    dtype: torch.dtype,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> bool:
    """Check whether Pallas ragged_paged_attention supports the given cache geometry."""
    return (
        HAS_PAGED_ATTN
        and dtype == torch.bfloat16
        and head_dim > 0
        and head_dim % 128 == 0
        and seq_len >= page_size
        and seq_len % page_size == 0
    )


def warmup_tpu_paged_attention_op():
    """Ensure TPU Pallas/JAX KV-cache custom ops are registered before torch.compile traces."""
    if HAS_PAGED_ATTN:
        _get_tpu_rpa_op()
        _get_tpu_rpa_update_op()
        _get_tpu_kv_update_op()


def _get_tpu_rpa_op():
    """Lazily register and return the torch.tpu.pallas.jax_op wrapper for JAX ragged_paged_attention."""
    global _TPU_RPA_OP
    if _TPU_RPA_OP is not None:
        return _TPU_RPA_OP
    import jax
    from jax.experimental.pallas.ops.tpu import ragged_paged_attention as rpa_mod

    @torch.tpu.pallas.jax_op("nanochat::ragged_paged_attention")
    def _tpu_rpa(
        q: jax.Array,
        kv_pages: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        num_seqs: jax.Array,
        *,
        sm_scale: float = 1.0,
        sliding_window: int | None = None,
        num_kv_pages_per_block: int = 4,
        num_queries_per_block: int = 16,
        vmem_limit_bytes: int = 64 * 1024 * 1024,
    ) -> jax.Array:
        return rpa_mod.ragged_paged_attention(
            q,
            kv_pages,
            kv_lens,
            page_indices,
            cu_q_lens,
            num_seqs,
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            num_kv_pages_per_block=num_kv_pages_per_block,
            num_queries_per_block=num_queries_per_block,
            vmem_limit_bytes=vmem_limit_bytes,
        )

    _TPU_RPA_OP = _tpu_rpa
    return _TPU_RPA_OP


def _get_tpu_rpa_update_op():
    """Lazily register buffer-donating fused KV-page update + Pallas ragged_paged_attention op."""
    global _TPU_RPA_UPDATE_OP
    if _TPU_RPA_UPDATE_OP is not None:
        return _TPU_RPA_UPDATE_OP
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas.ops.tpu import ragged_paged_attention as rpa_mod

    @torch.tpu.pallas.jax_op("nanochat::rpa_with_kv_update", donate_argnums=[1])
    def _tpu_rpa_with_kv_update(
        q: jax.Array,
        kv_pages: jax.Array,
        k_new: jax.Array,
        v_new: jax.Array,
        pos_idx: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        num_seqs: jax.Array,
        *,
        sm_scale: float = 1.0,
        sliding_window: int | None = None,
        num_kv_pages_per_block: int = 4,
        num_queries_per_block: int = 16,
        vmem_limit_bytes: int = 64 * 1024 * 1024,
    ) -> tuple[jax.Array, jax.Array]:
        B_dim, T_new = k_new.shape[0], k_new.shape[1]
        kv_flat = kv_pages.reshape(B_dim, -1, kv_pages.shape[2], kv_pages.shape[3])
        kv_pair = jnp.stack([k_new, v_new], axis=-2).reshape(
            B_dim, T_new, kv_pages.shape[2], kv_pages.shape[3]
        )
        kv_flat = jax.lax.dynamic_update_slice(kv_flat, kv_pair, (0, pos_idx[0], 0, 0))
        kv_pages_out = kv_flat.reshape(kv_pages.shape)
        out = rpa_mod.ragged_paged_attention(
            q,
            kv_pages_out,
            kv_lens,
            page_indices,
            cu_q_lens,
            num_seqs,
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            num_kv_pages_per_block=num_kv_pages_per_block,
            num_queries_per_block=num_queries_per_block,
            vmem_limit_bytes=vmem_limit_bytes,
        )
        return out, kv_pages_out

    _TPU_RPA_UPDATE_OP = _tpu_rpa_with_kv_update
    return _TPU_RPA_UPDATE_OP


def _get_tpu_kv_update_op():
    """Lazily register buffer-donating in-place KV cache slice update op for static SDPA."""
    global _TPU_KV_UPDATE_OP
    if _TPU_KV_UPDATE_OP is not None:
        return _TPU_KV_UPDATE_OP
    import jax

    @torch.tpu.pallas.jax_op("nanochat::kv_cache_update", donate_argnums=[0])
    def _tpu_kv_cache_update(
        cache: jax.Array,
        new_kv: jax.Array,
        pos_idx: jax.Array,
    ) -> jax.Array:
        return jax.lax.dynamic_update_slice(cache, new_kv, (0, pos_idx[0], 0, 0))

    _TPU_KV_UPDATE_OP = _tpu_kv_cache_update
    return _TPU_KV_UPDATE_OP


# =============================================================================
# Custom TPU Pallas causal attention (full-context L layers, head_dim=128)
# =============================================================================
_TPU_CAUSAL_ATTN_VALID_LAYOUTS = ("auto", "btd", "hybrid", "bhtd")
_TPU_CAUSAL_ATTN_CONCRETE_LAYOUTS = ("btd", "hybrid", "bhtd")
_TPU_CAUSAL_ATTN_OPS: dict[str, tuple] = {}
_TPU_CAUSAL_ATTN_3D_OPS: tuple | None = None
_TPU_ROPE_NORM_OPS: tuple | None = None


def _get_tpu_causal_attn_layout(n_heads: int | None = None) -> str:
    """Resolve HBM layout mode for custom TPU Pallas causal attention.

    - ``auto`` (default): selects ``btd`` when ``n_heads % 8 != 0`` (e.g. ``d12``
      ``H=6``, ``d24`` ``H=12``, where 3D ``(B, T, H*D)`` eliminates XLA's 2-hop
      attention-output retile and saves ``-18.2 / -41.1 ms`` on ``d24``) and
      ``bhtd`` when ``n_heads % 8 == 0`` (e.g. ``d32`` ``H=16``, where 4D
      ``(B, H, T, D)`` avoids strided-column DMA overhead on 32-layer models).
    - ``btd``: native 3D ``(B, T, H*D)`` inputs & outputs.
    - ``hybrid``: 4D ``(B, H, T, D)`` inputs + 3D ``(B, T, H*D)`` outputs.
    - ``bhtd``: legacy 4D ``(B, H, T, D)`` inputs & outputs (WS13 baseline).
    """
    raw = os.environ.get("NANOCHAT_TPU_CAUSAL_ATTN_LAYOUT", "auto").strip().lower()
    if not raw:
        raw = "auto"
    if raw not in _TPU_CAUSAL_ATTN_VALID_LAYOUTS:
        raise ValueError(
            f"Invalid NANOCHAT_TPU_CAUSAL_ATTN_LAYOUT={raw!r}; "
            f"expected one of {_TPU_CAUSAL_ATTN_VALID_LAYOUTS}"
        )
    if raw == "auto":
        if n_heads is None:
            return "auto"
        return "bhtd" if (n_heads % 8 == 0) else "btd"
    return raw


def warmup_tpu_causal_attn_ops(layout: str | None = None):
    """Register custom TPU Pallas causal attention jax_op wrappers outside torch.compile tracing."""
    if not HAS_TPU_CAUSAL_ATTN:
        return
    resolved = _get_tpu_causal_attn_layout() if layout is None else layout
    if resolved == "auto":
        _get_tpu_causal_attn_ops("btd")
        _get_tpu_causal_attn_ops("bhtd")
        _get_tpu_causal_attn_3d_ops()
        _get_tpu_rope_norm_ops()
    else:
        _get_tpu_causal_attn_ops(resolved)
        if resolved == "btd":
            _get_tpu_causal_attn_3d_ops()
            _get_tpu_rope_norm_ops()


def _get_tpu_causal_attn_ops(layout: str | None = None):
    resolved = _get_tpu_causal_attn_layout() if layout is None else layout
    if resolved == "auto":
        resolved = "btd"
    if resolved not in _TPU_CAUSAL_ATTN_CONCRETE_LAYOUTS:
        raise ValueError(
            f"Invalid layout={resolved!r}; expected one of {_TPU_CAUSAL_ATTN_CONCRETE_LAYOUTS}"
        )
    cached = _TPU_CAUSAL_ATTN_OPS.get(resolved)
    if cached is not None:
        return cached

    import jax
    import jax.numpy as jnp
    from nanochat.tpu_causal_attn import (
        attn_bwd,
        attn_bwd_btd,
        attn_bwd_hybrid,
        attn_fwd,
        attn_fwd_btd,
        attn_fwd_hybrid,
    )

    if resolved == "btd":
        @torch.tpu.pallas.jax_op("nanochat::causal_attn_fwd_btd")
        def _fwd_op(
            q: jax.Array, k: jax.Array, v: jax.Array, *, window_size: int = -1
        ) -> tuple[jax.Array, jax.Array]:
            B, T, H, D = q.shape
            out, lse = attn_fwd_btd(
                q.reshape(B, T, H * D),
                k.reshape(B, T, H * D),
                v.reshape(B, T, H * D),
                n_heads=H,
                window_size=None if window_size < 0 else window_size,
            )
            return out.reshape(B, T, H, D), lse

        @torch.tpu.pallas.jax_op("nanochat::causal_attn_bwd_btd")
        def _bwd_op(
            q: jax.Array,
            k: jax.Array,
            v: jax.Array,
            out: jax.Array,
            lse: jax.Array,
            do: jax.Array,
            *,
            window_size: int = -1,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            B, T, H, D = q.shape
            dq, dk, dv = attn_bwd_btd(
                q.reshape(B, T, H * D),
                k.reshape(B, T, H * D),
                v.reshape(B, T, H * D),
                out.reshape(B, T, H * D),
                lse,
                do.reshape(B, T, H * D),
                n_heads=H,
                window_size=None if window_size < 0 else window_size,
            )
            return (
                dq.reshape(B, T, H, D),
                dk.reshape(B, T, H, D),
                dv.reshape(B, T, H, D),
            )
    elif resolved == "hybrid":
        @torch.tpu.pallas.jax_op("nanochat::causal_attn_fwd_hybrid")
        def _fwd_op(
            q: jax.Array, k: jax.Array, v: jax.Array, *, window_size: int = -1
        ) -> tuple[jax.Array, jax.Array]:
            B, T, H, D = q.shape
            out, lse = attn_fwd_hybrid(
                jnp.transpose(q, (0, 2, 1, 3)),
                jnp.transpose(k, (0, 2, 1, 3)),
                jnp.transpose(v, (0, 2, 1, 3)),
                window_size=None if window_size < 0 else window_size,
            )
            return out.reshape(B, T, H, D), lse

        @torch.tpu.pallas.jax_op("nanochat::causal_attn_bwd_hybrid")
        def _bwd_op(
            q: jax.Array,
            k: jax.Array,
            v: jax.Array,
            out: jax.Array,
            lse: jax.Array,
            do: jax.Array,
            *,
            window_size: int = -1,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            B, T, H, D = q.shape
            dq, dk, dv = attn_bwd_hybrid(
                jnp.transpose(q, (0, 2, 1, 3)),
                jnp.transpose(k, (0, 2, 1, 3)),
                jnp.transpose(v, (0, 2, 1, 3)),
                out.reshape(B, T, H * D),
                lse,
                jnp.transpose(do, (0, 2, 1, 3)),
                window_size=None if window_size < 0 else window_size,
            )
            return (
                dq.reshape(B, T, H, D),
                dk.reshape(B, T, H, D),
                dv.reshape(B, T, H, D),
            )
    else:
        # Legacy WS13 baseline: (B, T, H, D) <-> (B, H, T, D) transposes inside jax_op.
        @torch.tpu.pallas.jax_op("nanochat::causal_attn_fwd")
        def _fwd_op(
            q: jax.Array, k: jax.Array, v: jax.Array, *, window_size: int = -1
        ) -> tuple[jax.Array, jax.Array]:
            out, lse = attn_fwd(
                jnp.transpose(q, (0, 2, 1, 3)),
                jnp.transpose(k, (0, 2, 1, 3)),
                jnp.transpose(v, (0, 2, 1, 3)),
                window_size=None if window_size < 0 else window_size,
            )
            return jnp.transpose(out, (0, 2, 1, 3)), lse

        @torch.tpu.pallas.jax_op("nanochat::causal_attn_bwd")
        def _bwd_op(
            q: jax.Array,
            k: jax.Array,
            v: jax.Array,
            out: jax.Array,
            lse: jax.Array,
            do: jax.Array,
            *,
            window_size: int = -1,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            dq, dk, dv = attn_bwd(
                jnp.transpose(q, (0, 2, 1, 3)),
                jnp.transpose(k, (0, 2, 1, 3)),
                jnp.transpose(v, (0, 2, 1, 3)),
                jnp.transpose(out, (0, 2, 1, 3)),
                lse,
                jnp.transpose(do, (0, 2, 1, 3)),
                window_size=None if window_size < 0 else window_size,
            )
            return (
                jnp.transpose(dq, (0, 2, 1, 3)),
                jnp.transpose(dk, (0, 2, 1, 3)),
                jnp.transpose(dv, (0, 2, 1, 3)),
            )

    _TPU_CAUSAL_ATTN_OPS[resolved] = (_fwd_op, _bwd_op)
    return _fwd_op, _bwd_op


def _use_tpu_causal_attn_window() -> bool:
    """Whether banded sliding-window S layers route to the custom TPU Pallas strip kernel."""
    val = _optional_bool_env("NANOCHAT_TPU_CAUSAL_ATTN_WINDOW", default=True)
    return True if val is None else val


def _use_tpu_3d_attn() -> bool:
    """Whether TPU btd attention keeps Q/K/V, RoPE, and QK-RMSNorm natively 3D (B, T, H*D)."""
    val = _optional_bool_env("NANOCHAT_TPU_3D_ATTN", default=True)
    return True if val is None else val


def _get_tpu_causal_attn_3d_ops():
    global _TPU_CAUSAL_ATTN_3D_OPS
    if _TPU_CAUSAL_ATTN_3D_OPS is not None:
        return _TPU_CAUSAL_ATTN_3D_OPS

    import jax
    from nanochat.tpu_causal_attn import attn_bwd_btd, attn_fwd_btd

    @torch.tpu.pallas.jax_op("nanochat::causal_attn_fwd_btd3d")
    def _fwd_3d_op(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        *,
        n_heads: int,
        window_size: int = -1,
    ) -> tuple[jax.Array, jax.Array]:
        return attn_fwd_btd(
            q,
            k,
            v,
            n_heads=n_heads,
            window_size=None if window_size < 0 else window_size,
        )

    @torch.tpu.pallas.jax_op("nanochat::causal_attn_bwd_btd3d")
    def _bwd_3d_op(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        out: jax.Array,
        lse: jax.Array,
        do: jax.Array,
        *,
        n_heads: int,
        window_size: int = -1,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return attn_bwd_btd(
            q,
            k,
            v,
            out,
            lse,
            do,
            n_heads=n_heads,
            window_size=None if window_size < 0 else window_size,
        )

    _TPU_CAUSAL_ATTN_3D_OPS = (_fwd_3d_op, _bwd_3d_op)
    return _TPU_CAUSAL_ATTN_3D_OPS


def _get_tpu_rope_norm_ops():
    global _TPU_ROPE_NORM_OPS
    if _TPU_ROPE_NORM_OPS is not None:
        return _TPU_ROPE_NORM_OPS

    import jax
    from nanochat.tpu_rope_norm import rope_rmsnorm_bwd, rope_rmsnorm_fwd

    @torch.tpu.pallas.jax_op("nanochat::rope_rmsnorm_fwd")
    def _rope_fwd_op(
        x: jax.Array,
        cos_full: jax.Array,
        sin_signed: jax.Array,
        *,
        n_heads: int,
        scale: float = 1.2,
    ) -> tuple[jax.Array, jax.Array]:
        return rope_rmsnorm_fwd(x, cos_full, sin_signed, n_heads=n_heads, scale=scale)

    @torch.tpu.pallas.jax_op("nanochat::rope_rmsnorm_bwd")
    def _rope_bwd_op(
        dy: jax.Array,
        y: jax.Array,
        rstd: jax.Array,
        cos_full: jax.Array,
        sin_signed: jax.Array,
        *,
        n_heads: int,
        scale: float = 1.2,
    ) -> jax.Array:
        return rope_rmsnorm_bwd(dy, y, rstd, cos_full, sin_signed, n_heads=n_heads, scale=scale)

    _TPU_ROPE_NORM_OPS = (_rope_fwd_op, _rope_bwd_op)
    return _TPU_ROPE_NORM_OPS


class _TpuCausalAttn3DFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, n_heads: int, window_size: int = -1):
        fwd_op, _ = _get_tpu_causal_attn_3d_ops()
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        eff_window = -1 if (window_size < 0 or window_size >= qc.size(1)) else int(window_size)
        out, lse = fwd_op(qc, kc, vc, n_heads=int(n_heads), window_size=eff_window)
        ctx.save_for_backward(qc, kc, vc, out, lse)
        ctx.n_heads = int(n_heads)
        ctx.window_size = eff_window
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse = ctx.saved_tensors
        _, bwd_op = _get_tpu_causal_attn_3d_ops()
        dq, dk, dv = bwd_op(
            q, k, v, out, lse, grad_out.contiguous(),
            n_heads=ctx.n_heads,
            window_size=ctx.window_size,
        )
        return dq, dk, dv, None, None


class _TpuRopeRmsNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos_3d, sin_3d, n_heads: int, scale: float = 1.2):
        fwd_op, _ = _get_tpu_rope_norm_ops()
        xc = x.contiguous()
        c = cos_3d.contiguous()
        s = sin_3d.contiguous()
        y, rstd = fwd_op(xc, c, s, n_heads=int(n_heads), scale=float(scale))
        # Save `y` (shared with attention saved tensors) + tiny `rstd` instead of `x`.
        ctx.save_for_backward(y, rstd, c, s)
        ctx.n_heads = int(n_heads)
        ctx.scale = float(scale)
        return y

    @staticmethod
    def backward(ctx, grad_y):
        y, rstd, c, s = ctx.saved_tensors
        _, bwd_op = _get_tpu_rope_norm_ops()
        dx = bwd_op(
            grad_y.contiguous(), y, rstd, c, s,
            n_heads=ctx.n_heads,
            scale=ctx.scale,
        )
        return dx, None, None, None, None


def can_use_tpu_3d_attn(x, n_head: int, n_kv_head: int, head_dim: int, window_size) -> bool:
    """Check whether CausalSelfAttention can run end-to-end 3D (B, T, H*D) on TPU."""
    if not _use_tpu_3d_attn() or not USE_TPU_CAUSAL_ATTN or not HAS_TPU_CAUSAL_ATTN:
        return False
    if x.device.type != "tpu" or x.dtype != torch.bfloat16 or x.ndim != 3:
        return False
    if n_head != n_kv_head or head_dim != 128:
        return False
    T = x.size(1)
    if T < 128 or T > 2048 or (T % 128) != 0:
        return False
    if _get_tpu_causal_attn_layout(n_heads=n_head) != "btd":
        return False
    window = window_size[0]
    if window < 0 or window >= T:
        return True
    return _use_tpu_causal_attn_window() and window > 0 and (window % 128) == 0


def tpu_rope_rmsnorm_scale(x, cos_3d, sin_3d, n_heads: int, scale: float = 1.2):
    """Fused 3D (B, T, H*128) RoPE + QK-RMSNorm + scalar scale on Cloud TPU."""
    return _TpuRopeRmsNormFn.apply(x, cos_3d, sin_3d, int(n_heads), float(scale))


def tpu_causal_attn_btd_3d(q, k, v, n_heads: int, window_size=(-1, -1)):
    """Native 3D (B, T, H*128) Pallas causal/sliding-window attention on Cloud TPU."""
    return _TpuCausalAttn3DFn.apply(q, k, v, int(n_heads), int(window_size[0]))


class _TpuCausalAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, window_size: int = -1):
        layout = _get_tpu_causal_attn_layout(n_heads=q.size(2))
        fwd_op, _ = _get_tpu_causal_attn_ops(layout)
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        eff_window = -1 if (window_size < 0 or window_size >= qc.size(1)) else int(window_size)
        out, lse = fwd_op(qc, kc, vc, window_size=eff_window)
        ctx.save_for_backward(qc, kc, vc, out, lse)
        ctx.layout = layout
        ctx.window_size = eff_window
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse = ctx.saved_tensors
        _, bwd_op = _get_tpu_causal_attn_ops(ctx.layout)
        dq, dk, dv = bwd_op(q, k, v, out, lse, grad_out.contiguous(), window_size=ctx.window_size)
        return dq, dk, dv, None


def _can_use_tpu_causal_attn(q, k, v, causal, window_size):
    """Check runtime compatibility with the custom TPU Pallas causal/sliding-window kernel."""
    if not USE_TPU_CAUSAL_ATTN or not HAS_TPU_CAUSAL_ATTN or not causal:
        return False
    if q.device.type != "tpu" or k.device.type != "tpu" or v.device.type != "tpu":
        return False
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    B, Tq, Hq, D = q.shape
    if k.shape != (B, Tq, Hq, D) or v.shape != (B, Tq, Hq, D):
        return False
    if D != 128 or Tq < 128 or Tq > 2048 or (Tq % 128) != 0:
        return False
    window = window_size[0]
    if window < 0 or window >= Tq:
        return True
    return _use_tpu_causal_attn_window() and window > 0 and (window % 128) == 0


# =============================================================================
# Splash Attention & SDPA helpers
# =============================================================================
def _can_use_splash_for_tensors(q, k, v):
    """Check runtime shape/dtype compatibility with torch.tpu.ops.splash_sdpa."""
    if not USE_SPLASH or _splash_sdpa is None:
        return False
    if q.device.type != "tpu" or q.dtype != torch.bfloat16:
        return False
    Tq, Hq, D = q.size(1), q.size(2), q.size(3)
    Tk, Hkv, Dk = k.size(1), k.size(2), k.size(3)
    if Tq != Tk or D != Dk:
        return False
    if Tq < 128 or (Tq % 128) != 0:
        return False
    if D < 32 or (D % 8) != 0:
        return False
    if Hq % Hkv != 0:
        return False
    return True


def _resolve_splash_opt(is_local: bool, s_val, global_val, default_val=None):
    if is_local and s_val is not None:
        return s_val
    if global_val is not None:
        return global_val
    return default_val


def _splash_attention(q, k, v, causal, window_size):
    """
    Run TorchTPU Pallas Splash Attention.
    q, k, v are (B, T, H, D) format.
    """
    Tq = q.size(1)
    window = window_size[0]
    q_bhtd = q.transpose(1, 2).contiguous()
    k_bhtd = k.transpose(1, 2).contiguous()
    v_bhtd = v.transpose(1, 2).contiguous()
    enable_gqa = q_bhtd.size(1) != k_bhtd.size(1)
    local_window = window if (causal and window >= 0 and window < Tq) else None
    is_local = local_window is not None
    kwargs = dict(
        is_causal=causal,
        local_window_size=local_window,
        enable_gqa=enable_gqa,
    )
    # Empirically on Cloud TPU v6e (XProf + 8-chip sweep verified):
    # - Full-causal L layers with T >= 1024 run fastest with block=1024 (block_kv_compute=512,
    #   use_fused_bwd_kernel=True), halving dQ HBM reduction slabs (2 vs. 4) vs. 512 blocks.
    # - Sliding-window S layers with T >= 1024 keep default 512 blocks in forward and q_dkv
    #   to preserve block-sparse skipping, while setting block_kv_dkv=1024 to halve fused
    #   backward dQ HBM reduction slabs (2 vs. 4, saving ~1.27 ms/step on d12 bs=8 ga=2 SSSL).
    t_aligned_1024 = Tq >= 1024 and (Tq % 1024) == 0
    default_l_block = 1024 if (not is_local and t_aligned_1024) else None
    default_kv_dkv = 1024 if t_aligned_1024 else None
    block_q = _resolve_splash_opt(is_local, SPLASH_S_BLOCK_Q, SPLASH_BLOCK_Q, default_l_block)
    block_kv = _resolve_splash_opt(is_local, SPLASH_S_BLOCK_KV, SPLASH_BLOCK_KV, default_l_block)
    block_kv_compute = _resolve_splash_opt(is_local, SPLASH_S_BLOCK_KV_COMPUTE, SPLASH_BLOCK_KV_COMPUTE)
    block_dkv = _resolve_splash_opt(is_local, SPLASH_S_BLOCK_DKV, SPLASH_BLOCK_DKV, default_l_block)
    block_q_dkv = _resolve_splash_opt(is_local, SPLASH_S_BLOCK_Q_DKV, SPLASH_BLOCK_Q_DKV)
    block_kv_dkv = _resolve_splash_opt(
        is_local,
        SPLASH_S_BLOCK_KV_DKV,
        SPLASH_BLOCK_KV_DKV,
        default_kv_dkv if block_dkv is None else None,
    )
    block_kv_dkv_compute = _resolve_splash_opt(is_local, SPLASH_S_BLOCK_KV_DKV_COMPUTE, SPLASH_BLOCK_KV_DKV_COMPUTE)
    block_q_dq = _resolve_splash_opt(is_local, SPLASH_S_BLOCK_Q_DQ, SPLASH_BLOCK_Q_DQ)
    block_kv_dq = _resolve_splash_opt(is_local, SPLASH_S_BLOCK_KV_DQ, SPLASH_BLOCK_KV_DQ)
    use_fused_bwd = _resolve_splash_opt(is_local, SPLASH_S_FUSED_BWD, SPLASH_FUSED_BWD)

    if block_q is not None:
        kwargs["block_q"] = block_q
    if block_kv is not None:
        kwargs["block_kv"] = block_kv
    if block_kv_compute is not None:
        kwargs["block_kv_compute"] = block_kv_compute
    if block_dkv is not None:
        kwargs["block_dkv"] = block_dkv
    if block_q_dkv is not None:
        kwargs["block_q_dkv"] = block_q_dkv
    if block_kv_dkv is not None:
        kwargs["block_kv_dkv"] = block_kv_dkv
    if block_kv_dkv_compute is not None:
        kwargs["block_kv_dkv_compute"] = block_kv_dkv_compute
    if block_q_dq is not None:
        kwargs["block_q_dq"] = block_q_dq
    if block_kv_dq is not None:
        kwargs["block_kv_dq"] = block_kv_dq
    if use_fused_bwd is not None:
        kwargs["use_fused_bwd_kernel"] = use_fused_bwd
    if SPLASH_VMAP_BWD is not None:
        kwargs["use_vmap_bwd"] = SPLASH_VMAP_BWD

    y_bhtd = _splash_sdpa(q_bhtd, k_bhtd, v_bhtd, **kwargs)
    return y_bhtd.transpose(1, 2)


def _sdpa_attention(q, k, v, window_size, enable_gqa):
    """
    SDPA attention with sliding window support.
    q, k, v are (B, H, T, D) format.
    """
    Tq = q.size(2)
    Tk = k.size(2)
    window = window_size[0]

    # Full context, same length
    if (window < 0 or window >= Tq) and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)

    # Single token generation
    if Tq == 1:
        if window >= 0 and window < Tk:
            # window is "left" tokens we need to include (window + 1) keys total
            start = max(0, Tk - (window + 1))
            k = k[:, :, start:, :]
            v = v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)

    # Need explicit mask for sliding window/chunk inference
    device = q.device
    # For chunk inference (Tq != Tk), is_causal is not aligned to cache position => build an explicit bool mask
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    mask = col_idx <= row_idx

    # sliding window (left)
    if window >= 0 and window < Tk:
        mask = mask & ((row_idx - col_idx) <= window)

    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)


def _tpu_static_kvcache_sdpa(q, k_cache, v_cache, k, v, cache_seqlens, causal, window_size):
    """
    Static-shape TPU KV-cache update and masked SDPA without host-device syncs
    or dynamic cache slicing.
    q: (B, T_new, H, D), k_cache/v_cache: (B, T_max, H_kv, D)
    """
    B, T_new, H, D = q.shape
    T_max = k_cache.size(1)
    device = q.device
    window = window_size[0]

    # In-place static-shape KV cache update using device index tensor (no .item() sync)
    if k is not None and v is not None:
        pos_idx = cache_seqlens[:1].to(torch.long) + torch.arange(T_new, device=device, dtype=torch.long)
        k_cache.index_copy_(1, pos_idx, k)
        v_cache.index_copy_(1, pos_idx, v)

    # Build static (B, 1, T_new, T_max) mask over the full static cache
    col_idx = torch.arange(T_max, device=device, dtype=cache_seqlens.dtype).view(1, 1, 1, T_max)
    if causal:
        row_pos = cache_seqlens.view(B, 1, 1, 1) + torch.arange(T_new, device=device, dtype=cache_seqlens.dtype).view(1, 1, T_new, 1)
        mask = col_idx <= row_pos
        if window >= 0 and window < T_max:
            mask = mask & ((row_pos - col_idx) <= window)
    else:
        end_pos = cache_seqlens.view(B, 1, 1, 1) + (T_new if (k is not None and v is not None) else 0)
        mask = col_idx < end_pos

    q_sdpa = q.transpose(1, 2)
    k_sdpa = k_cache.transpose(1, 2)
    v_sdpa = v_cache.transpose(1, 2)
    enable_gqa = q_sdpa.size(1) != k_sdpa.size(1)
    y_sdpa = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, attn_mask=mask, enable_gqa=enable_gqa)
    return y_sdpa.transpose(1, 2)


def _tpu_paged_kvcache_attention(
    q, kv_pages, page_indices, page_size, k, v, cache_seqlens, window_size
):
    """
    Static-shape TPU KV-cache update and Pallas ragged_paged_attention decode/prefill.
    q: (B, T_new, H, D)
    kv_pages: (B * pages_per_seq, page_size, 2 * H_kv_pad, D)
    page_indices: (B, pages_per_seq) int32
    """
    B, T_new, H, D = q.shape
    pages_per_seq = page_indices.size(1)
    T_max = pages_per_seq * page_size
    H_kv_pad = kv_pages.size(2) // 2
    H_kv = k.size(2) if k is not None else min(H, H_kv_pad)
    g = H // H_kv
    H_pad = H_kv_pad * g
    device = q.device
    window = window_size[0]

    # Update paged KV buffer in-place using static device indices (no .item() sync)
    if k is not None and v is not None:
        if H_kv_pad != H_kv:
            k_p = F.pad(k, (0, 0, 0, H_kv_pad - H_kv))
            v_p = F.pad(v, (0, 0, 0, H_kv_pad - H_kv))
        else:
            k_p, v_p = k, v
        kv_flat = kv_pages.view(B, T_max, 2 * H_kv_pad, D)
        pos_idx = cache_seqlens[:1].to(torch.long) + torch.arange(T_new, device=device, dtype=torch.long)
        kv_pair = torch.stack([k_p, v_p], dim=-2).reshape(B, T_new, 2 * H_kv_pad, D)
        kv_flat.index_copy_(1, pos_idx, kv_pair)
        kv_lens = cache_seqlens + T_new
    else:
        kv_lens = cache_seqlens

    q_p = F.pad(q, (0, 0, 0, H_pad - H)) if H_pad != H else q
    cu_q_lens = torch.arange(0, (B + 1) * T_new, T_new, dtype=torch.int32, device=device)
    num_seqs = torch.tensor([B], dtype=torch.int32, device=device)

    # JAX ragged_paged_attention masks (q_pos - k_pos >= sliding_window), keeping
    # strictly `sliding_window` tokens, whereas FA3/SDPA keep (window + 1) tokens.
    sw = (window + 1) if (0 <= window < T_max) else None
    nkvb = _tpu_rpa_num_kv_pages_per_block(pages_per_seq, page_size, window, T_max)
    tpu_rpa = _get_tpu_rpa_op()
    out = tpu_rpa(
        q_p.reshape(B * T_new, H_pad, D),
        kv_pages,
        kv_lens,
        page_indices,
        cu_q_lens,
        num_seqs,
        sm_scale=1.0 / math.sqrt(D),
        sliding_window=sw,
        num_kv_pages_per_block=nkvb,
        num_queries_per_block=min(B * T_new, 16),
        vmem_limit_bytes=64 * 1024 * 1024,
    ).view(B, T_new, H_pad, D)
    return out[:, :, :H, :] if H_pad != H else out


def tpu_paged_kvcache_step(
    q, kv_pages, page_indices, page_size, k, v, cache_seqlens, window_size
):
    """
    Buffer-donating static-shape TPU KV-cache update + Pallas ragged_paged_attention.
    Returns `(y, new_kv_pages)` with linear buffer ownership (zero full-cache copies
    inside `torch.compile(..., backend="tpu", dynamic=False)`).
    """
    B, T_new, H, D = q.shape
    pages_per_seq = page_indices.size(1)
    T_max = pages_per_seq * page_size
    H_kv_pad = kv_pages.size(2) // 2
    H_kv = k.size(2) if k is not None else min(H, H_kv_pad)
    g = H // H_kv
    H_pad = H_kv_pad * g
    device = q.device
    window = window_size[0]

    q_p = F.pad(q, (0, 0, 0, H_pad - H)) if H_pad != H else q
    cu_q_lens = torch.arange(0, (B + 1) * T_new, T_new, dtype=torch.int32, device=device)
    num_seqs = torch.tensor([B], dtype=torch.int32, device=device)
    sw = (window + 1) if (0 <= window < T_max) else None
    nkvb = _tpu_rpa_num_kv_pages_per_block(pages_per_seq, page_size, window, T_max)

    if k is not None and v is not None:
        if H_kv_pad != H_kv:
            k_p = F.pad(k, (0, 0, 0, H_kv_pad - H_kv))
            v_p = F.pad(v, (0, 0, 0, H_kv_pad - H_kv))
        else:
            k_p, v_p = k, v
        rpa_update = _get_tpu_rpa_update_op()
        out, new_kv_pages = rpa_update(
            q_p.reshape(B * T_new, H_pad, D),
            kv_pages,
            k_p,
            v_p,
            cache_seqlens[:1],
            cache_seqlens + T_new,
            page_indices,
            cu_q_lens,
            num_seqs,
            sm_scale=1.0 / math.sqrt(D),
            sliding_window=sw,
            num_kv_pages_per_block=nkvb,
            num_queries_per_block=min(B * T_new, 16),
            vmem_limit_bytes=64 * 1024 * 1024,
        )
    else:
        tpu_rpa = _get_tpu_rpa_op()
        out = tpu_rpa(
            q_p.reshape(B * T_new, H_pad, D),
            kv_pages,
            cache_seqlens,
            page_indices,
            cu_q_lens,
            num_seqs,
            sm_scale=1.0 / math.sqrt(D),
            sliding_window=sw,
            num_kv_pages_per_block=nkvb,
            num_queries_per_block=min(B * T_new, 16),
            vmem_limit_bytes=64 * 1024 * 1024,
        )
        new_kv_pages = kv_pages

    out = out.view(B, T_new, H_pad, D)
    return (out[:, :, :H, :] if H_pad != H else out), new_kv_pages


def tpu_static_kvcache_step(q, k_cache, v_cache, k, v, cache_seqlens, causal, window_size):
    """
    Buffer-donating static-shape TPU KV-cache update + masked SDPA.
    Returns `(y, new_k_cache, new_v_cache)` with linear buffer ownership.
    """
    B, T_new, H, D = q.shape
    T_max = k_cache.size(1)
    device = q.device
    window = window_size[0]

    if k is not None and v is not None:
        if HAS_PAGED_ATTN:
            kv_update = _get_tpu_kv_update_op()
            new_k_cache = kv_update(k_cache, k, cache_seqlens[:1])
            new_v_cache = kv_update(v_cache, v, cache_seqlens[:1])
        else:
            pos_idx = cache_seqlens[:1].to(torch.long) + torch.arange(T_new, device=device, dtype=torch.long)
            k_cache.index_copy_(1, pos_idx, k)
            v_cache.index_copy_(1, pos_idx, v)
            new_k_cache, new_v_cache = k_cache, v_cache
    else:
        new_k_cache, new_v_cache = k_cache, v_cache

    col_idx = torch.arange(T_max, device=device, dtype=cache_seqlens.dtype).view(1, 1, 1, T_max)
    if causal:
        row_pos = cache_seqlens.view(B, 1, 1, 1) + torch.arange(T_new, device=device, dtype=cache_seqlens.dtype).view(1, 1, T_new, 1)
        mask = col_idx <= row_pos
        if window >= 0 and window < T_max:
            mask = mask & ((row_pos - col_idx) <= window)
    else:
        end_pos = cache_seqlens.view(B, 1, 1, 1) + (T_new if (k is not None and v is not None) else 0)
        mask = col_idx < end_pos

    q_sdpa = q.transpose(1, 2)
    k_sdpa = new_k_cache.transpose(1, 2)
    v_sdpa = new_v_cache.transpose(1, 2)
    enable_gqa = q_sdpa.size(1) != k_sdpa.size(1)
    y_sdpa = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, attn_mask=mask, enable_gqa=enable_gqa)
    return y_sdpa.transpose(1, 2), new_k_cache, new_v_cache


# =============================================================================
# Public API: Same interface as FA3
# =============================================================================
def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    """
    Flash Attention for training (no KV cache).

    Args:
        q, k, v: Tensors of shape (B, T, H, D)
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.

    Returns:
        Output tensor of shape (B, T, H, D)
    """
    if USE_FA3:
        return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)

    if _can_use_tpu_causal_attn(q, k, v, causal, window_size):
        return _TpuCausalAttnFn.apply(q, k, v, int(window_size[0]))

    if _can_use_splash_for_tensors(q, k, v):
        return _splash_attention(q, k, v, causal=causal, window_size=window_size)

    # SDPA fallback: transpose (B, T, H, D) -> (B, H, T, D)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    y = _sdpa_attention(q, k, v, window_size, enable_gqa)
    return y.transpose(1, 2)  # back to (B, T, H, D)


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None,
                            causal=False, window_size=(-1, -1), *,
                            kv_pages=None, page_indices=None, page_size=DEFAULT_PAGE_SIZE):
    """
    Flash Attention with KV cache for inference.

    FA3 updates k_cache/v_cache in-place. Our TPU and SDPA fallbacks do the same.

    Args:
        q: Queries, shape (B, T_new, H, D)
        k_cache, v_cache: Pre-allocated cache tensors, shape (B, T_max, H_kv, D)
        k, v: New keys/values to insert, shape (B, T_new, H_kv, D)
        cache_seqlens: Current position in cache, shape (B,) int32
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.
        kv_pages, page_indices, page_size: Optional TPU paged KV-cache tensors.

    Returns:
        Output tensor of shape (B, T_new, H, D)
    """
    if USE_FA3:
        return _fa3.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens,
            causal=causal, window_size=window_size
        )

    if q.device.type == "tpu":
        if kv_pages is not None and page_indices is not None and HAS_PAGED_ATTN and causal:
            return _tpu_paged_kvcache_attention(
                q, kv_pages, page_indices, page_size, k, v, cache_seqlens, window_size
            )
        return _tpu_static_kvcache_sdpa(
            q, k_cache, v_cache, k, v, cache_seqlens, causal, window_size
        )

    # SDPA fallback (CPU / non-FA3 CUDA / MPS): manually manage KV cache
    B, T_new, H, D = q.shape
    pos = cache_seqlens[0].item()  # assume uniform position across batch

    # Insert new k, v into cache (in-place, matching FA3 behavior)
    if k is not None and v is not None:
        k_cache[:, pos:pos+T_new, :, :] = k
        v_cache[:, pos:pos+T_new, :, :] = v

    # Get full cache up to current position + new tokens
    end_pos = pos + T_new
    k_full = k_cache[:, :end_pos, :, :]
    v_full = v_cache[:, :end_pos, :, :]

    # Transpose to SDPA layout: (B, T, H, D) -> (B, H, T, D)
    q_sdpa = q.transpose(1, 2)
    k_sdpa = k_full.transpose(1, 2)
    v_sdpa = v_full.transpose(1, 2)

    enable_gqa = q_sdpa.size(1) != k_sdpa.size(1)
    y_sdpa = _sdpa_attention(q_sdpa, k_sdpa, v_sdpa, window_size, enable_gqa)

    return y_sdpa.transpose(1, 2)  # back to (B, T, H, D)


# =============================================================================
# Export: flash_attn module interface (drop-in replacement for FA3)
# =============================================================================
from types import SimpleNamespace
flash_attn = SimpleNamespace(
    flash_attn_func=flash_attn_func,
    flash_attn_with_kvcache=flash_attn_with_kvcache,
)
