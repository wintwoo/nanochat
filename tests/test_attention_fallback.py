"""
Test Flash Attention unified interface - verify FA3 and SDPA produce identical results.

Run: python -m pytest tests/test_attention_fallback.py -v -s

Note on test structure:
    Tests are split into two classes due to dtype/device constraints:

    1. TestFA3VsSDPA: Comparison tests that run both FA3 and SDPA on the same inputs
       and verify they produce identical results. These require a compatible GPU (FA3 only
       works on sm80 and sm90) and use bfloat16 (FA3 doesn't support float32).

    2. TestSDPAOnly: Tests that only exercise the SDPA fallback path. These can run
       on any device (CUDA, CPU, MPS) with the appropriate dtype for that device.
"""
import torch
import pytest
import nanochat.flash_attention as fa_module
from nanochat.common import _is_tpu_available
from nanochat.flash_attention import (
    flash_attn,
    HAS_FA3,
    HAS_SPLASH,
    HAS_PAGED_ATTN,
    HAS_TPU_CAUSAL_ATTN,
    warmup_tpu_causal_attn_ops,
)
from nanochat.engine import KVCache


def set_impl(impl):
    """Set the implementation override ('fa3', 'pallas', 'splash', 'sdpa', or None for auto) and re-resolve flags."""
    fa_module._override_impl = impl
    fa_module.USE_FA3 = fa_module._resolve_use_fa3()
    fa_module.USE_TPU_CAUSAL_ATTN = fa_module._resolve_use_tpu_causal_attn()
    fa_module.USE_SPLASH = fa_module._resolve_use_splash()


def run_both_impls(fn):
    """Run a function with both FA3 and SDPA, return both outputs."""
    set_impl('fa3')
    out_fa3 = fn()
    set_impl('sdpa')
    out_sdpa = fn()
    set_impl(None)  # reset
    return out_fa3, out_sdpa


def assert_close(t1, t2, name, atol=1e-2, rtol=1e-2):
    """Assert two tensors are close, with helpful error message."""
    max_diff = (t1 - t2).abs().max().item()
    mean_diff = (t1 - t2).abs().mean().item()
    assert torch.allclose(t1, t2, atol=atol, rtol=rtol), \
        f"{name}: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}"
    return max_diff, mean_diff


# =============================================================================
# FA3 vs SDPA comparison tests
# =============================================================================
@pytest.mark.skipif(not HAS_FA3, reason="FA3 required to compare implementations")
class TestFA3VsSDPA:
    """Compare FA3 and SDPA produce identical results."""

    DEVICE = "cuda"
    DTYPE = torch.bfloat16

    def test_basic_causal(self):
        """Basic causal attention."""
        B, T, H, D = 2, 64, 4, 32
        q = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)

        def run():
            return flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(T, 0))

        y_fa3, y_sdpa = run_both_impls(run)
        max_diff, mean_diff = assert_close(y_fa3, y_sdpa, "basic_causal")
        print(f"basic_causal: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_full_context(self):
        """Full context (window_size=-1)."""
        B, T, H, D = 2, 128, 4, 32
        q = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)

        def run():
            return flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(-1, -1))

        y_fa3, y_sdpa = run_both_impls(run)
        max_diff, mean_diff = assert_close(y_fa3, y_sdpa, "full_context")
        print(f"full_context: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_sliding_window(self):
        """Sliding window attention."""
        B, T, H, D = 2, 128, 4, 32
        window = 32
        q = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)

        def run():
            return flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(window, 0))

        y_fa3, y_sdpa = run_both_impls(run)
        max_diff, mean_diff = assert_close(y_fa3, y_sdpa, "sliding_window")
        print(f"sliding_window: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_gqa(self):
        """Group Query Attention (fewer KV heads than Q heads)."""
        B, T, D = 2, 64, 32
        n_heads = 8
        n_kv_heads = 2

        q = torch.randn(B, T, n_heads, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T, n_kv_heads, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T, n_kv_heads, D, device=self.DEVICE, dtype=self.DTYPE)

        def run():
            return flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(T, 0))

        y_fa3, y_sdpa = run_both_impls(run)
        max_diff, mean_diff = assert_close(y_fa3, y_sdpa, "gqa")
        print(f"gqa: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_larger_model(self):
        """Larger dimensions closer to real model."""
        B, T, H, D = 4, 256, 12, 64
        q = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)

        def run():
            return flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(-1, -1))

        y_fa3, y_sdpa = run_both_impls(run)
        max_diff, mean_diff = assert_close(y_fa3, y_sdpa, "larger_model")
        print(f"larger_model: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_kvcache_prefill(self):
        """Test prefill (inserting multiple tokens into empty cache)."""
        B, T_max, H, D = 2, 64, 4, 32
        T_prefill = 16

        q = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)

        def run():
            k_cache = torch.zeros(B, T_max, H, D, device=self.DEVICE, dtype=self.DTYPE)
            v_cache = torch.zeros(B, T_max, H, D, device=self.DEVICE, dtype=self.DTYPE)
            cache_seqlens = torch.zeros(B, dtype=torch.int32, device=self.DEVICE)
            return flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache, k=k, v=v,
                cache_seqlens=cache_seqlens,
                causal=True, window_size=(T_max, 0)
            )

        y_fa3, y_sdpa = run_both_impls(run)
        max_diff, mean_diff = assert_close(y_fa3, y_sdpa, "prefill")
        print(f"prefill: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_kvcache_single_token(self):
        """Test single token generation (cache already has content)."""
        B, T_max, H, D = 2, 64, 4, 32
        T_prefill = 16

        k_init = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v_init = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        q_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)

        def run():
            k_cache = torch.zeros(B, T_max, H, D, device=self.DEVICE, dtype=self.DTYPE)
            v_cache = torch.zeros(B, T_max, H, D, device=self.DEVICE, dtype=self.DTYPE)
            k_cache[:, :T_prefill, :, :] = k_init
            v_cache[:, :T_prefill, :, :] = v_init
            cache_seqlens = torch.full((B,), T_prefill, dtype=torch.int32, device=self.DEVICE)
            return flash_attn.flash_attn_with_kvcache(
                q_single, k_cache, v_cache, k=k_single, v=v_single,
                cache_seqlens=cache_seqlens,
                causal=True, window_size=(T_max, 0)
            )

        y_fa3, y_sdpa = run_both_impls(run)
        max_diff, mean_diff = assert_close(y_fa3, y_sdpa, "single_token")
        print(f"single_token: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_kvcache_single_token_sliding_window(self):
        """Test single token decode with sliding window smaller than cache size.

        This catches the bug where SDPA ignores window_size during Tq=1 decode.
        When window < Tk, FA3 only attends to the last (window+1) tokens,
        but SDPA was attending to all cached tokens.
        """
        B, T_max, H, D = 2, 64, 4, 32
        T_prefill = 32  # Enough tokens to exceed window
        window = 8      # Window SMALLER than cache size

        k_init = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v_init = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        q_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)

        def run():
            k_cache = torch.zeros(B, T_max, H, D, device=self.DEVICE, dtype=self.DTYPE)
            v_cache = torch.zeros(B, T_max, H, D, device=self.DEVICE, dtype=self.DTYPE)
            k_cache[:, :T_prefill, :, :] = k_init
            v_cache[:, :T_prefill, :, :] = v_init
            cache_seqlens = torch.full((B,), T_prefill, dtype=torch.int32, device=self.DEVICE)
            return flash_attn.flash_attn_with_kvcache(
                q_single, k_cache, v_cache, k=k_single, v=v_single,
                cache_seqlens=cache_seqlens,
                causal=True, window_size=(window, 0)  # window=8 < Tk=33
            )

        y_fa3, y_sdpa = run_both_impls(run)
        max_diff, mean_diff = assert_close(y_fa3, y_sdpa, "single_token_sliding_window")
        print(f"single_token_sliding_window: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    def test_backward_gradients_match(self):
        """Verify gradients are similar between FA3 and SDPA."""
        B, T, H, D = 2, 32, 4, 16

        q_data = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k_data = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v_data = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)

        def run():
            q = q_data.clone().requires_grad_(True)
            k = k_data.clone().requires_grad_(True)
            v = v_data.clone().requires_grad_(True)
            y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(T, 0))
            loss = y.sum()
            loss.backward()
            return y.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

        set_impl('fa3')
        y_fa3, q_grad_fa3, k_grad_fa3, v_grad_fa3 = run()
        set_impl('sdpa')
        y_sdpa, q_grad_sdpa, k_grad_sdpa, v_grad_sdpa = run()
        set_impl(None)

        max_diff, mean_diff = assert_close(y_fa3, y_sdpa, "backward_output")
        print(f"backward_output: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

        max_diff, mean_diff = assert_close(q_grad_fa3, q_grad_sdpa, "q_grad", atol=0.05, rtol=0.05)
        print(f"q_grad: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

        max_diff, mean_diff = assert_close(k_grad_fa3, k_grad_sdpa, "k_grad", atol=0.05, rtol=0.05)
        print(f"k_grad: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

        max_diff, mean_diff = assert_close(v_grad_fa3, v_grad_sdpa, "v_grad", atol=0.05, rtol=0.05)
        print(f"v_grad: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")


# =============================================================================
# SDPA-only tests (run on any device)
# =============================================================================
class TestSDPAOnly:
    """Test SDPA fallback works correctly. Runs on any device."""

    DEVICE = "cuda" if torch.cuda.is_available() else ("tpu" if _is_tpu_available() else "cpu")
    DTYPE = torch.bfloat16 if (torch.cuda.is_available() or _is_tpu_available()) else torch.float32

    def test_basic_forward(self):
        """Test SDPA forward pass produces valid output."""
        set_impl('sdpa')
        B, T, H, D = 2, 64, 4, 32
        q = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE)

        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(T, 0))

        assert y.shape == (B, T, H, D)
        assert not torch.isnan(y).any(), "Output contains NaN"
        set_impl(None)

    def test_backward(self):
        """Test gradients flow through SDPA."""
        set_impl('sdpa')
        B, T, H, D = 2, 32, 4, 16
        q = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE, requires_grad=True)
        k = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE, requires_grad=True)
        v = torch.randn(B, T, H, D, device=self.DEVICE, dtype=self.DTYPE, requires_grad=True)

        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(T, 0))
        loss = y.sum()
        loss.backward()

        assert q.grad is not None, "No gradient for q"
        assert k.grad is not None, "No gradient for k"
        assert v.grad is not None, "No gradient for v"
        assert not torch.isnan(q.grad).any(), "NaN in q gradient"
        set_impl(None)

    def test_kvcache(self):
        """Test SDPA with KV cache."""
        set_impl('sdpa')
        B, T_max, H, D = 2, 64, 4, 32
        n_layers = 1

        cache = KVCache(
            batch_size=B, num_heads=H, seq_len=T_max, head_dim=D,
            num_layers=n_layers, device=self.DEVICE, dtype=self.DTYPE
        )
        k_cache, v_cache = cache.get_layer_cache(0)

        # Prefill
        T_prefill = 16
        q = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v = torch.randn(B, T_prefill, H, D, device=self.DEVICE, dtype=self.DTYPE)

        y = flash_attn.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k, v=v,
            cache_seqlens=cache.cache_seqlens,
            causal=True, window_size=(T_max, 0)
        )
        cache.advance(T_prefill)

        assert y.shape == (B, T_prefill, H, D)
        assert cache.get_pos() == T_prefill

        # Generate single token
        q_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)
        k_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)
        v_single = torch.randn(B, 1, H, D, device=self.DEVICE, dtype=self.DTYPE)

        y_single = flash_attn.flash_attn_with_kvcache(
            q_single, k_cache, v_cache, k=k_single, v=v_single,
            cache_seqlens=cache.cache_seqlens,
            causal=True, window_size=(T_max, 0)
        )
        cache.advance(1)

        assert y_single.shape == (B, 1, H, D)
        assert cache.get_pos() == T_prefill + 1
        set_impl(None)


# =============================================================================
# TPU Splash Attention vs SDPA & Paged vs Static KV-cache tests
# =============================================================================
@pytest.mark.skipif(not HAS_SPLASH, reason="TPU Splash Attention required")
class TestSplashVsSDPA:
    """Compare TPU Pallas Splash Attention and PyTorch SDPA in bfloat16."""

    DEVICE = "tpu"
    DTYPE = torch.bfloat16

    def _run_both(self, fn):
        set_impl('splash')
        out_splash = fn()
        set_impl('sdpa')
        out_sdpa = fn()
        set_impl(None)
        return out_splash, out_sdpa

    def test_basic_causal(self):
        B, T, H, D = 2, 256, 6, 128
        torch.manual_seed(0)
        q = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        k = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        v = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        y_splash, y_sdpa = self._run_both(lambda: flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(T, 0)))
        assert_close(y_splash.float(), y_sdpa.float(), "splash_basic_causal", atol=2e-2, rtol=2e-2)

    def test_full_context(self):
        B, T, H, D = 2, 512, 6, 128
        torch.manual_seed(1)
        q = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        k = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        v = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        y_splash, y_sdpa = self._run_both(lambda: flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(-1, -1)))
        assert_close(y_splash.float(), y_sdpa.float(), "splash_full_context", atol=2e-2, rtol=2e-2)

    def test_sliding_window(self):
        B, T, H, D = 2, 512, 6, 128
        window = 128
        torch.manual_seed(2)
        q = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        k = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        v = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        y_splash, y_sdpa = self._run_both(lambda: flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(window, 0)))
        assert_close(y_splash.float(), y_sdpa.float(), "splash_sliding_window", atol=2e-2, rtol=2e-2)

    def test_gqa(self):
        B, T, H, H_kv, D = 2, 256, 8, 2, 128
        torch.manual_seed(3)
        q = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        k = torch.randn(B, T, H_kv, D, dtype=self.DTYPE).to(self.DEVICE)
        v = torch.randn(B, T, H_kv, D, dtype=self.DTYPE).to(self.DEVICE)
        y_splash, y_sdpa = self._run_both(lambda: flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(T, 0)))
        assert_close(y_splash.float(), y_sdpa.float(), "splash_gqa", atol=2e-2, rtol=2e-2)

    @pytest.mark.parametrize("window", [-1, 128])
    def test_compiled_backward_gradients_match(self, window):
        B, T, H, D = 2, 256, 6, 128
        torch.manual_seed(4)
        q_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        k_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        v_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        g_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        wsize = (window, 0) if window >= 0 else (-1, -1)

        def run_compiled(impl):
            set_impl(impl)
            fn = torch.compile(
                lambda q_, k_, v_: flash_attn.flash_attn_func(q_, k_, v_, causal=True, window_size=wsize),
                backend="tpu",
                dynamic=False,
            )
            q = q_data.clone().detach().requires_grad_(True)
            k = k_data.clone().detach().requires_grad_(True)
            v = v_data.clone().detach().requires_grad_(True)
            y = fn(q, k, v)
            y.backward(g_data)
            torch.accelerator.synchronize()
            return y.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

        y_sp, dq_sp, dk_sp, dv_sp = run_compiled('splash')
        y_sd, dq_sd, dk_sd, dv_sd = run_compiled('sdpa')
        set_impl(None)

        assert_close(y_sp.float(), y_sd.float(), f"splash_bwd_y_w{window}", atol=2e-2, rtol=2e-2)
        assert_close(dq_sp.float(), dq_sd.float(), f"splash_bwd_dq_w{window}", atol=5e-2, rtol=5e-2)
        assert_close(dk_sp.float(), dk_sd.float(), f"splash_bwd_dk_w{window}", atol=5e-2, rtol=5e-2)
        assert_close(dv_sp.float(), dv_sd.float(), f"splash_bwd_dv_w{window}", atol=5e-2, rtol=5e-2)

    @pytest.mark.parametrize("window", [512, 1024])
    def test_compiled_backward_hybrid_s_layer_2048(self, window):
        """Verify S-layer sliding window (T=2048 -> fwd=512, q_dkv=512, kv_dkv=1024) matches SDPA."""
        B, T, H, D = 1, 2048, 6, 128
        torch.manual_seed(5)
        q_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        k_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        v_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        g_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        wsize = (window, 0)

        def run_compiled(impl):
            set_impl(impl)
            fn = torch.compile(
                lambda q_, k_, v_: flash_attn.flash_attn_func(q_, k_, v_, causal=True, window_size=wsize),
                backend="tpu",
                dynamic=False,
            )
            q = q_data.clone().detach().requires_grad_(True)
            k = k_data.clone().detach().requires_grad_(True)
            v = v_data.clone().detach().requires_grad_(True)
            y = fn(q, k, v)
            y.backward(g_data)
            torch.accelerator.synchronize()
            return y.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

        y_sp, dq_sp, dk_sp, dv_sp = run_compiled('splash')
        y_sd, dq_sd, dk_sd, dv_sd = run_compiled('sdpa')
        set_impl(None)

        assert_close(y_sp.float(), y_sd.float(), f"splash_bwd_y_w{window}", atol=2e-2, rtol=2e-2)
        assert_close(dq_sp.float(), dq_sd.float(), f"splash_bwd_dq_w{window}", atol=5e-2, rtol=5e-2)
        assert_close(dk_sp.float(), dk_sd.float(), f"splash_bwd_dk_w{window}", atol=5e-2, rtol=5e-2)
        assert_close(dv_sp.float(), dv_sd.float(), f"splash_bwd_dv_w{window}", atol=5e-2, rtol=5e-2)

    def test_small_shape_falls_back_cleanly(self):
        set_impl('splash')
        B, T, H, D = 2, 32, 4, 16
        q = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        k = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        v = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(T, 0))
        assert y.shape == (B, T, H, D)
        assert not torch.isnan(y).any()
        set_impl(None)


@pytest.mark.skipif(not HAS_PAGED_ATTN, reason="TPU Pallas Paged Attention required")
class TestTPUPagedVsStaticKVCache:
    """Verify Pallas ragged_paged_attention KV-cache matches static masked SDPA on TPU."""

    DEVICE = "tpu"
    DTYPE = torch.bfloat16

    @pytest.mark.parametrize("H,H_kv,window", [(6, 6, -1), (6, 6, 128), (8, 2, 128)])
    def test_paged_matches_static_prefill_and_decode(self, H, H_kv, window):
        B, T_max, D = 2, 512, 128
        T_prefill = 160
        wsize = (window, 0) if window >= 0 else (T_max, 0)
        torch.manual_seed(10)

        q_pre = torch.randn(B, T_prefill, H, D, dtype=self.DTYPE).to(self.DEVICE)
        k_pre = torch.randn(B, T_prefill, H_kv, D, dtype=self.DTYPE).to(self.DEVICE)
        v_pre = torch.randn(B, T_prefill, H_kv, D, dtype=self.DTYPE).to(self.DEVICE)
        dec_steps = [
            (
                torch.randn(B, 1, H, D, dtype=self.DTYPE).to(self.DEVICE),
                torch.randn(B, 1, H_kv, D, dtype=self.DTYPE).to(self.DEVICE),
                torch.randn(B, 1, H_kv, D, dtype=self.DTYPE).to(self.DEVICE),
            )
            for _ in range(4)
        ]

        def run_mode(use_paged):
            cache = KVCache(
                batch_size=B, num_heads=H_kv, seq_len=T_max, head_dim=D,
                num_layers=1, device=self.DEVICE, dtype=self.DTYPE,
                use_paged_attention=use_paged,
            )
            assert cache.use_paged == use_paged
            kc, vc = cache.get_layer_cache(0)
            kvp, pi, ps = cache.get_layer_paged_cache(0)
            outs = []
            y0 = flash_attn.flash_attn_with_kvcache(
                q_pre, kc, vc, k=k_pre, v=v_pre,
                cache_seqlens=cache.cache_seqlens, causal=True, window_size=wsize,
                kv_pages=kvp, page_indices=pi, page_size=ps,
            )
            cache.advance(T_prefill)
            outs.append(y0)
            for q_s, k_s, v_s in dec_steps:
                ys = flash_attn.flash_attn_with_kvcache(
                    q_s, kc, vc, k=k_s, v=v_s,
                    cache_seqlens=cache.cache_seqlens, causal=True, window_size=wsize,
                    kv_pages=kvp, page_indices=pi, page_size=ps,
                )
                cache.advance(1)
                outs.append(ys)
            assert cache.get_pos() == T_prefill + len(dec_steps)
            torch.accelerator.synchronize()
            return outs

        outs_paged = run_mode(True)
        outs_static = run_mode(False)
        for idx, (yp, ys) in enumerate(zip(outs_paged, outs_static)):
            assert_close(yp.float(), ys.float(), f"paged_vs_static_step{idx}_H{H}_Hkv{H_kv}_w{window}", atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not HAS_TPU_CAUSAL_ATTN, reason="TPU Pallas causal attention required")
class TestTPUCausalPallas:
    """Compare custom TPU Pallas causal attention (WS13) against SDPA/Splash in bfloat16."""

    DEVICE = "tpu"
    DTYPE = torch.bfloat16

    @pytest.mark.parametrize("B,T,H,rmsnorm", [
        (2, 128, 6, False),
        (2, 256, 6, False),
        (2, 512, 5, False),
        (2, 1024, 6, False),
        (1, 2048, 12, True),
    ])
    def test_compiled_backward_matches_reference(self, B, T, H, rmsnorm):
        D = 128
        torch.manual_seed(100 + T + H)
        q_data = torch.randn(B, T, H, D, dtype=self.DTYPE)
        k_data = torch.randn(B, T, H, D, dtype=self.DTYPE)
        if rmsnorm:
            q_data = torch.nn.functional.rms_norm(q_data, (D,)) * 1.2
            k_data = torch.nn.functional.rms_norm(k_data, (D,)) * 1.2
        q_data = q_data.to(self.DEVICE)
        k_data = k_data.to(self.DEVICE)
        v_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        g_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        wsize = (T, 0) if T % 256 == 0 else (-1, -1)
        warmup_tpu_causal_attn_ops()

        def run_compiled(impl):
            set_impl(impl)
            torch._dynamo.reset()
            fn = torch.compile(
                lambda q_, k_, v_: flash_attn.flash_attn_func(q_, k_, v_, causal=True, window_size=wsize),
                backend="tpu",
                dynamic=False,
                fullgraph=True,
            )
            q = q_data.clone().detach().requires_grad_(True)
            k = k_data.clone().detach().requires_grad_(True)
            v = v_data.clone().detach().requires_grad_(True)
            y = fn(q, k, v)
            y.backward(g_data)
            torch.accelerator.synchronize()
            return y.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

        y_p, dq_p, dk_p, dv_p = run_compiled("pallas")
        ref_impl = "splash" if (HAS_SPLASH and T >= 1024) else "sdpa"
        y_r, dq_r, dk_r, dv_r = run_compiled(ref_impl)
        set_impl(None)

        assert y_p.dtype == self.DTYPE and dq_p.dtype == self.DTYPE
        assert dk_p.dtype == self.DTYPE and dv_p.dtype == self.DTYPE
        assert_close(y_p.float(), y_r.float(), f"pallas_y_T{T}_H{H}", atol=2e-2, rtol=2e-2)
        assert_close(dq_p.float(), dq_r.float(), f"pallas_dq_T{T}_H{H}", atol=5e-2, rtol=5e-2)
        assert_close(dk_p.float(), dk_r.float(), f"pallas_dk_T{T}_H{H}", atol=5e-2, rtol=5e-2)
        assert_close(dv_p.float(), dv_r.float(), f"pallas_dv_T{T}_H{H}", atol=5e-2, rtol=5e-2)

    def test_no_grad_strict_causality_and_overflow_spike(self):
        B, T, H, D = 1, 256, 4, 128
        torch.manual_seed(77)
        q = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        k = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        v = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        g = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        set_impl("pallas")
        try:
            with torch.no_grad():
                y_ng = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(-1, -1))
            assert y_ng.shape == (B, T, H, D) and y_ng.dtype == self.DTYPE and not y_ng.requires_grad

            # Large upper-triangle logits (exp2 overflows to +inf before post-exp2 diagonal mask)
            q_hi = q.clone()
            k_hi = k.clone()
            q_hi[:, : T // 2] = 100.0
            k_hi[:, T // 2 :] = 100.0
            q_hi.requires_grad_(True)
            k_hi.requires_grad_(True)
            v_hi = v.clone().requires_grad_(True)
            y_hi = flash_attn.flash_attn_func(q_hi, k_hi, v_hi, causal=True, window_size=(-1, -1))
            y_hi.backward(g)
            torch.accelerator.synchronize()
            for t in (y_hi, q_hi.grad, k_hi.grad, v_hi.grad):
                assert torch.isfinite(t).all()

            # Zero causal leak when perturbing future keys/values
            k2 = k.clone()
            v2 = v.clone()
            k2[:, T // 2 :] = -500.0
            v2[:, T // 2 :] = 500.0
            with torch.no_grad():
                y1 = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(-1, -1))
                y2 = flash_attn.flash_attn_func(q, k2, v2, causal=True, window_size=(-1, -1))
            torch.accelerator.synchronize()
            assert torch.equal(y1[:, : T // 2], y2[:, : T // 2])
        finally:
            set_impl(None)

    @pytest.mark.parametrize("layout", ["btd", "hybrid"])
    @pytest.mark.parametrize("B,T,H", [(2, 256, 6), (1, 2048, 12), (1, 512, 16)])
    def test_layout_modes_bitwise_parity(self, monkeypatch, layout, B, T, H):
        """Native 3D BTD and hybrid layouts must be bitwise-identical to legacy BHTD."""
        D = 128
        torch.manual_seed(200 + T + H)
        q_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        k_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        v_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        g_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        warmup_tpu_causal_attn_ops("bhtd")
        warmup_tpu_causal_attn_ops(layout)

        def run_layout(mode):
            monkeypatch.setenv("NANOCHAT_TPU_CAUSAL_ATTN_LAYOUT", mode)
            set_impl("pallas")
            torch._dynamo.reset()
            fn = torch.compile(
                lambda q_, k_, v_: flash_attn.flash_attn_func(q_, k_, v_, causal=True, window_size=(-1, -1)),
                backend="tpu",
                dynamic=False,
                fullgraph=True,
            )
            q = q_data.clone().detach().requires_grad_(True)
            k = k_data.clone().detach().requires_grad_(True)
            v = v_data.clone().detach().requires_grad_(True)
            y = fn(q, k, v)
            y.backward(g_data)
            torch.accelerator.synchronize()
            return y.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

        try:
            y_ref, dq_ref, dk_ref, dv_ref = run_layout("bhtd")
            y_new, dq_new, dk_new, dv_new = run_layout(layout)
        finally:
            set_impl(None)

        assert torch.equal(y_new, y_ref), f"{layout} y differs from bhtd"
        assert torch.equal(dq_new, dq_ref), f"{layout} dq differs from bhtd"
        assert torch.equal(dk_new, dk_ref), f"{layout} dk differs from bhtd"
        assert torch.equal(dv_new, dv_ref), f"{layout} dv differs from bhtd"

    @pytest.mark.parametrize("B,T,H,W,rmsnorm", [
        (2, 256, 6, 128, False),     # W < strip_b=256 (overlapping diag + window bounds)
        (2, 512, 6, 256, False),     # W == strip_b
        (2, 1024, 6, 256, False),
        (1, 2048, 12, 512, True),    # Production d24 S layer (btd via auto)
        (1, 2048, 16, 512, True),    # Production d32 S layer (bhtd via auto)
    ])
    def test_sliding_window_compiled_backward_matches_reference(self, B, T, H, W, rmsnorm):
        D = 128
        torch.manual_seed(300 + T + H + W)
        q_data = torch.randn(B, T, H, D, dtype=self.DTYPE)
        k_data = torch.randn(B, T, H, D, dtype=self.DTYPE)
        if rmsnorm:
            q_data = torch.nn.functional.rms_norm(q_data, (D,)) * 1.2
            k_data = torch.nn.functional.rms_norm(k_data, (D,)) * 1.2
        q_data = q_data.to(self.DEVICE)
        k_data = k_data.to(self.DEVICE)
        v_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        g_data = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        wsize = (W, 0)
        warmup_tpu_causal_attn_ops()

        def run_compiled(impl):
            set_impl(impl)
            torch._dynamo.reset()
            fn = torch.compile(
                lambda q_, k_, v_: flash_attn.flash_attn_func(q_, k_, v_, causal=True, window_size=wsize),
                backend="tpu",
                dynamic=False,
                fullgraph=True,
            )
            q = q_data.clone().detach().requires_grad_(True)
            k = k_data.clone().detach().requires_grad_(True)
            v = v_data.clone().detach().requires_grad_(True)
            y = fn(q, k, v)
            y.backward(g_data)
            torch.accelerator.synchronize()
            return y.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

        y_p, dq_p, dk_p, dv_p = run_compiled("pallas")
        ref_impl = "splash" if (HAS_SPLASH and T >= 1024) else "sdpa"
        y_r, dq_r, dk_r, dv_r = run_compiled(ref_impl)
        set_impl(None)

        assert y_p.dtype == self.DTYPE and dq_p.dtype == self.DTYPE
        assert dk_p.dtype == self.DTYPE and dv_p.dtype == self.DTYPE
        assert_close(y_p.float(), y_r.float(), f"pallas_sw_y_T{T}_W{W}_H{H}", atol=2e-2, rtol=2e-2)
        assert_close(dq_p.float(), dq_r.float(), f"pallas_sw_dq_T{T}_W{W}_H{H}", atol=5e-2, rtol=5e-2)
        assert_close(dk_p.float(), dk_r.float(), f"pallas_sw_dk_T{T}_W{W}_H{H}", atol=5e-2, rtol=5e-2)
        assert_close(dv_p.float(), dv_r.float(), f"pallas_sw_dv_T{T}_W{W}_H{H}", atol=5e-2, rtol=5e-2)

    def test_sliding_window_strict_band_and_overflow_spike(self):
        B, T, H, D, W = 1, 1024, 6, 128, 256
        torch.manual_seed(88)
        q = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        k = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        v = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        g = torch.randn(B, T, H, D, dtype=self.DTYPE).to(self.DEVICE)
        set_impl("pallas")
        try:
            # Overflow spikes outside both sides of the sliding window
            q_hi = q.clone()
            k_hi = k.clone()
            q_hi[:, 768:] = 100.0
            k_hi[:, :256] = 100.0   # below window (q - k > 256)
            q_hi[:, :256] = 100.0
            k_hi[:, 768:] = 100.0   # above causal diag (k > q)
            q_hi.requires_grad_(True)
            k_hi.requires_grad_(True)
            v_hi = v.clone().requires_grad_(True)
            y_hi = flash_attn.flash_attn_func(q_hi, k_hi, v_hi, causal=True, window_size=(W, 0))
            y_hi.backward(g)
            torch.accelerator.synchronize()
            for t in (y_hi, q_hi.grad, k_hi.grad, v_hi.grad):
                assert torch.isfinite(t).all()

            # Zero leakage from keys strictly older than window (k < q - W)
            k2 = k.clone()
            v2 = v.clone()
            k2[:, :256] = -500.0
            v2[:, :256] = 500.0
            with torch.no_grad():
                y1 = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(W, 0))
                y2 = flash_attn.flash_attn_func(q, k2, v2, causal=True, window_size=(W, 0))
            torch.accelerator.synchronize()
            # Queries q >= 256 + 256 = 512 cannot attend to k < 256 (512 - 255 = 257 > 256)
            assert torch.equal(y1[:, 512:], y2[:, 512:])
        finally:
            set_impl(None)

    def test_eligibility_guards(self, monkeypatch):
        set_impl(None)
        monkeypatch.delenv("NANOCHAT_TPU_CAUSAL_ATTN_WINDOW", raising=False)
        q = torch.empty(1, 256, 6, 128, dtype=self.DTYPE, device="tpu")
        assert fa_module._can_use_tpu_causal_attn(q, q, q, True, (-1, 0))
        assert fa_module._can_use_tpu_causal_attn(q, q, q, True, (256, 0))
        assert fa_module._can_use_tpu_causal_attn(q, q, q, True, (128, 0))
        assert not fa_module._can_use_tpu_causal_attn(q, q, q, True, (64, 0))
        monkeypatch.setenv("NANOCHAT_TPU_CAUSAL_ATTN_WINDOW", "0")
        assert not fa_module._can_use_tpu_causal_attn(q, q, q, True, (128, 0))
        monkeypatch.delenv("NANOCHAT_TPU_CAUSAL_ATTN_WINDOW", raising=False)
        assert not fa_module._can_use_tpu_causal_attn(q, q, q, False, (-1, 0))
        assert not fa_module._can_use_tpu_causal_attn(q, torch.empty(1, 256, 2, 128, dtype=self.DTYPE, device="tpu"), torch.empty(1, 256, 2, 128, dtype=self.DTYPE, device="tpu"), True, (-1, 0))
        assert not fa_module._can_use_tpu_causal_attn(torch.empty(1, 256, 6, 64, dtype=self.DTYPE, device="tpu"), torch.empty(1, 256, 6, 64, dtype=self.DTYPE, device="tpu"), torch.empty(1, 256, 6, 64, dtype=self.DTYPE, device="tpu"), True, (-1, 0))
        assert not fa_module._can_use_tpu_causal_attn(torch.empty(1, 64, 6, 128, dtype=self.DTYPE, device="tpu"), torch.empty(1, 64, 6, 128, dtype=self.DTYPE, device="tpu"), torch.empty(1, 64, 6, 128, dtype=self.DTYPE, device="tpu"), True, (-1, 0))
        assert not fa_module._can_use_tpu_causal_attn(q.float(), q.float(), q.float(), True, (-1, 0))

    @pytest.mark.parametrize("B,T,H", [(2, 128, 6), (2, 256, 12), (1, 512, 12)])
    def test_tpu_rope_rmsnorm_fwd_bwd_parity(self, B, T, H):
        """Fused 3D Pallas RoPE + QK-RMSNorm + 1.2 scale matches 4D reference in fwd & bwd."""
        from nanochat.gpt import apply_rotary_emb, norm

        warmup_tpu_causal_attn_ops()
        torch.manual_seed(42 + B + T + H)
        D = 128
        x = torch.randn(B, T, H * D, device=self.DEVICE, dtype=self.DTYPE)
        dy = torch.randn(B, T, H * D, device=self.DEVICE, dtype=self.DTYPE)
        # Precompute standard RoPE cos/sin
        channel_range = torch.arange(0, D, 2, dtype=torch.float32, device=self.DEVICE)
        inv_freq = 1.0 / (100000.0 ** (channel_range / D))
        t = torch.arange(T, dtype=torch.float32, device=self.DEVICE)
        freqs = torch.outer(t, inv_freq)
        cos = freqs.cos().to(self.DTYPE)[None, :, None, :]
        sin = freqs.sin().to(self.DTYPE)[None, :, None, :]
        cos_3d = torch.cat([cos[:, :, 0, :], cos[:, :, 0, :]], dim=-1)
        sin_3d = torch.cat([sin[:, :, 0, :], -sin[:, :, 0, :]], dim=-1)

        # Reference 4D path
        x_ref = x.detach().clone().requires_grad_(True)
        y_ref = (norm(apply_rotary_emb(x_ref.view(B, T, H, D), cos, sin)) * 1.2).reshape(B, T, H * D)
        y_ref.backward(dy)

        # Fused 3D Pallas path
        x_3d = x.detach().clone().requires_grad_(True)
        y_3d = fa_module.tpu_rope_rmsnorm_scale(x_3d, cos_3d, sin_3d, n_heads=H, scale=1.2)
        y_3d.backward(dy)

        assert_close(y_3d.float(), y_ref.float(), f"rope_norm_fwd_{B}_{T}_{H}", atol=2.5e-2, rtol=2e-2)
        assert_close(x_3d.grad.float(), x_ref.grad.float(), f"rope_norm_bwd_{B}_{T}_{H}", atol=3e-2, rtol=2e-2)

    @pytest.mark.parametrize("window", [(-1, 0), (512, 0)])
    def test_tpu_3d_causal_self_attention_parity(self, window, monkeypatch):
        """End-to-end 3D CausalSelfAttention matches 4D path for both L and S@512 layers."""
        from nanochat.gpt import GPT, GPTConfig

        warmup_tpu_causal_attn_ops()
        torch.manual_seed(123)
        B, T, H, D = 2, 1024, 12, 128
        cfg = GPTConfig(sequence_len=T, vocab_size=256, n_layer=2, n_head=H, n_kv_head=H, n_embd=H * D, window_pattern="SL")
        model = GPT(cfg).to(device=self.DEVICE)
        model.init_weights()
        attn = model.transformer.h[1].attn
        x = torch.randn(B, T, H * D, device=self.DEVICE, dtype=self.DTYPE)
        ve = torch.randn(B, T, H * D, device=self.DEVICE, dtype=self.DTYPE)
        dy = (torch.randn(B, T, H * D, device=self.DEVICE, dtype=torch.float32) * ((B * T) ** -0.5)).to(self.DTYPE)
        cos_sin = (model.cos[:, :T], model.sin[:, :T], model.cos_3d[:, :T], model.sin_3d[:, :T])

        # 4D reference path
        monkeypatch.setenv("NANOCHAT_TPU_3D_ATTN", "0")
        x_ref = x.detach().clone().requires_grad_(True)
        ve_ref = ve.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        y_ref = attn(x_ref, ve_ref, cos_sin, window, None)
        y_ref.backward(dy)
        grads_ref = {n: p.grad.detach().clone() for n, p in attn.named_parameters() if p.grad is not None}

        # 3D fused path
        monkeypatch.setenv("NANOCHAT_TPU_3D_ATTN", "1")
        x_3d = x.detach().clone().requires_grad_(True)
        ve_3d = ve.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        y_3d = attn(x_3d, ve_3d, cos_sin, window, None)
        y_3d.backward(dy)

        assert_close(y_3d.float(), y_ref.float(), f"attn3d_out_w{window[0]}", atol=3e-2, rtol=2e-2)
        assert_close(x_3d.grad.float(), x_ref.grad.float(), f"attn3d_dx_w{window[0]}", atol=3e-2, rtol=2e-2)
        assert_close(ve_3d.grad.float(), ve_ref.grad.float(), f"attn3d_dve_w{window[0]}", atol=3e-2, rtol=2e-2)
        for n, p in attn.named_parameters():
            if n in grads_ref:
                assert_close(p.grad.float(), grads_ref[n].float(), f"attn3d_dp_{n}_w{window[0]}", atol=4e-2, rtol=3e-2)


# =============================================================================
# Override mechanism tests
# =============================================================================
class TestOverrideMechanism:
    """Test that the override mechanism works correctly."""

    @pytest.mark.skipif(not HAS_FA3, reason="FA3 required")
    def test_override_fa3(self):
        """Test that override='fa3' uses FA3."""
        set_impl('fa3')
        assert fa_module.USE_FA3 == True
        assert fa_module.USE_TPU_CAUSAL_ATTN == False
        assert fa_module.USE_SPLASH == False
        set_impl(None)

    @pytest.mark.skipif(not HAS_TPU_CAUSAL_ATTN, reason="TPU Pallas causal attention required")
    def test_override_pallas(self):
        """Test that override='pallas' uses custom TPU Pallas causal attention."""
        set_impl('pallas')
        assert fa_module.USE_TPU_CAUSAL_ATTN == True
        assert fa_module.USE_SPLASH == False
        assert fa_module.USE_FA3 == False
        set_impl(None)

    @pytest.mark.skipif(not HAS_SPLASH, reason="TPU Splash Attention required")
    def test_override_splash(self):
        """Test that override='splash' uses TPU Splash Attention."""
        set_impl('splash')
        assert fa_module.USE_SPLASH == True
        assert fa_module.USE_TPU_CAUSAL_ATTN == False
        assert fa_module.USE_FA3 == False
        set_impl(None)

    def test_override_sdpa(self):
        """Test that override='sdpa' uses SDPA."""
        set_impl('sdpa')
        assert fa_module.USE_FA3 == False
        assert fa_module.USE_TPU_CAUSAL_ATTN == False
        assert fa_module.USE_SPLASH == False
        set_impl(None)

    def test_override_auto(self):
        """Test that override=None uses auto-detection."""
        set_impl(None)
        assert fa_module.USE_FA3 == HAS_FA3
        if HAS_SPLASH:
            from nanochat.common import COMPUTE_DTYPE
            assert fa_module.USE_SPLASH == (COMPUTE_DTYPE == torch.bfloat16)

    def test_tpu_causal_attn_layout_env(self, monkeypatch):
        """Test NANOCHAT_TPU_CAUSAL_ATTN_LAYOUT parsing, auto dispatch, and validation."""
        monkeypatch.delenv("NANOCHAT_TPU_CAUSAL_ATTN_LAYOUT", raising=False)
        assert fa_module._get_tpu_causal_attn_layout() == "auto"
        assert fa_module._get_tpu_causal_attn_layout(n_heads=6) == "btd"
        assert fa_module._get_tpu_causal_attn_layout(n_heads=12) == "btd"
        assert fa_module._get_tpu_causal_attn_layout(n_heads=16) == "bhtd"
        for mode in ("auto", "btd", "hybrid", "bhtd", " BTD "):
            monkeypatch.setenv("NANOCHAT_TPU_CAUSAL_ATTN_LAYOUT", mode)
            expected = mode.strip().lower()
            assert fa_module._get_tpu_causal_attn_layout() == expected
            if expected != "auto":
                assert fa_module._get_tpu_causal_attn_layout(n_heads=16) == expected
        monkeypatch.setenv("NANOCHAT_TPU_CAUSAL_ATTN_LAYOUT", "invalid_layout")
        with pytest.raises(ValueError, match="NANOCHAT_TPU_CAUSAL_ATTN_LAYOUT"):
            fa_module._get_tpu_causal_attn_layout()


if __name__ == "__main__":
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name()}")
        major, minor = torch.cuda.get_device_capability()
        print(f"Compute capability: {major}.{minor}")
    print(f"HAS_FA3: {HAS_FA3}")
    print()

    pytest.main([__file__, "-v", "-s"])
