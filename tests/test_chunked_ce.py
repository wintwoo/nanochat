"""
Tests for token-chunked lm_head + logit softcap + cross-entropy loss (nanochat/chunked_ce.py).

Run locally on CPU:
    .venv/bin/pytest tests/test_chunked_ce.py -v

Run on TPU VM:
    pytest tests/test_chunked_ce.py -v
"""

import pytest
import torch
import torch.nn.functional as F

from nanochat.chunked_ce import (
    DEFAULT_TPU_CHUNK_SIZE,
    _resolve_scan_chunk_size,
    chunked_linear_cross_entropy,
    get_chunked_ce_size,
)
from nanochat.common import COMPUTE_DTYPE, _is_tpu_available
from nanochat.gpt import GPT, GPTConfig


def _reference_linear_ce(x, weight, targets, vocab_size, softcap=15.0, loss_reduction="mean"):
    logits = F.linear(x, weight.to(dtype=x.dtype))
    logits = logits[..., :vocab_size]
    logits = logits.float()
    logits = softcap * torch.tanh(logits / softcap)
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=-1,
        reduction=loss_reduction,
    )


def test_get_chunked_ce_size_defaults_and_env(monkeypatch):
    monkeypatch.delenv("NANOCHAT_CHUNKED_CE_SIZE", raising=False)
    assert get_chunked_ce_size("tpu") == DEFAULT_TPU_CHUNK_SIZE
    assert get_chunked_ce_size("cuda") == 0
    assert get_chunked_ce_size("cpu") == 0

    monkeypatch.setenv("NANOCHAT_CHUNKED_CE_SIZE", "512")
    assert get_chunked_ce_size("tpu") == 512
    assert get_chunked_ce_size("cpu") == 512

    monkeypatch.setenv("NANOCHAT_CHUNKED_CE_SIZE", "0")
    assert get_chunked_ce_size("tpu") == 0


def test_resolve_scan_chunk_size():
    assert _resolve_scan_chunk_size(8192, 1024) == 1024
    assert _resolve_scan_chunk_size(1024, 1024) == 0  # single chunk -> unchunked
    assert _resolve_scan_chunk_size(512, 1024) == 0
    assert _resolve_scan_chunk_size(1536, 1024) == 512  # largest power-of-2 divisor >= 128
    assert _resolve_scan_chunk_size(300, 128) == 0


@pytest.mark.parametrize("loss_reduction", ["mean", "none"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "B,T,D,vocab_size,padded_vocab_size,chunk_size,with_ignore",
    [
        (2, 32, 32, 128, 128, 16, False),
        (2, 32, 32, 128, 128, 16, True),
        (2, 25, 32, 97, 128, 16, True),  # non-divisible N=50 and padded vocab
    ],
)
def test_chunked_ce_matches_reference(
    loss_reduction, dtype, B, T, D, vocab_size, padded_vocab_size, chunk_size, with_ignore
):
    torch.manual_seed(42)
    x_ref = torch.randn(B, T, D, dtype=dtype, requires_grad=True)
    w_ref = torch.randn(padded_vocab_size, D, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, vocab_size, (B, T), dtype=torch.long)
    if with_ignore:
        targets[0, : T // 3] = -1
        targets[1, -5:] = -1

    x_chk = x_ref.detach().clone().requires_grad_(True)
    w_chk = w_ref.detach().clone().requires_grad_(True)

    loss_ref = _reference_linear_ce(x_ref, w_ref, targets, vocab_size, softcap=15.0, loss_reduction=loss_reduction)
    loss_chk = chunked_linear_cross_entropy(
        x_chk, w_chk, targets, vocab_size=vocab_size, softcap=15.0, chunk_size=chunk_size, loss_reduction=loss_reduction
    )

    assert loss_chk.shape == loss_ref.shape
    assert loss_chk.dtype == torch.float32

    if loss_reduction == "mean":
        loss_ref.backward()
        loss_chk.backward()
    else:
        grad_out = torch.randn_like(loss_ref)
        loss_ref.backward(grad_out)
        loss_chk.backward(grad_out)

    if dtype == torch.float32:
        atol, rtol = 1e-5, 1e-5
    else:
        atol, rtol = 2e-2, 2e-2

    torch.testing.assert_close(loss_chk, loss_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_chk.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(w_chk.grad, w_ref.grad, atol=atol, rtol=rtol)

    if vocab_size < padded_vocab_size:
        assert torch.all(w_chk.grad[vocab_size:] == 0)


def test_chunked_ce_all_ignored_targets_safe():
    torch.manual_seed(0)
    x = torch.randn(2, 16, 16, dtype=torch.float32, requires_grad=True)
    w = torch.randn(64, 16, dtype=torch.float32, requires_grad=True)
    targets = torch.full((2, 16), -1, dtype=torch.long)

    loss = chunked_linear_cross_entropy(x, w, targets, vocab_size=64, softcap=15.0, chunk_size=8, loss_reduction="mean")
    assert loss.item() == 0.0
    loss.backward()
    assert torch.all(x.grad == 0)
    assert torch.all(w.grad == 0)


@pytest.mark.parametrize("loss_reduction", ["mean", "none"])
def test_gpt_forward_chunked_ce_parity(monkeypatch, loss_reduction):
    torch.manual_seed(123)
    cfg = GPTConfig(sequence_len=64, vocab_size=300, n_layer=2, n_head=2, n_kv_head=2, n_embd=64, window_pattern="SL")
    model_ref = GPT(cfg, pad_vocab_size_to=64)
    model_ref.init_weights()
    model_chk = GPT(cfg, pad_vocab_size_to=64)
    model_chk.init_weights()
    model_chk.load_state_dict(model_ref.state_dict())

    idx = torch.randint(0, cfg.vocab_size, (2, 32), dtype=torch.long)
    targets = torch.randint(0, cfg.vocab_size, (2, 32), dtype=torch.long)
    targets[0, :5] = -1

    monkeypatch.setenv("NANOCHAT_CHUNKED_CE_SIZE", "0")
    out_ref = model_ref(idx, targets, loss_reduction=loss_reduction)

    monkeypatch.setenv("NANOCHAT_CHUNKED_CE_SIZE", "16")
    out_chk = model_chk(idx, targets, loss_reduction=loss_reduction)

    assert out_chk.shape == out_ref.shape
    loss_tol = 1e-5 if COMPUTE_DTYPE == torch.float32 else 2e-2
    grad_tol = 1e-4 if COMPUTE_DTYPE == torch.float32 else 2e-2
    torch.testing.assert_close(out_chk, out_ref, atol=loss_tol, rtol=loss_tol)

    if loss_reduction == "mean":
        out_ref.backward()
        out_chk.backward()
    else:
        grad_out = torch.randn_like(out_ref)
        out_ref.backward(grad_out)
        out_chk.backward(grad_out)

    for (name, p_ref), (_, p_chk) in zip(model_ref.named_parameters(), model_chk.named_parameters()):
        if p_ref.grad is None:
            assert p_chk.grad is None, f"Unexpected grad for {name}"
        else:
            torch.testing.assert_close(p_chk.grad, p_ref.grad, atol=grad_tol, rtol=grad_tol, msg=f"Grad mismatch in {name}")


@pytest.mark.skipif(not _is_tpu_available(), reason="TPU not available")
@pytest.mark.parametrize("loss_reduction", ["mean", "none"])
def test_tpu_compiled_chunked_ce_parity(loss_reduction):
    device = torch.device("tpu")
    torch.manual_seed(7)
    B, T, D, V = 2, 256, 128, 512
    x_cpu = torch.randn(B, T, D, dtype=torch.bfloat16)
    w_cpu = torch.randn(V, D, dtype=torch.float32) * 0.02
    targets_cpu = torch.randint(0, V, (B, T), dtype=torch.long)
    targets_cpu[0, :17] = -1

    x_ref = x_cpu.to(device).requires_grad_(True)
    w_ref = w_cpu.to(device).requires_grad_(True)
    targets = targets_cpu.to(device)

    x_chk = x_cpu.to(device).requires_grad_(True)
    w_chk = w_cpu.to(device).requires_grad_(True)

    def fn_chk(x, w, t):
        return chunked_linear_cross_entropy(
            x, w, t, vocab_size=V, softcap=15.0, chunk_size=128, loss_reduction=loss_reduction
        )

    compiled_chk = torch.compile(fn_chk, backend="tpu", dynamic=False)

    loss_ref = _reference_linear_ce(x_ref, w_ref, targets, V, softcap=15.0, loss_reduction=loss_reduction)
    loss_chk = compiled_chk(x_chk, w_chk, targets)

    if loss_reduction == "mean":
        loss_ref.backward()
        loss_chk.backward()
    else:
        grad_out = torch.ones_like(loss_ref)
        loss_ref.backward(grad_out)
        loss_chk.backward(grad_out)

    torch.accelerator.synchronize()
    torch.testing.assert_close(loss_chk.cpu(), loss_ref.cpu(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(x_chk.grad.cpu(), x_ref.grad.cpu(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(w_chk.grad.cpu(), w_ref.grad.cpu(), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not _is_tpu_available(), reason="TPU not available")
@pytest.mark.parametrize("loss_reduction", ["mean", "none"])
def test_tpu_pallas_chunked_ce_parity(loss_reduction, monkeypatch):
    """WS14 Pallas fused CE matches jax.lax.scan reference in fwd and bwd under torch.compile."""
    device = torch.device("tpu")
    torch.manual_seed(11)
    B, T, D, V = 2, 1024, 256, 2048  # N=2048 (>=1024), V=2048 (>=1024), D=256 (%128==0)
    x_cpu = torch.randn(B, T, D, dtype=torch.bfloat16) * 0.5
    w_cpu = torch.randn(V, D, dtype=torch.float32) * 0.02
    targets_cpu = torch.randint(0, V, (B, T), dtype=torch.long)
    targets_cpu[0, :33] = -1

    targets = targets_cpu.to(device)
    x_scan = x_cpu.to(device).requires_grad_(True)
    w_scan = w_cpu.to(device).requires_grad_(True)
    x_pal = x_cpu.to(device).requires_grad_(True)
    w_pal = w_cpu.to(device).requires_grad_(True)

    monkeypatch.setenv("NANOCHAT_TPU_PALLAS_CE", "0")
    loss_scan = chunked_linear_cross_entropy(
        x_scan, w_scan, targets, vocab_size=V, softcap=15.0, chunk_size=1024, loss_reduction=loss_reduction
    )
    if loss_reduction == "mean":
        loss_scan.backward()
    else:
        loss_scan.backward(torch.ones_like(loss_scan))

    monkeypatch.setenv("NANOCHAT_TPU_PALLAS_CE", "1")
    loss_pal = chunked_linear_cross_entropy(
        x_pal, w_pal, targets, vocab_size=V, softcap=15.0, chunk_size=1024, loss_reduction=loss_reduction
    )
    if loss_reduction == "mean":
        loss_pal.backward()
    else:
        loss_pal.backward(torch.ones_like(loss_pal))

    torch.accelerator.synchronize()
    torch.testing.assert_close(loss_pal.cpu(), loss_scan.cpu(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x_pal.grad.cpu(), x_scan.grad.cpu(), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(w_pal.grad.cpu(), w_scan.grad.cpu(), atol=1e-3, rtol=1e-3)
