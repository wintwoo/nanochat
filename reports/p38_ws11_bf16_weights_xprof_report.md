# Phase 3.8 (WS11) Cloud TPU v6e-8 Training & XProf Report (`d24`, BF16 Weights + Sharded FP32 Masters)

- **Run ID**: `20261210T024311Z-37fe415849bf`
- **Profiler**: `xprof 2.24.2` (delegated to `tpu-diagnostics`)
- **Hardware**: 8 × Cloud TPU v6 Lite (`v6e-8`, `wwoo-v6e-8`, 31.24 GiB HBM/core, 1,525.5 GiB/s peak HBM BW, 946.7 TFLOP/s peak BF16; `torch 2.15.0+cu132`, `torch_tpu 0.3.0`, `libtpu 0.0.53.1`)
- **Trace Analyzed** (1 steady-state optimizer step, step 12 → 13, 8 ranks merged, `NANOCHAT_TPU_BF16_WEIGHTS=1`):
  - `d24_bs4_ga4_L` (WS11): 8 ranks (`79 MiB` each, `629 MiB` total, read in ~170s)

---

## Executive Summary (Measured Progression: Phase 3.7 WS8–WS10 → Phase 3.8 WS11)

### `d24 bs=4 ga=4 L` (`262k tok/step`) — 8-Rank XProf Comparison

| Metric (Measured) | Phase 3.7 (`BF16_WEIGHTS=0`) | Phase 3.8 WS11 (`BF16_WEIGHTS=1`) | Delta | Source Tool |
|---|---:|---:|---:|---|
| 8-Rank Coverage (`XLA Ops`/rank) | 8/8 (50,369 exact) | **8/8 (47,185 exact)** | **-3,184 ops (-6.3%)** | `query_events_db` |
| Step Span (`TPU:0` 8-rank mean / rank0) | 593.14 / 592.40 ms | **556.71 / 555.50 ms** | **-36.43 ms mean (-6.14%)** | `query_events_db` |
| Exposed Collectives (per-rank avg) | 64.58 ms (10.89%) | **54.09 ms (10.02%)** | **-10.49 ms (-16.2%)** | `get_hlo_stats` |
| `all-gather` Total / Muon 2D (3 ops) | 20.28 ms (`f32` Muon) | **13.76 ms** / **6.40 ms (`bf16` Muon)** | **-6.52 ms (-32.2%)** | `get_hlo_stats` |
| Muon `reduce-scatter` (3 ops, `bf16`) | 20.65 ms (`6.87–6.90 ms × 3`) | **18.87 ms (`6.29 ms × 3`)** | **-1.78 ms (-8.6%)** | `get_hlo_stats` |
| `data formatting` (`copy.*`, per-rank avg) | 48.10 ms (8.11%) | **47.82 ms (8.86%)** | -0.28 ms | `get_hlo_stats` |
| Device Duty Cycle | 96.1% | **96.9%** | **+0.8 pp** | `get_kpi_metrics` |
| HW `Avg MXU Busy` (rank0) | 36.88% | **39.01%** | **+2.13 pp** | `get_utilization_viewer` |
| HW `HBM Rd+Wr` / Roofline (Lower Bound\*) | 48.10% / 39.72% | **45.51%** / **40.09%** (`611.65 GiB/s`) | +0.37 pp roofline | `get_utilization_viewer` / `get_roofline_model` |
| Peak HBM Usage (of 31.24 GiB, all 8 ranks) | 27.01 GiB (`13.56` stack + `13.46` heap, `4.23` free) | **24.89 GiB (`12.68` stack + `12.21` heap, `6.35` free)** | **-2.12 GiB (-7.8%)** | `get_memory_profile` |

*\*Cost-model blind spot: Pallas Splash Attention custom calls account for **16.43%** of total device time (**16.94%** of active time, `91.49 ms/rank`: `35.60 ms` fwd + `55.88 ms` fused bwd). XLA assigns 0 cost-model FLOPs to custom calls (`flops_provenance: mixed`), so roofline figures remain lower bounds.*

---

## Same-Session A/B Benchmarks (`wwoo-v6e-8`, `T=2048`, `log5`, Dec 10)

| Workload (`v6e-8`, `T=2048`) | `BF16_WEIGHTS=0` (Step / Tok/s / MFU) | `BF16_WEIGHTS=1` (Step / Tok/s / MFU) | Delta | Loss Parity |
| :--- | :---: | :---: | :---: | :--- |
| `d12 bs=8 ga=2 SSSL` (`262k`) | 129.51 ms / 2,024k / 20.94% | **126.72 ms / 2,069k / 21.40%** | **-2.79 ms (+0.46 pp)** | Step 19 diff `0.000252` (`log1`: `0.000613`) |
| **`d24 bs=4 ga=4 L` (`262k`)** | 588.18 ms / 445.7k / 32.07% | **559.22 ms / 468.8k / 33.73%** | **-28.96 ms (+1.66 pp, +5.18%)** | Step 19 diff **`-0.000289`** |
| **`d24 bs=4 ga=8 L` (`524k`)** | 1,109.59 ms / 472.5k / 34.00% | **1,066.18 ms / 491.7k / 35.39%** | **-43.41 ms (+1.39 pp, +4.07%)** | Step 14 diff `0.002913` |
| `d32 bs=2 ga=16 L` (`524k`, `FUSED=1`) | *CompileTimeHbmOom* (`32.16G`) | *CompileTimeHbmOom* (`31.80G > 31.24G`) | `-0.36G` (misses by `0.56G`) | — |
| **`d32 bs=2 ga=16 L` (`524k`, `FUSED=0`)** | 2,697.48 ms / 194.4k / 30.90% | **2,523.70 ms / 207.7k / 33.03%** | **-173.78 ms (+2.13 pp, +6.89%)** | Step 10 diff `0.000558` |

---

## Key WS11 Findings & Exact Collective Breakdown (`d24 bs=4 ga=4 L`)

1. **Confirmed `bf16` Muon Weight `all-gather` (`6.40 ms/rank`, `-6.52 ms` / `-32.2%` total `all-gather`)**:
   - All 3 Muon 2D weight `all-gather` ops lowered cleanly in `bfloat16` at `222.4 GB/s`:
     - `distributed_all_gather_into_tensor.55` (`bf16[12,1536,1536] → bf16[96,1536,1536]`): `2.134 ms`
     - `distributed_all_gather_into_tensor.56` (`bf16[3,6144,1536] → bf16[24,6144,1536]`): `2.134 ms`
     - `distributed_all_gather_into_tensor.57` (`bf16[3,1536,6144] → bf16[24,1536,6144]`): `2.134 ms`
   - `lm_head` (`distributed_all_gather_into_tensor.71`: `0.948 ms`, `fusion.28`: `2.828 ms`) intentionally remains `f32` per the WS10 numerical guardrail (`±0.04` near-zero sign-flip divergence under AdamW `eps=1e-10`).
   - `wte` + 12 `value_embeds` (`13` `bf16[4096,1536]` `all-gather` = `6.40 ms`, `13` `bf16[32768,1536]` `all-reduce-scatter` = `18.39 ms`) remain unchanged in `bf16`.
2. **Per-Micro-Step Weight HBM Read & Cast Elimination (`~25.6 ms` saved, `-3,184` XLA Ops/rank)**:
   - Storing `transformer.h` matrix weights in `bfloat16` eliminated per-micro-step `f32 → bf16` weight casts and halved weight HBM read traffic across all `ga=4`/`8`/`16` micro-steps, while sharded FP32 `master_params` inside `MuonAdamW.state` eliminated `torch.stack(group_params)` + `index_select` on the 24 transformer layers.
   - HW `Avg MXU Busy` rose **+2.13 pp** (`36.88% → 39.01%`) while HW `HBM Rd+Wr` dropped (`48.10% → 45.51%`).
3. **Peak HBM Reclaimed (`-2.12 GiB` on `d24`, `6.35 GiB` Free)**:
   - Peak HBM across all 8 ranks dropped identically from `27.01 GiB` (`13.56` stack + `13.46` heap) to **`24.89 GiB`** (`12.68` stack + `12.21` heap), leaving **`6.35 GiB`** free (20.33% headroom).
   - On `d32` (`2.819B` params), `FUSED_FINAL_OPT=1` dropped from `32.16G` to `31.80G` (missing `31.24G` by `0.56 GiB` due to FP32 `acc_grads` + 32-layer activations inside one graph); with `FUSED_FINAL_OPT=0`, WS11 delivers **`33.03%` MFU (`-173.8 ms`, `+2.13 pp`)**.

---

## Top Remaining Bottleneck Levers (Post-WS11, Path to `40%+` MFU)

| Rank | Lever Kind | `d24` Active Share / Time | Next Structural Step |
|---:|---|---:|---|
| 1 | `kernel-block` (Splash Attn) | **16.94% (`91.49 ms/rank`)** | **WS13**: Low-VREG Pallas attention kernel (`VREG ≤ 48`) to eliminate `2.30–2.50 MiB` VREG spills (`35.60 ms` fwd + `55.88 ms` bwd). |
| 2 | `sharding-overhead` (`loop fusion`) | **15.26% (`82.42 ms/rank`)** | Elementwise HBM traffic (RMSNorm, residual adds, RoPE, ReLU², Splash glue). |
| 3 | `exposed-collective` | **10.02% (`54.09 ms/rank`)** | **WS12**: SparseCore collective offload + LHS (`LIBTPU_INIT_ARGS`) & async overlap for `wte`/`value_embeds` (`24.78 ms`) + Muon (`25.27 ms`). |
| 4 | `sharding-overhead` (`copy.*`) | **8.86% (`47.82 ms/rank`)** | **WS14**: Eliminate split-boundary `bf16[32768,1536]` copies (`copy.1444–1456`) and Q/K/V/O layout-mismatch copies. |
| 5 | `kernel-block` (Embeddings bwd+SC) | **5.22% (`28.18 ms/rank`)** | `scatter_custom_fusion.*` (`21.67 ms`) + SparseCore `OFFLOAD_GATHER` (`6.51 ms`) across `wte` + 12 `value_embeds`. |
| 6 | `kernel-block` (`chunked_ce.py`) | **4.45% (`24.02 ms/rank`)** | **WS14**: Fused Pallas linear + softcap + CE kernel to remove `multiply_convert_fusion.5`'s `2.52 MiB` VREG spill. |
| 7 | `host-critical-path` (`IDLE`) | **2.99% (`16.66 ms/rank`)** | `96.9%` Duty Cycle; eliminate remaining inter-module dispatch gaps. |

Raw `tpu-diagnostics` artifacts are saved under:
- `/usr/local/google/home/wwoo/.tpu-agent-suite/runs/20261210T024311Z-37fe415849bf/artifacts/tpu-diagnostics/ws11/d24_bs4_ga4_L/`
