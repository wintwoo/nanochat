# Post-WS3+WS4 Cloud TPU v6e-8 Training Profile Report (`d12` & `d24`)

- **Run ID**: `20261204T015243Z-45b5fe85bf0e`
- **Profiler**: `xprof 2.24.2`
- **Hardware**: 8 × Cloud TPU v6 Lite (`v6e-8`, 31.24 GiB HBM/core, 1,525.5 GiB/s peak HBM BW, 946.7 TFLOP/s peak BF16)
- **Traces Analyzed** (1 steady-state optimizer step each, with WS3 S-layer `block_kv_dkv=1024` and WS4 compiled in-graph `grad_accum` fusion):
  1. `d12_bs8_ga2_SSSL_ws4`: `/tmp/xprof_ws4_20261204/d12/merged/plugins/profile/merged` (8 ranks, 240 MB total, read in 49s)
  2. `d24_bs4_ga4_L_ws4`: `/tmp/xprof_ws4_20261204/d24/merged/plugins/profile/merged` (8 ranks, 462 MB total, read in 95s)

---

## Executive Summary (Measured vs Pre-WS4)

Both WS3 and WS4 landed cleanly and delivered every expected structural improvement:

| Metric (Measured) | `d12` Pre-WS4 | `d12` Post-WS3+WS4 | `d24` Pre-WS4 | `d24` Post-WS3+WS4 | Source Tool |
|---|---:|---:|---:|---:|---|
| 8-Rank Coverage (`XLA Ops`) | 8/8 | **8/8** (17,096–17,266 ops/rank) | 8/8 | **8/8** (71,962–72,014 ops/rank) | `aggregate_xplane_events` |
| Step Wall Time (`TPU:0` XLA Modules span) | — | **141.765 ms** (active 136.641 ms) | — | **645.846 ms** (active 631.546 ms) | `query_events_db` (rank0) |
| Combined Disjoint Device Duration | — | **149.966 ms** | — | **652.180 ms** | `get_kernel_stats` |
| Device Duty Cycle | — | **90.5%** | — | **95.8%** | `get_kpi_metrics` |
| HW `Avg MXU Busy` (`MXU BF16`) | — | **22.98%** (`2 MXU`: 21.46%) | — | **34.07%** (`2 MXU`: 32.56%) | `get_utilization_viewer` (rank0) |
| HW `HBM Rd+Wr - core 0` | — | **40.65%** (60.1% Rd / 39.9% Wr) | — | **46.79%** (66.3% Rd / 33.7% Wr) | `get_utilization_viewer` (rank0) |
| HW `Vector ALUs` / `Scalar Unit` / `Avg XLU` | — | **25.09% / 3.49% / 9.91%** | — | **28.09% / 2.73% / 11.07%** | `get_utilization_viewer` (rank0) |
| Roofline Efficiency (Lower Bound*) | — | **41.79%** (HBM-bound, 637.45 GiB/s) | — | **38.07%** (HBM-bound, 580.73 GiB/s) | `get_roofline_model` |
| Peak HBM Usage (of 31.24 GiB) | — | **8.47 GiB** (27.11%) | ~27.8 GiB | **23.41 GiB** (74.94%, **−4.4 GiB**) | `get_memory_profile` (rank0/7) |
| XLA Module Launch Count (rank0) | 273 | **87** (**−68.1%**) | 785 | **119** (**−84.8%**) | `query_events_db` (rank0) |
| Inter-Module Idle Gap (rank0) | 8.14 ms | **5.124 ms** (**−37.1%**, 3.61% step) | 18.24 ms | **14.300 ms** (**−21.6%**, 2.21% step) | `query_events_db` (rank0) |
| Eager `grad_accum` `add.2` Time | present | **0.000 ms (eliminated)** | 27.36 ms | **0.000 ms (eliminated)** | `query_events_db` (rank0) |
| `d12` S-Layer Bwd Splash dQ / Mask | 4-slab | **2-slab `bf16[8,2,6,2048,128]` / `s8[1,4,2]`** | N/A (L-only) | 2-slab `bf16[4,2,12,2048,128]` / `s8[1,2,2]` | `query_events_db` (rank0) |

\* **Cost-model blind spot**: Pallas Splash Attention custom calls account for **15.70%** of device self-time on `d12` and **13.88%** on `d24`. XLA's roofline assigns 0 cost-model FLOPs to opaque custom calls (`flops_provenance: mixed`, `derived_flops_fraction: 0.0378` on `d12` and `0.0122` on `d24`), so roofline FLOP/compute figures are **lower bounds**. Both traces were captured without LLO debug info (`get_llo_analysis` returned `UNAVAILABLE: LLO_DATA_ABSENT`), so custom calls are reported as opaque kernel blocks.

---

## 1. Coverage, Memory, and Hardware Counters

### 8-Rank Trace Coverage (Measured)
Every rank (`t1v-n-7034183e-w-0_rank0` through `rank7`) holds a `/device:TPU:0` plane with full `XLA Ops` timelines (counts below sum `count` over `aggregate_xplane_events` on `/device:TPU:` excluding `VF_CHIP_*`, `*COUNTER*`, and `HLO Module:` rows):

- **`d12_bs8_ga2_SSSL_ws4`**: `rank0`–`rank5` = **17,266** ops each; `rank6`–`rank7` = **17,096** ops each. Complete, balanced 8-rank coverage.
- **`d24_bs4_ga4_L_ws4`**: `rank0`–`rank5` = **72,014** ops each; `rank6`–`rank7` = **71,962** ops each. Complete, balanced 8-rank coverage.

### Peak HBM Verification (Measured)
- **`d12`** (`rank0`): **8.47 GiB** / 31.24 GiB (`27.11%` util) = `5.36 GiB` stack reservation + `3.11 GiB` heap allocation (`22.77 GiB` free).
- **`d24`** (`rank0` and `rank7` both verified identical at **23.41 GiB**): **23.41 GiB** / 31.24 GiB (`74.94%` util) = `10.68 GiB` stack reservation + `12.73 GiB` heap allocation (`7.83 GiB` free, `3.51%`–`3.86%` fragmentation).
  - **Finding**: Not only did `d24` stay under the pre-WS4 ~27.8 GiB watermark, **peak HBM dropped by ~4.4 GiB** with in-place `acc_grads` buffer donation and compiled `grad_accum` fusion, leaving **7.83 GiB** of free HBM headroom.

---

## 2. WS4 Verification: XLA Module Launches, Idle Gaps, and Eager `add.2` Elimination

### `d12_bs8_ga2_SSSL_ws4` (Measured on rank0 `TPU:0` `XLA Modules`)
- **Total launches**: **87** (down from **273** pre-WS4, **−68.1%**)
- **Step wall span**: **141.765 ms** (`33.287 ms` → `175.053 ms`); active module time = **136.641 ms**; inter-module idle gap = **5.124 ms** across 86 gaps (max single gap **2.158 ms**), down from **8.14 ms** (**−37.1%**).
- **Eager `grad_accum` `add.2`**: **0 launches / 0.000 ms** — completely eliminated.
- **Module breakdown**:
  - `gpt_fwd_bwd_grad_accum`: **2 launches**, **106.950 ms** (**75.44%**) — `gpt_L497_split0_fwd` (52.741 ms) + `gpt_L497_split1_fwd` (54.210 ms; in-graph `grad_accum` adds only ~1.47 ms on microstep 1).
  - `exposed_reduce_scatter`: **12 launches**, **20.585 ms** (**14.52%**).
  - `exposed_all_gather`: **20 launches**, **6.302 ms** (**4.45%**).
  - `inter_module_idle_gap`: **86 gaps**, **5.124 ms** (**3.61%**).
  - `optimizer_misc_copies_stack_zero`: **31 launches**, **1.598 ms** (**1.13%**).
  - `optimizer_compiled`: **17 launches**, **1.082 ms** (**0.76%**).
  - `exposed_all_reduce`: **5 launches**, **0.125 ms** (**0.09%**).

### `d24_bs4_ga4_L_ws4` (Measured on rank0 `TPU:0` `XLA Modules`)
- **Total launches**: **119** (down from **785** pre-WS4, **−84.8%**)
- **Step wall span**: **645.846 ms** (`34.788 ms` → `680.635 ms`); active module time = **631.546 ms**; inter-module idle gap = **14.300 ms** across 118 gaps (max single gap **2.988 ms**), down from **18.24 ms** (**−21.6%**).
- **Eager `grad_accum` `add.2`**: **0 launches / 0.000 ms** — completely eliminated (down from **27.36 ms** pre-WS4!).
- **Module breakdown**:
  - `gpt_fwd_bwd_grad_accum`: **4 launches**, **494.407 ms** (**76.55%**) — `gpt_L497_split0_fwd` (118.339 ms) + `gpt_L497_split1_fwd` × 3 (376.068 ms, 125.356 ms avg).
  - `exposed_reduce_scatter`: **18 launches**, **90.243 ms** (**13.97%**).
  - `exposed_all_gather`: **32 launches**, **28.517 ms** (**4.42%**).
  - `inter_module_idle_gap`: **118 gaps**, **14.300 ms** (**2.21%**).
  - `optimizer_compiled`: **23 launches**, **9.781 ms** (**1.51%**).
  - `optimizer_misc_copies_stack_zero`: **37 launches**, **8.448 ms** (**1.31%**).
  - `exposed_all_reduce`: **5 launches**, **0.150 ms** (**0.02%**).

---

## 3. WS3 Verification: `d12` S-Layer Backward Splash Attention Shapes

**CONFIRMED**: On `d12_bs8_ga2_SSSL_ws4`, all 18 S-layer backward calls (`splash_mha_dkv_no_residuals`, 9 S-layers × 2 microsteps) now emit **2-slab dQ** and **`s8[1,4,2]`** masks with `block_kv_dkv=1024`:

- **S-layer backward (`splash_mha_dkv_no_residuals`, 18 calls/rank, 11.532 ms total, 640.7 µs/call)**:
  - `xprof_metadata`: `{"block_q_dkv": 512, "block_kv_dkv": 1024, "block_kv_dkv_compute": 512, "q_layout": 1, "k_layout": 1, "v_layout": 1}`
  - **Outputs**: `(bf16[8,2,6,2048,128]{4,3,2,1,0:T(8,128)(2,1)}, bf16[8,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[8,6,2048,128]{3,2,1,0:T(8,128)(2,1)})` -> **2-slab dQ confirmed**!
  - **Mask operands 0 & 1**: `s8[1,4,2]{2,1,0:T(4,128)(4,1)S(1)}` -> **`s8[1,4,2]` confirmed**!
- **L-layer backward (`splash_mha_dkv_no_residuals`, 6 calls/rank, 3.440 ms total, 573.3 µs/call)**:
  - `xprof_metadata`: `{"block_q_dkv": 1024, "block_kv_dkv": 1024, "block_kv_dkv_compute": 512, "q_layout": 1, "k_layout": 1, "v_layout": 1}`
  - **Outputs**: `(bf16[8,2,6,2048,128]{4,3,2,1,0:T(8,128)(2,1)}, bf16[8,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[8,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)})`
  - **Mask operands 0 & 1**: `s8[1,2,2]{2,1,0:T(4,128)(4,1)S(1)}`
- **S-layer forward (`splash_mha_fwd_residuals`, 18 calls/rank, 5.828 ms total, 323.8 µs/call)**: `s8[1,4,2]` masks, outputs `(bf16[8,6,2048,128], f32[8,6,2048,128])`.
- **L-layer forward (`splash_mha_fwd_residuals`, 6 calls/rank, 2.153 ms total, 358.8 µs/call)**: `s8[1,2,2]` masks, outputs `(bf16[8,6,2048,128], f32[8,6,2048,128])`.

On `d24_bs4_ga4_L_ws4` (all L-layers, 24 layers × 4 microsteps = 96 calls/rank):
- **L-layer backward (`splash_mha_dkv_no_residuals`, 96 calls/rank, 55.612 ms total, 579.3 µs/call)**: `block_q_dkv=1024, block_kv_dkv=1024, block_kv_dkv_compute=512`, `s8[1,2,2]` masks, 2-slab dQ `bf16[4,2,12,2048,128]{4,3,2,1,0:T(8,128)(2,1)}`.
- **L-layer forward (`splash_mha_fwd_residuals`, 96 calls/rank, 34.409 ms total, 358.4 µs/call)**: `s8[1,2,2]` masks, outputs `(bf16[4,12,2048,128], f32[4,12,2048,128])`.

---

## 4. Top Remaining Bottleneck Levers (Inferred, Ranked by Share of Step Wall Time)

### `d12_bs8_ga2_SSSL_ws4` (Step Wall Time = 141.765 ms)

| Rank | Lever Kind | Share of Step | Time (ms/rank) | Source Tool | Summary & Next Step |
|---:|---|---:|---:|---|---|
| 1 | `exposed-collective` | **19.06%** | 27.012 ms | `query_events_db` | Exposed ZeRO-2 collectives: `reduce_scatter_tensor` (12 launches, 20.585 ms, 14.52%) + `all_gather_into_tensor` (20 launches, 6.302 ms, 4.45%) + `all_reduce` (5 launches, 0.125 ms, 0.09%), all HBM-bound. **Next step**: Bucket/fuse ZeRO-2 `reduce_scatter` and `all_gather` across parameter groups (or overlap gradient `reduce_scatter` with backward / prefetch `all_gather`). |
| 2 | `kernel-block` | **16.19%** | 22.953 ms | `query_events_db` | Splash Attention Pallas custom calls (`splash_mha_dkv_no_residuals`: 14.972 ms; `splash_mha_fwd_residuals`: 7.981 ms). **Next step**: Capture with `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` to inspect LLO static schedule / VMEM spills before further block-size tuning. |
| 3 | `other` | **11.07%** | 15.692 ms | `query_events_db` | Chunked cross-entropy / `lm_head` fusions (`nanochat/chunked_ce.py`, 291 ops on rank0; top ops `multiply_convert_fusion.5`, `select_add_fusion.3`, `fusion.1645`, `exponential_reduce_fusion.3`). **Next step**: Tune chunk size / fuse logits projection + CE reduction or evaluate Pallas fused linear-CE kernel. |
| 4 | `sharding-overhead` | **8.27%** | 11.729 ms | `get_hlo_op_profile` | `data formatting` (`copy.1`, etc.) across compiled graph and collectives (plus 1.310 ms/rank `copy-done`). **Next step**: Reduce layout retiling around collectives and `as_strided` views in optimizer/grad_accum boundaries. |
| 5 | `host-critical-path` | **3.61%** | 5.124 ms | `query_events_db` | Residual inter-module idle gaps across 86 module transitions (max gap 2.158 ms), mostly between optimizer and collective launches. **Next step**: Fuse optimizer + collective launches into fewer compiled XLA modules (eliminating the remaining 31 `foreach_copy`/`stack`/`zero_` + 17 `optim_*` + 37 collective launches). |

### `d24_bs4_ga4_L_ws4` (Step Wall Time = 645.846 ms)

| Rank | Lever Kind | Share of Step | Time (ms/rank) | Source Tool | Summary & Next Step |
|---:|---|---:|---:|---|---|
| 1 | `exposed-collective` | **18.41%** | 118.910 ms | `query_events_db` | Exposed ZeRO-2 collectives: `reduce_scatter_tensor` (18 launches, 90.243 ms, 13.97%, including 3 × 17.3 ms large reduce-scatters) + `all_gather_into_tensor` (32 launches, 28.517 ms, 4.42%, including 3 × 5.5 ms large all-gathers) + `all_reduce` (5 launches, 0.150 ms). **Next step**: Overlap/bucket ZeRO-2 `reduce_scatter` with backward pass and fuse/coalesce the 55 collective launches. |
| 2 | `kernel-block` | **13.94%** | 90.021 ms | `query_events_db` | L-layer Splash Attention Pallas custom calls (`splash_mha_dkv_no_residuals`: 96 calls, 55.612 ms, 579.3 µs/call; `splash_mha_fwd_residuals`: 96 calls, 34.409 ms, 358.4 µs/call). **Next step**: Re-capture with LLO debug info to check MXU/VMEM bottlenecks in `splash_mha_dkv_no_residuals`. |
| 3 | `sharding-overhead` | **8.48%** | 54.746 ms | `get_hlo_op_profile` | `data formatting` (`copy.1`, `copy.3`, layout retiling across compiled graph and collectives). **Next step**: Coalesce collective buffers / remove `as_strided` layout mismatches between ZeRO-2 collectives and compiled model/optimizer modules. |
| 4 | `other` | **3.74%** | 24.134 ms | `query_events_db` | Chunked cross-entropy / `lm_head` fusions (`nanochat/chunked_ce.py`, 309 ops on rank0). **Next step**: Tune chunking / linear-CE fusion. |
| 5 | `other` | **2.82%** | 18.229 ms | `query_events_db` | Optimizer compute (`optim_*`: 23 launches, 9.781 ms) + misc optimizer copies/stack/zero (37 launches, 8.448 ms). **Next step**: Consolidate optimizer step into a single compiled module. |
| 6 | `host-critical-path` | **2.21%** | 14.300 ms | `query_events_db` | Residual inter-module idle gaps across 118 transitions (max gap 2.988 ms). **Next step**: Fuse remaining 115 non-`gpt` optimizer/collective launches. |

---

## 5. XLA Op Category Breakdown (`get_hlo_op_profile`, Per-Rank Avg)

| Category | `d12` ms/rank | `d12` % | `d24` ms/rank | `d24` % |
|---|---:|---:|---:|---:|
| `convolution fusion` (GEMM/matmul fusions) | 45.728 | 31.27% | 247.082 | 38.06% |
| `loop fusion` | 23.107 | 15.80% | 89.255 | 13.75% |
| `custom-call` (Splash Attention) | 22.989 | 15.72% | 90.123 | 13.88% |
| `IDLE` (capture window incl. gaps) | 17.367 | 11.88% | 44.095 | 6.79% |
| `data formatting` | 11.729 | 8.02% | 54.746 | 8.43% |
| `all-reduce-scatter fusion` | 8.395 | 5.74% | 28.733 | 4.43% |
| `reduce-scatter` | 7.832 | 5.36% | 52.160 | 8.03% |
| `custom fusion` | 4.522 | 3.09% | 21.746 | 3.35% |
| `all-gather` | 4.116 | 2.81% | 19.885 | 3.06% |
| `copy-done` / `async-done` | 1.951 | 1.34% | 6.159 | 0.95% |

Raw tool outputs are saved under:
- `/usr/local/google/home/wwoo/.tpu-agent-suite/runs/20261204T015243Z-45b5fe85bf0e/artifacts/tpu-diagnostics/ws4/d12_bs8_ga2_SSSL_ws4/`
- `/usr/local/google/home/wwoo/.tpu-agent-suite/runs/20261204T015243Z-45b5fe85bf0e/artifacts/tpu-diagnostics/ws4/d24_bs4_ga4_L_ws4/`
