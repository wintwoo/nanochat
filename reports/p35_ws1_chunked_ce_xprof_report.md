# Phase 3.5 Workstream 1 (Chunked CE-2048) — 8-Chip Cloud TPU v6e-8 XProf Analysis Report

- **Profiler**: `xprof 2.24.2` (`/usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/.venv/bin/xprof`)
- **Hardware**: Cloud TPU v6e-8 (`TPU v6 Lite`, 8 chips, 31.24 GiB HBM/chip, peak BF16 946.7 TFLOP/s, peak HBM BW 1,525.5 GiB/s, HBM ridge point 577.96 FLOP/byte)
- **Run ID**: `20261125T222407Z-4005d6c26ba0`
- **Traces Analyzed** (each steady-state steps 10–11, 2 full steps, captured with `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"`):
  1. `d12_bs16_SSSL_ce2048` (`d12`, `bs=16`, `ga=1`, `SSSL`, `NANOCHAT_CHUNKED_CE_SIZE=2048`)
  2. `d12_bs8_ga2_SSSL_ce2048` (`d12`, `bs=8`, `ga=2`, `SSSL`, `NANOCHAT_CHUNKED_CE_SIZE=2048`)
  3. `d24_bs4_ga4_L_ce2048_prof` (`d24`, `bs=4`, `ga=4`, `L`, `NANOCHAT_CHUNKED_CE_SIZE=2048`)

> **Multi-Rank Capture Note**: Because `torchrun --nproc_per_node=8` flushed rank traces 1–3 seconds apart across adjacent timestamp directories (`plugins/profile/<ts>/`), all 8 rank `.xplane.pb` files per run were merged via symlinks into a unified 8-rank session for all-hosts XProf tools (`get_kpi_metrics`, `get_overview`, `get_roofline_model`, `get_hlo_stats`, `get_top_hlo_ops`), while single-host tools (`get_memory_profile`, `get_peak_allocations`, `get_utilization_viewer`, `analyze_async_overlap`, `list_xplane_events`) were run on `rank0` and LLO static analysis (`get_llo_static_analysis`) on the rank holding full LLO debug info (`rank2` for `d12_*`, `rank0` for `d24_*`).

---

## 1. Executive Summary & Core Metrics (8-Rank Coverage, Step Wall Time, HW Utilization, Roofline, Peak HBM)

### 1.1 8-Rank Trace Coverage (Measured)

All 8 ranks (`rank0`–`rank7`, 1 TPU chip per rank, each with `/device:TPU:0`, `SparseCore 0`, `SparseCore 1`) carry complete `XLA Ops` and `Async XLA Ops` timelines across the 2-step capture window:

| Trace | `rank0`–`rank5` XLA Ops / rank | `rank6`–`rank7` XLA Ops / rank | LLO Debug Info Present | Read Duration |
|---|---:|---:|---|---:|
| `d12_bs16_SSSL_ce2048` | 11,040 (`3,456` async) | 10,782 (`3,410` async) | Yes (`rank2`: 296 LLO ops) | 38 s |
| `d12_bs8_ga2_SSSL_ce2048` | 22,008 | 21,750 | Yes (`rank2`: 242 LLO ops) | 54 s |
| `d24_bs4_ga4_L_ce2048_prof` | 83,096 | 83,022 | Yes (`rank0`: 355 LLO ops) | 93 s |

### 1.2 Step Wall Time, HW Counter Utilization, Roofline, and Peak HBM (Measured)

> **Important Cost-Model Caveat**: Pallas Splash Attention `custom-call` ops account for **15.92%** (`d12_bs16`), **15.78%** (`d12_bs8_ga2`), and **13.52%** (`d24_bs4_ga4`) of total device self-time. XLA assigns 0 FLOPs to opaque custom calls, so XLA Roofline `compute_efficiency_percent` and `mxu_utilization_percent` (`0.0%` in `get_kpi_metrics`) are **lower bounds**. Hardware performance counters from `get_utilization_viewer` (which include Pallas Splash kernels, averaged over the whole capture window) provide the true hardware unit utilization below.

| Metric (Source Tool) | `d12 bs16 SSSL CE-2048` | `d12 bs8 ga2 SSSL CE-2048` | `d24 bs4 ga4 L CE-2048` |
|---|---:|---:|---:|
| **Step Wall Time** (`fwd[next]-fwd[0]`, `list_xplane_events`) | **153.73 ms** (span/2: 152.57 ms) | **144.15 ms** (span/2: 144.37 ms) | **648.60 ms** (span/2: 645.95 ms) |
| **Fwd + Bwd Module Time / step** (`list_xplane_events`) | 41.00 + 80.20 = **121.20 ms** | 37.05 + 71.07 = **108.12 ms** | 181.01 + 291.61 = **472.62 ms** |
| **Device Duty Cycle** (`get_kpi_metrics`) | **94.4%** (idle 5.4%) | **90.6%** (idle 9.2%) | **96.0%** (idle 3.8%) |
| **HW MXU Utilization** (`get_utilization_viewer`, rank0) | **22.13%** | **23.08%** | **34.60%** |
| **HW HBM BW Utilization** (`get_utilization_viewer`, rank0) | **53.68%** | **45.71%** | **45.31%** |
| **HW Vector ALU Utilization** (`get_utilization_viewer`, rank0) | **22.92%** | **24.15%** | **26.09%** |
| **HW Scalar Unit / XLU Util** (`get_utilization_viewer`, rank0) | 4.22% / 9.56% | 4.60% / 10.05% | 3.27% / 10.82% |
| **HW VMEM Loads / Stores Util** (`get_utilization_viewer`, rank0) | 17.93% / 20.19% | **20.05% / 22.02%** | 27.17% / 28.28% |
| **HW ICI Read / Write Util** (`get_utilization_viewer`, rank0) | 1.82% / 1.81% | 1.90% / 1.89% | 2.20% / 2.19% |
| **Roofline Bound By** (`get_roofline_model`) | **HBM** | **HBM** | **HBM** |
| **Roofline Efficiency / HBM BW** (`get_roofline_model`) | 50.78% (774.69 GiB/s) | 44.03% (671.64 GiB/s) | 39.85% (607.95 GiB/s) |
| **Roofline OI (All / Bottleneck)** (`get_roofline_model`, ridge 578.0) | 137.89 / **190.07** FLOP/B | 116.91 / **225.11** FLOP/B | 185.21 / **357.58** FLOP/B |
| **Roofline Compute Eff (Lower Bound)** (`get_roofline_model`) | 16.70% | 17.15% | 24.66% |
| **Peak HBM Usage** (`get_memory_profile`, cap 31.24 GiB) | **15.92 GiB** (50.96%) | **9.81 GiB** (31.40%) | **27.77 GiB** (88.89%) |
| **Peak HBM Heap / Stack / Free** (`get_memory_profile`) | 14.04 / 1.88 / **15.32 GiB** | 8.85 / 0.97 / **21.43 GiB** | 25.91 / 1.86 / **3.47 GiB** |
| **vs Unchunked Baseline Peak HBM** | **-13.86 GiB (-46.5%)** vs 29.78 GiB | **-19.97 GiB (-67.1%)** vs 29.78 GiB | **-0.05 GiB (-0.2%)** vs 27.82 GiB |

### 1.3 Why `d12 bs=16` Dropped 13.86 GiB While `d24 bs=4` Dropped Only 0.05 GiB (Measured + Inferred)

- **Measured (`get_peak_allocations`)**:
  - In `d12_bs16`, peak HBM is now **15.92 GiB** (vs 29.78 GiB unchunked baseline). Chunking eliminates the full-batch `[32768, 32768]` `f32` logits + softmax/grad temporaries (~4–12 GiB across fwd/bwd), leaving `gpt_L497_split1_bwd` at `14.86 GiB` (dominated by saved activations: 137×48 MiB = 6.42 GiB + 24×192 MiB = 4.50 GiB).
  - In `d12_bs8_ga2`, halving micro-batch size halves all saved activations too (`gpt_L497_split1_bwd` drops to `7.93 GiB`), bringing total Peak HBM to **9.81 GiB** (21.43 GiB free) AND running **6.2% faster** (144.15 ms vs 153.73 ms)!
  - In `d24_bs4_ga4`, `B*T = 4 × 2048 = 8,192` tokens per micro-step, so unchunked logits `[8192, 32768]` were only 1.0 GiB `f32` — **not** the peak memory watermark. Instead, `get_peak_allocations` shows `gpt_L497_split1_bwd` consumes **19.10 GiB** of saved 24-layer activations (`255×24 MiB = 5.98 GiB`, `49×96 MiB = 4.59 GiB`, `47×36 MiB = 1.65 GiB`, `12×96 MiB = 1.13 GiB`) on top of weights/optimizer/grad-accum buffers (`25.91 GiB` heap total), so peak HBM stays at **27.77 GiB** (vs 27.82 GiB baseline).

---

## 2. Verification of Rolled Chunked CE `while` Loops & Scan Body Breakdown

### 2.1 Rolled XLA `while` Loop & O(1) Chunk Memory Verification (Measured from Full HLO Text)

In **all three traces**, `chunked_lm_head_ce_fwd` and `chunked_lm_head_ce_bwd` compiled cleanly into **rolled XLA `while` loops** (`while.12` in `gpt_L497_split0_fwd`, `while.13` in `gpt_L497_split1_bwd`) with **no unrolling** and **O(1) chunk memory** (`f32[2048, 32768]` = 256 MiB in fwd; `bf16[2048, 32768]` = 128 MiB in bwd):

| Trace | Fwd Loop (`while.12`) | Bwd Loop (`while.13`) | Loop Carried VMEM (`:S(1)`) | Chunk Tensor Shape |
|---|---|---|---|---|
| `d12_bs16_SSSL_ce2048` | `constant(16)` (16 iters × 1 ga = 16/step) | `constant(16)` (16/step) | Fwd: `W: bf16[768,32768]:S(1)` (48 MiB) | `f32[2048,32768]` (fwd) / `bf16[2048,32768]` (bwd) |
| `d12_bs8_ga2_SSSL_ce2048` | `constant(8)` (8 iters × 2 ga = 16/step) | `constant(8)` (16/step) | Fwd: `x: bf16[8,2048,768]:S(1)` & `W: bf16[768,32768]:S(1)`; Bwd: `dx: bf16[8,2048,768]:S(1)` | `f32[2048,32768]` (fwd) / `bf16[2048,32768]` (bwd) |
| `d24_bs4_ga4_L_ce2048_prof` | `constant(4)` (4 iters × 4 ga = 16/step) | `constant(4)` (16/step) | Fwd: `x: bf16[4,2048,1536]:S(1)` (`W` 96 MiB in HBM) | `f32[2048,32768]` (fwd) / `bf16[2048,32768]` (bwd) |

### 2.2 Exact Per-Step HLO Breakdown Inside the Scan Body (Measured from `get_hlo_stats --include_nested=True`, `program_id`-matched)

All times are exact per-step per-rank milliseconds (`total_self_time_us / 16,000` across 8 ranks × 2 steps; 16 chunk iterations/step in all 3 runs):

| Phase / Scan Body HLO Op (`chunked_ce.py`) | Fused Operation | `d12 bs16` (ms/step) | `d12 bs8 ga2` (ms/step) | `d24 bs4 ga4` (ms/step) | Bottleneck & Memory Behavior |
|---|---|---:|---:|---:|---|
| **FWD `fusion.477` / `fusion.1029`** (`:92`) | `x_chunk @ W` + softcap (`tanh`) + `max` reduce | **3.360** (1428 GB/s) | **2.749** (1745 GB/s) | **4.183** (1337 GB/s) | HBM-bound writing `f32[2048,32768]` (256 MiB×16 = 4 GiB/step); `bs8_ga2` is 0.61 ms faster with `x` & `W` in VMEM |
| **FWD `exponential_reduce_fusion.2`** (`:95`) | `sum(exp(logits - max))` | **3.358** (1191 GB/s) | **2.754** (1453 GB/s) | **2.750** (1455 GB/s) | HBM-bound 2nd pass reading `f32[2048,32768]` (4 GiB/step) back from HBM |
| **FWD gather + slice/update** (`gather_offload_async_done`, `dus`, `compare_select`) | SparseCore target gather + chunk `lse`/`loss` store | **0.095** | **0.088** | **<0.01** | Negligible (<0.1 ms/step) |
| **Total Fwd Scan (`while.12`)** | | **6.813 ms** | **5.591 ms** | **6.933 ms** | **4.4% / 3.9% / 1.1%** of step |
| **BWD `multiply_convert_fusion.2`** (`:140`) | Recompute `x @ W` + softcap + `softmax - one_hot` → `bf16[2048,32768]` | **3.242** (863 GB/s, HBM) | **3.210** (871 GB/s, HBM) | **6.654** (540 GB/s, Compute) | Recompute matmul + `tanh`/`exp`/`one_hot` fused into 1 op; Compute-bound at `d24` (`D=1536`) |
| **BWD `select_add_fusion.2`** (`:150`) | `dW_accum += dlogits.T @ x_chunk` (`f32[32768, D]`) | **4.134** (1221 GB/s, HBM) | **4.060** (1243 GB/s, HBM) | **5.989** (1351 GB/s, HBM) | **#1 scan bottleneck in d12**: reads+writes `f32[32768,D]` HBM `dW_accum` on every chunk (3.07 GiB in d12, 6.14 GiB in d24) |
| **BWD `bitcast_dynamic-update-slice_fusion.2`** (`:149`) | `dx_chunk = dlogits @ W.T` + DUS into `dx` | **2.455** (1139 GB/s, HBM) | **2.357** (1187 GB/s, HBM) | **4.138** (868 GB/s, Compute) | `bs8_ga2` keeps `dx` in VMEM (`:S(1)`) |
| **BWD `constant_dynamic-slice_fusion.5/6`** | Slice `lse` / `targets` into VMEM | **0.034** | **0.029** | **<0.01** | Negligible |
| **Total Bwd Scan (`while.13`)** | | **9.865 ms** | **9.657 ms** | **16.781 ms** | **6.4% / 6.7% / 2.6%** of step |
| **Combined Chunked CE (Fwd + Bwd)** | | **16.678 ms (10.8%)** | **15.248 ms (10.6%)** | **23.714 ms (3.7%)** | Clean O(1) memory; HBM-bound on `f32[2048,32768]` round-trip & `dW_accum` RMW |

---

## 3. VMEM (`:S(1)`) Residency Comparison: `d12_bs16_SSSL_ce2048` vs `d12_bs8_ga2_SSSL_ce2048`

Halving micro-batch size from `bs=16` (`48 MiB` per `[16, 2048, 768]` activation) to `bs=8, ga=2` (`24 MiB` per `[8, 2048, 768]` activation) allows XLA's Memory Space Assignment (MSA) to keep substantially more activations in on-chip VMEM (`:S(1)`), cutting `fwd + bwd` module time by **13.08 ms/step** (`121.20 ms → 108.12 ms`) and raising HW VMEM load/store utilization from `17.93%/20.19%` to `20.05%/22.02%` while dropping HW HBM BW utilization from `53.68%` to `45.71%`:

| Region / Op Group (from Full HLO `ENTRY` + `get_hlo_stats`) | `d12 bs16` Out `:S(1)` | `d12 bs8 ga2` Out `:S(1)` | `d12 bs16` Time / step | `d12 bs8 ga2` Time / step | Delta (bs8_ga2 vs bs16) |
|---|---:|---:|---:|---:|---:|
| **All `ENTRY` ops — Fwd** | 1,726 / 2,652 (**65.1%**) | 1,859 / 2,698 (**68.9%**) | 41.00 ms | 37.05 ms | **-3.95 ms** (+3.8 pp VMEM) |
| **All `ENTRY` ops — Bwd** | 2,710 / 4,060 (**66.7%**) | 3,344 / 4,501 (**74.3%**) | 80.20 ms | 71.07 ms | **-9.13 ms** (+7.6 pp VMEM) |
| **Splash Attention (`splash_mha_fwd_residuals.*`) — Fwd** | 0 / 12 (**0.0%**) | 4 / 12 (**33.3%**) | 8.26 ms | 7.63 ms | **-0.63 ms** (+33.3 pp; inputs `:S(1)` 4/6→5/6) |
| **Splash Attention (`splash_mha_dkv_no_residuals.*`) — Bwd** | 6 / 12 (**50.0%**) | 12 / 12 (**100.0%**) | 16.21 ms | 15.67 ms | **-0.54 ms** (+50.0 pp; inputs `:S(1)` 5/9→6/9) |
| **RMSNorm (`[B, 2048, 768]`) — Fwd** | 40 / 54 (**74.1%**) | 42 / 54 (**77.8%**) | 1.48 ms | 0.79 ms | **-0.69 ms** (-46.6% time!) |
| **RMSNorm (`[B, 2048, 768]`) — Bwd** | 13 / 16 (**81.2%**) | 16 / 16 (**100.0%**) | 1.59 ms | 1.19 ms | **-0.40 ms** (+18.8 pp VMEM) |
| **QK-Norm + Fused RoPE (`[B, 2048, 6, 128]`) — Fwd** | 47 / 47 (**100.0%**) | 47 / 47 (**100.0%**) | 2.22 ms | 2.27 ms | +0.05 ms (inputs `:S(1)` 25/47→35/47) |
| **QK-Norm + Fused RoPE (`[B, 2048, 6, 128]`) — Bwd** | 24 / 48 (**50.0%**) | 45 / 48 (**93.8%**) | 4.11 ms | 3.24 ms | **-0.87 ms** (+43.8 pp VMEM!) |
| **RoPE `cos/sin` Table (`bf16[2048,64]`) — Fwd & Bwd** | 1 / 1 (**100.0%**) | 1 / 1 (**100.0%**) | <0.01 ms | <0.01 ms | RoPE arithmetic is fused into QK-norm/QKV fusions |

- **Trade-off**: `bs=8, ga=2` adds **+3.59 ms/step** of host launch gap (`device_idle_gap`: 4.44 ms → 8.03 ms) and **+1.54 ms/step** of eager `tt_jit_add`/`tt_jit_div` grad-accum overhead (`4.25 ms → 5.79 ms`), but the **-13.08 ms/step** VMEM speedup inside `fwd + bwd` still nets **-9.58 ms/step (-6.2%)** wall-clock improvement!

---

## 4. Ranked Remaining Training MFU Bottlenecks (Levers)

### 4.1 `d12` (`d12_bs16_SSSL_ce2048` / `d12_bs8_ga2_SSSL_ce2048`)

| Rank | Kind | Share of Step (`bs16` / `bs8_ga2`) | Measured Time (`bs16` / `bs8_ga2`) | Source Tool | Summary & Next Step |
|---:|---|---:|---:|---|---|
| **1** | `kernel-block` | **16.0% / 16.1%** | 24.47 / 23.30 ms | `get_hlo_stats` | **Pallas Splash Attention (12 layers fwd + bwd)**: Heavy VREG spilling in LLO (64–66 VREGs, 2.50 MiB static spills in fwd, 1.10 MiB in bwd; 38.7% load/store instructions). **Next step**: Tune Splash `block_q`/`block_kv` tile sizes (smaller `block_kv` or `block_q_dkv` to cut VREG pressure below 64 and eliminate spill/fill bundles). |
| **2** | `exposed-collective` | **14.2% / 14.8%** | 21.65 / 21.39 ms | `list_xplane_events` + `get_hlo_stats` | **Unoverlapped ZeRO-2 Collectives** (`reduce_scatter` 14.88 ms + `all_gather` 6.69 ms + `all_reduce` 0.08 ms): Serialized as standalone `tt_jit_distributed.*` modules outside `gpt_L497_split1_bwd` instead of overlapped with backward compute (ICI util is only 1.8%). **Next step**: Overlap gradient `reduce_scatter` with backward passes (bucketed async hooks) and prefetch `all_gather`. |
| **3** | `kernel-block` | **10.9% / 10.6%** | 16.68 / 15.25 ms | `get_hlo_stats` (`--include_nested=True`) | **Chunked CE Scan Body (`while.12` + `while.13`)**: HBM-bound on `f32[2048,32768]` 2-pass logsumexp round-trip (6.72 ms fwd) and 16× `dW_accum` HBM read-modify-write in `select_add_fusion.2` (4.13 ms bwd). **Next step**: Test `CHUNK_SIZE=4096` (halves `dW_accum` RMW traffic from 16× to 8×; 15–21 GiB HBM is free!) or online-softmax / Pallas fused chunked CE kernel to avoid writing `f32[2048,32768]` to HBM. |
| **4** | `host-critical-path` | **5.7% / 9.6%** | 8.69 / 13.82 ms | `list_xplane_events` | **Device Idle Gaps + Unfused Grad-Accum/Zero/Copy** (`idle` 4.44/8.03 ms + `tt_jit_div`/`ones_like`/`foreach_copy` 4.25/5.79 ms across 173–273 module launches/step). **Next step**: Fuse micro-step loop / grad accumulation into a compiled graph or `foreach` kernel. |
| **5** | `other` (HBM-bound fusions) | **~21.5% / ~23.0%** | ~32.9 / 33.1 ms | `get_hlo_stats` + `get_roofline_model` | **HBM-bound Linear/MLP/Elementwise Fusions** (overall `bottleneck_OI` = 190–225 vs 578 ridge point; `d12` `D=768` matmuls have low arithmetic intensity). **Next step**: Use `bs8_ga2` (or fuse micro-steps) to maximize VMEM `:S(1)` residency; larger `D` (as in `d24`) naturally raises OI toward the ridge point. |

### 4.2 `d24_bs4_ga4_L_ce2048_prof` (645.95–648.60 ms/step)

| Rank | Kind | Share of Step | Measured Time / step | Source Tool | Summary & Next Step |
|---:|---|---:|---:|---|---|
| **1** | `exposed-collective` | **15.0%** | **96.70 ms** | `list_xplane_events` + `get_hlo_stats` | **Unoverlapped ZeRO-2 Collectives**: `reduce_scatter` = **67.91 ms** (3 huge 13.58 ms calls + 13× `all-reduce-scatter fusion` 19.75 ms) + `all_gather` = **28.71 ms** + `all_reduce` = 0.08 ms, all serialized outside `bwd` (ICI util only 2.2%). **Next step**: Overlap `reduce_scatter` with backward layers and bucket/prefetch `all_gather`. |
| **2** | `kernel-block` | **13.5%** | **87.44 ms** | `get_hlo_stats` | **Pallas Splash Attention (24 full-causal `L` layers × 4 ga, fwd + bwd)**: LLO reveals **67 VREGs** and **2.30 MiB static spills** (4,224 spill + 5,028 fill bundles) in `splash_mha_dkv_no_residuals.24` and **2.50 MiB spills** in `splash_mha_fwd_residuals.24`. **Next step**: Tune Splash block sizes to eliminate VREG spilling, and evaluate `SSSL` windowing if model quality permits. |
| **3** | `host-critical-path` | **10.3%** | **66.89 ms** | `list_xplane_events` + `get_hlo_stats` | **Unfused Eager Grad-Accum (`ga=4`) + Host Launch Gaps**: **45.30 ms (7.0%)** in hundreds of standalone `tt_jit_add` (29.21 ms across 471 calls/step!), `tt_jit_div` (8.89 ms), `zero_`/`copy` modules + **21.59 ms (3.3%)** device idle gap across 785 XLA module launches/step! **Next step**: Fuse `ga=4` gradient accumulation (or compile the accumulation step / use `foreach_add_` in one compiled graph) — single easiest ~45–55 ms/step win! |
| **4** | `kernel-block` | **3.7%** | **23.71 ms** | `get_hlo_stats` (`--include_nested=True`) | **Chunked CE Scan Body (`while.12` 6.93 ms + `while.13` 16.78 ms)**: `select_add_fusion.2` (`dW_accum` HBM RMW of 192 MiB × 16 = 6.14 GiB) takes 5.99 ms; `multiply_convert_fusion.2` (6.65 ms) and `dx` (4.14 ms) are Compute-bound at `D=1536`. **Next step**: Increase `CHUNK_SIZE` to 4096 (if HBM headroom allows after activation checkpointing) or accumulate `dW` across micro-steps. |
| **5** | `memory-capacity` | **88.9% HBM** | 27.77 / 31.24 GiB | `get_memory_profile` + `get_peak_allocations` | **24-Layer Saved Activations Cap Micro-Batch at `bs=4`**: `gpt_L497_split1_bwd` holds 19.10 GiB of saved activations, forcing `ga=4` (which drives Lever #3). **Next step**: Selective activation checkpointing (e.g., MLP/Attention remat) to enable `bs=8, ga=2`, halving eager grad-accum overhead. |

---

## 5. LLO Static Analysis of Pallas Splash Kernels (Measured via `get_llo_static_analysis`)

LLO debug info was present and readable in all three traces (`rank2` for `d12_*`, `rank0` for `d24_*`). Every analyzed Splash kernel saturates the TPU v6e **64-VREG** file and suffers **multi-megabyte static VREG spilling**:

| Trace & Kernel (`--hlo_op`) | Peak Regs (`VREG` / `SREG` / `VMREG` / `PREG`) | Total Static Spill Bytes | Spill / Fill Bundles | Total Static Instructions | Opcode Mix (`vector` / `load_store` / `matrix` / `crosslane`) | BDI Stalls |
|---|---|---:|---:|---:|---|---|
| `d12_bs16` `splash_mha_fwd_residuals.15` | **64** / 31 / 17 / 8 | **2,625,640 B (2.50 MiB)** (667/687 allocs) | **3,374 / 3,881** | 27,192 | 41.8% / **38.6%** / 14.4% / 3.8% | 0 |
| `d12_bs16` `splash_mha_dkv_no_residuals.14` | **66** / 43 / 18 / 7 | **1,151,148 B (1.10 MiB)** (324/349 allocs) | **577 / 723** | 9,563 | 41.9% / **24.2%** / 22.8% / 2.8% | 0 |
| `d12_bs8_ga2` `splash_mha_fwd_residuals.15` | **64** / 31 / 17 / 7 | **2,625,636 B (2.50 MiB)** (666/680 allocs) | **3,374 / 3,881** | 27,104 | 41.9% / **38.8%** / 14.4% / 3.8% | 0 |
| `d12_bs8_ga2` `splash_mha_dkv_no_residuals.14` | **66** / 37 / 18 / 9 | **1,151,148 B (1.10 MiB)** (324/344 allocs) | **577 / 723** | 9,482 | 42.3% / **24.3%** / 22.9% / 2.8% | 0 |
| `d24_bs4_ga4` `splash_mha_fwd_residuals.24` | **64** / 31 / 17 / 8 | **2,625,652 B (2.50 MiB)** (670/687 allocs) | **3,374 / 3,881** | 27,159 | 41.8% / **38.7%** / 14.4% / 3.8% | 0 |
| `d24_bs4_ga4` `splash_mha_dkv_no_residuals.24` | **67** / 37 / 18 / 7 | **2,416,788 B (2.30 MiB)** (627/645 allocs) | **4,224 / 5,028** | 35,516 | 37.3% / **34.3%** / 24.1% / 3.0% | 0 |

**Interpretation (Inferred)**:
- Across both `d12` and `d24`, `splash_mha_fwd_residuals` spends **38.7%** of its static instructions on `load_store` (vs only **14.4%** `matrix`), driven by 3,374 spill bundles and 3,881 fill bundles at the 64-VREG ceiling.
- In `d24` full-causal `L` layers, `splash_mha_dkv_no_residuals.24` is even heavier (**67 peak VREGs**, **4,224 spill / 5,028 fill bundles**, **34.3% `load_store`**), explaining why Splash alone consumes **87.44 ms/step (13.5%)** of `d24` training time. Tuning Splash tile sizes (`block_q`, `block_kv`, `block_q_dkv`, `block_kv_dkv`) to reduce VREG pressure below 64 is a high-leverage kernel optimization target.

---

## 6. Hot Ops Provenance, Fusion Context, and Custom-Call Shapes

Representative top ops and Pallas custom calls per trace (dispatcher frame resolved past `torch_tpu._internal` wrappers):

- **`splash_mha_fwd_residuals.*`** (`custom-call`, not fused: `fusion: null`, `fused_with: []`):
  - Source: `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:1153` (dispatched via `torch_tpu/_internal/ops/splash_attention.py:288` / `pallas.py:1381`)
  - `d12_bs16` call shapes: operands `s8[1,4,2]{2,1,0:T(4,128)(4,1)S(1)}`, `s8[1,4,2]{2,1,0:T(4,128)(4,1)S(1)}`, `bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}`, `bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}`, `bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}`, `s32[2048,128]{1,0:T(8,128)S(1)}`; outputs `bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}`, `f32[16,6,2048,128]{3,2,1,0:T(8,128)}`.
  - `d12_bs8_ga2` call shapes: `B=8` (`bf16[8,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` in VMEM for Q & K and 4/12 outputs).
  - `d24_bs4_ga4` call shapes: `B=4, H=12` (`bf16[4,12,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}`).
- **`splash_mha_dkv_no_residuals.*`** (`custom-call`, not fused: `fusion: null`, `fused_with: []`):
  - Source: `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py` (dispatched via `torch_tpu/_internal/ops/splash_attention.py`)
  - `d12_bs16` call shapes: outputs `bf16[16,2,6,2048,128]{4,3,2,1,0:T(8,128)(2,1)}`, `bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}`, `bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}`.
- **Chunked CE Scan Fusions** (`chunked_ce.py:92, 95, 140, 149, 150`):
  - `fusion.477` / `fusion.1029` (`convolution fusion`, `fused_with`: `convolution`, `multiply`, `tanh`, `multiply`, `reduce`)
  - `exponential_reduce_fusion.2` (`loop fusion`, `fused_with`: `subtract`, `exponential`, `reduce`)
  - `multiply_convert_fusion.2` (`convolution fusion`, `fused_with`: `convolution`, `multiply`, `tanh`, `multiply`, `subtract`, `exponential`)
  - `select_add_fusion.2` (`convolution fusion`, `fused_with`: `select`, `convolution`, `add`)
  - `bitcast_dynamic-update-slice_fusion.2` (`convolution fusion`, `fused_with`: `convolution`, `convert`, `dynamic-update-slice`)
