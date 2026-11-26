# Cloud TPU v6e XProf Analysis: Phase 3 `d12` Decode Inference & 4-Chip `d24` Training

- **Profiler:** `xprof 2.24.2` (`/usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/.venv/bin/xprof`)
- **Hardware:** Cloud TPU v6e (`TPU v6 Lite`), peak BF16 compute **946,700 GFLOP/s** (`946.7 TFLOP/s`), peak HBM bandwidth **1,525.5 GiB/s** (`1,637.99 GB/s`), HBM ridge point **577.963 FLOP/byte**, HBM capacity **31.24 GiB/chip** (from `get_roofline_model` `device_info` and `get_memory_profile`).
- **Run ID:** `20261120T020727Z-32265c165243`
- **Traces Analyzed (4 sessions):**
  1. **Part A — Trace 1 (`infer d12 B32 Paged-RPA`):** `.xprof_traces_infer_d24/infer_d12_paged_compiled/plugins/profile/session` (1 chip, 15 decode steps, compiled Pallas `ragged_paged_attention`)
  2. **Part A — Trace 2 (`infer d12 B32 Static-SDPA`):** `.xprof_traces_infer_d24/infer_d12_static_sdpa_compiled/plugins/profile/session` (1 chip, 15 decode steps, compiled static-shape masked SDPA)
  3. **Part B — Trace 3 (`d24 bs4 SSSL Splash-512`):** `.xprof_traces_infer_d24/d24_bs4_SSSL_splash_512/plugins/profile/session` (4 chips / 4 ranks, 2 training steps, `SSSL` window pattern, Splash `block=512`)
  4. **Part B — Trace 4 (`d24 bs4 L Splash-1024`):** `.xprof_traces_infer_d24/d24_bs4_L_splash_1024/plugins/profile/session` (4 chips / 4 ranks, 2 training steps, all-`L` full context, Splash `block=1024`)

> **Measured vs. Inferred Separation:** All timings, byte volumes, bandwidths, hardware utilization counters, memory footprints, op occurrence counts, and HLO instructions in this report are **measured** directly from XProf CLI outputs saved under `.xprof_traces_infer_d24/_tool_outputs/`. Root-cause explanations, bottleneck classifications, and optimization projections are explicitly marked **Inferred**.

---

## Executive Summary

### Part A — `d12` `B=32`, `prompt=1024`, `SSSL` Single-Chip Decode Inference

1. **Measured — Why MBU drops to 4.7%–5.4% at `B=32` while TPU HBM is actually 60%–69% saturated:**
   - Across 15 profiled decode steps (`gpt_L580_split3_fwd`), median wall-clock TPOT is **20.194 ms/step** (avg **20.210 ms/step**, active `gpt_L580_split3_fwd` **18.428 ms/step**) for **Paged-RPA** and **17.723 ms/step** (avg **17.735 ms/step**, active **16.028 ms/step**) for **Static-SDPA**.
   - Model minimum HBM traffic per decode step for `d12` (`n_layer=12, n_embd=768, H=H_kv=6, D=128, vocab=32768, SSSL, B=32, context_mid=1152`) is **1,585.45 MB/step** (`792.72 MB` weights + `792.72 MB` active KV read), yielding **4.79% MBU** (Paged-RPA) and **5.46% MBU** (Static-SDPA) against `1,637.99 GB/s` (`1,525.5 GiB/s`) — or **4.91% / 5.59%** against `1.6 TB/s`.
   - Yet XProf measures **60.39% HBM roofline utilization** (`921.26 GiB/s`) and **66.58% hardware HBM counter utilization** (`58.16% Read / 41.84% Write`) for Paged-RPA, and **68.88% HBM roofline utilization** (`1,050.75 GiB/s`) and **65.29% hardware HBM counter utilization** (`57.48% Read / 42.52% Write`) for Static-SDPA.
   - **Inferred root cause (proven directly from HLO):** The ~13× gap between hardware HBM utilization (~65%) and model MBU (~5%), plus the anomalous **~42% HBM write share** (normal decode is >98% HBM reads), is caused by **three full-KV-cache HBM copies on every single decode step**, totaling **14.64 ms/step (72.8% of total trace time, 79.4% of active TPU time; ~19.3 GB/step)** in Paged-RPA and **13.27 ms/step (75.3% of total trace time, 82.7% of active TPU time; ~16.9 GB/step)** in Static-SDPA. By contrast, all 12 layers of transformer matmuls + `lm_head` (`convolution fusion`, 61 ops) take only **0.148 ms/step (0.74%)** in Paged-RPA and **0.152 ms/step (0.86%)** in Static-SDPA.

2. **Measured — Exact verification of `index_copy_` KV-cache updates:**
   - **Yes — the 5D `[12, ...]` stacked KV cache + per-layer slice view mutation (`kv_pages[i]` / `k_cache[i]`, `v_cache[i]`) + non-donated graph I/O forces 3 full copies of the entire KV buffer in HBM every step:**
     - **Copy Pass 1 (Graph entry/exit non-donated copy + layout transpose):**
       - Paged-RPA: `copy.914 = bf16[12,512,128,16,128] copy(%Arg_10.0)` copies the entire **3,072 MiB (3.0 GiB)** `kv_pages` buffer into a second 3,072 MiB allocation every step (**4.445 ms/step, 22.10% of total time, 1,350.0 GB/s**).
       - Static-SDPA: THREE **1,152 MiB** copies — `copy.414` clones `v_cache` (`1.667 ms/step`), `copy.185` transposes `k_cache` `{4,2,3,1,0} -> {4,1,3,2,0}` at entry (`1.657 ms/step`), and `copy.252` transposes `k_cache` back `{4,1,3,2,0} -> {4,2,3,1,0}` before `ROOT tuple.1350` (`1.717 ms/step`), totaling **5.041 ms/step (28.59% of total time)**.
     - **Copy Pass 2 (Per-layer view slice materialization `as_strided.*`):** `flash_attention.py:364` (Paged) and `:313–314` (Static) slice layer `i` out of the 5D base tensor (`slice={[i:i+1], ...}`), copying **256 MiB/layer × 12 = 3.0 GiB/step** in Paged-RPA (**5.200 ms/step, 25.85%**) and **96 MiB × 24 (K+V) = 2.25 GiB/step** in Static-SDPA (**4.111 ms/step, 23.32%**).
     - **Copy Pass 3 (Per-layer view-mutation writeback `constant_dynamic-update-slice_fusion.*`):** The actual 1-token scatter (`fusion.393` in Paged, `estimated_cycles=2616`; `fusion.592` / `dynamic-update-slice.115` in Static, 0.073 ms/step total) IS small and aliased in-place on the 1-layer slice, **but** AOTAutograd then writes the entire updated 256 MiB (or 96 MiB) layer slice back into the 5D `[12, ...]` tensor via `constant_dynamic-update-slice_fusion.*`: **4.983 ms/step (24.78%)** in Paged-RPA and **4.067 ms/step (23.07%)** in Static-SDPA.

3. **Measured — Verification of `nanochat::ragged_paged_attention` Pallas custom calls & why Static-SDPA beat Paged-RPA:**
   - **Yes, all 12 layers fired Pallas RPA custom calls** (`ragged_paged_attention_kernel.12` through `.23`, `occ=15` each), totaling **53.030 ms (3.535 ms/step, 17.58% of total time)**. Trace 2 (Static-SDPA) had **zero** RPA custom calls (`custom-call` = 0.100 ms = 0.04% for argmax/RNG only); its masked SDPA (`convert_reduce_fusion.*`) took **35.810 ms (2.387 ms/step, 13.54%)**.
   - **Inferred why Paged-RPA was slower than Static-SDPA (20.19 ms vs 17.72 ms):**
     1. `rpa_padded_kv_heads(6) = 8` inflates the KV cache by **+33.3%** (`3,072 MiB` vs `2,304 MiB`), increasing all 3 full-buffer copies by +1.37 ms/step.
     2. In `flash_attention.py:385`, `num_kv_pages_per_block=8` with `page_size=128` sets the KV block size to **1,024 tokens**. At `context ≈ 1034–1049`, both `L` layers and `S` layers (`sw=513`, positions `~525..1045`) straddle the 1,024-token block boundary `[0..1023]` and `[1024..2047]`, forcing RPA to read **both 1,024-token blocks (all 2,048 tokens = 256 MiB/layer)** on every `S` and `L` layer alike (~250–260 us/layer uncontended, vs ~192 us/layer for unpadded Static-SDPA).
     3. In layers 4–6 (`t = 9.3–14.0 ms`), all HBM-bound ops in Trace 1 (`as_strided`, `cdus`, and `ragged_paged_attention_kernel.16/.17/.18`) experience a ~1.5×–2.5× HBM bandwidth dip (`1,350 -> 604 GB/s`), inflating layer 6 RPA to **595.1 us** (adding +0.48 ms/step to RPA).
   - **Host critical-path idle:** Both traces stall for **1.59–1.67 ms/step (8.30%–9.02% IDLE)** between `tt_jit_argmax` and `tt_jit_execute_as_strided` / `gpt_L580_split3_fwd` due to blocking per-step `.tolist()` D2H sync, Python row loop, H2D token tensor creation (`engine.py:321–364`), and `_sync_device()` (`infer_bench.py:104`).

---

### Part B — 4-Chip `d24` (1.384B Params, `bs=4/chip`, `T=2048`) Training Comparison

1. **Measured — Splash Attention custom calls fired on all 24 layers in BOTH traces, and `L Splash-1024` beat `SSSL Splash-512`:**
   - Every layer (`transformer.h.0`–`23`) fired `splash_mha_fwd_residuals` (24 calls/step/chip) and fused backward `splash_mha_dkv_no_residuals` (24 calls/step/chip, returning the 3-tuple `(dQ_partial, dK, dV)`).
   - **4-rank mean wall step time (`fwd0 -> fwd1`):** **`d24_bs4_L_splash_1024` = 224.85 ms/step** (range 223.25–227.33 ms) vs **`d24_bs4_SSSL_splash_512` = 229.15 ms/step** (range 226.27–232.95 ms) — **`L Splash-1024` is 4.30 ms/step (-1.88%) faster** while delivering 100% full-context attention across all 24 layers!
   - **Measured Splash Attention time (per chip/step, rank 0):**
     - `SSSL Splash-512`: Forward **8.188 ms** (18 `S` layers @ 309.5 us, 6 `L` layers @ 436.1 us) + Backward `dkv` **16.639 ms** (`S` @ 693.8 us, `L` @ 691.7 us) = **24.826 ms/step** (10.96% of 4-chip trace time).
     - `L Splash-1024`: Forward **8.284 ms** (all 24 `L` layers @ 345.2 us — **21% faster** per full-context layer than `block=512`'s 436.1 us!) + Backward `dkv` **13.869 ms** (all 24 `L` layers @ 577.9 us — **16.6% faster**!) = **22.153 ms/step** (9.95% of 4-chip trace time, **-2.67 ms/step / -10.8% faster**).
   - **Inferred why `block=1024` wins (proven from HLO shapes):** In `SSSL Splash-512`, `operand_layout_constraints` uses a `4×4` block grid (`s8[1,4,4]`), causing `splash_mha_dkv_no_residuals` to emit a **4-way partitioned dQ tensor `bf16[4,4,12,2048,128]` (192 MiB/layer)** that must be written to HBM and reduced — even on `S` layers. In `L Splash-1024`, the `2×2` block grid (`s8[1,2,2]`) emits a **2-way partitioned dQ tensor `bf16[4,2,12,2048,128]` (96 MiB/layer — half the HBM traffic)**, cutting backward pass time by **-3.45 ms/step (-4.18%)** (`82.40 -> 78.95 ms/step`), cutting `loop fusion` bytes by **9.66 GB** over 2 steps, and lifting **hardware MXU utilization from 23.64% to 26.06% (+2.42 pp)**.
2. **Measured — Peak HBM and Utilization:**
   - **Peak HBM (identical across all 4 ranks in both runs):** **27.82 GiB / 31.24 GiB (89.05%)** — Heap **24.64 GiB**, Stack **3.18 GiB**, Free headroom **3.42 GiB** (`fragmentation`: 0.84% SSSL vs 0.58% L).
   - **MXU & HBM Utilization (4-rank hardware counter means from `get_kernel_utilization` + XProf roofline):**
     - `SSSL Splash-512`: Hardware MXU **23.64%** (23.61–23.68%), Roofline Compute Efficiency **20.51%** (lower bound due to Splash custom calls; `get_kpi_metrics` `mxu_utilization_percent` reports `"0.0%"`), Hardware HBM **47.59%** (`59.18% R / 40.82% W`), Roofline HBM **44.37%** (`676.81 GiB/s`), ICI **5.16%**, Vector ALUs **19.62%**, Scalar Unit **3.85%**.
     - `L Splash-1024`: Hardware MXU **26.06%** (26.04–26.07%), Roofline Compute Efficiency **20.57%** (lower bound), Hardware HBM **47.43%** (`59.20% R / 40.80% W`), Roofline HBM **44.81%** (`683.61 GiB/s`), ICI **5.22%**, Vector ALUs **20.87%**, Scalar Unit **2.88%**.
3. **Measured — Dominant Training Bottleneck:**
   - **Unoverlapped ZeRO-2 / DDP Collectives (`reduce_scatter` + `all_gather`)** are the #1 bottleneck in both runs: **55.67 ms/step (24.61% of wall step)** in `SSSL Splash-512` and **59.78 ms/step (26.30%)** in `L Splash-1024`, running as separate synchronous `tt_jit_distributed.*` modules after `gpt_bwd` completes (`0%` overlap with backward compute; average ICI utilization only ~5.2%).
   - **#2 Bottleneck:** Optimizer compute (`optim_L*`: 9.3%) + grad/param marshalling (`foreach_copy`/`stack`: 3.8%) + materialized **`fp32` `[4, 2048, 32768]` (1,024 MiB) logits softcap & cross-entropy** (`gpt.py:553,559`, ~10.5%).

---

## Trace Coverage & Data Quality

All 4 traces hold complete TPU TensorCore (`XLA Ops` + `XLA Modules`) and host timelines; the two 4-chip `d24` traces cover **all 4 chips (ranks 0–3)** symmetrically with identical XLA op counts per rank (zero missing ranks, zero sparse devices). Hardware performance counter rows (`counters_0`) are excluded from `op_event_counts` per protocol.

| Trace | Host / Rank Files | Devices Traced | Devices with Op Events | TensorCore XLA Op Occurrences (excl. counters) | SparseCore Op Occurrences | Steps Captured | Coverage Note |
|---|---|---|---|---:|---:|---:|---|
| 1. `infer d12 B32 Paged-RPA` | `t1v-n-794bc51d-w-0_bs32` (1 file) | `TPU:0`, `cpu:0` | `TPU:0` | 15,225 (43,641 `counters_0` excluded) | 0 | 15 decode steps | Full single-chip decode capture |
| 2. `infer d12 B32 Static-SDPA` | `t1v-n-794bc51d-w-0_bs32` (1 file) | `TPU:0`, `cpu:0` | `TPU:0` | 14,865 (43,641 `counters_0` excluded) | 0 | 15 decode steps | Full single-chip decode capture |
| 3. `d24 bs4 SSSL Splash-512` | `t1v-n-794bc51d-w-0_rank0..3` (4 files) | 4× (`TPU:0`, `SC 0`, `SC 1`, `cpu:0`) | All 4 ranks (TC + SC0 + SC1) | 21,510 per rank (**86,040** total) | 56 SC0 + 56 SC1 per rank | 2 train steps | Complete 4-chip DP capture; balanced across ranks 0–3 |
| 4. `d24 bs4 L Splash-1024` | `t1v-n-794bc51d-w-0_rank0..3` (4 files) | 4× (`TPU:0`, `SC 0`, `SC 1`, `cpu:0`) | All 4 ranks (TC + SC0 + SC1) | 21,510 per rank (**86,040** total) | 56 SC0 + 56 SC1 per rank | 2 train steps | Complete 4-chip DP capture; balanced across ranks 0–3 |

---

## What XProf Cost Models Cannot See (Caveats & Unavailable Signals)

1. **`custom-call` Opaque FLOPs & Bytes (`ragged_paged_attention_kernel`, `splash_mha_*`):**
   - XLA's static cost model assigns **0 FLOPs** (or partial shape-derived FLOPs) to `tpu_custom_call` kernels. In `get_roofline_model` / `get_kpi_metrics`:
     - Trace 1 (`Paged-RPA`): `custom_call_share_pct = 17.58%`, `flops_provenance = "mixed"`, `derived_flops_fraction = 0.0002`, `has_opaque_custom_calls = true`.
     - Trace 2 (`Static-SDPA`): `custom-call` is only `0.04%` (tiny argmax/RNG custom calls), `flops_provenance = "opaque_custom_call"`, `derived_flops_fraction = 0.0`.
     - Trace 3 (`d24 SSSL Splash-512`): `custom_call_share_pct = 10.95%`, `flops_provenance = "mixed"`, `derived_flops_fraction = 0.0351`, `has_opaque_custom_calls = true`.
     - Trace 4 (`d24 L Splash-1024`): `custom-call` = `9.95%` (from `get_hlo_op_profile`), `flops_provenance = "mixed"`, `derived_flops_fraction = 0.0213`, `has_opaque_custom_calls = true`.
   - Therefore, roofline `compute_efficiency_percent` (**20.51%** SSSL / **20.57%** L) is a **lower bound** excluding Pallas Splash attention FLOPs. Hardware counter MXU utilization (`get_kernel_utilization`: **23.64%** SSSL / **26.06%** L) captures true hardware MXU busy cycles including inside Pallas kernels.
2. **`get_kpi_metrics` / `get_overview` `mxu_utilization_percent: "0.0%"` and `step_time_ms: "0.00"`:**
   - All 4 traces lack explicit XProf step-marker annotations (`get_step_trace` returns `status: "NO_DATA"`, `check_host_boundness` returns `status: "INSUFFICIENT_DATA"`, and `get_overview` reports `steptime_ms_average: "0.00"`). Step wall times and phase breakdowns were therefore measured directly from `XLA Modules` timestamps in `query_events_db` and `step_durations_us` in `get_kernel_stats`.
   - `mxu_utilization_percent` in `get_kpi_metrics` reads `"0.0%"` on all 4 traces; real hardware MXU utilization was measured via `get_kernel_utilization` hardware performance counters.
3. **LLO Debug Info Absent (`status: UNAVAILABLE`, `reason: LLO_DATA_ABSENT`):**
   - `get_llo_analysis` returned `UNAVAILABLE / LLO_DATA_ABSENT` on all 4 traces, so Pallas kernels (`ragged_paged_attention_kernel.*` and `splash_mha_*`) are reported as opaque timing blocks without internal VLIW bundle/spill breakdowns.
   - To enable static LLO schedule inspection on a future capture, export `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` strictly before `import jax` (without `--xla_xprof_enable_custom_call_tracing`).

---

## Part A: `d12` `B=32`, `prompt=1024`, `SSSL` Decode Inference Analysis

### A.1 Headline Comparison Table (Measured)

| Metric | Source Tool | Trace 1: `infer d12 B32 Paged-RPA` | Trace 2: `infer d12 B32 Static-SDPA` | Delta (Paged vs Static) |
|---|---|---:|---:|---:|
| Median Wall TPOT (`fwd -> fwd`) | `query_events_db` (`XLA Modules`) | **20.194 ms** (avg 20.210 ms) | **17.723 ms** (avg 17.735 ms) | **+2.471 ms (+13.9%)** |
| Active `gpt_L580_split3_fwd` / step | `query_events_db` (`XLA Modules`) | **18.428 ms** (med 18.408 ms) | **16.028 ms** (med 16.018 ms) | **+2.400 ms (+15.0%)** |
| Total Trace Device Time (15 steps) | `get_roofline_model` | **301.663 ms** | **264.496 ms** | +37.167 ms |
| Device Duty Cycle / IDLE | `get_kpi_metrics`, `get_overview` | **91.7%** / 8.3% (1.67 ms/step) | **91.0%** / 9.0% (1.59 ms/step) | +0.7 pp duty |
| **Model Bandwidth Util (MBU @ 1,638 GB/s)** | Computed (`1.585 GB / TPOT / peak_hbm_bw`) | **4.79%** (4.91% @ 1.6 TB/s) | **5.46%** (5.59% @ 1.6 TB/s) | -0.67 pp |
| **XProf Roofline HBM Utilization** | `get_roofline_model` | **60.39%** (`921.26 GiB/s`) | **68.88%** (`1,050.75 GiB/s`) | -8.49 pp |
| **Hardware Counter HBM Utilization** | `get_kernel_utilization` | **66.58%** (`58.16% R / 41.84% W`) | **65.29%** (`57.48% R / 42.52% W`) | +1.29 pp |
| Hardware Counter MXU / VALU / SALU | `get_kernel_utilization` | **0.57%** / 4.09% / 2.22% | **0.04%** / 6.97% / 2.05% | +0.53 pp MXU |
| Roofline Bound & Operational Intensity | `get_roofline_model` | `HBM` (OI `0.337`, bottleneck OI `0.3635` vs ridge `577.963`) | `HBM` (OI `0.6744`, bottleneck OI `0.7308` vs ridge `577.963`) | Both deeply HBM-bound |
| Peak HBM Usage / Capacity | `get_memory_profile` | **7.58 / 31.24 GiB** (24.26%; heap 6.80, stack 0.77) | **6.63 / 31.24 GiB** (21.22%; heap 5.31, stack 1.32) | +0.95 GiB (due to `H_kv` 6→8 pad) |
| KV Cache Buffer Footprint (`Arg_10`/`11`) | `get_peak_allocations` | `Arg_10.0`: **3,072 MiB** + `copy.914`: **3,072 MiB** | `Arg_10/11`: **2×1,152 MiB** + `copy.*`: **3×1,152 MiB** | 6,144 vs 5,760 MiB KV+copies |
| Custom-Call Time (15 steps / per step) | `get_hlo_stats` | **53.030 ms** (3.535 ms/step, **17.58%**) | **0.100 ms** (0.007 ms/step, **0.04%**) | +52.93 ms (12 RPA kernels fired) |
| Actual Attention Kernel Time / step | `query_events_db` | **3.535 ms/step** (12 × Pallas RPA) | **2.409 ms/step** (`convert_reduce_fusion` + SDPA) | +1.126 ms/step |
| Redundant Full-KV HBM Copies / step | `query_events_db`, `get_hlo_op_profile` | **14.64 ms/step (72.8% of total)** | **13.27 ms/step (75.3% of total)** | +1.37 ms/step |
| Transformer Matmuls (`convolution fusion`) | `get_hlo_op_profile` | **0.148 ms/step (0.74%)** | **0.152 ms/step (0.86%)** | Identical |

### A.2 Exact Decode Step Anatomy (Per Step, Averaged Over 15 Steps)

| Decode Component | Trace 1: Paged-RPA (ms/step) | Share (%) | Trace 2: Static-SDPA (ms/step) | Share (%) | Root Cause in Code / HLO |
|---|---:|---:|---:|---:|---|
| 1. Full-KV Entry/Exit Copies (`copy.*`) | **4.461 ms** (`copy.914`: 4.445) | 22.20% | **5.091 ms** (`copy.252/.414/.185`: 5.041) | 28.87% | Non-donated mutated `Arg_10.0` (3,072 MiB) / `Arg_10/11` (1,152 MiB×2) + K-cache layout round-trip `{4,2,3,1,0}↔{4,1,3,2,0}` |
| 2. Per-Layer KV Slice Copies (`as_strided.*`) | **5.200 ms** (12 × 256 MiB) | 25.85% | **4.111 ms** (24 × 96 MiB) | 23.32% | `gpt.py:601/603` slices `kv_pages[i]` / `k_cache[i], v_cache[i]` from 5D `[12,...]` tensor -> full HBM slice copy (`flash_attention.py:364,313–314`) |
| 3. Per-Layer KV Writeback Copies (`constant_dynamic-update-slice_fusion.*`) | **4.983 ms** (12 × 256 MiB) | 24.78% | **4.067 ms** (24 × 96 MiB) | 23.07% | AOTAutograd functionalizing view-mutation copies updated 1-layer slice back into 5D `[12,...]` base tensor |
| **Subtotal: Redundant Full-KV Copies** | **14.644 ms** | **72.83%** | **13.269 ms** | **75.26%** | **~19.3 GB/step (Paged) / ~16.9 GB/step (Static) of wasted HBM copies (42% HBM writes!)** |
| 4. Attention Execution (RPA vs Masked SDPA) | **3.535 ms** (12 × `ragged_paged_attention_kernel`) | 17.58% | **2.409 ms** (SDPA `convert_reduce_fusion` + softmax) | 13.66% | Paged-RPA pads `H_kv 6→8` & uses `num_kv_pages_per_block=8` (1,024 tok/block -> reads all 2,048 tok on S & L layers!) |
| 5. Device IDLE (Host Sync / Python Loop) | **1.669 ms** (`argmax→as_strided` 1.544 + `→fwd` 0.202) | 8.30% | **1.591 ms** (`argmax→as_strided` 1.450 + `→fwd` 0.215) | 9.02% | Blocking D2H `.tolist()` (`engine.py:321`), Python row loop, H2D `torch.tensor`, `_sync_device()` (`infer_bench.py:104`) |
| 6. All Linear Matmuls (`convolution fusion`) | **0.148 ms** (61 ops: QKV, O, MLP, `lm_head`) | 0.74% | **0.152 ms** (61 ops) | 0.86% | Actual model weights (`f32` cast to `bf16` on the fly) — completely dwarfed by KV copy overhead |
| 7. Actual 1-Token KV Write + Norms/RoPE/Argmax | **0.115 ms** | 0.57% | **0.211 ms** (incl. `dus_1tok` 0.073 ms) | 1.20% | `fusion.393` (2,616 cyc) / `dynamic-update-slice.115` + `tt_jit_argmax` (9.6–9.9 us) + `tt_jit_add` (1.6 us) |
| **Total (15-step avg from roofline / Events DB)** | **20.111 ms** (wall period 20.210 ms) | **100%** | **17.633 ms** (wall period 17.735 ms) | **100%** | — |

### A.3 HLO Proof of Full-Buffer KV Copying (`index_copy_` Verification)

From `get_hlo_neighborhood` and `get_graph_viewer --output_type=short_txt` on `gpt_L580_split3_fwd`:

- **Trace 1 (`infer_d12_paged_compiled`, `program_id=1389751061532838527`):**
  1. `%Arg_10.0 = bf16[12,512,128,16,128]{4,3,2,1,0:T(8,128)(2,1)} parameter(10)` (**3,072 MiB** stacked 12-layer `kv_pages`).
  2. `%copy.914 = bf16[12,512,128,16,128]{4,3,2,1,0:T(8,128)(2,1)} copy(%Arg_10.0)` — identity layout full-buffer clone (**3,072 MiB read + 3,072 MiB write = 6.44 GB/step**, **4.445 ms/step**), required because `Arg_10.0` is returned mutated in `ROOT tuple.689` without XLA input-output buffer donation.
  3. Per layer `i`: `%as_strided.* = bf16[1,512,128,16,128] slice(%constant_dynamic-update-slice_fusion.*), slice={[i:i+1], [0:512], [0:128], [0:16], [0:128]}` — materializes a **256 MiB copy** of layer `i` (**379–827 us/layer**, **5.20 ms/step** total).
  4. Per layer `i`: `%fusion.393 = bf16[32,2048,16,128] fusion(...)` (`aliasing_operands: [0,4]`, `output_window_bounds: [32,1,2,1]`, `estimated_cycles: 2616` ≈ **1.7 us**) performs the actual 1-token write at `pos_idx` in-place on that 256 MiB slice.
  5. Per layer `i`: `%constant_dynamic-update-slice_fusion.* = bf16[12,512,128,16,128] fusion(%prev_cdus, %bitcast_slice)` (`calls=fused_computation.746`, `fused_with=[constant, dynamic-update-slice]`) writes the **entire 256 MiB layer slice** back into the 12-layer buffer (**368–646 us/layer**, **4.98 ms/step** total).

- **Trace 2 (`infer_d12_static_sdpa_compiled`, `program_id=2150250495020331910`):**
  1. `%Arg_10.0` (`k_cache`) and `%Arg_11.0` (`v_cache`): each `bf16[12,32,2048,6,128]{4,2,3,1,0:T(8,128)(2,1)}` (**1,152 MiB** each).
  2. `%copy.185` transposes all 1,152 MiB of `k_cache` from `{4,2,3,1,0}` to `{4,1,3,2,0}` (**1.657 ms/step**); `%copy.414` clones all 1,152 MiB of `v_cache` (**1.667 ms/step**); `%copy.252` transposes mutated `k_cache` back `{4,1,3,2,0} -> {4,2,3,1,0}` before `ROOT tuple.1350` (**1.717 ms/step**).
  3. Per layer `i` (×2 for K and V = 24 ops each): `%as_strided.*` copies **96 MiB** out (**4.11 ms/step**), `%fusion.592` / `%dynamic-update-slice.115` inserts the 1 new token (**0.073 ms/step**), and `%constant_dynamic-update-slice_fusion.*` writes all **96 MiB** back into the 5D base tensor (**4.07 ms/step**).

### A.4 Pallas `ragged_paged_attention` Per-Layer Timing & Block-Size Finding (Trace 1)

| Layer | Window (`SSSL`) | Trace Name | Calls | Total (ms) | Min (us) | P50 (us) | Max (us) | Observation |
|---:|:---:|---|---:|---:|---:|---:|---:|---|
| 0 | S (512) | `ragged_paged_attention_kernel.12` | 15 | 3.773 | 247.7 | 249.2 | 272.3 | Reads full 256 MiB (`2×1024`-tok blocks) |
| 1 | S (512) | `ragged_paged_attention_kernel.13` | 15 | 3.836 | 251.6 | 253.3 | 277.1 | Reads full 256 MiB |
| 2 | S (512) | `ragged_paged_attention_kernel.14` | 15 | 3.901 | 258.2 | 260.3 | 261.5 | Reads full 256 MiB |
| 3 | **L (2048)** | `ragged_paged_attention_kernel.15` | 15 | 3.841 | 252.7 | 255.8 | 258.9 | **Same latency as S layers!** |
| 4 | S (512) | `ragged_paged_attention_kernel.16` | 15 | 4.304 | 279.1 | 285.3 | 300.6 | Start of mid-step HBM BW dip |
| 5 | S (512) | `ragged_paged_attention_kernel.17` | 15 | 5.425 | 349.8 | 359.8 | 376.8 | Mid-step HBM BW dip (`972 GB/s`) |
| 6 | S (512) | `ragged_paged_attention_kernel.18` | 15 | 8.926 | 530.1 | **592.8** | 656.7 | Peak HBM BW dip (`604 GB/s` on concurrent ops) |
| 7 | **L (2048)** | `ragged_paged_attention_kernel.19` | 15 | 3.793 | 251.3 | 252.7 | 256.5 | Recovers to 253 us |
| 8 | S (512) | `ragged_paged_attention_kernel.20` | 15 | 3.738 | 248.1 | 248.8 | 252.0 | Reads full 256 MiB |
| 9 | S (512) | `ragged_paged_attention_kernel.21` | 15 | 3.841 | 250.9 | 252.5 | 286.1 | Reads full 256 MiB |
| 10 | S (512) | `ragged_paged_attention_kernel.22` | 15 | 3.757 | 248.6 | 250.0 | 256.5 | Reads full 256 MiB |
| 11 | **L (2048)** | `ragged_paged_attention_kernel.23` | 15 | 3.797 | 250.7 | 253.4 | 256.1 | **Same latency as S layers!** |
| **Total** | **9S + 3L** | **12 Pallas RPA kernels** | **180** | **53.030** | — | **avg 294.6 us** | — | **3.535 ms/step (17.58% of trace time)** |

**Inferred explanation of identical S vs L latency in RPA:** `flash_attention.py:385` passes `num_kv_pages_per_block = min(pages_per_seq, 8) = 8` with `page_size = 128`, giving a **1,024-token KV block granularity**. At decode steps 10–25 after a 1,024-token prompt (`kv_lens = 1034..1049`), even a 513-token sliding window (`[522..1034]` to `[537..1049]`) straddles both Block 0 (`[0..1023]`) and Block 1 (`[1024..2047]`), forcing the Pallas kernel to DMA all 16 pages (`2,048` tokens = `256 MiB`) per layer on **both `S` and `L` layers** (`256 MiB / 1,016 GiB/s ≈ 252 us`).

### A.5 Ranked Bottleneck Levers — Decode Inference

#### Trace 1: `infer d12 B32 Paged-RPA` (Ranked by Decode Step Share)

| Rank | Kind | Share (%) | Source Tool | Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `other` | **72.83%** | `get_hlo_op_profile`, `query_events_db` | **Redundant full-KV-cache HBM copies (14.64 ms/step, ~19.3 GB/step):** `as_strided` (25.85%) + `constant_dynamic-update-slice_fusion` (24.78%) + `copy.914` (22.20%) caused by mutating views `kv_pages[i]` of a non-donated 5D `[12,...]` tensor via `index_copy_` | Pass 12 separate per-layer `kv_pages` tensors (eliminating `[12,...]` slice/writeback copies) and donate/alias them in-place (or update the 1-token slot inside a Pallas/in-place op without view mutation) |
| 2 | `kernel-block` | **17.58%** | `get_hlo_stats`, `get_kpi_metrics` | **12 × `ragged_paged_attention_kernel.*` (3.535 ms/step):** padded `H_kv 6→8` (+33% KV size) + `num_kv_pages_per_block=8` (1,024 tokens/block) reads all 2,048 tokens on both S and L layers; layers 4–6 also hit a mid-step HBM BW dip (`595 us` on layer 6) | Reduce `num_kv_pages_per_block` from `8` to `2` (256 tokens/block) or `1` (128 tokens/block) in `nanochat/flash_attention.py:385` so S layers skip `[0..512]` and all layers skip empty `[1050..2047]` pages |
| 3 | `host-critical-path` | **8.30%** | `get_overview`, `query_events_db` | **Device IDLE waiting on host (1.67 ms/step):** blocking D2H `next_ids[:, 0].tolist()` (`engine.py:321`), Python row loop, H2D `torch.tensor`, and `_sync_device()` (`infer_bench.py:104`) stall TPU 1.54 ms after `argmax` + 0.20 ms before `fwd` | Keep token sampling and `ids` on TPU across a multi-step compiled decode loop (or async double-buffered host transfer) and avoid per-step `accelerator.synchronize()` in the hot loop |
| 4 | `other` | **0.74%** | `get_hlo_op_profile` | **Transformer matmuls (`convolution fusion`, 0.148 ms/step) read `fp32` weights (`Arg_97.0 = f32[32768,768]` etc.) and cast to `bf16` every step** | After fixing levers #1–#3, cast eval/inference weights to `bfloat16` once at checkpoint load (`model.to(torch.bfloat16)`) to halve weight HBM traffic (~756→~378 MiB) |

#### Trace 2: `infer d12 B32 Static-SDPA` (Ranked by Decode Step Share)

| Rank | Kind | Share (%) | Source Tool | Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `other` | **75.26%** | `get_hlo_op_profile`, `query_events_db` | **Redundant full-KV-cache HBM copies (13.27 ms/step, ~16.9 GB/step):** 3×1,152 MiB `copy.252/.414/.185` (28.87%, incl. `k_cache` layout round-trip `{4,2,3,1,0}↔{4,1,3,2,0}`) + 24×96 MiB `as_strided` (23.32%) + 24×96 MiB `cdus` writeback (23.07%) | Replace stacked 5D `k_cache`/`v_cache` view mutations with 12 donated per-layer tensors stored in XLA's preferred layout, eliminating all 3 copy passes |
| 2 | `recompilation-padding` | **13.66%** | `query_events_db`, `get_hlo_stats` | **Static-shape masked SDPA (`convert_reduce_fusion.*`, 2.41 ms/step)** attends over the full padded `T_max=2048` buffer on all 12 layers (even for 512-token S layers and empty `[1049..2047]` slots) | Switch to fixed/donated per-layer Paged-RPA with smaller `num_kv_pages_per_block` (`1`–`2`) once lever #1 is fixed so empty & out-of-window pages are skipped |
| 3 | `host-critical-path` | **9.02%** | `get_overview`, `query_events_db` | **Device IDLE waiting on host (1.59 ms/step):** `argmax→as_strided` 1.45 ms + `as_strided→fwd` 0.21 ms blocking sync & Python loop | Eliminate per-step `.tolist()` D2H sync and batch multiple decode steps on-device |
| 4 | `other` | **0.86%** | `get_hlo_op_profile` | **Transformer matmuls (`convolution fusion`, 0.152 ms/step)** casting `fp32` weights to `bf16` on the fly | Pre-cast eval weights to `bfloat16` after fixing levers #1–#3 |

### A.6 Category Breakdowns — Part A

#### Trace 1: `infer d12 B32 Paged-RPA` (`get_hlo_op_profile --view=category`)
| Category | Self Time (ms) | Share (%) | Bytes Accessed (GB) | FLOPs (GFLOP) | Ops | Top Op |
|---|---:|---:|---:|---:|---:|---|
| `slice` | 77.979 | 25.85% | 96.637 | 0.000 | 12 | `as_strided.261` |
| `loop fusion` | 75.502 | 25.03% | 97.032 | 0.692 | 257 | `constant_dynamic-update-slice_fusion.3` |
| `data formatting` | 66.963 | 22.20% | 96.985 | 0.000 | 50 | `copy.914` |
| `custom-call` | 53.030 | 17.58% | 96.660 | 0.377 | 42 | `ragged_paged_attention_kernel.18` |
| `IDLE` | 25.037 | 8.30% | 0.000 | 0.000 | 1 | `IDLE` |
| `convolution fusion` | 2.220 | 0.74% | 6.150 | 107.442 | 61 | `multiply_bitcast_fusion` |
| `copy-done` | 0.501 | 0.17% | 2.657 | 0.000 | 100 | `copy-done.1` |
| `custom fusion` | 0.327 | 0.11% | 0.010 | 0.000 | 7 | `gather_fusion.4` |
| `non-fusion elementwise` | 0.069 | 0.02% | 1.911 | 0.319 | 39 | `to_copy.29` |
| `copy-start` | 0.010 | 0.00% | 2.002 | 0.000 | 100 | `copy-start` |
| `async-start` | 0.007 | 0.00% | 3.397 | 0.000 | 72 | `slice-start.66` |
| `async-done` | 0.000 | 0.00% | 3.397 | 0.000 | 72 | `slice-done.61` |
| `broadcast` | 0.000 | 0.00% | 0.000 | 0.000 | 1 | `broadcast.573.seq_buf_idx_ref` |

#### Trace 2: `infer d12 B32 Static-SDPA` (`get_hlo_op_profile --view=category`)
| Category | Self Time (ms) | Share (%) | Bytes Accessed (GB) | FLOPs (GFLOP) | Ops | Top Op |
|---|---:|---:|---:|---:|---:|---|
| `loop fusion` | 97.632 | 36.91% | 109.214 | 109.306 | 217 | `constant_dynamic-update-slice_fusion.19` |
| `data formatting` | 76.364 | 28.87% | 109.584 | 0.000 | 55 | `copy.252` |
| `slice` | 61.670 | 23.32% | 72.478 | 0.000 | 24 | `as_strided.452` |
| `IDLE` | 23.858 | 9.02% | 0.000 | 0.000 | 1 | `IDLE` |
| `convolution fusion` | 2.277 | 0.86% | 6.163 | 107.464 | 61 | `multiply_bitcast_fusion` |
| `dynamic-update-slice` | 1.090 | 0.41% | 0.018 | 0.000 | 12 | `dynamic-update-slice.115` |
| `copy-done` | 0.983 | 0.37% | 2.744 | 0.000 | 100 | `copy-done.173` |
| `custom fusion` | 0.218 | 0.08% | 0.010 | 0.000 | 7 | `gather_fusion.6` |
| `output fusion` | 0.157 | 0.06% | 0.731 | 0.992 | 24 | `select_convert_fusion` |
| `custom-call` | 0.100 | 0.04% | 0.000 | 0.000 | 30 | `custom-call.2` |
| `non-fusion elementwise` | 0.070 | 0.03% | 1.911 | 0.319 | 39 | `to_copy.10` |
| `async-done` | 0.046 | 0.02% | 3.397 | 0.000 | 72 | `slice-done.64` |
| `copy-start` | 0.010 | 0.00% | 1.563 | 0.000 | 100 | `copy-start` |
| `async-start` | 0.006 | 0.00% | 3.397 | 0.000 | 72 | `slice-start.36` |

### A.7 Top 30 Hot Ops & Custom-Call Shapes — Part A

#### Trace 1: `infer d12 B32 Paged-RPA` — Top 30 Ops (`get_hlo_stats` + `get_top_hlo_ops` + `get_graph_viewer`)
| Rank | Trace Name | HLO Op | Category | Self Time (ms) | Share (%) | Occ | Avg (us) | BW (GB/s) | Source (`file:line`) | Fusion | Fused With |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `copy.914` | `copy` | data formatting | 66.669 | 22.10% | 15 | 4444.59 | 1350.0 | `empty in trace` | `null` | `[]` |
| 2 | `as_strided.261` | `slice` | slice | 12.409 | 4.11% | 15 | 827.25 | 604.4 | `nanochat/flash_attention.py:364` | `null` | `[]` |
| 3 | `constant_dynamic-update-slice_fusion.3` | `fusion` | loop fusion | 9.697 | 3.21% | 15 | 646.44 | 773.5 | `nanochat/flash_attention.py:364` | `constant_dynamic-update-slice_fusion.3` | constant, dynamic-update-slice |
| 4 | `ragged_paged_attention_kernel.18` | `custom-call` | custom-call | 8.926 | 2.96% | 15 | 595.06 | 0.0 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `null` | `[]` |
| 5 | `constant_dynamic-update-slice_fusion.2` | `fusion` | loop fusion | 7.852 | 2.60% | 15 | 523.46 | 955.2 | `nanochat/flash_attention.py:364` | `constant_dynamic-update-slice_fusion.2` | constant, dynamic-update-slice |
| 6 | `as_strided.225` | `slice` | slice | 7.713 | 2.56% | 15 | 514.19 | 972.4 | `nanochat/flash_attention.py:364` | `null` | `[]` |
| 7 | `constant_dynamic-update-slice_fusion.4` | `fusion` | loop fusion | 6.894 | 2.29% | 15 | 459.57 | 1088.0 | `nanochat/flash_attention.py:364` | `constant_dynamic-update-slice_fusion.4` | constant, dynamic-update-slice |
| 8 | `as_strided.181` | `slice` | slice | 6.169 | 2.04% | 15 | 411.24 | 1215.8 | `nanochat/flash_attention.py:364` | `null` | `[]` |
| 9 | `as_strided.0` | `slice` | slice | 5.904 | 1.96% | 15 | 393.63 | 1270.2 | `nanochat/flash_attention.py:364` | `null` | `[]` |
| 10 | `as_strided.21` | `slice` | slice | 5.848 | 1.94% | 15 | 389.84 | 1282.6 | `nanochat/flash_attention.py:364` | `null` | `[]` |
| 11 | `constant_dynamic-update-slice_fusion.6` | `fusion` | loop fusion | 5.785 | 1.92% | 15 | 385.64 | 1296.5 | `nanochat/flash_attention.py:364` | `constant_dynamic-update-slice_fusion.6` | constant, dynamic-update-slice |
| 12 | `as_strided.385` | `slice` | slice | 5.752 | 1.91% | 15 | 383.48 | 1303.9 | `nanochat/flash_attention.py:364` | `null` | `[]` |
| 13 | `as_strided.65` | `slice` | slice | 5.727 | 1.90% | 15 | 381.78 | 1309.7 | `nanochat/flash_attention.py:364` | `null` | `[]` |
| 14 | `as_strided.101` | `slice` | slice | 5.713 | 1.89% | 15 | 380.88 | 1312.7 | `nanochat/flash_attention.py:364` | `null` | `[]` |
| 15 | `as_strided.145` | `slice` | slice | 5.695 | 1.89% | 15 | 379.70 | 1316.8 | `nanochat/flash_attention.py:364` | `null` | `[]` |
| 16 | `as_strided.421` | `slice` | slice | 5.688 | 1.89% | 15 | 379.22 | 1318.5 | `nanochat/flash_attention.py:364` | `null` | `[]` |
| 17 | `as_strided.305` | `slice` | slice | 5.682 | 1.88% | 15 | 378.81 | 1319.9 | `nanochat/flash_attention.py:364` | `null` | `[]` |
| 18 | `constant_dynamic-update-slice_fusion.11` | `fusion` | loop fusion | 5.680 | 1.88% | 15 | 378.68 | 1320.4 | `nanochat/flash_attention.py:364` | `constant_dynamic-update-slice_fusion.11` | constant, dynamic-update-slice |
| 19 | `as_strided.341` | `slice` | slice | 5.679 | 1.88% | 15 | 378.57 | 1320.7 | `nanochat/flash_attention.py:364` | `null` | `[]` |
| 20 | `constant_dynamic-update-slice_fusion.8` | `fusion` | loop fusion | 5.629 | 1.87% | 15 | 375.25 | 1332.5 | `nanochat/flash_attention.py:364` | `constant_dynamic-update-slice_fusion.8` | constant, dynamic-update-slice |
| 21 | `constant_dynamic-update-slice_fusion.9` | `fusion` | loop fusion | 5.563 | 1.84% | 15 | 370.88 | 1348.2 | `nanochat/flash_attention.py:364` | `constant_dynamic-update-slice_fusion.9` | constant, dynamic-update-slice |
| 22 | `constant_dynamic-update-slice_fusion.10` | `fusion` | loop fusion | 5.544 | 1.84% | 15 | 369.60 | 1352.8 | `nanochat/flash_attention.py:364` | `constant_dynamic-update-slice_fusion.10` | constant, dynamic-update-slice |
| 23 | `constant_dynamic-update-slice_fusion.1` | `fusion` | loop fusion | 5.530 | 1.83% | 15 | 368.63 | 1356.4 | `nanochat/flash_attention.py:364` | `constant_dynamic-update-slice_fusion.1` | constant, dynamic-update-slice |
| 24 | `constant_dynamic-update-slice_fusion.7` | `fusion` | loop fusion | 5.528 | 1.83% | 15 | 368.56 | 1356.6 | `nanochat/flash_attention.py:364` | `constant_dynamic-update-slice_fusion.7` | constant, dynamic-update-slice |
| 25 | `constant_dynamic-update-slice_fusion.5` | `fusion` | loop fusion | 5.522 | 1.83% | 15 | 368.13 | 1358.2 | `nanochat/flash_attention.py:364` | `constant_dynamic-update-slice_fusion.5` | constant, dynamic-update-slice |
| 26 | `constant_dynamic-update-slice_fusion` | `fusion` | loop fusion | 5.521 | 1.83% | 15 | 368.07 | 1358.4 | `nanochat/flash_attention.py:364` | `constant_dynamic-update-slice_fusion` | constant, dynamic-update-slice |
| 27 | `ragged_paged_attention_kernel.17` | `custom-call` | custom-call | 5.425 | 1.80% | 15 | 361.68 | 0.0 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `null` | `[]` |
| 28 | `ragged_paged_attention_kernel.16` | `custom-call` | custom-call | 4.304 | 1.43% | 15 | 286.91 | 0.0 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `null` | `[]` |
| 29 | `ragged_paged_attention_kernel.14` | `custom-call` | custom-call | 3.900 | 1.29% | 15 | 260.03 | 0.0 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `null` | `[]` |
| 30 | `ragged_paged_attention_kernel.21` | `custom-call` | custom-call | 3.841 | 1.27% | 15 | 256.08 | 0.0 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `null` | `[]` |

#### Trace 1: All 12 `ragged_paged_attention_kernel` Custom Calls & Call Shapes
| Rank | Custom-Call Trace Name | Occ | Total (ms) | Avg (us) | Source (`file:line`) | Operands (`dtype[dims]{layout}`) | Outputs (`dtype[dims]{layout}`) |
|---:|---|---:|---:|---:|---|---|---|
| 4 | `ragged_paged_attention_kernel.18` | 15 | 8.926 | 595.06 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `s32[32]{0}`, `s32[32,16]{1,0}`, `s32[33]{0}`, `s32[2]{0}`, `s32[1]{0}`, `bf16[32,8,128]{2,1,0}`, `bf16[512,128,16,128]{3,2,1,0}` | `bf16[32,8,128]{2,1,0:T(8,128)(2,1)S(1)}` |
| 27 | `ragged_paged_attention_kernel.17` | 15 | 5.425 | 361.68 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `s32[32]{0}`, `s32[32,16]{1,0}`, `s32[33]{0}`, `s32[2]{0}`, `s32[1]{0}`, `bf16[32,8,128]{2,1,0}`, `bf16[512,128,16,128]{3,2,1,0}` | `bf16[32,8,128]{2,1,0:T(8,128)(2,1)S(1)}` |
| 28 | `ragged_paged_attention_kernel.16` | 15 | 4.304 | 286.91 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `s32[32]{0}`, `s32[32,16]{1,0}`, `s32[33]{0}`, `s32[2]{0}`, `s32[1]{0}`, `bf16[32,8,128]{2,1,0}`, `bf16[512,128,16,128]{3,2,1,0}` | `bf16[32,8,128]{2,1,0:T(8,128)(2,1)S(1)}` |
| 29 | `ragged_paged_attention_kernel.14` | 15 | 3.900 | 260.03 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `s32[32]{0}`, `s32[32,16]{1,0}`, `s32[33]{0}`, `s32[2]{0}`, `s32[1]{0}`, `bf16[32,8,128]{2,1,0}`, `bf16[512,128,16,128]{3,2,1,0}` | `bf16[32,8,128]{2,1,0:T(8,128)(2,1)S(1)}` |
| 30 | `ragged_paged_attention_kernel.21` | 15 | 3.841 | 256.08 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `s32[32]{0}`, `s32[32,16]{1,0}`, `s32[33]{0}`, `s32[2]{0}`, `s32[1]{0}`, `bf16[32,8,128]{2,1,0}`, `bf16[512,128,16,128]{3,2,1,0}` | `bf16[32,8,128]{2,1,0:T(8,128)(2,1)S(1)}` |
| 31 | `ragged_paged_attention_kernel.15` | 15 | 3.841 | 256.07 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `s32[32]{0}`, `s32[32,16]{1,0}`, `s32[33]{0}`, `s32[2]{0}`, `s32[1]{0}`, `bf16[32,8,128]{2,1,0}`, `bf16[512,128,16,128]{3,2,1,0}` | `bf16[32,8,128]{2,1,0:T(8,128)(2,1)S(1)}` |
| 32 | `ragged_paged_attention_kernel.13` | 15 | 3.835 | 255.69 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `s32[32]{0}`, `s32[32,16]{1,0}`, `s32[33]{0}`, `s32[2]{0}`, `s32[1]{0}`, `bf16[32,8,128]{2,1,0}`, `bf16[512,128,16,128]{3,2,1,0}` | `bf16[32,8,128]{2,1,0:T(8,128)(2,1)S(1)}` |
| 33 | `ragged_paged_attention_kernel.23` | 15 | 3.797 | 253.15 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `s32[32]{0}`, `s32[32,16]{1,0}`, `s32[33]{0}`, `s32[2]{0}`, `s32[1]{0}`, `bf16[32,8,128]{2,1,0}`, `bf16[512,128,16,128]{3,2,1,0}` | `bf16[32,8,128]{2,1,0:T(8,128)(2,1)S(1)}` |
| 34 | `ragged_paged_attention_kernel.19` | 15 | 3.793 | 252.87 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `s32[32]{0}`, `s32[32,16]{1,0}`, `s32[33]{0}`, `s32[2]{0}`, `s32[1]{0}`, `bf16[32,8,128]{2,1,0}`, `bf16[512,128,16,128]{3,2,1,0}` | `bf16[32,8,128]{2,1,0:T(8,128)(2,1)S(1)}` |
| 35 | `ragged_paged_attention_kernel.12` | 15 | 3.773 | 251.51 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `s32[32]{0}`, `s32[32,16]{1,0}`, `s32[33]{0}`, `s32[2]{0}`, `s32[1]{0}`, `bf16[32,8,128]{2,1,0}`, `bf16[512,128,16,128]{3,2,1,0}` | `bf16[32,8,128]{2,1,0:T(8,128)(2,1)S(1)}` |
| 36 | `ragged_paged_attention_kernel.22` | 15 | 3.757 | 250.44 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `s32[32]{0}`, `s32[32,16]{1,0}`, `s32[33]{0}`, `s32[2]{0}`, `s32[1]{0}`, `bf16[32,8,128]{2,1,0}`, `bf16[512,128,16,128]{3,2,1,0}` | `bf16[32,8,128]{2,1,0:T(8,128)(2,1)S(1)}` |
| 37 | `ragged_paged_attention_kernel.20` | 15 | 3.738 | 249.21 | `<venv>/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899` | `s32[32]{0}`, `s32[32,16]{1,0}`, `s32[33]{0}`, `s32[2]{0}`, `s32[1]{0}`, `bf16[32,8,128]{2,1,0}`, `bf16[512,128,16,128]{3,2,1,0}` | `bf16[32,8,128]{2,1,0:T(8,128)(2,1)S(1)}` |

#### Trace 2: `infer d12 B32 Static-SDPA` — Top 30 Ops (`get_hlo_stats` + `get_top_hlo_ops` + `get_graph_viewer`)
| Rank | Trace Name | HLO Op | Category | Self Time (ms) | Share (%) | Occ | Avg (us) | BW (GB/s) | Source (`file:line`) | Fusion | Fused With |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `copy.252` | `copy` | data formatting | 25.749 | 9.74% | 15 | 1716.63 | 1310.7 | `empty in trace` | `null` | `[]` |
| 2 | `copy.414` | `copy` | data formatting | 25.004 | 9.45% | 15 | 1666.95 | 1349.8 | `empty in trace` | `null` | `[]` |
| 3 | `copy.185` | `copy` | data formatting | 24.858 | 9.40% | 15 | 1657.19 | 1357.7 | `empty in trace` | `null` | `[]` |
| 4 | `constant_dynamic-update-slice_fusion.19` | `fusion` | loop fusion | 5.229 | 1.98% | 15 | 348.62 | 537.8 | `nanochat/flash_attention.py:314` | `constant_dynamic-update-slice_fusion.19` | constant, dynamic-update-slice |
| 5 | `as_strided.452` | `slice` | slice | 4.935 | 1.87% | 15 | 329.01 | 569.9 | `nanochat/flash_attention.py:313` | `null` | `[]` |
| 6 | `constant_dynamic-update-slice_fusion` | `fusion` | loop fusion | 4.542 | 1.72% | 15 | 302.81 | 619.2 | `nanochat/flash_attention.py:313` | `constant_dynamic-update-slice_fusion` | constant, dynamic-update-slice |
| 7 | `as_strided.466` | `slice` | slice | 3.899 | 1.47% | 15 | 259.93 | 721.4 | `nanochat/flash_attention.py:314` | `null` | `[]` |
| 8 | `constant_dynamic-update-slice_fusion.1` | `fusion` | loop fusion | 3.728 | 1.41% | 15 | 248.51 | 754.5 | `nanochat/flash_attention.py:314` | `constant_dynamic-update-slice_fusion.1` | constant, dynamic-update-slice |
| 9 | `as_strided.405` | `slice` | slice | 3.518 | 1.33% | 15 | 234.54 | 799.4 | `nanochat/flash_attention.py:313` | `null` | `[]` |
| 10 | `as_strided.491` | `slice` | slice | 3.488 | 1.32% | 15 | 232.56 | 806.3 | `nanochat/flash_attention.py:314` | `null` | `[]` |
| 11 | `constant_dynamic-update-slice_fusion.2` | `fusion` | loop fusion | 3.289 | 1.24% | 15 | 219.27 | 855.1 | `nanochat/flash_attention.py:313` | `constant_dynamic-update-slice_fusion.2` | constant, dynamic-update-slice |
| 12 | `as_strided.419` | `slice` | slice | 3.046 | 1.15% | 15 | 203.09 | 923.2 | `nanochat/flash_attention.py:314` | `null` | `[]` |
| 13 | `convert_reduce_fusion` | `fusion` | loop fusion | 2.885 | 1.09% | 15 | 192.33 | 491.5 | `empty in trace` | `convert_reduce_fusion` | bitcast, broadcast, constant, convert, multiply, reduce, reduce-precision |
| 14 | `constant_dynamic-update-slice_fusion.3` | `fusion` | loop fusion | 2.850 | 1.08% | 15 | 189.99 | 986.9 | `nanochat/flash_attention.py:314` | `constant_dynamic-update-slice_fusion.3` | constant, dynamic-update-slice |
| 15 | `as_strided.366` | `slice` | slice | 2.695 | 1.02% | 15 | 179.68 | 1043.5 | `nanochat/flash_attention.py:313` | `null` | `[]` |
| 16 | `constant_dynamic-update-slice_fusion.4` | `fusion` | loop fusion | 2.579 | 0.97% | 15 | 171.91 | 1090.7 | `nanochat/flash_attention.py:313` | `constant_dynamic-update-slice_fusion.4` | constant, dynamic-update-slice |
| 17 | `as_strided.380` | `slice` | slice | 2.499 | 0.94% | 15 | 166.59 | 1125.5 | `nanochat/flash_attention.py:314` | `null` | `[]` |
| 18 | `as_strided.247` | `slice` | slice | 2.461 | 0.93% | 15 | 164.04 | 1143.0 | `nanochat/flash_attention.py:314` | `null` | `[]` |
| 19 | `constant_dynamic-update-slice_fusion.11` | `fusion` | loop fusion | 2.416 | 0.91% | 15 | 161.07 | 1164.1 | `nanochat/flash_attention.py:313` | `constant_dynamic-update-slice_fusion.11` | constant, dynamic-update-slice |
| 20 | `convert_reduce_fusion.13` | `fusion` | loop fusion | 2.393 | 0.90% | 15 | 159.57 | 592.4 | `empty in trace` | `convert_reduce_fusion.13` | bitcast, broadcast, constant, convert, multiply, reduce, reduce-precision |
| 21 | `constant_dynamic-update-slice_fusion.6` | `fusion` | loop fusion | 2.366 | 0.89% | 15 | 157.73 | 1188.7 | `nanochat/flash_attention.py:314` | `constant_dynamic-update-slice_fusion.6` | constant, dynamic-update-slice |
| 22 | `constant_dynamic-update-slice_fusion.13` | `fusion` | loop fusion | 2.349 | 0.89% | 15 | 156.63 | 1197.1 | `nanochat/flash_attention.py:314` | `constant_dynamic-update-slice_fusion.13` | constant, dynamic-update-slice |
| 23 | `as_strided.194` | `slice` | slice | 2.332 | 0.88% | 15 | 155.44 | 1206.3 | `nanochat/flash_attention.py:313` | `null` | `[]` |
| 24 | `as_strided.319` | `slice` | slice | 2.317 | 0.88% | 15 | 154.45 | 1214.0 | `nanochat/flash_attention.py:313` | `null` | `[]` |
| 25 | `as_strided.233` | `slice` | slice | 2.291 | 0.87% | 15 | 152.72 | 1227.8 | `nanochat/flash_attention.py:313` | `null` | `[]` |
| 26 | `constant_dynamic-update-slice_fusion.14` | `fusion` | loop fusion | 2.277 | 0.86% | 15 | 151.79 | 1235.3 | `nanochat/flash_attention.py:313` | `constant_dynamic-update-slice_fusion.14` | constant, dynamic-update-slice |
| 27 | `as_strided.208` | `slice` | slice | 2.270 | 0.86% | 15 | 151.36 | 1238.8 | `nanochat/flash_attention.py:314` | `null` | `[]` |
| 28 | `as_strided.333` | `slice` | slice | 2.238 | 0.85% | 15 | 149.18 | 1256.9 | `nanochat/flash_attention.py:314` | `null` | `[]` |
| 29 | `constant_dynamic-update-slice_fusion.7` | `fusion` | loop fusion | 2.230 | 0.84% | 15 | 148.67 | 1261.2 | `nanochat/flash_attention.py:313` | `constant_dynamic-update-slice_fusion.7` | constant, dynamic-update-slice |
| 30 | `as_strided.147` | `slice` | slice | 2.179 | 0.82% | 15 | 145.30 | 1290.5 | `nanochat/flash_attention.py:313` | `null` | `[]` |

---

## Part B: 4-Chip `d24` (1.384B Params, `bs=4/chip`, `T=2048`) Training Analysis

### B.1 Headline Comparison Table (Measured Across All 4 Ranks)

| Metric | Source Tool | Trace 3: `d24 bs4 SSSL Splash-512` | Trace 4: `d24 bs4 L Splash-1024` | Delta (L-1024 vs SSSL-512) |
|---|---|---:|---:|---:|
| **4-Rank Mean Wall Step Time (`fwd0→fwd1`)** | `query_events_db` (ranks 0–3) | **229.15 ms** (226.27–232.95 ms) | **224.85 ms** (223.25–227.33 ms) | **-4.30 ms (-1.88% faster)** |
| **4-Rank Mean `gpt_L492_split0_fwd` / step** | `query_events_db` (8 calls) | **46.98 ms** (46.91–47.07 ms) | **47.02 ms** (46.93–47.10 ms) | +0.04 ms (+0.08%) |
| **4-Rank Mean `gpt_L492_split1_bwd` / step** | `query_events_db` (8 calls) | **82.40 ms** (82.23–83.03 ms) | **78.95 ms** (78.62–79.46 ms) | **-3.45 ms (-4.18% faster)** |
| Total 4-Chip Trace Time (2 steps × 4 chips) | `get_roofline_model` | **1,816.38 ms** | **1,785.16 ms** | **-31.22 ms (-1.72%)** |
| Device Duty Cycle (Combined / Per-Rank) | `get_kpi_metrics` | **95.5%** (94.8%–96.0%) | **95.6%** (95.2%–96.1%) | +0.1 pp |
| **Hardware Counter MXU Utilization (4-rank mean)** | `get_kernel_utilization` (ranks 0–3) | **23.64%** (23.61%–23.68%) | **26.06%** (26.04%–26.07%) | **+2.42 pp (+10.2% rel)** |
| Roofline Compute Efficiency *(lower bound)* | `get_roofline_model` | **20.51%** (`194.12 TFLOP/s`*) | **20.57%** (`194.74 TFLOP/s`*) | +0.06 pp |
| `get_kpi_metrics` `mxu_utilization_percent` | `get_kpi_metrics` | `"0.0%"` *(unpopulated in overview)* | `"0.0%"` *(unpopulated in overview)* | Use HW counters above |
| **Hardware Counter HBM Utilization (4-rank mean)** | `get_kernel_utilization` (ranks 0–3) | **47.59%** (`59.18% R / 40.82% W`) | **47.43%** (`59.20% R / 40.80% W`) | -0.16 pp |
| **Roofline HBM Utilization & Achieved BW** | `get_roofline_model` | **44.37%** (`676.81 GiB/s`) | **44.81%** (`683.61 GiB/s`) | +0.44 pp (+6.8 GiB/s) |
| Roofline Bound & Operational Intensity | `get_roofline_model` | `HBM` (OI `175.06`, bottleneck OI `267.12` < ridge `577.963`) | `HBM` (OI `173.43`, bottleneck OI `265.31` < ridge `577.963`) | Both HBM-bound overall |
| Hardware Counter ICI / VALU / SALU (4-rank mean) | `get_kernel_utilization` | **5.16%** / **19.62%** / **3.85%** | **5.22%** / **20.87%** / **2.88%** | +1.25 pp VALU, -0.97 pp SALU |
| **Peak HBM / 31.24 GiB Capacity (all 4 ranks)** | `get_memory_profile` (ranks 0–3) | **27.82 / 31.24 GiB (89.05%)** | **27.82 / 31.24 GiB (89.05%)** | **0.00 GiB (identical)** |
| Peak HBM Heap / Stack / Free / Frag | `get_memory_profile` (ranks 0–3) | 24.64 / 3.18 / **3.42 GiB** / 0.84% | 24.64 / 3.18 / **3.42 GiB** / 0.58% | -0.26 pp fragmentation |
| **Splash Attention Custom Calls (rank 0, per step)** | `query_events_db` (`XLA Ops`) | **24.826 ms/step** (10.96% of 4-chip time) | **22.153 ms/step** (9.95% of 4-chip time) | **-2.673 ms/step (-10.8% faster)** |
| — `splash_mha_fwd_residuals` (24 layers/step) | `query_events_db` | **8.188 ms/step** (`S`: 309.5 us, `L`: 436.1 us) | **8.284 ms/step** (all `L`: **345.2 us**) | +0.096 ms/step (-21% per L layer) |
| — `splash_mha_dkv_no_residuals` (24 layers/step) | `query_events_db` | **16.639 ms/step** (`S`: 693.8 us, `L`: 691.7 us) | **13.869 ms/step** (all `L`: **577.9 us**) | **-2.770 ms/step (-16.6% faster)** |

*\*Note: `measured_flop_rate_gflops` in `get_roofline_model` excludes opaque FLOPs inside Pallas Splash Attention custom calls (`has_opaque_custom_calls=true`).*

### B.2 Complete Training Step Breakdown (Rank 0 Step 0 Wall Window + 4-Rank Active Means)

| Step Phase (Logical Module Group) | `d24 SSSL Splash-512` Step 0 (Rank 0) | Share (%) | `d24 L Splash-1024` Step 0 (Rank 0) | Share (%) | 4-Rank Avg Active / Step (SSSL vs L) |
|---|---:|---:|---:|---:|---|
| Backward (`gpt_L492_split1_bwd`) | **82.232 ms** | 36.34% | **79.456 ms** | 34.95% | **82.40 ms** vs **78.95 ms** (**-3.45 ms**) |
| Forward (`gpt_L492_split0_fwd`) | **46.911 ms** | 20.73% | **46.972 ms** | 20.66% | **46.98 ms** vs **47.02 ms** (+0.04 ms) |
| Collective: `reduce_scatter` (unoverlapped!) | **29.588 ms** | 13.08% | **33.316 ms** | 14.66% | **31.13 ms** vs **30.54 ms** (-0.59 ms) |
| Collective: `all_gather` (unoverlapped!) | **26.045 ms** | 11.51% | **26.423 ms** | 11.62% | **26.20 ms** vs **26.33 ms** (+0.13 ms) |
| Optimizer compute (`optim_L133_split8/9/10`, `optim_L46`) | **21.129 ms** | 9.34% | **21.129 ms** | 9.29% | **21.15 ms** vs **21.14 ms** (identical) |
| Device IDLE (inter-module host dispatch / sync gaps) | **8.870 ms** | 3.92% | **8.536 ms** | 3.75% | ~9.8 ms vs ~9.4 ms |
| Grad/Param marshalling (`foreach_copy`, `stack`, `copy`) | **8.516 ms** | 3.76% | **8.530 ms** | 3.75% | **8.52 ms** vs **8.53 ms** (identical) |
| Other tiny JIT modules (`div`, etc.) | **2.935 ms** | 1.30% | **2.927 ms** | 1.29% | **2.93 ms** vs **2.93 ms** (identical) |
| Collective: `all_reduce` (scalars) | **0.039 ms** | 0.02% | **0.039 ms** | 0.02% | **0.04 ms** vs **0.04 ms** (identical) |
| **Total Wall Step (`fwd0 → fwd1`)** | **226.265 ms** | **100%** | **227.328 ms** | **100%** | **4-rank mean: 229.15 ms vs 224.85 ms** |

**Per-Rank Load Balance (2 Steps Active Time & Step 0 Wall Time):**
- **`d24_bs4_SSSL_splash_512`:** rank0 `436.10 ms` (step0 wall `226.27 ms`), rank1 `440.07 ms` (`230.11 ms`), rank2 `435.65 ms` (`227.26 ms`), rank3 `442.99 ms` (`232.95 ms`). Forward (`93.83–94.07 ms`) and backward (`164.54–165.26 ms`) are balanced within <0.5%; inter-rank variance (6.8 ms) is absorbed in `reduce_scatter` wait (`59.16–65.96 ms`).
- **`d24_bs4_L_splash_1024`:** rank0 `433.96 ms` (step0 wall `227.33 ms`), rank1 `428.42 ms` (`223.55 ms`), rank2 `429.99 ms` (`223.25 ms`), rank3 `431.61 ms` (`225.27 ms`). Forward (`93.93–94.13 ms`) and backward (`157.41–158.44 ms`) are balanced within <0.7%; inter-rank variance (4.3 ms) is absorbed in `reduce_scatter` (`59.16–63.47 ms`).

### B.3 Why `L Splash-1024` Outperforms `SSSL Splash-512` (HLO Proof)

Inspecting `hlo_fwd_short.txt` and `hlo_bwd_short.txt` on rank 0 reveals the exact structural difference between `block=512` and `block=1024`:
- **Forward (`splash_mha_fwd_residuals`):**
  - `SSSL Splash-512`: `S` layers use a `s8[1,4,2]` mask grid (`309.5 us/call`) and `L` layers use `s8[1,4,4]` (`436.1 us/call`), averaging `341.2 us/call` (`8.188 ms/step`).
  - `L Splash-1024`: all 24 `L` layers use a `s8[1,2,2]` mask grid (`345.2 us/call`, `8.284 ms/step`), cutting full-context forward latency by **21%** (`436.1 -> 345.2 us`) via 4× larger tiles and higher MXU arithmetic intensity.
- **Backward (`splash_mha_dkv_no_residuals` — fused `dQ + dK + dV`):**
  - `SSSL Splash-512`: ALL 24 layers (both `S` and `L`) use `s8[1,4,4]` and output a **4-way partitioned `dQ` tensor** `bf16[4,4,12,2048,128]` (**192 MiB/layer** written to HBM and reduced by a subsequent `loop fusion`), taking **693.8 us** on `S` layers and **691.7 us** on `L` layers (**16.639 ms/step**). Thus `SSSL` saved **zero** time in Splash backward!
  - `L Splash-1024`: ALL 24 layers use `s8[1,2,2]` and output only a **2-way partitioned `dQ` tensor** `bf16[4,2,12,2048,128]` (**96 MiB/layer — 50% less dQ HBM traffic!**), taking **577.9 us/call** (**13.869 ms/step**, saving **-2.77 ms/step** in the custom call plus **~0.68 ms/step** in downstream `loop fusion` dQ reduction = **-3.45 ms/step** in backward!).

### B.4 Ranked Bottleneck Levers — 4-Chip `d24` Training

#### Trace 3: `d24 bs4 SSSL Splash-512`

| Rank | Kind | Share (%) | Source Tool | Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `exposed-collective` | **24.61%** | `query_events_db`, `get_hlo_op_profile` | **Unoverlapped ZeRO-2/DDP collectives (55.67 ms/step on rank 0; 19.21% of HLO op time):** synchronous `tt_jit_distributed.reduce_scatter_tensor` (13.08%, incl. 13×96 MiB embedding `all-reduce-scatter` + 3×1,944 MiB matrix stacks) + `all_gather_into_tensor` (11.51%) run sequentially after `gpt_bwd`; ICI util averages only 5.16% | Overlap gradient `reduce_scatter` with backward pass (bucketed async hooks / FSDP-style communication overlap) and fuse the 13 separate per-table embedding collectives (`870182...`, 10.3 ms/step) into one coalesced collective |
| 2 | `other` | **13.10%** | `query_events_db` | **Optimizer compute (`optim_L*`: 21.13 ms/step, 9.34%) + grad/param marshalling (`foreach_copy` / `stack` / `copy`: 8.52 ms/step, 3.76%)** — 3 separate `optim_L133` graphs + 26 `optim_L46` calls + `5,184 MiB` `foreach_copy` staging module | Fuse optimizer parameter groups / eliminate redundant `foreach_copy` & `stack` intermediate copies (`5.06 GiB` module footprint) by maintaining contiguous flat parameter/grad buffers |
| 3 | `kernel-block` | **10.96%** | `get_hlo_op_profile`, `get_hlo_stats` | **Pallas Splash Attention (`splash_mha_dkv_no_residuals` + `splash_mha_fwd_residuals`, 24.83 ms/step on rank 0):** `block=512` forces 4-way `dQ` partition (`bf16[4,4,12,2048,128]`, 192 MiB/layer) on all 24 layers so `S` layers gain zero backward speedup (`693.8 us`) | Switch `block_q/kv/dkv` from `512` to `1024` (already proven in Trace 4 to cut Splash time by -2.67 ms/step, backward by -3.45 ms/step, and lift hardware MXU from 23.64% to 26.06%) |
| 4 | `other` | **10.50%** | `get_hlo_stats`, `get_peak_allocations` | **Materialized `fp32` `[4, 2048, 32768]` (1,024 MiB) logits softcap & cross-entropy + `data formatting` copies:** `multiply_convert_fusion` (`gpt.py:553`), `exponential_reduce_fusion` + `fusion` + `fusion.13` (`gpt.py:559`) move 3×1,024 MiB `fp32` buffers in HBM | Implement chunked / fused cross-entropy + softcap over sequence chunks (`T=2048` in chunks of 256–512) to eliminate the 3×1,024 MiB `fp32` logits allocations (saving both HBM time and ~2–3 GiB of peak HBM headroom!) |
| 5 | `host-critical-path` | **3.92%** | `query_events_db`, `get_overview` | **Device IDLE (8.87 ms/step across 238 separate XLA module launches per step)** | Coalescing the 26× embedding collectives & `optim_L46` modules reduces per-step XLA launch count and inter-module idle gaps |
| 6 | `memory-capacity` | **0.00%** *(headroom constraint: 89.05% HBM)* | `get_memory_profile` | **Peak HBM is 27.82 / 31.24 GiB (89.05%, only 3.42 GiB free)** across all 4 ranks — blocks `bs=8/chip` (which would lift operational intensity toward the 578 FLOP/byte ridge point) | Chunked cross-entropy (-2–3 GiB) + eliminating `foreach_copy` staging + selective activation checkpointing to unlock higher microbatch size or larger models |

#### Trace 4: `d24 bs4 L Splash-1024`

| Rank | Kind | Share (%) | Source Tool | Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `exposed-collective` | **26.30%** | `query_events_db`, `get_hlo_op_profile` | **Unoverlapped ZeRO-2/DDP collectives (59.78 ms/step on rank 0; 19.55% of HLO op time):** `reduce_scatter` (14.66%) + `all_gather` (11.62%) synchronous after `gpt_bwd`; ICI util only 5.22% | Overlap `reduce_scatter` with backward pass and coalesce the 13 per-table embedding collectives |
| 2 | `other` | **13.04%** | `query_events_db` | **Optimizer (`optim_L*`: 21.13 ms/step, 9.29%) + grad/param marshalling (`foreach_copy` / `stack` / `copy`: 8.53 ms/step, 3.75%)** | Maintain flat contiguous grad/param buffers to remove `foreach_copy` (`3.73 ms/step`) and `stack` copies |
| 3 | `other` | **10.65%** | `get_hlo_stats`, `get_peak_allocations` | **Materialized `fp32` `[4, 2048, 32768]` (1,024 MiB) logits softcap & cross-entropy** (`gpt.py:553,559`) | Chunked cross-entropy + softcap to cut HBM traffic and reclaim 2–3 GiB HBM |
| 4 | `kernel-block` | **9.95%** | `get_hlo_op_profile`, `get_hlo_stats` | **Pallas Splash Attention (`splash_mha_dkv_no_residuals` 13.87 ms/step + `splash_mha_fwd_residuals` 8.28 ms/step = 22.15 ms/step)** — already well-tuned at `block=1024` (`s8[1,2,2]`, 26.06% overall HW MXU) | Keep `block=1024` as the default for `T=2048` on v6e; focus optimization effort on collective overlap and chunked cross-entropy |
| 5 | `host-critical-path` | **3.75%** | `query_events_db`, `get_overview` | **Device IDLE (8.54 ms/step across 238 XLA module launches/step)** | Coalesce small per-embedding collective and optimizer launches |
| 6 | `memory-capacity` | **0.00%** *(headroom constraint: 89.05% HBM)* | `get_memory_profile` | **Peak HBM is 27.82 / 31.24 GiB (89.05%, 3.42 GiB free)** across all 4 ranks | Free 2–3 GiB via chunked cross-entropy + flat optimizer buffers to allow higher batch/intensity |

### B.5 Category Breakdowns — Part B

#### Trace 3: `d24 bs4 SSSL Splash-512` (`get_hlo_op_profile --view=category`, 4-chip combined)
| Category | Self Time (ms) | Share (%) | Bytes Accessed (GB) | FLOPs (GFLOP) | Ops | Top Op |
|---|---:|---:|---:|---:|---:|---|
| `convolution fusion` | 514.856 | 28.35% | 516.256 | 339640.027 | 526 | `fusion.850` |
| `loop fusion` | 349.330 | 19.23% | 543.359 | 584.785 | 1018 | `multiply_convert_fusion` |
| `data formatting` | 206.341 | 11.36% | 301.420 | 0.000 | 831 | `copy.1` |
| `custom-call` | 199.065 | 10.96% | 53.150 | 98956.046 | 640 | `splash_mha_dkv_no_residuals.25` |
| `IDLE` | 162.196 | 8.93% | 0.000 | 0.000 | 15 | `IDLE` |
| `all-gather` | 136.324 | 7.51% | 42.279 | 0.000 | 6 | `distributed_all_gather_into_tensor.2` |
| `reduce-scatter` | 134.971 | 7.43% | 27.179 | 0.000 | 4 | `distributed_reduce_scatter_tensor.12` |
| `all-reduce-scatter fusion` | 75.979 | 4.18% | 15.135 | 5.703 | 2 | `fusion` |
| `custom fusion` | 39.007 | 2.15% | 10.469 | 1.309 | 13 | `scatter_custom_fusion.12` |
| `non-fusion elementwise` | 24.922 | 1.37% | 42.279 | 7.047 | 175 | `to_copy.658` |
| `concatenate` | 11.966 | 0.66% | 6.323 | 0.000 | 2 | `concatenate` |
| `copy-done` | 11.089 | 0.61% | 16.924 | 0.000 | 219 | `copy-done.216` |
| `async-done (OFFLOAD_GATHER)` | 10.856 | 0.60% | 2.618 | 0.000 | 14 | `gather_offload_async_done` |
| `slice` | 8.464 | 0.47% | 11.492 | 0.000 | 27 | `as_strided.2` |
| `async-done` | 6.238 | 0.34% | 4.186 | 0.000 | 214 | `gather_offload_custom_fusion.43.cloned.1.call-done.12` |
| `dynamic-update-slice` | 4.806 | 0.26% | 0.478 | 0.000 | 26 | `as_strided_inverse.144` |
| `broadcast` | 2.725 | 0.15% | 4.196 | 0.000 | 62 | `force_strides.3` |
| `pad` | 1.890 | 0.10% | 6.083 | 0.000 | 27 | `as_strided_inverse.142` |
| `collective-permute-done` | 1.258 | 0.07% | 0.106 | 0.000 | 2 | `collective-permute-done` |
| `all-reduce` | 0.193 | 0.01% | 0.000 | 0.000 | 2 | `distributed_all_reduce.10` |
| `collective-permute-start` | 0.186 | 0.01% | 0.106 | 0.000 | 2 | `collective-permute-start` |
| `iota` | 0.113 | 0.01% | 0.214 | 0.000 | 50 | `broadcast_in_dim.187.q_sequence_ref` |
| `sort` | 0.054 | 0.00% | 0.001 | 0.001 | 1 | `sort` |
| `copy-start` | 0.021 | 0.00% | 12.139 | 0.000 | 219 | `copy-start` |
| `async-start` | 0.019 | 0.00% | 4.922 | 0.000 | 200 | `slice-start.982` |
| `async-update` | 0.004 | 0.00% | 19.063 | 0.000 | 14 | `gather_offload_async_start.update` |

#### Trace 4: `d24 bs4 L Splash-1024` (`get_hlo_op_profile --view=category`, 4-chip combined)
| Category | Self Time (ms) | Share (%) | Bytes Accessed (GB) | FLOPs (GFLOP) | Ops | Top Op |
|---|---:|---:|---:|---:|---:|---|
| `convolution fusion` | 515.166 | 28.86% | 516.256 | 339640.027 | 526 | `fusion.850` |
| `loop fusion` | 343.052 | 19.22% | 533.695 | 575.121 | 1018 | `multiply_convert_fusion` |
| `data formatting` | 206.400 | 11.56% | 301.420 | 0.000 | 831 | `copy.1` |
| `custom-call` | 177.615 | 9.95% | 43.487 | 59373.628 | 641 | `splash_mha_dkv_no_residuals.45` |
| `IDLE` | 158.317 | 8.87% | 0.000 | 0.000 | 15 | `IDLE` |
| `all-gather` | 136.322 | 7.64% | 42.279 | 0.000 | 6 | `distributed_all_gather_into_tensor.2` |
| `reduce-scatter` | 134.943 | 7.56% | 27.179 | 0.000 | 4 | `distributed_reduce_scatter_tensor.12` |
| `all-reduce-scatter fusion` | 75.973 | 4.26% | 15.135 | 5.703 | 2 | `fusion` |
| `custom fusion` | 38.927 | 2.18% | 10.469 | 1.309 | 13 | `scatter_custom_fusion.12` |
| `non-fusion elementwise` | 24.948 | 1.40% | 42.279 | 7.047 | 175 | `to_copy.658` |
| `concatenate` | 11.969 | 0.67% | 6.323 | 0.000 | 2 | `concatenate` |
| `copy-done` | 11.092 | 0.62% | 16.011 | 0.000 | 219 | `copy-done.266` |
| `async-done (OFFLOAD_GATHER)` | 11.045 | 0.62% | 2.618 | 0.000 | 14 | `gather_offload_async_done` |
| `slice` | 8.457 | 0.47% | 11.492 | 0.000 | 27 | `as_strided.2` |
| `async-done` | 6.256 | 0.35% | 4.333 | 0.000 | 214 | `gather_offload_custom_fusion.43.cloned.1.call-done.3` |
| `dynamic-update-slice` | 4.807 | 0.27% | 0.478 | 0.000 | 26 | `as_strided_inverse.144` |
| `broadcast` | 2.718 | 0.15% | 4.196 | 0.000 | 62 | `force_strides.3` |
| `pad` | 1.889 | 0.11% | 6.083 | 0.000 | 27 | `as_strided_inverse.142` |
| `collective-permute-done` | 1.254 | 0.07% | 0.106 | 0.000 | 2 | `collective-permute-done` |
| `all-reduce` | 0.193 | 0.01% | 0.000 | 0.000 | 2 | `distributed_all_reduce.10` |
| `collective-permute-start` | 0.183 | 0.01% | 0.106 | 0.000 | 2 | `collective-permute-start` |
| `iota` | 0.177 | 0.01% | 0.214 | 0.000 | 50 | `broadcast_in_dim.14.q_sequence_ref` |
| `sort` | 0.054 | 0.00% | 0.001 | 0.001 | 1 | `sort` |
| `copy-start` | 0.021 | 0.00% | 11.898 | 0.000 | 219 | `copy-start` |
| `async-start` | 0.019 | 0.00% | 4.829 | 0.000 | 200 | `slice-start.967` |
| `async-update` | 0.004 | 0.00% | 19.063 | 0.000 | 14 | `gather_offload_async_start.update` |

### B.6 Top 30 Hot Ops & Splash Custom-Call Shapes — Part B

*(Note: For the 4-chip combined `get_hlo_stats` tables below, `Self Time (ms)` and `Occ` are summed across all 4 chips × 2 steps = 8 calls per per-step op; `Avg (us)` is exact per-call single-chip latency.)*

#### Trace 3: `d24 bs4 SSSL Splash-512` — Top 30 Ops
| Rank | Trace Name | HLO Op | Category | Self Time (ms) | Share (%) | Occ | Avg (us) | BW (GB/s) | Source (`file:line`) | Fusion | Fused With |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `fusion` | `fusion` | all-reduce-scatter fusion | 65.888 | 3.63% | 104 | 633.54 | 185.4 | `empty in trace` | `fusion` | all-reduce, constant, dynamic-slice, multiply, pad, partition-id |
| 2 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | reduce-scatter | 44.999 | 2.48% | 8 | 5624.92 | 187.5 | `empty in trace` | `null` | `[]` |
| 3 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | reduce-scatter | 44.960 | 2.48% | 8 | 5619.96 | 187.7 | `empty in trace` | `null` | `[]` |
| 4 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | reduce-scatter | 44.957 | 2.48% | 8 | 5619.64 | 187.7 | `empty in trace` | `null` | `[]` |
| 5 | `distributed_all_gather_into_tensor.2` | `all-gather` | all-gather | 42.355 | 2.33% | 104 | 407.26 | 287.7 | `empty in trace` | `null` | `[]` |
| 6 | `distributed_all_gather_into_tensor.2` | `all-gather` | all-gather | 29.144 | 1.60% | 8 | 3642.99 | 289.5 | `empty in trace` | `null` | `[]` |
| 7 | `distributed_all_gather_into_tensor.2` | `all-gather` | all-gather | 29.144 | 1.60% | 8 | 3642.98 | 289.5 | `empty in trace` | `null` | `[]` |
| 8 | `distributed_all_gather_into_tensor.2` | `all-gather` | all-gather | 29.144 | 1.60% | 8 | 3642.97 | 289.5 | `empty in trace` | `null` | `[]` |
| 9 | `fusion.850` | `fusion` | convolution fusion | 16.988 | 0.94% | 8 | 2123.53 | 526.1 | `nanochat/gpt.py:51` | `fusion.850` | abs, add, broadcast, constant, convert, convolution, divide, exponential-minus-one ... |
| 10 | `copy.1` | `copy` | data formatting | 14.344 | 0.79% | 104 | 137.92 | 1359.5 | `empty in trace` | `null` | `[]` |
| 11 | `multiply_convert_fusion` | `fusion` | loop fusion | 14.103 | 0.78% | 8 | 1762.83 | 1418.2 | `nanochat/gpt.py:553` | `multiply_convert_fusion` | broadcast, constant, convert, multiply, subtract |
| 12 | `fusion.3` | `fusion` | loop fusion | 12.660 | 0.70% | 104 | 121.73 | 1347.7 | `nanochat/optim.py:66` | `fusion.3` | add, broadcast, convert, divide, multiply, sqrt, subtract, tuple |
| 13 | `fusion` | `fusion` | loop fusion | 11.790 | 0.65% | 8 | 1473.72 | 1357.2 | `nanochat/gpt.py:559` | `fusion` | bitcast, broadcast, subtract |
| 14 | `fusion.13` | `fusion` | loop fusion | 11.790 | 0.65% | 8 | 1473.69 | 1357.2 | `nanochat/gpt.py:554` | `fusion.13` | and, broadcast, compare, constant, exponential, iota, multiply, select ... |
| 15 | `exponential_reduce_fusion` | `fusion` | loop fusion | 11.789 | 0.65% | 8 | 1473.63 | 1357.2 | `nanochat/gpt.py:559` | `exponential_reduce_fusion` | broadcast, constant, exponential, multiply, reduce, subtract, tuple |
| 16 | `concatenate` | `concatenate` | concatenate | 10.907 | 0.60% | 104 | 104.88 | 467.9 | `empty in trace` | `null` | `[]` |
| 17 | `fusion` | `fusion` | all-reduce-scatter fusion | 10.091 | 0.56% | 8 | 1261.35 | 186.2 | `empty in trace` | `null` | `[]` |
| 18 | `copy.1` | `copy` | data formatting | 9.943 | 0.55% | 8 | 1242.84 | 1357.8 | `empty in trace` | `null` | `[]` |
| 19 | `copy.1` | `copy` | data formatting | 9.942 | 0.55% | 8 | 1242.69 | 1357.9 | `empty in trace` | `null` | `[]` |
| 20 | `copy.1` | `copy` | data formatting | 9.940 | 0.55% | 8 | 1242.49 | 1358.2 | `empty in trace` | `null` | `[]` |
| 21 | `fusion.17` | `fusion` | convolution fusion | 8.461 | 0.47% | 8 | 1057.60 | 605.8 | `nanochat/gpt.py:51` | `fusion.17` | broadcast, constant, convert, convolution, fusion, multiply, reduce, tuple |
| 22 | `slice_bitcast_fusion` | `fusion` | loop fusion | 7.891 | 0.43% | 8 | 986.37 | 1354.4 | `empty in trace` | `null` | `[]` |
| 23 | `slice_bitcast_fusion.24` | `fusion` | loop fusion | 7.879 | 0.43% | 8 | 984.83 | 1356.5 | `empty in trace` | `null` | `[]` |
| 24 | `convolution_convert_fusion` | `fusion` | convolution fusion | 7.806 | 0.43% | 8 | 975.80 | 728.6 | `nanochat/gpt.py:51` | `convolution_convert_fusion` | convert, convolution, fusion |
| 25 | `distributed_all_gather_into_tensor.2` | `all-gather` | all-gather | 6.494 | 0.36% | 8 | 811.77 | 288.7 | `empty in trace` | `null` | `[]` |
| 26 | `fusion.10` | `fusion` | loop fusion | 5.667 | 0.31% | 8 | 708.38 | 1340.2 | `nanochat/optim.py:142` | `fusion.10` | add, broadcast, constant, convert, multiply, reduce, subtract, tuple |
| 27 | `splash_mha_dkv_no_residuals.25` | `custom-call` | custom-call | 5.663 | 0.31% | 8 | 707.88 | 0.0 | `<venv>/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210` | `null` | `[]` |
| 28 | `fusion.10` | `fusion` | loop fusion | 5.663 | 0.31% | 8 | 707.86 | 1341.2 | `nanochat/optim.py:142` | `null` | `[]` |
| 29 | `fusion.10` | `fusion` | loop fusion | 5.656 | 0.31% | 8 | 707.06 | 1342.5 | `nanochat/optim.py:142` | `null` | `[]` |
| 30 | `splash_mha_dkv_no_residuals.39` | `custom-call` | custom-call | 5.630 | 0.31% | 8 | 703.78 | 0.0 | `<venv>/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210` | `null` | `[]` |

#### Trace 3: Splash Attention Custom Calls & Call Shapes (Representative `S` & `L` FWD + BWD; all 48 calls in JSON)
| Rank | Custom-Call Trace Name | Occ | Total (ms) | Avg (us) | Source (`file:line`) | Operands (`dtype[dims]{layout}`) | Outputs (`dtype[dims]{layout}`) |
|---:|---|---:|---:|---:|---|---|---|
| 27 | `splash_mha_dkv_no_residuals.25` | 8 | 5.663 | 707.88 | `<venv>/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210` | `s8[1,4,4]{2,1,0}`, `s8[1,4,4]{2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `f32[4,12,8,2048]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `f32[4,12,8,2048]{3,2,1,0}`, `s32[8,2048]{1,0}` | `bf16[4,4,12,2048,128]{4,3,2,1,0:T(8,128)(2,1)}`, `bf16[4,12,2048,128]{3,2,1,0:T(8,128)(2,1)}`, `bf16[4,12,2048,128]{3,2,1,0:T(8,128)(2,1)}` |
| 46 | `splash_mha_dkv_no_residuals.24` | 8 | 5.494 | 686.75 | `<venv>/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210` | `s8[1,4,4]{2,1,0}`, `s8[1,4,4]{2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `f32[4,12,8,2048]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `f32[4,12,8,2048]{3,2,1,0}`, `s32[8,2048]{1,0}` | `bf16[4,4,12,2048,128]{4,3,2,1,0:T(8,128)(2,1)}`, `bf16[4,12,2048,128]{3,2,1,0:T(8,128)(2,1)}`, `bf16[4,12,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` |
| 63 | `splash_mha_fwd_residuals.43` | 8 | 3.497 | 437.13 | `<venv>/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:1153` | `s8[1,4,4]{2,1,0}`, `s8[1,4,4]{2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `s32[2048,128]{1,0}` | `bf16[4,12,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}`, `f32[4,12,2048,128]{3,2,1,0:T(8,128)}` |
| 92 | `splash_mha_fwd_residuals.24` | 8 | 2.648 | 330.98 | `<venv>/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:1153` | `s8[1,4,2]{2,1,0}`, `s8[1,4,2]{2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `s32[2048,128]{1,0}` | `bf16[4,12,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}`, `f32[4,12,2048,128]{3,2,1,0:T(8,128)}` |

*(All 24 `splash_mha_fwd_residuals` calls share outputs `(bf16[4,12,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,12,2048,128]{3,2,1,0:T(8,128)})` with `s8[1,4,2]` mask on 18 `S` layers and `s8[1,4,4]` on 6 `L` layers; all 24 `splash_mha_dkv_no_residuals` calls share `s8[1,4,4]` and 4-way partitioned dQ output `bf16[4,4,12,2048,128]`.)*

#### Trace 4: `d24 bs4 L Splash-1024` — Top 30 Ops
| Rank | Trace Name | HLO Op | Category | Self Time (ms) | Share (%) | Occ | Avg (us) | BW (GB/s) | Source (`file:line`) | Fusion | Fused With |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `fusion` | `fusion` | all-reduce-scatter fusion | 65.884 | 3.69% | 104 | 633.50 | 185.4 | `empty in trace` | `fusion` | all-reduce, constant, dynamic-slice, multiply, pad, partition-id |
| 2 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | reduce-scatter | 44.974 | 2.52% | 8 | 5621.76 | 187.6 | `empty in trace` | `null` | `[]` |
| 3 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | reduce-scatter | 44.963 | 2.52% | 8 | 5620.41 | 187.7 | `empty in trace` | `null` | `[]` |
| 4 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | reduce-scatter | 44.951 | 2.52% | 8 | 5618.90 | 187.7 | `empty in trace` | `null` | `[]` |
| 5 | `distributed_all_gather_into_tensor.2` | `all-gather` | all-gather | 42.353 | 2.37% | 104 | 407.24 | 287.8 | `empty in trace` | `null` | `[]` |
| 6 | `distributed_all_gather_into_tensor.2` | `all-gather` | all-gather | 29.144 | 1.63% | 8 | 3643.02 | 289.5 | `empty in trace` | `null` | `[]` |
| 7 | `distributed_all_gather_into_tensor.2` | `all-gather` | all-gather | 29.144 | 1.63% | 8 | 3643.00 | 289.5 | `empty in trace` | `null` | `[]` |
| 8 | `distributed_all_gather_into_tensor.2` | `all-gather` | all-gather | 29.144 | 1.63% | 8 | 3642.94 | 289.5 | `empty in trace` | `null` | `[]` |
| 9 | `fusion.850` | `fusion` | convolution fusion | 16.975 | 0.95% | 8 | 2121.87 | 526.5 | `nanochat/gpt.py:51` | `fusion.850` | abs, add, broadcast, constant, convert, convolution, divide, exponential-minus-one ... |
| 10 | `copy.1` | `copy` | data formatting | 14.341 | 0.80% | 104 | 137.90 | 1359.7 | `empty in trace` | `null` | `[]` |
| 11 | `multiply_convert_fusion` | `fusion` | loop fusion | 14.106 | 0.79% | 8 | 1763.25 | 1417.8 | `nanochat/gpt.py:553` | `multiply_convert_fusion` | broadcast, constant, convert, multiply, subtract |
| 12 | `fusion.3` | `fusion` | loop fusion | 12.671 | 0.71% | 104 | 121.84 | 1346.6 | `nanochat/optim.py:66` | `fusion.3` | add, broadcast, convert, divide, multiply, sqrt, subtract, tuple |
| 13 | `exponential_reduce_fusion` | `fusion` | loop fusion | 11.791 | 0.66% | 8 | 1473.92 | 1357.0 | `nanochat/gpt.py:559` | `exponential_reduce_fusion` | broadcast, constant, exponential, multiply, reduce, subtract, tuple |
| 14 | `fusion.13` | `fusion` | loop fusion | 11.790 | 0.66% | 8 | 1473.75 | 1357.2 | `nanochat/gpt.py:554` | `fusion.13` | and, broadcast, compare, constant, exponential, iota, multiply, select ... |
| 15 | `fusion` | `fusion` | loop fusion | 11.788 | 0.66% | 8 | 1473.53 | 1357.3 | `nanochat/gpt.py:559` | `fusion` | bitcast, broadcast, subtract |
| 16 | `concatenate` | `concatenate` | concatenate | 10.915 | 0.61% | 104 | 104.95 | 467.6 | `empty in trace` | `null` | `[]` |
| 17 | `fusion` | `fusion` | all-reduce-scatter fusion | 10.089 | 0.57% | 8 | 1261.10 | 186.3 | `empty in trace` | `null` | `[]` |
| 18 | `copy.1` | `copy` | data formatting | 9.941 | 0.56% | 8 | 1242.63 | 1358.0 | `empty in trace` | `null` | `[]` |
| 19 | `copy.1` | `copy` | data formatting | 9.939 | 0.56% | 8 | 1242.40 | 1358.3 | `empty in trace` | `null` | `[]` |
| 20 | `copy.1` | `copy` | data formatting | 9.939 | 0.56% | 8 | 1242.39 | 1358.3 | `empty in trace` | `null` | `[]` |
| 21 | `fusion.17` | `fusion` | convolution fusion | 8.575 | 0.48% | 8 | 1071.82 | 597.8 | `nanochat/gpt.py:51` | `fusion.17` | broadcast, constant, convert, convolution, fusion, multiply, reduce, tuple |
| 22 | `slice_bitcast_fusion` | `fusion` | loop fusion | 7.889 | 0.44% | 8 | 986.09 | 1354.8 | `empty in trace` | `null` | `[]` |
| 23 | `slice_bitcast_fusion.24` | `fusion` | loop fusion | 7.881 | 0.44% | 8 | 985.08 | 1356.2 | `empty in trace` | `null` | `[]` |
| 24 | `convolution_convert_fusion` | `fusion` | convolution fusion | 7.808 | 0.44% | 8 | 975.95 | 728.5 | `nanochat/gpt.py:51` | `convolution_convert_fusion` | convert, convolution, fusion |
| 25 | `distributed_all_gather_into_tensor.2` | `all-gather` | all-gather | 6.494 | 0.36% | 8 | 811.69 | 288.7 | `empty in trace` | `null` | `[]` |
| 26 | `fusion.10` | `fusion` | loop fusion | 5.669 | 0.32% | 8 | 708.63 | 1339.7 | `nanochat/optim.py:142` | `fusion.10` | add, broadcast, constant, convert, multiply, reduce, subtract, tuple |
| 27 | `fusion.10` | `fusion` | loop fusion | 5.662 | 0.32% | 8 | 707.73 | 1341.4 | `nanochat/optim.py:142` | `null` | `[]` |
| 28 | `fusion.10` | `fusion` | loop fusion | 5.652 | 0.32% | 8 | 706.47 | 1343.6 | `nanochat/optim.py:142` | `null` | `[]` |
| 29 | `splash_mha_dkv_no_residuals.45` | `custom-call` | custom-call | 4.686 | 0.26% | 8 | 585.72 | 0.0 | `<venv>/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210` | `null` | `[]` |
| 30 | `splash_mha_dkv_no_residuals.37` | `custom-call` | custom-call | 4.684 | 0.26% | 8 | 585.51 | 0.0 | `<venv>/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210` | `null` | `[]` |

#### Trace 4: Splash Attention Custom Calls & Call Shapes (Representative FWD + BWD; all 48 calls in JSON)
| Rank | Custom-Call Trace Name | Occ | Total (ms) | Avg (us) | Source (`file:line`) | Operands (`dtype[dims]{layout}`) | Outputs (`dtype[dims]{layout}`) |
|---:|---|---:|---:|---:|---|---|---|
| 29 | `splash_mha_dkv_no_residuals.45` | 8 | 4.686 | 585.72 | `<venv>/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210` | `s8[1,2,2]{2,1,0}`, `s8[1,2,2]{2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `f32[4,12,8,2048]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `f32[4,12,8,2048]{3,2,1,0}`, `s32[8,2048]{1,0}` | `bf16[4,2,12,2048,128]{4,3,2,1,0:T(8,128)(2,1)}`, `bf16[4,12,2048,128]{3,2,1,0:T(8,128)(2,1)}`, `bf16[4,12,2048,128]{3,2,1,0:T(8,128)(2,1)}` |
| 52 | `splash_mha_dkv_no_residuals.24` | 8 | 4.580 | 572.52 | `<venv>/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210` | `s8[1,2,2]{2,1,0}`, `s8[1,2,2]{2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `f32[4,12,8,2048]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `f32[4,12,8,2048]{3,2,1,0}`, `s32[8,2048]{1,0}` | `bf16[4,2,12,2048,128]{4,3,2,1,0:T(8,128)(2,1)}`, `bf16[4,12,2048,128]{3,2,1,0:T(8,128)(2,1)}`, `bf16[4,12,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` |
| 79 | `splash_mha_fwd_residuals.24` | 8 | 2.959 | 369.89 | `<venv>/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:1153` | `s8[1,2,2]{2,1,0}`, `s8[1,2,2]{2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `s32[2048,128]{1,0}` | `bf16[4,12,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}`, `f32[4,12,2048,128]{3,2,1,0:T(8,128)}` |
| 104 | `splash_mha_fwd_residuals.27` | 8 | 2.749 | 343.61 | `<venv>/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:1153` | `s8[1,2,2]{2,1,0}`, `s8[1,2,2]{2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `bf16[4,12,2048,128]{3,2,1,0}`, `s32[2048,128]{1,0}` | `bf16[4,12,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}`, `f32[4,12,2048,128]{3,2,1,0:T(8,128)}` |

*(All 24 `splash_mha_fwd_residuals` and all 24 `splash_mha_dkv_no_residuals` calls use the `s8[1,2,2]` mask grid, halving the backward dQ partition output to `bf16[4,2,12,2048,128]`.)*

---

## Saved Raw Tool Outputs

All raw XProf CLI JSON/text outputs used in this analysis are saved under:
- `.xprof_traces_infer_d24/_tool_outputs/infer_d12_paged_compiled/`
- `.xprof_traces_infer_d24/_tool_outputs/infer_d12_static_sdpa_compiled/`
- `.xprof_traces_infer_d24/_tool_outputs/d24_bs4_SSSL_splash_512/`
- `.xprof_traces_infer_d24/_tool_outputs/d24_bs4_L_splash_1024/`

*(Note: `~/.tpu-agent-suite/runs/20261120T020727Z-32265c165243/artifacts/` is mounted read-only in this sandbox, so raw tool outputs were preserved alongside the traces in the writable workspace.)*
