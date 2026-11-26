# Cloud TPU v6e XProf Analysis: Post-Fix Donated-KV `d12` `B=32` Decode Inference Comparison

- **Profiler:** `xprof 2.24.2` (`/usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/.venv/bin/xprof`)
- **Hardware:** Cloud TPU v6e (`TPU v6 Lite`, single chip), peak BF16 compute **946,700 GFLOP/s** (`946.7 TFLOP/s`), peak HBM bandwidth **1,525.5 GiB/s** (`1,637.99 GB/s`), HBM ridge point **577.963 FLOP/byte**, HBM capacity **31.24 GiB/chip** (from `get_roofline_model` `device_info` and `get_memory_profile`).
- **Workload:** `scripts/infer_bench.py` single-chip decode at `d12` (`n_layer=12`, `n_embd=768`, `n_head=n_kv_head=6`, `head_dim=128`, `vocab=32768`, `window_pattern="SSSL"` [9× `S` @ 512, 3× `L` @ 2048]), `batch_size=32`, `prompt=1024`, `T_max=2048` bucket, steps 10–24 profiled (15 decode steps, `kv_lens = 1034..1048`).
- **Run ID:** `20261120T020727Z-32265c165243`
- **Code Change Evaluated:** Independent per-layer 4D KV-cache buffers with buffer-donating `@torch.tpu.pallas.jax_op` updates:
  - **Trace 1 (`infer d12 B32 Paged-RPA (post-fix donated)`):** `.xprof_traces_infer_post/infer_d12_paged_donated/plugins/profile/session` — `nanochat::rpa_with_kv_update` (`donate_argnums=[1]`, `num_kv_pages_per_block=4`, `page_size=128`, `H_kv` padded `6→8`, 12 × 256 MiB buffers).
  - **Trace 2 (`infer d12 B32 Static-SDPA (post-fix donated)`):** `.xprof_traces_infer_post/infer_d12_static_sdpa_donated/plugins/profile/session` — `nanochat::kv_cache_update` (`donate_argnums=[0]`, 12 K + 12 V = 24 × 96 MiB buffers) + static-shape masked `F.scaled_dot_product_attention`.
- **Raw XProf Tool Outputs:** Saved under `/usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/.xprof_traces_infer_post/tool_outputs/{paged_donated,static_sdpa_donated}/`.

> **Measured vs. Inferred Separation:** Every latency, step count, HBM footprint, hardware counter percentage, roofline figure, op occurrence count, and HLO instruction / layout / alias mapping in this report is **Measured** directly from XProf `2.24.2` CLI outputs. Pre-fix comparison figures come from the prior baseline XProf report (`reports/p3_infer_d24_xprof_report.md`). All root-cause explanations, bottleneck classifications, and expected speedup projections are explicitly marked **Inferred**.

---

## Executive Summary

### 1. Verification of Full-KV-Cache Copy Elimination (`copy.*`, `as_strided.*`, `constant_dynamic-update-slice_fusion.*`)

- **Trace 1 — Paged-RPA (post-fix donated): 100% ELIMINATED (Measured).**
  - Pre-fix redundant full-KV copies (**14.644 ms/step**, 72.83% of wall time, ~19.3 GB/step) dropped to **0.000 ms/step**.
  - All 12 donated KV buffers (`Arg_13, 23, 30, 39, 46, 55, 62, 71, 78, 87, 94, 103`, 256 MiB each) match `input_output_alias` `{2..13}` → `ROOT tuple.140` **12-for-12** with zero full-buffer `copy.*`, zero 5D `as_strided.*` KV slices, and zero 5D `constant_dynamic-update-slice_fusion.*` writebacks.
  - The 12 in-place 1-token KV updates (`copy_dynamic-update-slice_fusion.*`, `bf16[32,1,16,128]` into donated `bf16[32,2048,16,128]`) take **0.59–0.60 µs/layer** = **0.0071 ms/step total** (a **700× reduction** vs. pre-fix `4.983 ms/step`).
  - Residual non-KV `copy.*` (42 small ops: `copy.296` logits `5.82 µs`, `copy.3/.4` RoPE `4.08 µs` each, `ve_gate` `0.12 µs` each) totals only **0.0185 ms/step** (`data formatting`: **0.0200 ms/step**, 0.44% wall); residual non-KV `as_strided` totals **0.0063 ms/step**.
  - Hardware HBM write traffic collapsed from **41.84% Write** pre-fix to **0.37% Write** (`99.63% Read`), and peak HBM halved from **7.58 GiB → 3.89 GiB** (`-48.7%`, zero 256 MiB copy allocations).

- **Trace 2 — Static-SDPA (post-fix donated): PARTIALLY ELIMINATED — 2 of 3 copy passes are gone, BUT 24 × 96 MiB `copy.*` HBM copies STILL REMAIN at 3.554 ms/step (49.90% of wall time / 61.14% of active device time) (Measured).**
  - Both 5D view-mutation copy passes are **100% eliminated**: 5D `as_strided.*` (`4.111 ms/step` pre-fix → **0.0024 ms/step** non-KV residual) and 5D `constant_dynamic-update-slice_fusion.*` (`4.067 ms/step` pre-fix → replaced by 24 in-place 1-token `dynamic_update_slice.0..23` ops totaling **0.1133 ms/step**, `3.75–6.77 µs` each).
  - **However, 24 full 96 MiB `bf16[32,2048,6,128]` copies (`copy.279..289`, `copy.292..296`, `copy.303..309`, `copy.313`) still execute every step**, consuming **53.303 ms / 15 = 3.5535 ms/step** (`data formatting` total = **3.5721 ms/step**, **4.85 GB/step** HBM traffic), keeping hardware HBM writes elevated at **31.05% Write** (`68.95% Read`) and forcing **5 × 96 MiB = 480.0 MiB** of peak scratch copy allocations in HBM.
  - **Inferred root cause (proven directly from HLO `input_output_alias` vs. `ROOT tuple.116`):** In `nanochat/gpt.py:606–623`, the layer loop consumes KV buffers in **interleaved** order `(K0, V0, K1, V1, ..., K11, V11)`, so TorchTPU generates `input_output_alias` paired in **interleaved** order (`{2}:Arg_13(K0), {3}:Arg_14(V0), {4}:Arg_23(K1), ..., {25}:Arg_114(V11)`). Yet `gpt.py:623` returns `(logits, next_prev_embedding, *out_kv_a, *out_kv_b)` in **grouped** order `(K0..K11, V0..V11)`. Only the two endpoints match (`K0` at slot 2 and `V11` at slot 25 → **0 copies**). All **22 interior buffers** are mis-aliased in permutation cycles (e.g. `K1` aliased to `V0`, `V0` aliased to `K6`, `V10` aliased to `K11`), forcing XLA `CopyInsertion` to insert 11 pre-DUS copies + 13 post-DUS copies (including **double copies** on `L6 V` [`327.9 µs`] and `L10 V` [`325.4 µs`]).
  - **Actionable 2-line fix (Inferred):** Interleaving `(K0, V0, K1, V1, ..., K11, V11)` identically in `engine.py:444–449` and `gpt.py:606–623` will make all 24 KV buffers match `input_output_alias` 1-to-1 with **0 copies**, cutting **~3.55 ms/step** and **~480 MiB HBM** — projecting Static-SDPA active decode down to **~2.30 ms/step** and wall TPOT to **~3.68 ms/step** (faster than post-fix Paged-RPA's 4.635 ms/step!).

### 2. Headline Speedup & Utilization Summary (Measured)

- **Paged-RPA (post-fix donated)** achieved a **4.36× wall-clock speedup** (`20.194 → 4.635 ms/step`, **6,904 tok/s** at `B=32`), a **5.72× active forward speedup** (`18.428 → 3.221 ms/step`), **4.36× higher MBU** (`4.79% → 20.88%` at `ctx_mid=1152` vs. `1,637.99 GB/s`; **29.81%** active-only MBU), and **-48.7% peak HBM** (`7.58 → 3.89 GiB`).
- **Static-SDPA (post-fix donated)** achieved a **2.45× wall-clock speedup** (`17.723 → 7.238 ms/step`, **4,421 tok/s** at `B=32`), **2.75× active forward speedup** (`16.028 → 5.832 ms/step` mean; alternating even `~5.47 ms` / odd `~6.25 ms`), **2.45× higher MBU** (`5.46% → 13.37%`), and **-49.9% peak HBM** (`6.63 → 3.32 GiB`), currently trailing Paged-RPA solely because of the **3.554 ms/step** aliasing-order bug above.

### 3. Pallas `ragged_paged_attention_kernel` & S vs. L Latency at `num_kv_pages_per_block=4` (Measured)

- **All 12 layers (`transformer.h.0`–`11`) fired `ragged_paged_attention_kernel.12`..`.23`** (`occ=15` each, 180 calls total), totaling **43.889 ms** (Events DB; `43.870 ms` in `get_hlo_stats`) = **2.926 ms/step** (**90.44% of active XLA op time**, **64.02% of wall profile time**).
- **S layers (`window=512`, `sw=513`, 9 layers) and L layers (`window=2048`, `sw=None`, 3 layers) have virtually identical latency at `num_kv_pages_per_block=4`:**
  - **9 S layers:** mean **243.91 µs/call** (range `243.65–244.70 µs`), compiled with distinct MLIR body #0 (`38,520` base64 bytes).
  - **3 L layers:** mean **243.59 µs/call** (range `243.41–243.86 µs`), compiled with distinct MLIR body #1 (`37,996` base64 bytes).
  - **Inferred conclusion:** Although the sliding-window mask is compiled into S layers (larger MLIR body and `+0.32 µs` mask overhead), `ragged_paged_attention` does **not** skip leading out-of-window KV blocks (`[0..511]`) at `kv_lens = 1034..1048`. Lowering `num_kv_pages_per_block` from `8 → 4` shaved only `~6–10 µs/layer` off uncontended layers (`249–260 → 243.7 µs`); the larger `-0.61 ms/step` RPA drop (`3.535 → 2.926 ms/step`) came from eliminating the pre-fix copy storm's mid-step HBM congestion spike on layers 4–6 (`595.1 → 244.7 µs` on Layer 6).
  - Furthermore, **Paged-RPA (`243.7 µs/layer`) is 1.72× slower per layer than uncontended Static-SDPA (`142.1 µs/layer` = `66.4 µs QK^T + 75.7 µs PV`)** despite reading at most the same 192 MiB/layer (3 blocks of 512 tokens with padded `H_kv=8`, vs. 2,048 tokens with unpadded `H_kv=6` in Static-SDPA), achieving only ~46% active hardware HBM bandwidth vs. Static-SDPA's ~86.5%.

### 4. Remaining Top Bottlenecks (Measured)

- **Paged-RPA (4.635 ms/step wall TPOT):**
  1. **Attention (`kernel-block`, 64.02% wall / 90.44% active — 2.926 ms/step):** 12 × `ragged_paged_attention_kernel.*` (`243.7 µs/layer`, S == L, +33.3% `H_kv` padding, ~46% active hardware HBM BW).
  2. **Host IDLE (`host-critical-path`, 29.21% wall [30.01% of step-to-step TPOT] — 1.392 ms/step):** Blocking per-step `CopyTpuToCpu` D2H `.tolist()` (`engine.py:380`) + `_sync_device()` (`infer_bench.py:104`) + Python row loop + H2D `torch.tensor(s64[32])` + TorchDynamo dispatch (`argmax → as_strided` `1.128 ms` + `as_strided → fwd` `0.251 ms`).
  3. **Weights / Linear Matmuls (`other`, 3.16% wall / 4.46% active — 0.144 ms/step):** `convolution fusion` (61 ops), led by `lm_head` (`67.20 µs`, reading `f32[32768,768]` = 96 MiB at `1,454.6 GB/s`) + 12 MLP `c_proj` fusions (`4.2–4.9 µs` each).
  4. **VMEM Embedding Prefetch (`other`, 1.52% wall — 0.070 ms/step):** `copy-done.1` (`26.8 µs`) + `copy-done` (`17.4 µs`) staging `wte` `bf16[32768,768]` into VMEM.
- **Static-SDPA (7.238 ms/step wall TPOT):**
  1. **Mis-Aliased KV Permutation Copies (`other`, 49.90% wall / 61.14% active — 3.554 ms/step):** 24 × 96 MiB `copy.*` ops from interleaved-vs-grouped return order mismatch in `gpt.py:623` / `engine.py:444–449`.
  2. **Padded Static-SDPA Attention (`recompilation-padding`, 25.87% wall / 31.70% active — 1.852 ms/step `loop fusion`, of which 24 `convert_reduce_fusion` = 1.824 ms/step):** Scans all 2,048 padded slots on all 12 layers (`142.1 µs/layer` uncontended, `152.0 µs/layer` mean).
  3. **Host IDLE (`host-critical-path`, 18.38% wall [19.00% of step-to-step TPOT] — 1.378 ms/step):** Identical D2H `.tolist()` / Python / H2D / TorchDynamo stall (`1.106 ms` + `0.264 ms`).
  4. **Weights / Linear Matmuls (`other`, 2.34% wall — 0.168 ms/step):** `convolution fusion` (`lm_head` `91.08 µs` mean, oscillating `66.3 µs` even / `112–124 µs` odd).

---

## 1. Trace Coverage & Data Quality (Measured)

Both traces are complete single-chip Cloud TPU v6e (`TPU v6 Lite`) captures covering all 15 profiled decode steps (`gpt_L578_split3_fwd`, `tt_jit_add`, `tt_jit_argmax`, `tt_jit_execute_as_strided` × 15 = 60 `XLA Modules` events) plus full host Python/PJRT timelines. Hardware performance counter rows (`counters_0`, 43,641 rows) are excluded from `op_event_counts` per diagnostic protocol.

| Trace | Host / Trace File | Devices Traced | Devices with Op Events | TensorCore XLA Op Occurrences (excl. counters) | XLA Module Launches | Steps Captured | Coverage Note |
|---|---|---|---|---:|---:|---:|---|
| 1. `infer d12 B32 Paged-RPA (post-fix donated)` | `t1v-n-794bc51d-w-0_bs32` (9.40 MB) | `TPU:0`, `cpu:0` | `TPU:0` | **10,545** (703 ops × 15 steps; 43,641 `counters_0` excluded) | 60 (4 mods × 15) | 15 decode steps | Complete single-chip decode capture |
| 2. `infer d12 B32 Static-SDPA (post-fix donated)` | `t1v-n-794bc51d-w-0_bs32` (9.33 MB) | `TPU:0`, `cpu:0` | `TPU:0` | **12,075** (805 ops × 15 steps; 43,641 `counters_0` excluded) | 60 (4 mods × 15) | 15 decode steps | Complete single-chip decode capture |

---

## 2. What XProf Cost Models Cannot See (Caveats & Unavailable Signals)

1. **Opaque Pallas Custom Calls (`ragged_paged_attention_kernel.12`..`.23`):**
   - On Trace 1 (`Paged-RPA`), `custom-call` accounts for **64.29% of wall time** (**90.82% of active XLA op time**). `get_roofline_model` and `get_kpi_metrics` report `flops_provenance = "mixed"`, `derived_flops_fraction = 0.0002`, `has_opaque_custom_calls = true`, and warn explicitly that XLA assigns 0 FLOPs / 0 HBM roofline bytes to opaque Pallas kernels.
   - Consequently, Trace 1's roofline HBM utilization (**7.51%**, `114.58 GiB/s`) and roofline compute efficiency (**0.17%**) are **strict lower bounds** that exclude all 12 Pallas RPA kernels. True hardware utilization including inside Pallas kernels is measured via `get_utilization_viewer` / `get_kernel_utilization` hardware counters (**32.53%** HBM BW, **1.64%** MXU, **13.24%** Vector ALUs).
   - On Trace 2 (`Static-SDPA`), `custom-call` is only **0.16%** of wall time (tiny XLA `X64SplitHigh`/`X64SplitLow`/`X64Combine` ops for 64-bit token IDs and `argmax`), so `get_roofline_model` (`66.63%` HBM BW, `1,016.44 GiB/s`) sees essentially all attention and copy HBM traffic (`flops_provenance = "opaque_custom_call"`, `derived_flops_fraction = 0.0` solely due to those 0.16% X64 helpers).
2. **Missing Step Markers (`step_time_ms: "0.00"`):**
   - Neither trace emits explicit XProf step-marker annotations (`get_step_trace` returns `status: "NO_DATA"`, `check_host_boundness` returns `status: "INSUFFICIENT_DATA"`, and `get_overview` / `get_kpi_metrics` report `step_time_ms: "0.00"`). Exact wall TPOT and active decode latencies are therefore measured directly from `XLA Modules` timestamps in `query_events_db`.
   - `get_kpi_metrics` / `get_overview` also report `mxu_utilization_percent: "0.0%"` on both traces; actual hardware MXU utilization is measured from `get_utilization_viewer` / `get_kernel_utilization`.
3. **LLO Debug Info Absent (`status: UNAVAILABLE`, `reason: LLO_DATA_ABSENT`):**
   - `get_llo_analysis` returned `status: "UNAVAILABLE"`, `reason: "LLO_DATA_ABSENT"` on both traces. Pallas `ragged_paged_attention_kernel.*` ops are therefore reported as opaque timing blocks without internal VLIW bundle utilization or register-spill breakdowns. To inspect LLO schedules in a future capture, export `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` strictly before `import jax` (without `--xla_xprof_enable_custom_call_tracing`).
4. **Hardware Counter Window Denominator (`get_utilization_viewer`):**
   - `get_utilization_viewer` averages hardware counters over the entire capture window (free-running TensorCore clock, including inter-step TPU IDLE). Dividing Trace 1's whole-capture hardware HBM utilization (`32.53%`) by its active duty cycle (`70.8%`) yields an active-period hardware HBM utilization of **~45.95%** (vs. Static-SDPA's `59.12% / 81.6% ≈ 72.5%`).

---

## 3. Headline Metrics Comparison: Post-Fix vs. Pre-Fix (Measured)

**MBU Formula (consistent with `scripts/infer_bench.py` and `reports/p3_infer_d24_xprof_report.md`):**
- Model stored parameter bytes (`weight_bytes` verified from 91 HLO weight parameters): **792,725,384 bytes (792.73 MB / 756.00 MiB)** (`176,160,768 bf16` embedding params = `352.32 MB` + `110,100,962 f32` linear/gate params = `440.40 MB`). *(Note: decode only gathers 32 rows of the embedding tables per step, so physical HBM weight traffic is ~440.4 MB rather than 792.7 MB; `infer_bench.py` includes full stored `weight_bytes` in MBU.)*
- Model active KV read bytes (`B=32`, `SSSL`: 9 × `S@512` + 3 × `L@ctx`, `2 × 6 × 128 × 2 = 3,072 B/tok/layer`):
  - At `infer_bench.py` representative `context_mid = 1152`: **792,723,456 bytes (792.72 MB)** → total `bytes_per_step` = **1,585,448,840 bytes (1,585.45 MB)**.
  - At profiled steps 10–24 midpoint `context = 1041`: **759,988,224 bytes (759.99 MB)** → total `bytes_per_step` = **1,552,713,608 bytes (1,552.71 MB)**.
- Peak HBM BW (`get_roofline_model` `device_info` & `nanochat/common.py:449`): `1,525.5 GiB/s` = **1,637.99 GB/s** (`1,637,993,144,320 B/s`).

| Metric | Source Tool | Pre-Fix Paged-RPA | **Post-Fix Paged-RPA (Donated)** | Delta (Paged) | Pre-Fix Static-SDPA | **Post-Fix Static-SDPA (Donated)** | Delta (Static) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Median Wall TPOT (`fwd → fwd`)** | `query_events_db` | 20.194 ms | **4.635 ms** (avg 4.639) | **-77.0% (4.36×)** | 17.723 ms | **7.238 ms** (avg 7.252) | **-59.2% (2.45×)** |
| **Wall TPOT Range (14 intervals)** | `query_events_db` | — | **4.599 – 4.769 ms** | Tight (±1.7%) | — | **6.809 – 7.732 ms** | Even/odd oscillation |
| **Decode Throughput (`B=32`)** | Computed (`32 / TPOT`) | 1,585 tok/s | **6,904 tok/s** (avg 6,898) | **+335.6% (4.36×)** | 1,806 tok/s | **4,421 tok/s** (avg 4,413) | **+144.8% (2.45×)** |
| **Active `gpt_L578_split3_fwd` / step** | `query_events_db` | 18.428 ms | **3.221 ms** (med 3.221) | **-82.5% (5.72×)** | 16.028 ms | **5.832 ms** (med 5.579) | **-63.6% (2.75×)** |
| **Active All 4 Modules / step** | `query_events_db` | 18.450 ms | **3.247 ms** (15-step avg) | **-82.4% (5.68×)** | 16.050 ms | **5.855 ms** (15-step avg) | **-63.5% (2.74×)** |
| **Total 15-Step Profile Span** | `get_roofline_model` | 301.663 ms | **68.523 ms** | -77.3% | 264.496 ms | **107.384 ms** | -59.4% |
| **Device Duty Cycle / IDLE** | `get_overview`, `get_kpi_metrics` | 91.7% / 8.3% | **70.8% / 29.2%** | -20.9 pp duty | 91.0% / 9.0% | **81.6% / 18.4%** | -9.4 pp duty |
| **Inter-Step Host IDLE / step** | `query_events_db` | 1.669 ms | **1.392 ms** (30.0% TPOT) | -0.277 ms | 1.591 ms | **1.378 ms** (19.0% TPOT) | -0.213 ms |
| **Model Bandwidth Util (MBU @ `ctx=1152`, `1,638 GB/s`)** | Computed | 4.79% | **20.88%** (active: 29.81%) | **+16.09 pp (4.36×)** | 5.46% | **13.37%** (active: 16.53%) | **+7.91 pp (2.45×)** |
| **MBU @ profiled `ctx=1041` (`1,638 GB/s`)** | Computed | — | **20.45%** | — | — | **13.10%** | — |
| **Hardware HBM BW Util (whole capture)** | `get_utilization_viewer` | 66.58% | **32.53%** (~46.0% active) | -34.05 pp | 65.29% | **59.12%** (~72.5% active) | -6.17 pp |
| **Hardware HBM Read / Write Split** | `get_utilization_viewer` | 58.16% R / 41.84% W | **99.63% R / 0.37% W** | **-41.47 pp writes** | 57.48% R / 42.52% W | **68.95% R / 31.05% W** | -11.47 pp writes |
| **Roofline HBM BW Util** | `get_roofline_model` | 60.39% (921.3 GiB/s) | **7.51%** (114.6 GiB/s, **lower bound**) | Excludes opaque RPA | 68.88% (1,050.8 GiB/s) | **66.63%** (1,016.4 GiB/s) | -2.25 pp |
| **Hardware MXU Utilization** | `get_utilization_viewer` | 0.57% | **1.64%** (`matpush`: 10.15%) | **+1.07 pp (2.88×)** | 0.04% | **0.10%** (`matpush`: 0.79%) | +0.06 pp |
| **Hardware XLU / Vector ALU / Scalar** | `get_utilization_viewer` | — / 4.09% / 2.22% | **0.82% / 13.24% / 1.28%** | +9.15 pp VALU | — / 6.97% / 2.05% | **16.69% / 10.54% / 1.31%** | High XLU (SDPA) |
| **Peak HBM Usage / 31.24 GiB** | `get_memory_profile` | **7.58 GiB** (24.26%) | **3.89 GiB** (12.45%) | **-3.69 GiB (-48.7%)** | **6.63 GiB** (21.22%) | **3.32 GiB** (10.63%) | **-3.31 GiB (-49.9%)** |
| Peak HBM Breakdown (Heap / Stack / Frag) | `get_memory_profile` | 6.80 / 0.77 GiB | **3.79 / 0.09 GiB** (2.95%) | Zero copy buffers | 5.31 / 1.32 GiB | **3.05 / 0.27 GiB** (10.54%) | **480 MiB copy scratch** |
| **Redundant Full-KV Copies / step** | `get_hlo_stats`, `query_events_db` | **14.644 ms** (72.83%) | **0.000 ms (0.00%)** | **-14.644 ms (-100%)** | **13.269 ms** (75.26%) | **3.554 ms (49.64%)** | **-9.715 ms (-73.2%)** |
| **Attention Execution / step** | `query_events_db`, `get_hlo_stats` | 3.535 ms (12× RPA) | **2.926 ms** (12× RPA, 64.0%) | -0.609 ms (-17.2%) | 2.409 ms (SDPA) | **1.824 ms** (SDPA, 25.5%) | -0.585 ms (-24.3%) |
| **Linear Matmuls (`convolution fusion`) / step** | `get_hlo_op_profile` | 0.148 ms | **0.144 ms** (3.16%) | Identical | 0.152 ms | **0.168 ms** (2.34%) | +0.016 ms (odd dip) |

---

## 4. Exact Verification of KV-Cache Copy Elimination & Static-SDPA Aliasing Bug

### 4.1 Copy Pass Accounting: Pre-Fix vs. Post-Fix (Measured)

| KV Copy Component | Pre-Fix Paged-RPA | Post-Fix Paged-RPA | Pre-Fix Static-SDPA | Post-Fix Static-SDPA | Status |
|---|---:|---:|---:|---:|---|
| 1. Full-KV Entry/Exit `copy.*` | 4.445 ms/step (`copy.914`, 3 GiB) | **0.000 ms/step** (0 KV copies) | 5.041 ms/step (`copy.252/.414/.185`) | **3.554 ms/step** (**24 × 96 MiB `copy.*`**) | Paged: **Eliminated**; Static: **Bug remains** |
| 2. 5D Slice Copies (`as_strided.*`) | 5.200 ms/step (12 × 256 MiB) | **0.000 ms/step** (0 KV slices) | 4.111 ms/step (24 × 96 MiB) | **0.000 ms/step** (0 KV slices) | **100% Eliminated in both** |
| 3. 5D Writeback (`constant_dynamic-update-slice_fusion.*`) | 4.983 ms/step (12 × 256 MiB) | **0.000 ms/step** (`0` ops) | 4.067 ms/step (24 × 96 MiB) | **0.000 ms/step** (`0` ops) | **100% Eliminated in both** |
| **Total Redundant Full-KV Copies** | **14.644 ms/step** | **0.000 ms/step (-100%)** | **13.269 ms/step** | **3.554 ms/step (-73.2%)** | — |
| Legitimate 1-Token KV Update (`DUS`) | ~0.02 ms (`fusion.393`) | **0.0071 ms/step** (12 × `0.59 µs` in-place) | 0.073 ms (`dus.115`) | **0.1133 ms/step** (24 × `3.75–6.77 µs` in-place) | Expected in-place 1-token write |
| Residual Non-KV `copy.*` / `as_strided` | 0.016 ms/step | **0.0248 ms/step** (logits `5.8 µs`, RoPE `8.2 µs`, etc.) | 0.050 ms/step | **0.0210 ms/step** (logits `3.9 µs`, RoPE `8.2 µs`, etc.) | Negligible (<0.5%) |

### 4.2 HLO Proof — Paged-RPA (`gpt_L578_split3_fwd`, `program_id=16420644190660620196`)

From `get_graph_viewer --output_type=short_txt`:
- **12-for-12 exact input-output donation:** `input_output_alias={ {2}: (13, {}, may-alias), {3}: (23, {}, may-alias), ..., {13}: (103, {}, may-alias) }`.
- `ROOT tuple.140` returns `(copy.296, copy-done.50, bitcast.38.kv_pages_hbm_ref, bitcast.60.kv_pages_hbm_ref, ..., bitcast.270.kv_pages_hbm_ref)` in exact layer order `0..11`, matching `Arg_13..Arg_103` 1-to-1.
- Each layer updates its donated buffer in place via `copy_dynamic-update-slice_fusion.*` (`fused_computation.201`), writing only `bf16[32,1,16,128]` (128 KiB) at `param_1` (`pos_idx`) into `bf16[32,2048,16,128]` in **0.59 µs**.
- `get_peak_allocations` confirms `gpt_L578_split3_fwd` allocates **3,841.63 MiB** total = **12 × 256 MiB** (`3,072 MiB`) donated KV buffers + model weights (`756 MiB`) + minor temporaries (`13.6 MiB`) — **zero 256 MiB copy allocations**.

### 4.3 HLO Proof — Static-SDPA Interleaved-vs-Grouped Aliasing Mismatch (`program_id=17019975026296220046`)

From `get_graph_viewer --output_type=short_txt`, `get_hlo_stats`, and `get_peak_allocations`:
- `input_output_alias` pairs output indices `{2..25}` with **interleaved** KV parameters `(Arg_13=L0 K, Arg_14=L0 V, Arg_23=L1 K, Arg_24=L1 V, ..., Arg_113=L11 K, Arg_114=L11 V)` (matching layer execution order in `gpt.py:606`).
- `ROOT tuple.116` returns the 24 updated KV tensors in **grouped** order `(L0 K..L11 K, L0 V..L11 V)` (from `gpt.py:623`: `return (logits, next_prev_embedding, *out_kv_a, *out_kv_b)`).
- Every single mismatched slot forces a full 96 MiB HBM-to-HBM `bf16[32,2048,6,128]{3,1,2,0:T(8,128)(2,1)}` copy (identical input/output layout!), and two slots (`L6 V` and `L10 V`) incur **double copies** (both pre-DUS and post-DUS) to break permutation cycles:

| `ROOT tuple` OutIdx | `input_output_alias` Target | Actual `ROOT` Expression | Origin Buffer | Pre-DUS Copy (`avg µs`) | Post-DUS Copy (`avg µs`) | Total Copy (µs/step) | Match? |
|---:|---|---|---|---|---|---:|:---:|
| 2 | `L0 K` (`Arg_13`) | `dynamic_update_slice.0` | `L0 K` (`Arg_13`) | — | — | **0.00** | **MATCH** |
| 3 | `L0 V` (`Arg_14`) | `copy.292` | `L1 K` (`Arg_23`) | — | `copy.292` (138.5) | 138.55 | MISMATCH |
| 4 | `L1 K` (`Arg_23`) | `copy.293` | `L2 K` (`Arg_31`) | — | `copy.293` (139.3) | 139.28 | MISMATCH |
| 5 | `L1 V` (`Arg_24`) | `copy.294` | `L3 K` (`Arg_41`) | — | `copy.294` (138.1) | 138.06 | MISMATCH |
| 6 | `L2 K` (`Arg_31`) | `copy.295` | `L4 K` (`Arg_49`) | — | `copy.295` (140.7) | 140.70 | MISMATCH |
| 7 | `L2 V` (`Arg_32`) | `copy.296` | `L5 K` (`Arg_59`) | — | `copy.296` (147.0) | 147.04 | MISMATCH |
| 8 | `L3 K` (`Arg_41`) | `dynamic_update_slice.12` | `L6 K` (`Arg_67`) | `copy.279` (138.2) | — | 138.20 | MISMATCH |
| 9 | `L3 V` (`Arg_42`) | `dynamic_update_slice.14` | `L7 K` (`Arg_77`) | `copy.281` (138.2) | — | 138.23 | MISMATCH |
| 10 | `L4 K` (`Arg_49`) | `dynamic_update_slice.16` | `L8 K` (`Arg_85`) | `copy.283` (143.0) | — | 143.03 | MISMATCH |
| 11 | `L4 V` (`Arg_50`) | `dynamic_update_slice.18` | `L9 K` (`Arg_95`) | `copy.285` (153.3) | — | 153.32 | MISMATCH |
| 12 | `L5 K` (`Arg_59`) | `dynamic_update_slice.20` | `L10 K` (`Arg_103`) | `copy.287` (148.8) | — | 148.78 | MISMATCH |
| 13 | `L5 V` (`Arg_60`) | `dynamic_update_slice.22` | `L11 K` (`Arg_113`) | `copy.289` (170.5) | — | 170.47 | MISMATCH |
| 14 | `L6 K` (`Arg_67`) | `copy.303` | `L0 V` (`Arg_14`) | — | `copy.303` (138.5) | 138.52 | MISMATCH |
| 15 | `L6 V` (`Arg_68`) | `copy.304` | `L1 V` (`Arg_24`) | — | `copy.304` (138.1) | 138.12 | MISMATCH |
| 16 | `L7 K` (`Arg_77`) | `copy.305` | `L2 V` (`Arg_32`) | — | `copy.305` (145.1) | 145.08 | MISMATCH |
| 17 | `L7 V` (`Arg_78`) | `copy.306` | `L3 V` (`Arg_42`) | — | `copy.306` (138.3) | 138.32 | MISMATCH |
| 18 | `L8 K` (`Arg_85`) | `copy.307` | `L4 V` (`Arg_50`) | — | `copy.307` (152.4) | 152.44 | MISMATCH |
| 19 | `L8 V` (`Arg_86`) | `copy.308` | `L5 V` (`Arg_60`) | — | `copy.308` (164.6) | 164.60 | MISMATCH |
| 20 | `L9 K` (`Arg_95`) | `copy.309` | `L6 V` (`Arg_68`) | `copy.280` (138.2) | `copy.309` (189.7) | **327.91** | **DOUBLE COPY** |
| 21 | `L9 V` (`Arg_96`) | `dynamic_update_slice.15` | `L7 V` (`Arg_78`) | `copy.282` (138.2) | — | 138.20 | MISMATCH |
| 22 | `L10 K` (`Arg_103`) | `dynamic_update_slice.17` | `L8 V` (`Arg_86`) | `copy.284` (150.7) | — | 150.73 | MISMATCH |
| 23 | `L10 V` (`Arg_104`) | `dynamic_update_slice.19` | `L9 V` (`Arg_96`) | `copy.286` (138.1) | — | 138.13 | MISMATCH |
| 24 | `L11 K` (`Arg_113`) | `copy.313` | `L10 V` (`Arg_104`) | `copy.288` (138.4) | `copy.313` (187.0) | **325.42** | **DOUBLE COPY** |
| 25 | `L11 V` (`Arg_114`) | `dynamic_update_slice.23` | `L11 V` (`Arg_114`) | — | — | **0.00** | **MATCH** |
| **Total** | **24 KV buffers** | **2 matched, 22 mis-aliased** | — | **11 pre-DUS** | **13 post-DUS** | **3,553.16 µs (3.553 ms)** | **24 × 96 MiB** |

- **Even/Odd Step Oscillation in Static-SDPA (Measured):** Active `gpt_L578_split3_fwd` alternates cleanly between **5.45–5.60 ms** on even steps (0, 2, 4, 6, 8, 10, 12, 14) and **6.13–6.32 ms** on odd steps (1, 3, 5, 7, 9, 11, 13) (`+0.75 ms`). On odd steps, late-step HBM-bound ops slow down uniformly by ~1.6×–1.9× (`copy.309`: `141 → 248–276 µs`, `copy.313`: `138 → 240–248 µs`, `convert_reduce_fusion.12`: `75.4 → 125–132 µs`, `lm_head`: `66.3 → 112–124 µs`), while mid-step `copy.279` remains `138.1 µs` on every step. **Inferred:** Eliminating the 4.85 GB/step redundant copy writes via the interleaved-return fix will cut both the 3.55 ms copy cost and the sustained HBM write pressure driving the odd-step tail slowdown.

---

## 5. Pallas `ragged_paged_attention_kernel` Per-Layer Verification & S vs. L Analysis (Measured)

All 12 layers fired `ragged_paged_attention_kernel.12` through `.23` (`occ=15` each, `query_events_db` + `get_hlo_stats` + `get_graph_viewer`):

- **Dispatcher:** `/tmp/nanochat_p3/nanochat/flash_attention.py:259` (`_tpu_rpa_with_kv_update` calling `rpa_mod.ragged_paged_attention`), invoked via `/tmp/nanochat_p3/nanochat/engine.py:426` and TorchTPU wrapper `/mnt/disks/data/tpu_venv/lib/python3.12/site-packages/torch_tpu/_internal/pallas/pallas.py:1381`.
- **Kernel File (from HLO stack metadata on remote TPU VM):** `/mnt/disks/data/tpu_venv/lib/python3.12/site-packages/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py:899`.
- **Call Shapes (identical across all 12 layers, verbatim with `{layout}` from HLO):**
  - Operands: `s32[32]{0:T(128)S(1)}` (`kv_lens`), `s32[32,16]{1,0:T(8,128)S(1)}` (`page_indices`), `s32[33]{0:T(128)S(1)}` (`cu_q_lens`), `s32[2]{0:T(128)S(1)}` (`seq_buf_idx`), `s32[1]{0:T(128)}` (`num_seqs={32}`), `bf16[32,8,128]{2,1,0:T(8,128)(2,1)S(1)}` (`q`, padded `H 6→8`), `bf16[512,128,16,128]{3,2,1,0:T(8,128)(2,1)}` (`kv_pages`, 256 MiB, padded `2*H_kv 12→16`).
  - Output: `bf16[32,8,128]{2,1,0:T(8,128)(2,1)S(1)}`.

| Layer | `SSSL` Window | Trace Name | MLIR Body (`base64` len) | Calls | Total (ms) | Min (µs) | P50 (µs) | Mean (µs) | Max (µs) | Pre-Fix P50 (µs) | Delta vs. Pre-Fix |
|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | S (512, `sw=513`) | `ragged_paged_attention_kernel.12` | Body #0 (38,520) | 15 | 3.6556 | 243.43 | 243.75 | 243.71 | 243.88 | 249.2 | -5.5 µs |
| 1 | S (512, `sw=513`) | `ragged_paged_attention_kernel.13` | Body #0 (38,520) | 15 | 3.6611 | 243.87 | 244.04 | 244.07 | 244.39 | 253.3 | -9.3 µs |
| 2 | S (512, `sw=513`) | `ragged_paged_attention_kernel.14` | Body #0 (38,520) | 15 | 3.6548 | 243.34 | 243.60 | 243.65 | 244.03 | 260.3 | -16.7 µs |
| 3 | **L (2048)** | `ragged_paged_attention_kernel.15` | Body #1 (37,996) | 15 | 3.6579 | 243.63 | 243.88 | 243.86 | 244.17 | 255.8 | -11.9 µs |
| 4 | S (512, `sw=513`) | `ragged_paged_attention_kernel.16` | Body #0 (38,520) | 15 | 3.6559 | 243.50 | 243.75 | 243.72 | 243.92 | 285.3 | -41.6 µs |
| 5 | S (512, `sw=513`) | `ragged_paged_attention_kernel.17` | Body #0 (38,520) | 15 | 3.6549 | 243.43 | 243.65 | 243.66 | 243.90 | 359.8 | -116.2 µs |
| 6 | S (512, `sw=513`) | `ragged_paged_attention_kernel.18` | Body #0 (38,520) | 15 | 3.6705 | 244.37 | 244.69 | 244.70 | 245.12 | **592.8** | **-348.1 µs** |
| 7 | **L (2048)** | `ragged_paged_attention_kernel.19` | Body #1 (37,996) | 15 | 3.6523 | 243.23 | 243.42 | 243.49 | 243.94 | 252.7 | -9.3 µs |
| 8 | S (512, `sw=513`) | `ragged_paged_attention_kernel.20` | Body #0 (38,520) | 15 | 3.6556 | 243.42 | 243.69 | 243.71 | 244.03 | 248.8 | -5.1 µs |
| 9 | S (512, `sw=513`) | `ragged_paged_attention_kernel.21` | Body #0 (38,520) | 15 | 3.6635 | 243.92 | 244.24 | 244.23 | 244.64 | 252.5 | -8.3 µs |
| 10 | S (512, `sw=513`) | `ragged_paged_attention_kernel.22` | Body #0 (38,520) | 15 | 3.6556 | 243.41 | 243.67 | 243.70 | 244.13 | 250.0 | -6.3 µs |
| 11 | **L (2048)** | `ragged_paged_attention_kernel.23` | Body #1 (37,996) | 15 | 3.6511 | 243.18 | 243.27 | 243.41 | 244.42 | 253.4 | -10.1 µs |
| **Total** | **9 S + 3 L** | **12 Pallas RPA kernels** | **2 bodies** | **180** | **43.889** | — | **S: 243.91 / L: 243.59** | **243.83 µs** | — | **avg 294.6 µs** | **-0.61 ms/step** |

**Key Observations (Inferred from Measured Timings & HLO):**
1. **Zero S-vs-L speedup in Pallas RPA:** Even with `num_kv_pages_per_block=4` (512 tokens/block, so an `S@512` window at `pos=1034..1048` only needs blocks `[512..1023]` and `[1024..1535]` = 128 MiB vs. 3 blocks = 192 MiB for `L`), the 9 `S` layers average **243.91 µs** vs. **243.59 µs** for the 3 `L` layers (`+0.32 µs` mask overhead). The kernel does not skip leading out-of-window KV blocks (`[0..511]`).
2. **Pre-fix mid-step congestion completely resolved:** Eliminating the 19.3 GB/step KV copy storm eliminated the layers 4–6 HBM dip (`L6`: `592.8 → 244.7 µs`), stabilizing all 12 layers within a `1.3 µs` band (`243.4–244.7 µs`) and cutting step-to-step active variance to `±1.5 µs` (`3.220–3.223 ms`).
3. **Why Static-SDPA's raw attention (`142.1 µs/layer`) beats Paged-RPA (`243.8 µs/layer`) by 1.72×:**
   - Static-SDPA's `convert_reduce_fusion` streams unpadded contiguous `K` (`96 MiB`, `66.4 µs` = `1,446 GiB/s`, 94.8% peak HBM) and `V` (`96 MiB`, `75.7 µs` = `1,268 GiB/s`, 83.1% peak HBM) via TPU vector/XLU lanes (`16.7% XLU`, `0.10% MXU`), completing 192 MiB/layer in **142.1 µs** uncontended (`1.705 ms/step` across 12 layers; `1.824 ms/step` mean including odd-step dip).
   - Paged-RPA pads `H_kv 6 → 8` (+33.3% bytes/token), reads 3 blocks = **192 MiB/layer** across `32` individual `q_len=1` sequences (96 small 2 MiB per-seq DMAs with MXU tile padding, `1.64% MXU` / `10.15% MXU matpush`), achieving only **~769 GiB/s (~50.4% peak HBM BW)** inside the kernel (**~46% active whole-step HBM BW**).
   - **Implication for `d12` (`H_kv=6`) vs. larger models:** Once the 2-line Static-SDPA return-order bug is fixed, Static-SDPA will be ~1.0–1.1 ms/step faster than Paged-RPA at `T_max=2048, B=32, prompt=1024`. Paged-RPA's advantages emerge when (a) `H_kv` is a multiple of 8 (no 33% padding tax), (b) `T_max >> context` (sparse occupancy, e.g., `T_max=8192+` at `ctx=1024`), or (c) `S` layers pass a ring-buffer / windowed `page_indices` subset (`pages_per_seq = 5` instead of `16`) so RPA physically cannot DMA out-of-window blocks!

---

## 6. Decode Step Anatomy & Remaining Bottlenecks (Measured)

### 6.1 Complete Category Breakdown (`get_hlo_op_profile --view=category`)

#### Trace 1: `infer d12 B32 Paged-RPA (post-fix donated)` (`total_profile_time_ms = 68.5233 ms`, 15 steps)
| Category | Total Self Time (ms) | Per-Step (ms) | Share of Wall (%) | Share of Active (%) | Bytes Accessed (GB) | FLOPs (GFLOP) | Ops | Top Op |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `custom-call` | **44.0539** | **2.9369** | **64.29%** | **90.82%** | 96.660 | 0.377 | 42 | `ragged_paged_attention_kernel.18` |
| `IDLE` | **20.0187** | **1.3346** | **29.21%** | — | 0.000 | 0.000 | 1 | `IDLE` |
| `convolution fusion` | **2.1644** | **0.1443** | **3.16%** | **4.46%** | 6.150 | 107.442 | 61 | `multiply_bitcast_fusion` (`lm_head`) |
| `copy-done` | **1.0434** | **0.0696** | **1.52%** | **2.15%** | 3.175 | 0.000 | 58 | `copy-done.1` (`wte` VMEM prefetch) |
| `loop fusion` | **0.5887** | **0.0392** | **0.86%** | **1.21%** | 0.371 | 0.680 | 244 | `bitcast_reduce_fusion` (`argmax`) |
| `data formatting` | **0.3006** | **0.0200** | **0.44%** | **0.62%** | 0.348 | 0.000 | 49 | `copy.296` (logits) |
| `custom fusion` | **0.2131** | **0.0142** | **0.31%** | **0.44%** | 0.010 | 0.000 | 7 | `gather_fusion.4` (`value_embeds`) |
| `non-fusion elementwise` | **0.1316** | **0.0088** | **0.19%** | **0.27%** | 1.911 | 0.319 | 39 | `to_copy.4` (`f32→bf16` weight cast) |
| `async-start` / `copy-start` / `async-done` / `broadcast` | **0.0062** | **0.0004** | **0.01%** | **0.01%** | 9.970 | 0.000 | 203 | `slice-start.7` |

#### Trace 2: `infer d12 B32 Static-SDPA (post-fix donated)` (`total_profile_time_ms = 107.3839 ms`, 15 steps)
| Category | Total Self Time (ms) | Per-Step (ms) | Share of Wall (%) | Share of Active (%) | Bytes Accessed (GB) | FLOPs (GFLOP) | Ops | Top Op |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `data formatting` | **53.5822** | **3.5721** | **49.90%** | **61.14%** | 72.814 | 0.000 | 76 | `copy.309` (24 × 96 MiB KV copies) |
| `loop fusion` | **27.7796** | **1.8520** | **25.87%** | **31.70%** | 36.710 | 109.297 | 180 | `convert_reduce_fusion.12` (SDPA) |
| `IDLE` | **19.7417** | **1.3161** | **18.38%** | — | 0.000 | 0.000 | 1 | `IDLE` |
| `convolution fusion` | **2.5138** | **0.1676** | **2.34%** | **2.87%** | 6.154 | 107.460 | 61 | `multiply_bitcast_fusion` (`lm_head`) |
| `dynamic-update-slice` | **1.6997** | **0.1133** | **1.58%** | **1.94%** | 0.035 | 0.000 | 24 | `dynamic_update_slice.23` (1-tok KV) |
| `copy-done` | **1.2316** | **0.0821** | **1.15%** | **1.41%** | 3.106 | 0.000 | 100 | `copy-done.1` (`wte` VMEM prefetch) |
| `output fusion` | **0.2597** | **0.0173** | **0.24%** | **0.30%** | 0.731 | 0.992 | 24 | `select_convert_fusion.3` (SDPA mask) |
| `custom fusion` | **0.2488** | **0.0166** | **0.23%** | **0.28%** | 0.010 | 0.000 | 7 | `gather_fusion.6` (`value_embeds`) |
| `custom-call` | **0.1737** | **0.0116** | **0.16%** | **0.20%** | 0.000 | 0.000 | 30 | `custom-call.1` (`X64SplitHigh`) |
| `non-fusion elementwise` | **0.1324** | **0.0088** | **0.12%** | **0.15%** | 1.911 | 0.319 | 39 | `to_copy.4` (`f32→bf16` weight cast) |
| `copy-start` / `async-start` / `async-done` | **0.0111** | **0.0007** | **0.01%** | **0.01%** | 9.960 | 0.000 | 244 | `copy-start` |

### 6.2 Host IDLE Gap Anatomy (`query_events_db` Inter-Module Timeline, Measured)

Both traces execute the exact same 4 XLA modules per decode step (`gpt_L578_split3_fwd` → `tt_jit_add` [`1.48 µs`] → `tt_jit_argmax` [`9.81 / 9.97 µs`] → `tt_jit_execute_as_strided` [`14.41 / 12.09 µs`]) and stall identically for **1.38–1.39 ms/step** on host synchronization:

| Inter-Module TPU Gap | Paged-RPA Mean (µs) | Static-SDPA Mean (µs) | Host Critical-Path Events During Gap (`cpu:0`, Step 1) |
|---|---:|---:|---|
| `gpt_L578_split3_fwd → tt_jit_add` | 10.07 | 4.42 | Async PJRT dispatch of `cache_seqlens += 1` (`engine.py:451`) |
| `tt_jit_add → tt_jit_argmax` | 3.65 | 3.65 | Async PJRT dispatch of `torch.argmax` (`engine.py:270`) |
| `tt_jit_argmax → tt_jit_execute_as_strided` | **1,127.85** | **1,105.73** | **0–815 µs:** `CopyTpuToCpu` + `ReadSyncFlag` + `D2H Dispatch` (`next_ids[:,0].tolist()`, `engine.py:380` + `_sync_device()`, `infer_bench.py:104`); **815–887 µs:** Python `RowState` loop (`engine.py:385–415`); **887–1,080 µs:** H2D `BufferFromHostBuffer(s64[32])` (`engine.py:423`) |
| `tt_jit_execute_as_strided → next_fwd` | **250.70** | **263.87** | `TorchDynamo Cache Lookup` (~167 µs) + `Torch-Compiled Region: 0/3` (~162 µs) + `Execute (gpt_L578_split3_fwd)` launch (~159–179 µs) |
| **Total Inter-Step TPU IDLE** | **1,392.27 µs (1.392 ms)** | **1,377.68 µs (1.378 ms)** | **30.01% of Paged-RPA TPOT / 19.00% of Static-SDPA TPOT** |

---

## 7. Ranked Bottleneck Levers (Decode Phase)

### Trace 1: `infer d12 B32 Paged-RPA (post-fix donated)`

| Rank | Kind | Share (%) | Source Tool | Pct of Roofline | Summary | Next Step |
|---:|---|---:|---|---:|---|---|
| 1 | `kernel-block` | **64.02%** | `get_hlo_stats`, `get_roofline_model` | ~46% active HW HBM | **12 × `ragged_paged_attention_kernel.*` (2.926 ms/step, 243.8 µs/layer):** `H_kv 6→8` (+33% KV size), S layers do not skip leading `[0..511]` KV blocks (`243.9 µs` vs. L `243.6 µs`), and per-seq `q_len=1` Pallas loop achieves ~46–50% HBM BW vs. Static-SDPA's 86.5%. | (a) Pass only the active sliding-window pages (`pages_per_seq=5`) in `page_indices` for S layers (or switch `S` layers to a ring buffer) so RPA cannot DMA out-of-window blocks; (b) compare against fixed zero-copy Static-SDPA (expected ~1.1 ms/step faster on `d12` `H_kv=6`); (c) capture with `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` for LLO-level kernel tuning. |
| 2 | `host-critical-path` | **29.21%** | `get_overview`, `query_events_db` | — | **Inter-step TPU IDLE waiting on host (1.392 ms/step, 30.0% of wall TPOT):** blocking D2H `next_ids[:, 0].tolist()` (`engine.py:380`), `_sync_device()` (`infer_bench.py:104`), Python row loop, H2D `s64[32]` upload (`engine.py:423`), and TorchDynamo cache lookup (`~329 µs`). | Fuse `argmax` + `cache_seqlens += 1` + token feed into a multi-step on-device decode loop (or async double-buffered D2H token ring without per-step `.tolist()` / `accelerator.synchronize()`). |
| 3 | `other` | **3.16%** | `get_hlo_op_profile`, `get_hlo_stats` | 88.8% (`lm_head`) | **Transformer linear matmuls (`convolution fusion`, 0.144 ms/step):** `lm_head` (`67.2 µs`, `1,454.6 GB/s`) + 12 MLP/QKV/O projections read **420 MiB of `fp32` weights** and cast to `bf16` on the fly. | Cast eval/inference linear weights to `bfloat16` once at checkpoint load (`model.to(torch.bfloat16)`), halving linear weight HBM bytes (`420 → 210 MiB`, saving ~0.07 ms/step). |
| 4 | `other` | **1.52%** | `get_hlo_op_profile`, `get_hlo_stats` | — | **VMEM prefetch stalls (`copy-done.1` 26.8 µs + `copy-done` 17.4 µs; 0.070 ms/step total):** XLA MSA prefetches `bf16[32768,768]` `wte` table (48 MiB) into VMEM before gathering 32 rows. | Low priority after levers #1–#2; optionally constrain embedding table memory space if MSA over-prefetches. |

### Trace 2: `infer d12 B32 Static-SDPA (post-fix donated)`

| Rank | Kind | Share (%) | Source Tool | Pct of Roofline | Summary | Next Step |
|---:|---|---:|---|---:|---|---|
| 1 | `other` | **49.90%** | `get_hlo_op_profile`, `get_hlo_stats` | 64.8%–82.9% HBM | **24 × 96 MiB mis-aliased KV permutation `copy.*` ops (3.554 ms/step, 4.85 GB/step, 480 MiB scratch HBM, 31.05% HBM writes):** `gpt.py:623` returns grouped `(K0..K11, V0..V11)` while `input_output_alias` pairs interleaved `(K0, V0, ..., K11, V11)`. | **2-line fix:** Interleave `(K0, V0, K1, V1, ..., K11, V11)` identically in `engine.py:444–449` and `gpt.py:606–623` (`out_kv.extend((new_k_i, new_v_i))`) so all 24 KV buffers alias 1-to-1 with 0 copies (projected **-3.55 ms/step** and **-480 MiB HBM**, bringing TPOT to **~3.68 ms/step**). |
| 2 | `recompilation-padding` | **25.87%** | `get_hlo_op_profile`, `query_events_db` | 83%–95% HBM | **Padded static-shape masked SDPA (`loop fusion` 1.852 ms/step; 24 `convert_reduce_fusion` = 1.824 ms/step, 142.1 µs/layer uncontended):** streams all 2,048 static cache slots on all 12 layers, reading unused `[1049..2047]` padding and out-of-window `[0..511]` S-layer slots. | Allocate S-layer KV caches at `window_size=512` (or ring-buffer size `512`, cutting S-layer KV reads by **4×** from 96 → 24 MiB/tensor and cutting Static-SDPA attention from `1.71 ms` → `~0.75 ms/step`!). |
| 3 | `host-critical-path` | **18.38%** | `get_overview`, `query_events_db` | — | **Inter-step TPU IDLE waiting on host (1.378 ms/step, 19.0% of wall TPOT):** identical D2H `.tolist()`, `_sync_device()`, Python loop, H2D `s64[32]`, and TorchDynamo dispatch overhead. | Move `argmax` + `cache_seqlens` update + token feedback inside a multi-step on-device decode loop without per-step host sync. |
| 4 | `other` | **2.34%** | `get_hlo_op_profile`, `get_hlo_stats` | 65.5%–88.8% | **Transformer linear matmuls (`convolution fusion`, 0.168 ms/step):** `lm_head` (`91.1 µs` mean, `66.3 µs` even / `112–124 µs` odd) + MLP/QKV/O reading `fp32` weights. | Cast eval linear weights to `bfloat16` once at load time (`420 → 210 MiB`). |
| 5 | `other` | **1.58%** | `get_hlo_op_profile`, `get_hlo_stats` | — | **24 × 1-token `dynamic_update_slice` KV updates (0.113 ms/step, `3.75–6.77 µs` each):** in-place 1-token scatter on K and V per layer. | Expected minimal cost (becomes ~5% of active time after lever #1). |

---

## 8. Top 25 Hot Ops & Custom-Call Provenance, Fusion Context, and Call Shapes (Measured)

### 8.1 Trace 1: `infer d12 B32 Paged-RPA (post-fix donated)` — Top 25 Ops (`get_hlo_stats` + `get_top_hlo_ops` + `get_graph_viewer`)

| Rank | Trace Name | HLO Op | Category | Self Time (ms) | Wall Share (%) | Occ | Per-Call (µs) | BW (GB/s) | Source (`file:line`, wrapper skipped) | Fusion | Fused With |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `ragged_paged_attention_kernel.18` (L6, S) | `custom-call` | custom-call | 3.6689 | 5.35% | 15 | 244.60 | 0.0 | `.../ragged_paged_attention/kernel.py:899` (disp: `nanochat/flash_attention.py:259`) | `null` | `[]` |
| 2 | `ragged_paged_attention_kernel.21` (L9, S) | `custom-call` | custom-call | 3.6619 | 5.34% | 15 | 244.13 | 0.0 | `.../ragged_paged_attention/kernel.py:899` (disp: `nanochat/flash_attention.py:259`) | `null` | `[]` |
| 3 | `ragged_paged_attention_kernel.13` (L1, S) | `custom-call` | custom-call | 3.6595 | 5.34% | 15 | 243.97 | 0.0 | `.../ragged_paged_attention/kernel.py:899` (disp: `nanochat/flash_attention.py:259`) | `null` | `[]` |
| 4 | `ragged_paged_attention_kernel.15` (L3, L) | `custom-call` | custom-call | 3.6563 | 5.34% | 15 | 243.75 | 0.0 | `.../ragged_paged_attention/kernel.py:899` (disp: `nanochat/flash_attention.py:259`) | `null` | `[]` |
| 5 | `ragged_paged_attention_kernel.16` (L4, S) | `custom-call` | custom-call | 3.6543 | 5.33% | 15 | 243.62 | 0.0 | `.../ragged_paged_attention/kernel.py:899` (disp: `nanochat/flash_attention.py:259`) | `null` | `[]` |
| 6 | `ragged_paged_attention_kernel.20` (L8, S) | `custom-call` | custom-call | 3.6540 | 5.33% | 15 | 243.60 | 0.0 | `.../ragged_paged_attention/kernel.py:899` (disp: `nanochat/flash_attention.py:259`) | `null` | `[]` |
| 7 | `ragged_paged_attention_kernel.12` (L0, S) | `custom-call` | custom-call | 3.6540 | 5.33% | 15 | 243.60 | 0.0 | `.../ragged_paged_attention/kernel.py:899` (disp: `nanochat/flash_attention.py:259`) | `null` | `[]` |
| 8 | `ragged_paged_attention_kernel.22` (L10, S) | `custom-call` | custom-call | 3.6540 | 5.33% | 15 | 243.60 | 0.0 | `.../ragged_paged_attention/kernel.py:899` (disp: `nanochat/flash_attention.py:259`) | `null` | `[]` |
| 9 | `ragged_paged_attention_kernel.17` (L5, S) | `custom-call` | custom-call | 3.6533 | 5.33% | 15 | 243.55 | 0.0 | `.../ragged_paged_attention/kernel.py:899` (disp: `nanochat/flash_attention.py:259`) | `null` | `[]` |
| 10 | `ragged_paged_attention_kernel.14` (L2, S) | `custom-call` | custom-call | 3.6532 | 5.33% | 15 | 243.55 | 0.0 | `.../ragged_paged_attention/kernel.py:899` (disp: `nanochat/flash_attention.py:259`) | `null` | `[]` |
| 11 | `ragged_paged_attention_kernel.19` (L7, L) | `custom-call` | custom-call | 3.6507 | 5.33% | 15 | 243.38 | 0.0 | `.../ragged_paged_attention/kernel.py:899` (disp: `nanochat/flash_attention.py:259`) | `null` | `[]` |
| 12 | `ragged_paged_attention_kernel.23` (L11, L) | `custom-call` | custom-call | 3.6495 | 5.33% | 15 | 243.30 | 0.0 | `.../ragged_paged_attention/kernel.py:899` (disp: `nanochat/flash_attention.py:259`) | `null` | `[]` |
| 13 | `multiply_bitcast_fusion` (`lm_head`) | `fusion` | convolution fusion | 1.0080 | 1.47% | 15 | 67.20 | 1,454.6 | `nanochat/gpt.py:51` | `multiply_bitcast_fusion` | `abs, add, bitcast, broadcast, constant, convert, convolution, divide, exponential-minus-one, fusion, multiply, negate, sign` |
| 14 | `copy-done.1` (`wte` VMEM) | `copy-done` | copy-done | 0.4020 | 0.59% | 15 | 26.80 | 1,748.9 | `empty in trace` | `null` | `[]` |
| 15 | `copy-done` (`wte` VMEM) | `copy-done` | copy-done | 0.2616 | 0.38% | 15 | 17.44 | 2,688.1 | `empty in trace` | `null` | `[]` |
| 16 | `bitcast_reduce_fusion` (`argmax`) | `fusion` | loop fusion | 0.1195 | 0.17% | 15 | 7.97 | 490.2 | `empty in trace` | `bitcast_reduce_fusion` | `bitcast, broadcast, constant, copy, iota, reduce` |
| 17 | `copy.296` (logits `f32[32,1,32768]`) | `copy` | data formatting | 0.0873 | 0.13% | 15 | 5.82 | 1,342.5 | `empty in trace` | `null` | `[]` |
| 18 | `fusion.416` (L6 MLP `c_proj`) | `fusion` | convolution fusion | 0.0742 | 0.11% | 15 | 4.95 | 3,599.7 | `nanochat/gpt.py:51` | `fusion.416` | `add, bitcast, broadcast, constant, convert, convolution, fusion, multiply, reduce, reduce-precision, tuple` |
| 19 | `fusion.420` (L7 MLP `c_proj`) | `fusion` | convolution fusion | 0.0712 | 0.10% | 15 | 4.75 | 3,742.3 | `nanochat/gpt.py:51` | `fusion.420` | `add, bitcast, broadcast, constant, convert, convolution, fusion, multiply, reduce, reduce-precision, tuple` |
| 20 | `fusion.428` (L9 MLP `c_proj`) | `fusion` | convolution fusion | 0.0674 | 0.10% | 15 | 4.49 | 3,952.6 | `nanochat/gpt.py:51` | `fusion.428` | `add, bitcast, broadcast, constant, convert, convolution, fusion, multiply, reduce, reduce-precision, tuple` |
| 21 | `fusion.432` (L10 MLP `c_proj`) | `fusion` | convolution fusion | 0.0673 | 0.10% | 15 | 4.49 | 3,957.6 | `nanochat/gpt.py:51` | `fusion.432` | `add, bitcast, broadcast, constant, convert, convolution, fusion, multiply, reduce, reduce-precision, tuple` |
| 22 | `fusion.396` (L1 MLP `c_proj`) | `fusion` | convolution fusion | 0.0673 | 0.10% | 15 | 4.48 | 3,961.1 | `nanochat/gpt.py:51` | `fusion.396` | `add, bitcast, broadcast, constant, convert, convolution, fusion, multiply, reduce, reduce-precision, tuple` |
| 23 | `fusion.400` (L2 MLP `c_proj`) | `fusion` | convolution fusion | 0.0663 | 0.10% | 15 | 4.42 | 4,020.9 | `nanochat/gpt.py:51` | `fusion.400` | `add, bitcast, broadcast, constant, convert, convolution, fusion, multiply, reduce, reduce-precision, tuple` |
| 24 | `fusion.392` (L0 MLP `c_proj`) | `fusion` | convolution fusion | 0.0660 | 0.10% | 15 | 4.40 | 4,039.6 | `nanochat/gpt.py:51` | `fusion.392` | `add, bitcast, broadcast, constant, convert, convolution, fusion, multiply, reduce, reduce-precision, tuple` |
| 25 | `fusion.412` (L5 MLP `c_proj`) | `fusion` | convolution fusion | 0.0655 | 0.10% | 15 | 4.37 | 4,066.0 | `nanochat/gpt.py:51` | `fusion.412` | `add, bitcast, broadcast, constant, convert, convolution, fusion, multiply, reduce, reduce-precision, tuple` |

*(Non-Pallas custom calls in Trace 1 with >0 µs: 6 XLA 64-bit integer split/combine helpers `X64SplitHigh`/`X64SplitLow`/`X64Combine` totaling 0.184 ms across 15 steps = 0.012 ms/step; 24 `ConcatBitcast` custom calls at 0.00 µs.)*

### 8.2 Trace 2: `infer d12 B32 Static-SDPA (post-fix donated)` — Top 25 Ops (`get_hlo_stats` + `get_top_hlo_ops` + `get_graph_viewer`)

| Rank | Trace Name | HLO Op | Category | Self Time (ms) | Wall Share (%) | Occ | Per-Call (µs) | BW (GB/s) | Source (`file:line`) | Fusion | Fused With |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `copy.309` (`L6 V` post-DUS) | `copy` | data formatting | 2.8453 | 2.65% | 15 | 189.69 | 988.5 | `empty in trace` | `null` | `[]` |
| 2 | `copy.313` (`L10 V` post-DUS) | `copy` | data formatting | 2.8051 | 2.61% | 15 | 187.01 | 1,002.6 | `empty in trace` | `null` | `[]` |
| 3 | `copy.289` (`L11 K` pre-DUS) | `copy` | data formatting | 2.5571 | 2.38% | 15 | 170.47 | 1,099.9 | `empty in trace` | `null` | `[]` |
| 4 | `copy.308` (`L5 V` post-DUS) | `copy` | data formatting | 2.4691 | 2.30% | 15 | 164.60 | 1,139.1 | `empty in trace` | `null` | `[]` |
| 5 | `copy.285` (`L9 K` pre-DUS) | `copy` | data formatting | 2.2998 | 2.14% | 15 | 153.32 | 1,223.0 | `empty in trace` | `null` | `[]` |
| 6 | `copy.307` (`L4 V` post-DUS) | `copy` | data formatting | 2.2867 | 2.13% | 15 | 152.44 | 1,230.0 | `empty in trace` | `null` | `[]` |
| 7 | `copy.284` (`L8 V` pre-DUS) | `copy` | data formatting | 2.2609 | 2.10% | 15 | 150.73 | 1,244.0 | `empty in trace` | `null` | `[]` |
| 8 | `copy.287` (`L10 K` pre-DUS) | `copy` | data formatting | 2.2317 | 2.08% | 15 | 148.78 | 1,260.2 | `empty in trace` | `null` | `[]` |
| 9 | `copy.296` (`L5 K` post-DUS) | `copy` | data formatting | 2.2057 | 2.05% | 15 | 147.04 | 1,275.1 | `empty in trace` | `null` | `[]` |
| 10 | `copy.305` (`L2 V` post-DUS) | `copy` | data formatting | 2.1763 | 2.03% | 15 | 145.08 | 1,292.3 | `empty in trace` | `null` | `[]` |
| 11 | `copy.283` (`L8 K` pre-DUS) | `copy` | data formatting | 2.1455 | 2.00% | 15 | 143.03 | 1,310.9 | `empty in trace` | `null` | `[]` |
| 12 | `copy.295` (`L4 K` post-DUS) | `copy` | data formatting | 2.1106 | 1.97% | 15 | 140.70 | 1,332.6 | `empty in trace` | `null` | `[]` |
| 13 | `copy.293` (`L2 K` post-DUS) | `copy` | data formatting | 2.0893 | 1.95% | 15 | 139.28 | 1,346.2 | `empty in trace` | `null` | `[]` |
| 14 | `copy.292` (`L1 K` post-DUS) | `copy` | data formatting | 2.0782 | 1.94% | 15 | 138.55 | 1,353.3 | `empty in trace` | `null` | `[]` |
| 15 | `copy.303` (`L0 V` post-DUS) | `copy` | data formatting | 2.0779 | 1.94% | 15 | 138.52 | 1,353.6 | `empty in trace` | `null` | `[]` |
| 16 | `copy.288` (`L10 V` pre-DUS) | `copy` | data formatting | 2.0762 | 1.93% | 15 | 138.41 | 1,354.7 | `empty in trace` | `null` | `[]` |
| 17 | `copy.306` (`L3 V` post-DUS) | `copy` | data formatting | 2.0748 | 1.93% | 15 | 138.32 | 1,355.6 | `empty in trace` | `null` | `[]` |
| 18 | `copy.281` (`L7 K` pre-DUS) | `copy` | data formatting | 2.0735 | 1.93% | 15 | 138.23 | 1,356.4 | `empty in trace` | `null` | `[]` |
| 19 | `copy.280` (`L6 V` pre-DUS) | `copy` | data formatting | 2.0734 | 1.93% | 15 | 138.23 | 1,356.5 | `empty in trace` | `null` | `[]` |
| 20 | `copy.279` (`L6 K` pre-DUS) | `copy` | data formatting | 2.0730 | 1.93% | 15 | 138.20 | 1,356.7 | `empty in trace` | `null` | `[]` |
| 21 | `copy.282` (`L7 V` pre-DUS) | `copy` | data formatting | 2.0730 | 1.93% | 15 | 138.20 | 1,356.7 | `empty in trace` | `null` | `[]` |
| 22 | `copy.286` (`L9 V` pre-DUS) | `copy` | data formatting | 2.0720 | 1.93% | 15 | 138.13 | 1,357.4 | `empty in trace` | `null` | `[]` |
| 23 | `copy.304` (`L1 V` post-DUS) | `copy` | data formatting | 2.0718 | 1.93% | 15 | 138.12 | 1,357.5 | `empty in trace` | `null` | `[]` |
| 24 | `copy.294` (`L3 K` post-DUS) | `copy` | data formatting | 2.0709 | 1.93% | 15 | 138.06 | 1,358.1 | `empty in trace` | `null` | `[]` |
| 25 | `convert_reduce_fusion.12` (L11 SDPA `PV`) | `fusion` | loop fusion | 1.5010 | 1.40% | 15 | 100.07 | 944.7 | `empty in trace` | `convert_reduce_fusion.12` | `bitcast, broadcast, constant, convert, multiply, reduce, reduce-precision` |

*(Trace 2 has **zero** Pallas/Mosaic custom calls; its 6 non-zero `custom-call` ops are XLA `X64SplitHigh`/`X64SplitLow`/`X64Combine` integer helpers totaling 0.174 ms across 15 steps = 0.0116 ms/step.)*

---

## 9. Summary of Verified Next Steps (Inferred Priority Order)

1. **Immediate 2-line fix in Static-SDPA (`nanochat/gpt.py:606–623` & `nanochat/engine.py:444–449`):** Interleave `(K0, V0, K1, V1, ..., K11, V11)` in both inputs and outputs so `input_output_alias` matches `ROOT tuple` 24-for-24. Expected impact: **-3.55 ms/step** (TPOT `7.24 → ~3.68 ms/step`, beating current Paged-RPA's `4.64 ms/step`!) and **-480 MiB peak HBM** (`3.32 → ~2.85 GiB`).
2. **Eliminate host critical-path IDLE (`1.38–1.39 ms/step`, 30% of Paged-RPA / 38% of post-aliasing-fix Static-SDPA):** Move `argmax` + `cache_seqlens += 1` + next-token feedback into a multi-step on-device decode loop (or async double-buffered D2H transfer) without per-step `.tolist()` (`engine.py:380`) or `accelerator.synchronize()` (`infer_bench.py:104`). Expected impact: **~-1.1 to -1.25 ms/step** (bringing Paged-RPA toward **~3.4 ms** and fixed Static-SDPA toward **~2.4 ms**).
3. **Exploit `SSSL` sliding windows in decode (75% of layers are `S@512`):**
   - For Static-SDPA: allocate S-layer KV buffers at ring-buffer size `512` instead of `2048` (cutting S-layer KV reads by **4×**, saving **~0.95 ms/step**).
   - For Paged-RPA: slice `page_indices` to the active 5-page window for S layers (or use a ring-buffer page table) so `ragged_paged_attention_kernel` physically skips out-of-window blocks instead of scanning from block 0.
4. **Pre-cast eval linear weights to `bfloat16` (`420 → 210 MiB`):** Cuts `lm_head` (`67.2 µs`) and transformer linear weight traffic in half (~**-0.07 ms/step**).
