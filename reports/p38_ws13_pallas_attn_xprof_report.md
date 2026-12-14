# Phase 3.8 (WS13) Cloud TPU v6e-8 Training & XProf Report (`d24`, Custom Pallas Causal Attention)

- **Run ID**: `20261113T001829Z-644cfb5f06c0` (kernel slot `k02`, benchmark job `job-20261214063904-8a859c`)
- **Profiler**: `xprof 2.24.2` (delegated to `tpu-diagnostics`, session `2026_12_14_06_59_52`, captured without `--xla_xprof_register_llo_debug_info` or `--xla_xprof_enable_custom_call_tracing`)
- **Hardware / Stack**: 8 × Cloud TPU v6 Lite (`v6e-8`, `wwoo-v6e-8`, `2x4` topology, `31.24 GiB` HBM/core, `1,525.5 GiB/s` peak HBM BW, `946.7 TFLOP/s` peak BF16; `torch 2.15.0+cu132`, `torch_tpu 0.3.0`, `jax 0.12.1`, `jaxlib 0.12.1`, `libtpu 0.0.53.1`)
- **Trace Analyzed**: 1 steady-state optimizer step (step 12 → 13), 8 ranks merged (`~78.78 MB` / file, `~630.3 MB` total uncompressed), `NANOCHAT_TPU_CAUSAL_ATTN=1`, `NANOCHAT_TPU_BF16_WEIGHTS=1`, `NANOCHAT_TPU_FUSED_FINAL_OPT=1`, `NANOCHAT_TPU_MUON_BUCKET_SIZE=0`, WS12 Bundle 2 `LIBTPU_INIT_ARGS`.
- **Implementation**: [tpu_causal_attn.py](file:///usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/nanochat/tpu_causal_attn.py) (winning `k02/iter4` kernel path, verified bitwise-identical across 6 shapes), wrapped in `@torch.tpu.pallas.jax_op` with in-`jax_op` `(B, T, H, D) ↔ (B, H, T, D)` transposes in [flash_attention.py](file:///usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/nanochat/flash_attention.py), warmed up in [gpt.py](file:///usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/nanochat/gpt.py) (`warmup_tpu_causal_attn_ops`), with Splash Attention retained for sliding-window `S`, GQA, and unsupported shapes.

---

## Executive Summary (Measured Progression: Phase 3.8 WS12 Bundle 2 → Phase 3.8 WS13)

### `d24 bs=4 ga=4 L` (`262k tok/step`) — 8-Rank XProf Comparison

| Metric (Measured) | WS12 Bundle 2 (Splash L)\* | WS13 (Custom Pallas L + in-`jax_op` transpose) | Delta | Source Tool |
|---|---:|---:|---:|---|
| 8-Rank Coverage (`XLA Ops` / SC0 / SC1) | 8/8 (51,849 TC / 172 SC0 / 136 SC1) | **8/8 (46,056 TC / 172 SC0 / 136 SC1)** | Identical across all 8 ranks | `aggregate_xplane_events` |
| Step Span (`TPU:0` 8-rank mean / rank0) | 532.95 / 528.22 ms | **480.75 / 478.71 ms** | **-52.20 ms mean / -49.51 ms rk0 (-9.8% / -9.4%)** | `query_events_db` |
| Attention Custom Calls (per-rank avg) | 90.78 ms (17.04%) | **42.29 ms (8.80% span / 9.24% TC self)** | **-48.49 ms (-53.4%, 2.15× faster; 0 Splash)** | `get_hlo_stats` |
| — Attention Forward (96 calls/rank) | 34.74 ms | **15.81 ms** (`164.67 µs/call`) | **-18.93 ms (-54.5%)** | `get_hlo_stats` |
| — Attention Backward (96 calls/rank) | 56.05 ms | **26.48 ms** (`275.88 µs/call`) | **-29.57 ms (-52.8%)** | `get_hlo_stats` |
| `data formatting` (`copy.*` + `copy-done`) | 54.78 + 4.27 = 59.04 ms (11.08%) | **45.10 + 5.33 = 50.43 ms (10.49%)**† | **-8.61 ms (-14.6%)** | `get_hlo_stats` |
| Exposed TC Collectives (per-rank avg) | 16.75 ms (3.14%) | **20.49 ms (4.26%)** | `+3.74 ms (+22.3%)` | `get_hlo_stats` |
| — Muon `reduce-scatter` (exposed, `bf16`) | 8.21 ms | **11.95 ms** (3 × 432 MiB stacked) | `+3.74 ms (+45.6%)` | `get_hlo_stats` |
| — `all-gather` Total (rk0 Muon / Emb+`lm_head`) | 8.52 ms (5.12 / 3.40 ms) | **8.52 ms** (5.12 / 3.41 ms rk0) | `0.00 ms` | `get_hlo_stats` |
| SparseCore Utilization (`SC Vector Issue`, rk0 / mean) | 1.92% / 1.91% | **2.12% / 2.10%** | `+0.20 / +0.19 pp` | `get_utilization_viewer` |
| SparseCore Busy (8-rank mean) | SC0 `64.69 ms` / SC1 `8.57 ms` | **SC0 `64.67 ms` (13.45%) / SC1 `8.69 ms` (1.81%)** | All 36 coll. serialized on SC0 | `analyze_async_overlap` |
| Async Overlap Ratio (rk0 / combined) | 91.63% / 91.71% mean | **90.58% / 90.61% combined** (`0.906074`) | `-1.05 / -1.10 pp` | `analyze_async_overlap` |
| Device Duty Cycle (combined / rk0) | 95.8% | **95.1% / 95.4%** (`93.2%–96.7%`) | `-0.7 pp` (`7.18 ms` barrier skew) | `get_kpi_metrics` |
| HW `Avg MXU Busy` (rk0 / 8-rank mean)‡ | 40.70% / 40.46% | **40.12% / 39.81%** | `-0.58 / -0.65 pp` | `get_utilization_viewer` |
| HW `HBM Rd+Wr` / Roofline HBM BW§ | 50.25% / 44.88% (`684.58 GiB/s`) | **52.79% mean (53.20% rk0) / 50.62% (`772.14 GiB/s`)** | **`+2.54 pp` / `+5.74 pp`** | `get_utilization_viewer` / `get_roofline_model` |
| Peak HBM Usage (of 31.24 GiB, all 8 ranks) | 25.29 GiB (`13.13` stack + `12.17` heap, `5.95` free) | **24.11 GiB (`11.90` stack + `12.21–12.22` heap, `7.13` free)** | **`-1.18 GiB` (`+1.18 GiB` free)** | `get_memory_profile` |

*\*WS12 baseline columns from [p38_ws12_sc_offload_xprof_report.md](file:///usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/reports/p38_ws12_sc_offload_xprof_report.md).*
*†Excludes `1.89 ms` of `reshape.*` (`1.886 ms`) + `as_strided.*` (`0.005 ms`) (`52.32 ms` total XProf `data formatting + copy-done`).*
*‡Whole-capture free-running TensorCore clock denominator (`samples_per_metric = 1`, host `Grpc` span `569.76–587.92 ms` vs. step span `472.65–490.27 ms`), not rescaled for pre/post-step idle dilution.*
*§Combined XLA roofline efficiency and HBM BW utilization both read `50.62%` (`50.83%` rank 0) as lower bounds (`flops_provenance = "opaque_custom_call"`, `derived_flops_fraction = 0.0`, `8.80%` custom calls carry 0 FLOPs/bytes).*

---

## Kernel Optimization Summary (`tpu-kernel-development`, Slot `k02`)

- **Baseline & provenance**: `ws13_base_causal_attn_v2.py` (production Splash L `1024/1024/512`, fused bwd, `B=4, H=12, T=2048, D=128` `bf16`, `baseline_verified = null` because it is a JAX primary). Setup 1b `tpu-knowledge-base` lookup for `jax.experimental.pallas.ops.tpu.splash_attention` returned `partial` (5 of 8 remote URLs returned HTTP 403; only local KB pages readable).
- **Official paired harness (`state.json`, fixed baseline `1.091137905 ms`)**: iter 1 `0.877050 ms` (`1.2441×`) → iter 2 `0.603702 ms` (`1.8176×`) → iter 3 `0.526911 ms` (`2.0695×`) → **iter 4 `0.514836 ms` (`2.1194×` vs. fixed baseline; `2.1190×` paired vs. co-run `1.090945 ms`)**.
- **Mechanism (correction to initial low-VREG hypothesis)**: The speedup came from whole-head `(1, hp, T, D)` double-buffered VMEM staging (`hp=3` fwd, `hp=2` bwd; `12.93 / 19.08 MiB` scoped `S(1)`, within the default 32 MiB limit), single-shot `256`-wide causal strips (`56.25%` live vs. Splash's `75%`), transposed-output MXU matmuls with non-transposed RHS, explicit `ds_t_sc` VMEM scratch, MXU-augmented `[V^T; ones(16, T)]`, unbiased `f32 → bf16` pre-scaling by `log2(e) / sqrt(D)`, early `s → exp2 → p_bf16` compression, bitwise `bf16` post-`exp2` diagonal masking, and exact causal `pl.CostEstimate` — **not** from reducing peak VREG below 48 (standalone `k02/iter4` XProf still measured static LLO peak `VREG = 67` fwd / `66` bwd and `6.93 / 9.08 MiB` static spills, trading spills for `75.32%` active avg MXU busy and zero mid-kernel `SyncWait`).
- **Standalone verification**: `0` eager JAX allocations and `0` hoisted constants; `17/17` parity passes against FP32 `Precision.HIGHEST` (and Splash where enabled) with `mean_abs` matching Splash (`0.00022–0.00033` vs. `0.00021–0.00032` on `d24` RMSNorm, bias `~1e-7`), finite outputs/grads under `+100` upper-triangle overflow spikes, exact `0.0` bitwise causal leakage; `6/6` bitwise-identical (`0.0` diff) vs. verbatim `k02/iter4/optimized.py` after stripping dead autotune branches into [tpu_causal_attn.py](file:///usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/nanochat/tpu_causal_attn.py); `26 passed, 10 skipped` in [test_attention_fallback.py](file:///usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/tests/test_attention_fallback.py).

---

## Same-Session 8-Chip A/B Benchmarks (`wwoo-v6e-8`, `T=2048`, `log5`, Dec 14)

All 11 `torchrun` invocations logged `0/8` unbounded dynamic hits (`88/88` ranks) and `248/248` zero-CPU graph splits. Because `~/.cache/nanochat` was absent on `wwoo-v6e-8`, the runner bootstrapped 5 ClimbMix shards + a temporary tokenizer via `scripts.tok_train` (removed after exit), so both arms share identical inputs while absolute losses differ slightly from Dec 10. 20-step runs report the median of steps `10/15/19`; 16-step runs report the mean of steps `10/15` (raw values in parentheses).

| Workload (`v6e-8`, `T=2048`) | Splash Baseline (Step / Tok/s / MFU) | WS13 Pallas (Step / Tok/s / MFU) | Delta | Loss Parity |
| :--- | :---: | :---: | :---: | :--- |
| `d12 bs=8 ga=2 SSSL` (`262k`, `FUSED=1`) | 125.82 ms / 2,083.4k / 21.55% | **124.84 ms / 2,099.9k / 21.72%** | **-0.98 ms (+0.17 pp, +0.79%)** | Step 0 identical (`10.397642`), step 19 diff `-0.000596` |
| `d24 bs=4 ga=4 SSSL` (`262k`, `FUSED=1`) | 534.18 ms / 490.7k / 31.91% | **520.04 ms / 504.1k / 32.78%** | **-14.14 ms (+0.87 pp, +2.72%)** | Step 0 identical (`10.398289`), step 19 diff `-0.000011` |
| **`d24 bs=4 ga=4 L` (`262k`, `FUSED=1`)** | 531.28 ms / 493.4k / 35.51% | **479.49 ms / 546.7k / 39.34%** | **-51.79 ms (+3.83 pp, +10.80%)** | Step 0 identical (`10.398289`), step 19 diff `+0.000406` |
| **`d24 bs=4 ga=8 L` (`524k`, `FUSED=1`)** | 1,037.31 ms (`1,037.40/1,037.22`) / 505.4k / 36.37% | **925.38 ms (`925.25/925.51`) / 566.6k / 40.78%** | **-111.93 ms (+4.41 pp, +12.10%)** | Step 0 identical (`10.397255`), step 15 diff `+0.003228` |
| **`d32 bs=2 ga=16 L` (`524k`, `FUSED=0`)** | 2,521.15 ms (`2,522.08/2,520.21`) / 208.0k / 33.07% | **2,374.76 ms (`2,373.48/2,376.03`) / 220.8k / 35.10%** | **-146.39 ms (+2.04 pp, +6.16%)** | Step 0 identical (`10.396254`), step 15 diff `-0.000801` |

---

## Key WS13 XProf Findings & Caveats

1. **Step-Time Accounting (`-52.20 ms` 8-rank mean)**: `-48.49 ms` attention custom calls (`90.78 → 42.29 ms`, `0` remaining Splash calls) + `-8.61 ms` `data formatting` (`59.04 → 50.43 ms`) + `+3.74 ms` exposed Muon `reduce-scatter` (`8.21 → 11.95 ms`, as shorter backward compute in `split2` exposed slightly more of the 3 serialized `432 MiB` stacked SC0 `reduce-scatter`s) = `-53.36 ms`, within ~`1.2 ms` of the measured `-52.20 ms` mean step-span delta (remaining difference lies within single-step `barrier-cores` skew: mean `7.18 ms`, `0.004 ms` on straggler rank 5 to `17.53 ms` on rank 6).
2. **In-`jax_op` Transpose Behavior**: Moving `(B, T, H, D) ↔ (B, H, T, D)` inside `@torch.tpu.pallas.jax_op` fused `v` and `do` input transposes as zero-cost bitcasts inside `kOutput` matmuls and `q`/`k` into QK-RMSNorm `kLoop` fusions (`6.26 ms` rank 0), saving `8.61 ms` in `copy.* + copy-done` and **`1.18 GiB`** peak HBM (`-1.23 GiB` stack). However, on rank 0 `35.56 ms` of `copy.*` remains as attention-adjacent output layout retiling (`24.43 ms` across 768 `bf16[4,2048,12,128]` copies + `11.13 ms` across 432 `bf16[192,8,4,2048]` copies, including a 2-hop `{3,1,2,0:T(8,128)} → {1,0,3,2:T(4,128)} → {3,1,2,0:T(8,128)}` double-retile into `dW` matmuls verified on 96/108 `split0` copies).
3. **Trace Limitations**: No step markers (`get_kpi_metrics.step_time_ms = "0.00"`, `get_step_trace = NO_DATA`, `check_host_boundness = INSUFFICIENT_DATA`), `get_llo_analysis = UNAVAILABLE (LLO_DATA_ABSENT)` on this 8-rank training trace, `get_kpi_metrics.mxu_utilization_percent = "0.0%"` (unpopulated in overview), `get_utilization_viewer` records a single whole-capture free-running sample (`samples_per_metric = 1`), framework frames truncate user source metadata on offloaded collectives, and `get_graph_viewer --output_type=module_list` returned `INVALID_VALUE` (worked around via `list_hlo_modules` / `query_hlo_graph`).

---

## Top Remaining Bottleneck Levers (Post-WS13, Ordered by Share of `480.75 ms` Mean Step Span)

*Note: productive dense matmuls (`convolution fusion`, `225.85 ms`, `46.98%` of step span) are tracked as baseline compute. Separately, `chunked_ce.py` spans `24.36 ms` on rank 0 (`5.33%` of TC self-time, split across `convolution fusion` `19.47 ms` and `loop fusion` / `to_copy`).*

| Rank | `kind` | `share_pct` | Mean Cost | Next Step |
|---:|---|---:|---:|---|
| 1 | `other` (`loop fusion`) | 17.66% | 84.90 ms | Reduce HBM traffic in elementwise/reduction fusions (residual/RoPE `27.27 ms`, RMSNorm bwd/fwd `15.62 / 10.42 ms`, `u8` ReLU² mask `8.04 ms`, `sum` `7.93 ms`, Q/K norm+transpose `6.26 ms`). |
| 2 | `other` (`data formatting`) | 10.49% | 50.43 ms | Eliminate attention-output 2-hop `T(8,128) → T(4,128) → T(8,128)` retile copies (`35.56 ms` rk0) and inspect aliasing/donation on 53 identity `[32768,1536]` HBM copies (`7.51 ms` rk0). |
| 3 | `kernel-block` (`causal_attn_bwd`) | 5.51% | 26.48 ms | Lower priority than loop fusions/copies; if revisited, re-profile with `--xla_xprof_register_llo_debug_info=true` or align output layouts to cut downstream retiles. |
| 4 | `other` (`scatter_custom_fusion`) | 4.64% | 22.32 ms | Evaluate offloading `[32768,1536]` embedding gradient scatters (52 calls/rank) to SparseCore or consolidating across `ga=4`. |
| 5 | `exposed-collective` | 4.26% | 20.49 ms | Re-evaluate bucketing the 3 `432 MiB` Muon `reduce-scatter`s (`11.95 ms`; note `MUON_BUCKET_SIZE=8` regressed `+4.70 ms` pre-WS13) and distributing collectives across both SparseCores. |
| 6 | `kernel-block` (`causal_attn_fwd`) | 3.29% | 15.81 ms | Low standalone share; focus on downstream `[4,2048,12,128]` output retile copies (`5.35 ms` rk0) rather than kernel compute alone. |
| 7 | `host-critical-path` (inter-module gaps) | 3.14% | 15.11 ms | Remove 4 tiny `~8.5 µs` `tt_jit_execute_as_strided` dispatches and reduce inter-module host dispatch/Dynamo lookup gaps across the 7 gaps. |
| 8 | `load-imbalance` (`barrier-cores`) | 1.49% | 7.18 ms | Investigate single-host CPU scheduling/dataloader jitter delaying rank 5 by `~17.4 ms` before `split2` (e.g., per-rank CPU pinning). |
| 9 | `other` (`OFFLOAD_GATHER` wait) | 0.85% | 4.11 ms | Low share; schedule gather prefetches earlier if queue depth permits. |

Raw `tpu-diagnostics` artifacts are stored under:
- `/usr/local/google/home/wwoo/.tpu-agent-suite/runs/20261113T001829Z-644cfb5f06c0/artifacts/tpu-diagnostics/ws13_pallas_d24_bs4_ga4_L/`
