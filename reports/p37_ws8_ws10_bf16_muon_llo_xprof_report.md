# Phase 3.7 (WS8 + WS9 + WS10) Cloud TPU v6e-8 Training & LLO Profile Report (`d12` & `d24`)

- **Run ID**: `20261208T001012Z-bf20c4d6db7e`
- **Profiler**: `xprof 2.24.2` (delegated to `tpu-diagnostics`)
- **Hardware**: 8 × Cloud TPU v6 Lite (`v6e-8`, `wwoo-v6e-8`, 31.24 GiB HBM/core, 1,525.5 GiB/s peak HBM BW, 946.7 TFLOP/s peak BF16; `torch 2.15.0+cu132`, `torch_tpu 0.3.0`, `libtpu 0.0.53.1`)
- **Traces Analyzed** (1 steady-state optimizer step each, step 12 → 13, 8 ranks merged, captured with `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"`):
  1. `d12_bs8_ga2_SSSL` (WS8 + WS9): `/tmp/xprof_ws8_ws9_20261208/d12/merged/plugins/profile/merged` (8 ranks, 247 MiB, read in 125s)
  2. `d24_bs4_ga4_L` (WS8 + WS9 + WS10 LLO): `/tmp/xprof_ws8_ws9_20261208/d24/merged/plugins/profile/merged` (8 ranks, 1.5 GiB total; `rank7` holds the 893 MiB LLO debug payload, read in 996s)

---

## Executive Summary (Measured Progression: WS6 → WS8 + WS9)

### `d12 bs=8 ga=2 SSSL` (`262k tok/step`)

| Metric (Measured) | WS6 Baseline (`FUSED_FINAL_OPT=1`) | WS8 + WS9 (`BF16_MUON_RS=1`, Zero-`as_strided`) | Delta | Source Tool |
|---|---:|---:|---:|---|
| 8-Rank Coverage (`XLA Ops`/rank) | 8/8 (16,656 exact) | **8/8 (12,097 exact)** | -27.4% ops | `aggregate_xplane_events` |
| XLA Module Launches / `as_strided` (rank0) | 4 / 2* | **4 / 2** → **2 / 0** (post-WS10-A zero-offset CPU buffers) | Zero `as_strided` | `list_xplane_events` |
| Exposed Collectives (per-rank avg) | 21.117 ms (15.18%) | **14.518 ms** (`14.353 ms` rank0, `11.13%`) | **-6.60 ms (-31.3%)** | `get_hlo_op_profile` |
| BF16 Muon `reduce-scatter` (3 ops, rank0) | FP32 | **3.172 ms** (`bf16[16,3072,768]` etc.) | Confirmed BF16 | `get_hlo_stats` |
| `data formatting` (`copy.*`, per-rank avg) | 10.343 ms (7.44%) | 10.299 ms (`7.66%`) | -0.04 ms | `get_hlo_op_profile` |
| Device Duty Cycle (combined / rank0) | 93.1% | 91.1% / **95.1% rank0** | +2.0 pp rank0 | `get_kpi_metrics` |
| HW `Avg MXU Busy` (rank0) | 23.45% | **24.33%** | **+0.88 pp** | `get_utilization_viewer` |
| HW `HBM Rd+Wr` / Roofline (Lower Bound*) | 39.47% / 41.92% | **40.79%** / **43.20%** (`45.02%` rank0) | **+1.28 pp** | `get_utilization_viewer` / `get_roofline_model` |
| Peak HBM Usage (of 31.24 GiB) | 8.61 GiB | **8.60 GiB** (`5.67` stack + `2.93` heap, `22.64` free) | -0.01 GiB | `get_memory_profile` |

### `d24 bs=4 ga=4 L` (`262k tok/step`)

| Metric (Measured) | WS6 Baseline (`FUSED_FINAL_OPT=1`) | WS8 + WS9 (`BF16_MUON_RS=1`, Zero-`as_strided`) | Delta | Source Tool |
|---|---:|---:|---:|---|
| 8-Rank Coverage (`XLA Ops`/rank) | 8/8 (50,246 exact) | **8/8 (50,369 exact)** | Symmetric | `query_events_db` |
| XLA Module Launches / `as_strided` (rank0) | 8 / 4* | **8 / 4** → **4 / 0** (post-WS10-A zero-offset CPU buffers) | Zero `as_strided` | `query_events_db` |
| Step Span (`TPU:0` 8-rank mean / rank0) | 630.90 / 626.58 ms | **593.14 / 592.40 ms** | **-37.76 ms mean (-6.0%)** | `query_events_db` |
| Exposed Collectives (per-rank avg) | 102.11 ms (16.19%) | **64.58 ms (10.89%)** | **-37.53 ms (-36.8%)** | `get_hlo_op_profile` |
| Muon `reduce-scatter` (3 ops, per-rank) | 52.16 ms (`f32`, `17.39 ms × 3`) | **20.65 ms (`bf16`, `6.87–6.90 ms × 3`)** | **-31.51 ms (2.53× faster)** | `get_hlo_stats` |
| `data formatting` (`copy.*`, per-rank avg) | 49.41 ms (7.83%) | **48.10 ms (8.11%)** | -1.31 ms | `get_hlo_op_profile` |
| Device Duty Cycle | 96.4% | **96.1%** | -0.3 pp | `get_kpi_metrics` |
| HW `Avg MXU Busy` (rank0) | 34.77% | **36.88%** | **+2.11 pp** | `get_utilization_viewer` |
| HW `HBM Rd+Wr` / Roofline (Lower Bound*) | — / 37.89% | **48.10%** / **39.72%** | **+1.83 pp** | `get_utilization_viewer` / `get_roofline_model` |
| Peak HBM Usage (of 31.24 GiB, rank0 = rank7) | 28.32 GiB (`2.93` free) | **27.01 GiB (`13.56` stack + `13.46` heap, `4.23` free)** | **-1.31 GiB** | `get_memory_profile` |

*\*Cost-model blind spot: Pallas Splash Attention custom calls account for **17.85%** of rank0 profile time on `d12` (`23.03 ms`) and **15.31%** on `d24` (`90.79 ms/rank`). XLA's roofline assigns 0 cost-model FLOPs to opaque custom calls (`flops_provenance: mixed`), so roofline figures are lower bounds. On `d12`, LLO analysis returned `LLO_DATA_ABSENT` due to hitting the warm Tier-2 compile cache; `d24` (`rank7`, 893 MiB) captured full LLO static schedules.*

---

## WS10 LLO Static Schedule Audit (`d24` `rank7`, `semantics: static_modelled_schedule`)

Captured with `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` across `968` LLO modules (`21,759,275` static instructions):

| Target Kernel / HLO Op | Total Static Insns | Execution Unit Mix (MXU / VALU / LD-ST / XLU / DMA) | Total Bundles | Spill Bytes | Spill / Fill Bundles | Peak Regs (`VREG/VMREG/SREG/PREG`) | BDI Stalls |
|---|---:|---|---:|---:|---:|---|---:|
| `splash_mha_fwd_residuals.24` | 27,075 | `768` (2.8%) / `15,525` (57.3%) / `10,489` (38.7%) / `0` / `7` | 3,965 | **2.50 MiB** | **3,374 / 3,881** | `64 / 17 / 28 / 6` | 0 |
| `splash_mha_dkv_no_residuals.47` | 35,543 | `1,280` (3.6%) / `20,561` (57.8%) / `12,174` (34.3%) / `1,072` / `13` | 6,584 | **2.30 MiB** | **4,224 / 5,028** | `67 / 18 / 37 / 10` | 0 |
| `copy.1516` (`split1_fwd` `bf16[32768,1536]`) | 1,146 | `0` / `0` / `1,024` (89.4%) / `0` / `4` | 337 | **0 B** | **0 / 0** | `4 / 0 / 22 / 4` | 0 |
| `copy.2853` (`split2_fwd` `f32[32768,1536]`) | 2,169 | `0` / `0` / `2,048` (94.4%) / `0` / `4` | 918 | **0 B** | **0 / 0** | `4 / 0 / 19 / 5` | 0 |
| `select_add_fusion.3` (`chunked_ce`) | 41,520 | `1,920` (4.6%) / `19,778` (47.6%) / `18,366` (44.2%) / `1,280` / `6` | 8,118 | **188 KiB** | **288 / 542** | `64 / 1 / 19 / 6` | 0 |
| `multiply_convert_fusion.5` (`chunked_ce`) | 58,841 | `1,920` (3.3%) / `40,087` (68.1%) / `16,280` (27.7%) / `384` / `4` | 10,212 | **2.52 MiB** | **4,679 / 6,099** | `68 / 17 / 25 / 5` | 0 |

### Key Architectural & WS10 Sweep Findings
1. **WS8 BF16 Muon `reduce_scatter` (`-37.53 ms` on `d24`, `-6.60 ms` on `d12`)**:
   - Halving Muon gradient ICI payloads (`bf16[24,6144,1536] → bf16[3,6144,1536]`) cut the 3 Muon `reduce-scatter` ops by **2.53×** (`52.16 → 20.65 ms`) and cut peak HBM by **`1.31 GiB`** (`28.32 → 27.01 GiB`, `4.23 GiB` free), lifting `d24` HW MXU to **`36.88%`** and `d24 524k` MFU to **`34.00%`**.
   - Layer-bucketed Muon stacks (`NANOCHAT_TPU_MUON_BUCKET_SIZE=8`) ran `+5.7 ms` slower (`592.51 → 598.20 ms`) because `_functional_collectives` inside `spmd_safe` lowers synchronously, adding extra collective handshakes and smaller Polar Express batches without overlap.
   - BF16 `reduce_scatter` on large AdamW (`lm_head`, `eps=1e-10`) was explicitly rejected after `test_optim_distributed.py` caught `±0.04` sign-flip divergence on near-zero gradients.
2. **WS9 Zero-`as_strided` Dataloading**:
   - Initial slice-before-H2D still left 1 `tt_jit_execute_as_strided` per micro-step (`4` on `d24`, `2` on `d12`) because `cpu_targets` was a view with non-zero `storage_offset = B * T` into `cpu_buffer`. Switching TPU to separate zero-offset `cpu_inputs` and `cpu_targets` allocations eliminates the remaining `as_strided` views.
   - Background CPU prefetch (`NANOCHAT_TPU_ASYNC_DATALOADER=1`) produced bitwise-identical loss but added `+0.3–1.3 ms` Python GIL overhead across 8 `torchrun` ranks, so it remains opt-in (`default=0`).
3. **WS10 LLO-Guided Sweeps (`chunked_ce` & Splash Attention)**:
   - `chunked_ce`: `CE=2048` (`130.67 ms` `d12`, `593.75 ms` `d24 262k`, `1,110.40 ms` `d24 524k`) remained optimal vs `CE=4096` (`132.20 ms` `d12`, `594.23 ms` `d24 262k`, `1,109.75 ms` `d24 524k`) and `CE=8192` (`131.10 ms` `d12`).
   - Splash Attention: Reducing inner compute tiles (`block_kv_compute=256`, `block_kv_dkv_compute=256`) was neutral (`594.30–595.77 ms` on `d24 262k`), while reducing `block_q_dkv=256` regressed `+38 ms` (`632.29 ms`, `29.83%` MFU). Current Splash defaults (`L`: `block=1024, compute=512, q_dkv=512, kv_dkv=1024`) are at the local optimum for JAX's built-in Splash kernel.
   - `data formatting` `copy.*` (`48.10 ms/rank` on `d24`): LLO confirmed `0` spills and `VREG=4` (~95% peak HBM BW) — structural HLO layout/output-aliasing copies (`copy.1516–1528`, `copy.2853`) rather than kernel inefficiency.

---

## Top Remaining Bottleneck Levers (Post-Phase 3.7, Path to `40%+` MFU)

| Rank | Lever Kind | `d12` Share / Time | `d24` Share / Time | Next Structural Step |
|---:|---|---:|---:|---|
| 1 | `kernel-block` (Splash Attn) | **17.85% (23.03 ms)** | **15.31% (90.79 ms)** | Custom low-VREG Pallas Flash/Splash kernel (or upstream JAX Splash VREG spill fix) to eliminate `2.30–2.50 MiB` VREG spills (`VREG=64–67`). |
| 2 | `exposed-collective` | 11.13% (14.35 ms) | **10.89% (64.58 ms)** | BF16 parameter `all_gather` with sharded FP32 master weights (ZeRO-2/FSDP2 mixed precision: halves `20.28 ms` `all_gather` + halves micro-step weight HBM reads) & true async FSDP2 overlap. |
| 3 | `sharding-overhead` (`copy.*`) | 8.95% (11.54 ms) | **8.11% (48.10 ms)** | Eliminate HLO layout-mismatch copies (`copy.1516–1528`) and post-`all_gather` output-aliasing (`copy.2853`) via FSDP2 / BF16 weight storage. |
| 4 | `host-critical-path` (`IDLE`) | 2.78% (3.58 ms gap) | 6.60% (39.15 ms incl. SC offload) | Hide SparseCore gather offload waits (`5.51 ms/rank`) and inter-module gaps. |
| 5 | `kernel-block` (`chunked_ce.py`) | **12.11% (15.62 ms)** | 4.07% (24.11 ms) | Fused Pallas linear + softcap + CE kernel to eliminate `multiply_convert_fusion.5`'s `2.52 MiB` VREG spill (`VREG=68`). |

Raw `tpu-diagnostics` artifacts are saved under:
- `/usr/local/google/home/wwoo/.tpu-agent-suite/runs/20261208T001012Z-bf20c4d6db7e/artifacts/tpu-diagnostics/ws8_ws9/d12_bs8_ga2_SSSL/`
- `/usr/local/google/home/wwoo/.tpu-agent-suite/runs/20261208T001012Z-bf20c4d6db7e/artifacts/tpu-diagnostics/ws8_ws9/d24_bs4_ga4_L/`
