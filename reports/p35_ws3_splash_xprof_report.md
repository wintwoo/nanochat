# nanochat Phase 3.5 Workstream 3 — Pallas Splash Attention XProf + LLO Analysis Report

- **Profiler**: `xprof 2.24.2` (`/usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/.venv/bin/xprof`)
- **Hardware**: 8 × Cloud TPU v6e (`TPU v6 Lite`, 8 cores, 31.24 GiB HBM/core, 946.7 TFLOP/s BF16 peak, 1,525.5 GiB/s HBM peak, HBM ridge point 577.96 FLOP/byte)
- **Capture Flags**: `LIBTPU_INIT_ARGS='--xla_xprof_register_llo_debug_info=true'`
- **Traces Analyzed**:
  1. `d12_bs8_ga2_SSSL_S1024_merged`: `/tmp/xprof_ws3_20261130/d12_bs8_ga2_SSSL_S1024_merged/plugins/profile/merged` (d12, `bs=8`, `ga=2`, `SSSL`, `S=1024` default; LLO-bearing rank: `rank0`, 129.5 MB)
  2. `d24_bs4_ga4_L_L1024_merged`: `/tmp/xprof_ws3_20261130/d24_bs4_ga4_L_L1024_merged/plugins/profile/merged` (d24, `bs=4`, `ga=4`, `L`, `L=1024` default post-WS2+WS3; LLO-bearing rank: `rank2`, 154.5 MB)

> **Important Capture Scope Note (Measured)**: Although the capture targeted steps 10–11, `events_db` timestamps and `get_hlo_stats` occurrence counts prove that **each rank captured 1 complete steady-state optimizer step** (not 2 steps):
> - **d12 (`ga=2`)**: `2` `splash_mha_fwd_residuals.12` calls per rank (`occ=16` across 8 ranks = `8 × 2` microsteps) and `occ=8` on optimizer `distributed_reduce_scatter_tensor.12` (`1` optimizer step/rank). Total device self-time across 8 ranks (`1,102.43 ms`) ÷ `8` = `137.80 ms/step/rank`, matching `events_db` per-rank `sum_self_ms` (`137.85 ms` on `rank0`) to within `0.05 ms`.
> - **d24 (`ga=4`)**: `4` `splash_mha_fwd_residuals.24` calls per rank (`occ=32` across 8 ranks = `8 × 4` microsteps) and `occ=8` on optimizer `distributed_reduce_scatter_tensor.12` (`1` optimizer step/rank). Total device self-time across 8 ranks (`5,109.83 ms`) ÷ `8` = `638.73 ms/step/rank`, matching `events_db` per-rank `sum_self_ms` (`638.89 ms` on `rank2`) to within `0.16 ms`.
> - Accordingly, all per-step-per-rank times from merged 8-rank `get_hlo_stats` are computed as `total_across_8_ranks / 8`.

---

## 1. Executive Summary & Headline Findings

1. **CRITICAL FINDING — d12 S-Layer Backward Still Emits 4-Slab dQ (`s8[1,4,4]` / `bf16[8,4,6,2048,128]`)** *(Measured)*:
   - In `d12_bs8_ga2_SSSL_S1024_merged`, **forward** S layers (`9/12` layers) correctly use 2-slab KV masks **`s8[1,4,2]{2,1,0}`** (`block_q=512, block_kv=1024`) and run in **303–312 µs/call** (faster than L layers at **339–343 µs/call**).
   - However, **backward** S layers (`splash_mha_dkv_no_residuals.{13,14,15,17,18,19,21,22,23}`) **still emit 4-slab dQ `bf16[8,4,6,2048,128]{4,3,2,1,0:T(8,128)(2,1)}` and 4×4 masks `s8[1,4,4]{2,1,0}`** (100.66 MB HBM partial dQ write per call), whereas L layers (`.12, .16, .20`) emit 2-slab dQ `bf16[8,2,6,2048,128]` and `s8[1,2,2]` (50.33 MB).
   - Consequently, S-layer backward takes **679–687 µs/call** — **~115 µs/call (~20.3%) slower** than L-layer backward (**561–569 µs/call**), directly costing **~2.07 ms/step** on d12 before even counting the extra 4-slab dQ reduction.
2. **d24 (`L`, `L=1024`) Splash Attention is Uniformly 2-Slab** *(Measured)*:
   - All 24/24 layers in `d24_bs4_ga4_L_L1024_merged` emit `s8[1,2,2]{2,1,0}` masks and 2-slab `dQ = bf16[4,2,12,2048,128]{4,3,2,1,0:T(8,128)(2,1)}`.
   - Total Splash Attention is **87.38 ms/step** (**13.09%** of 667.67 ms wall, **13.68%** of 638.73 ms device self-time), down to second place behind exposed collectives (**101.53 ms/step**, 15.21% of wall).
3. **LLO Static Analysis (Static Modelled Schedule)**:
   - Zero BDI stalls (`0` instructions with BDI codes) across all Splash forward and backward kernels on both traces.
   - `1024×1024` L-layer kernels (`d12` L layers and all `d24` layers) have identical static schedules: `VREG=64` (fwd) / `67` (bwd), `2.63 MB` / `2.42 MB` static spill bytes (`3,374`/`4,224` spill bundles, `3,881`/`5,028` fill bundles), `27.1k` / `35.5k` static instructions.
   - `d12` S-layer kernels (`512×1024` fwd, `512×512` bwd) are much smaller statically (`VREG=63`/`66`, `1.00–1.15 MB` spill bytes, `7.75k`/`9.48k` instructions), confirming S-layer backward's 20% runtime penalty vs L-layer is driven by its `4×4` grid / 4-slab HBM partial dQ traffic rather than register spilling.
4. **Top Remaining Bottlenecks** *(Inferred from measured op times)*:
   - **d12**: Splash Attention (**14.58%** wall; fixable S-layer bwd 4-slab), Device Idle / Inter-Module Gaps (**13.8%** wall), Exposed Collectives (**12.89%** wall), `chunked_ce.py` (**9.80%** wall).
   - **d24**: Exposed Collectives (**15.21%** wall, led by 3× 17.38 ms `reduce-scatter` + 24.86 ms `all-reduce-scatter fusion`), Splash Attention (**13.09%** wall), Eager `grad_accum` `add.2` + Idle Gaps (**4.10%** top-4 `add.2` + **4.3%** idle), `chunked_ce.py` (**3.80%** wall).

---

## 2. 8-Rank Coverage, Step Wall Time, KPIs, HW Counters, Roofline & Peak HBM

### 2.1 Requested KPI Fields (`get_kpi_metrics` / `get_overview`, 8-rank merged)

| Field | `d12_bs8_ga2_SSSL_S1024_merged` | `d24_bs4_ga4_L_L1024_merged` | Source Tool | Notes |
|---|---|---|---|---|
| `duty_cycle_percent` | **86.1%** | **95.4%** | `get_kpi_metrics` / `get_overview` | Measured across 8 ranks |
| `mxu_utilization_percent` | **0.0%** *(HW counter: **19.85%**)* | **0.0%** *(HW counter: **32.54%**)* | `get_kpi_metrics` *(HW: `get_utilization_viewer`)* | `get_kpi_metrics` reports `0.0%` on TorchTPU; lower bound due to opaque custom calls (`14.58%` / `13.09%`). Real capture-wide HW counter MXU busy is `19.85%` (d12 rank0) / `32.54%` (d24 rank2). |
| `roofline_utilization` | **40.67%** | **38.60%** | `get_kpi_metrics` / `get_roofline_model` | `flops_provenance: mixed`, `has_opaque_custom_calls: true` (lower bound) |
| `peak_hbm_gib` | **9.81 GiB** (31.4% of 31.24 GiB) | **27.77 GiB** (88.89% of 31.24 GiB) | `get_kpi_metrics` / `get_memory_profile` | d12: 0.97 GiB stack + 8.85 GiB heap (21.43 GiB free); d24: 1.86 GiB stack + 25.91 GiB heap (3.47 GiB free, 1.07% frag) |
| `tc_idle_ms_average` | **0.00 ms** *(XPlane idle: **22.01 ms**)* | **0.00 ms** *(XPlane idle: **28.94 ms**)* | `get_overview` | `0.00` because TorchTPU emits no XProf `Steps` markers; derived from `span_ms - sum_self_ms` (`13.8%` / `4.3%` idle) |
| `sc_idle_ms_average` | **N/A (`null`)** | **N/A (`null`)** | `none` | Not emitted by `get_overview` |
| `tc_infeed_ms_average` | **0.00 ms** | **0.00 ms** | `get_overview` | No XProf `Steps` markers |

### 2.2 8-Rank Coverage & Step Wall Time (`query_events_db`, `XLA Ops` excluding counters)

| Rank | d12 `XLA Ops` Count | d12 Wall Span (ms) | d12 Active Self (ms) | d24 `XLA Ops` Count | d24 Wall Span (ms) | d24 Active Self (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `rank0` | 11,004 | 155.456 | 137.850 | 41,548 | 661.357 | 636.418 |
| `rank1` | 11,004 | 155.371 | 138.118 | 41,548 | 663.603 | 637.190 |
| `rank2` | 11,004 | 163.499 | 137.463 | 41,548 | 670.055 | 638.890 |
| `rank3` | 11,004 | 166.205 | 138.352 | 41,548 | 668.789 | 636.616 |
| `rank4` | 11,004 | 165.843 | 137.697 | 41,548 | 674.079 | 639.727 |
| `rank5` | 11,004 | 158.993 | 138.606 | 41,548 | 664.616 | 641.438 |
| `rank6` | 10,875 | 148.655 | 137.705 | 41,511 | 664.767 | 640.316 |
| `rank7` | 10,875 | 164.507 | 136.900 | 41,511 | 674.099 | 640.575 |
| **8-Rank Mean** | **10,972** | **159.816** | **137.836** | **41,539** | **667.670** | **638.896** |

- All 8 ranks carry full, uniform `XLA Ops` timelines (ranks 6–7 have 129 / 37 fewer tail ops on d12 / d24 due to slight capture-stop skew). No rank is sparse or missing.
- Inter-XLA-module dispatch gaps (`events_db`, `XLA Modules`): **8.14 ms** total (`273` modules, max gap `2.46 ms`, `4.94 ms` in gaps >0.5 ms) on d12 rank0; **18.24 ms** total (`785` modules, max gap `3.87 ms`, `14.46 ms` in gaps >0.5 ms) on d24 rank2.

### 2.3 Hardware Utilization Counters (`get_utilization_viewer`, capture-wide cycle-weighted)

| HW Unit Counter | `d12` (`rank0`) | `d24` (`rank2`) |
|---|---:|---:|
| **MXU Busy (Avg / 2-MXU / 1-MXU / No MXU)** | **19.85%** (18.80% / 2.09% / 79.11%) | **32.54%** (31.62% / 1.85% / 66.53%) |
| **HBM Bandwidth (Rd+Wr)** | **39.30%** (58.37% Rd / 41.63% Wr) | **42.61%** (60.59% Rd / 39.41% Wr) |
| **Vector ALU Utilization** | **20.77%** | **24.54%** |
| **Scalar Unit Utilization** | **3.96%** | **3.07%** |
| **VMEM Loads** | **17.24%** | **25.55%** |
| **VMEM/CMEM Stores** | **18.94%** | **26.60%** |
| **XLU Utilization** | **8.64%** | **10.18%** |
| **ICI Read / Write** | **1.63% / 1.63%** | **2.07% / 2.07%** |

### 2.4 Roofline Model (`get_roofline_model`, 8-rank merged)

| Metric | `d12` | `d24` |
|---|---|---|
| Bound By | **HBM** *(ridge 577.96 FLOP/B)* | **HBM** *(ridge 577.96 FLOP/B)* |
| Operational Intensity (all-space / bottleneck HBM) | 118.61 / **228.38** FLOP/B | 185.78 / **358.68** FLOP/B |
| Roofline Efficiency (= HBM BW Util) | **40.67%** | **38.60%** |
| Compute Efficiency (lower bound; excludes opaque custom calls) | **16.07%** | **23.95%** |
| Measured FLOP Rate / Optimal FLOP Rate | 152.16 / 374.08 TFLOP/s | 226.78 / 587.52 TFLOP/s |
| Measured HBM BW (of 1,525.5 GiB/s peak) | **620.49 GiB/s** (40.67%) | **588.83 GiB/s** (38.60%) |
| `flops_provenance` / `derived_flops_fraction` | `mixed` / `0.0286` (`has_opaque_custom_calls: true`) | `mixed` / `0.0061` (`has_opaque_custom_calls: true`) |

> **What the Cost Model Cannot See**: Pallas Splash Attention `custom-call` ops (`14.58%` of wall on d12, `13.09%` on d24) carry 0 XLA cost-model FLOPs and 0 bytes. Roofline compute efficiency (`16.07%` / `23.95%`) and `get_kpi_metrics.mxu_utilization_percent` (`0.0%`) are strict lower bounds; use `get_utilization_viewer` HW counters (`19.85%` / `32.54%` MXU) for actual hardware activity.

---

## 3. Exact Per-Step Pallas Splash Attention Breakdown (`get_hlo_stats`, 8 ranks / 1 step)

### 3.1 Summary Comparison

| Trace | Component | Layers | Calls/Step/Rank | Per-Call Latency (µs) | **ms / step** | % of Device Self | % of Step Wall |
|---|---|---:|---:|---:|---:|---:|---:|
| **d12 (`ga=2`, `SSSL`)** | `splash_mha_fwd_residuals.*` (9 S + 3 L) | 12 | 24 | S: 303.0–312.1 / L: 338.6–342.6 | **7.619** | 5.53% | 4.77% |
| **d12 (`ga=2`, `SSSL`)** | `splash_mha_dkv_no_residuals.*` (9 S + 3 L) | 12 | 24 | **S: 679.1–686.9** / **L: 561.3–569.1** | **15.678** | 11.38% | 9.81% |
| **d12 Total Splash** | **FWD + BWD** | **12** | **48** | — | **23.297** | **16.91%** | **14.58%** |
| **d24 (`ga=4`, `L`)** | `splash_mha_fwd_residuals.*` (24 L) | 24 | 96 | 340.4–342.1 (L0 `.24`: 370.3) | **32.886** | 5.15% | 4.93% |
| **d24 (`ga=4`, `L`)** | `splash_mha_dkv_no_residuals.*` (24 L) | 24 | 96 | 559.3–574.2 | **54.490** | 8.53% | 8.16% |
| **d24 Total Splash** | **FWD + BWD** | **24** | **192** | — | **87.376** | **13.68%** | **13.09%** |

- Both totals match `get_kpi_metrics.custom_call_share_pct` (`14.58%` for d12, `13.09%` for d24) to two decimal places.

---

## 4. Verification of d12 Splash Output Shapes, Mask Shapes & VMEM `:S(1)` Residency (`get_graph_viewer`)

### 4.1 `d12_bs8_ga2_SSSL_S1024_merged` — All 12 Forward & Backward Layers (`rank0` HLO)

| Layer Type | FWD Op IDs | FWD Mask Constraint | FWD Output Shapes & `:S(1)` | BWD Op IDs | BWD Mask Constraint | **BWD Partial dQ Shape** | BWD Avg (µs) |
|---|---|---|---|---|---|---|---:|
| **S layers (9/12)** | `.12,.13,.14,.16,.17,.18,.20,.21,.22` | **`s8[1,4,2]{2,1,0}`** (2-slab KV) | `bf16[8,6,2048,128]` (`:S(1)` on `.13,.14`), `f32[8,6,2048,128]` (HBM) | `.13,.14,.15,.17,.18,.19,.21,.22,.23` | **`s8[1,4,4]{2,1,0}`** (**OLD 4-slab!**) | **`bf16[8,4,6,2048,128]{4,3,2,1,0:T(8,128)(2,1)}`** (**4-slab HBM, 100.66 MB!**) | **679.1–686.9** |
| **L layers (3/12)** | `.15,.19,.23` | **`s8[1,2,2]{2,1,0}`** (2-slab KV) | `bf16[8,6,2048,128]` (`:S(1)` on `.15,.23`), `f32[8,6,2048,128]` (HBM) | `.12,.16,.20` | **`s8[1,2,2]{2,1,0}`** (2-slab) | **`bf16[8,2,6,2048,128]{4,3,2,1,0:T(8,128)(2,1)}`** (2-slab HBM, 50.33 MB) | **561.3–569.1** |

- **Explicit Answer to Question (3)**:
  - **NO — S layers in backward (`splash_mha_dkv_no_residuals.*`) do NOT yet emit 2-slab dQ `bf16[8,2,6,2048,128]` / `s8[1,4,2]`**. All 9 S layers still emit **4-slab dQ `bf16[8,4,6,2048,128]`** and **`s8[1,4,4]`** masks (`block_kv_dkv=512`), whereas forward S layers DID switch to `s8[1,4,2]` (`block_kv=1024`).
  - Fixing S-layer `block_kv_dkv` to `1024` (to emit `s8[1,4,2]` and 2-slab `bf16[8,2,6,2048,128]`) is expected to cut S-layer backward from `~682 µs` down toward `~565 µs` (or lower, given the half-window mask), saving `~2.1+ ms/step` on d12.
- **d24 (`L`, `L=1024`) Verification**:
  - All 24/24 forward layers (`splash_mha_fwd_residuals.24..47`): `mask = s8[1,2,2]{2,1,0}`, `out = (bf16[4,12,2048,128], f32[4,12,2048,128])`.
  - All 24/24 backward layers (`splash_mha_dkv_no_residuals.24..47`): `mask = s8[1,2,2]{2,1,0}`, `out = (bf16[4,2,12,2048,128]{4,3,2,1,0:T(8,128)(2,1)}, bf16[4,12,2048,128], bf16[4,12,2048,128])` (2-slab dQ in HBM).

### 4.2 VMEM `:S(1)` Residency of Splash Inputs and Outputs (`get_graph_viewer`)

| Module | Inputs in VMEM `:S(1)` | Outputs in VMEM `:S(1)` |
|---|---|---|
| **d12 FWD** (12 layers) | **5/6** on all 12 layers (`mask_info` ×2, `q_ref`, `k_ref`, `q_sequence_ref`; `v_ref` in HBM) | **4/12** layers (`.13,.14,.15,.23`) place `O` in `:S(1)`; `8/12` place both outputs in HBM; `logsumexp` always HBM |
| **d12 BWD** (12 layers) | **6/9** on 10 layers (all 9 S + L `.20`), **7/9** on L `.12,.16` (`mask_info` ×2, `logsumexp`, `do_ref`, `di_ref`, `q_seq`, + `q_ref` on `.12,.16`) | **12/12** layers place 1–2 of `(dK, dV)` in `:S(1)` (`.20` places both); partial `dQ` is **always HBM** |
| **d24 FWD** (24 layers) | **5/6** on 23/24 layers (`4/6` on `.24`) | `O` in `:S(1)` on layers with available VMEM slack; `logsumexp` always HBM |
| **d24 BWD** (24 layers) | **6/9** on all 24/24 layers (`mask_info` ×2, `q_ref`, `logsumexp`, `di_ref`, `q_seq`) | **24/24** layers place alternating **2** (even IDs: both `dK, dV`) or **1** (odd IDs: `dK` only) outputs in `:S(1)`; partial `dQ` is **always HBM** |

---

## 5. Full LLO Static Analysis (`get_llo_static_analysis`, Static Modelled Schedule)

> **Semantics Note**: All metrics below come from `get_llo_static_analysis` (`"semantics": "static_modelled_schedule"`), describing the compiler's static VLIW schedule, not dynamic hardware counters.

| Trace (Rank) | Kernel (Layer Type) | Peak Regs (`VREG / SREG / VMREG / PREG`) | Total Spill Bytes | Spill / Fill Bundles | Total Static Bundles | Total Static Insts | Opcode Mix (`vec / load_store / mat / xlane / scalar / pred / ctrl / dma`) | BDI Stalls |
|---|---|---:|---:|---:|---:|---:|---|---:|
| **d12** (`rank0`) | `splash_mha_fwd_residuals.12` (S, `1×4×2`) | `63 / 31 / 18 / 8` | **995,432 B** (0.95 MiB) | `502 / 502` | 1,637 | **7,774** | `3,749 / 2,108 / 1,056 / 256 / 257 / 293 / 38 / 9` | **0** (`{}`) |
| **d12** (`rank0`) | `splash_mha_fwd_residuals.13` (S, `1×4×2`) | `63 / 31 / 18 / 7` | **1,073,252 B** (1.02 MiB) | `521 / 521` | 1,600 | **7,749** | `3,749 / 2,125 / 1,056 / 256 / 234 / 285 / 31 / 7` | **0** (`{}`) |
| **d12** (`rank0`) | `splash_mha_fwd_residuals.15` (L, `1×2×2`) | `64 / 31 / 17 / 7` | **2,625,636 B** (2.50 MiB) | `3,374 / 3,881` | 4,022 | **27,104** | `11,365 / 10,503 / 3,904 / 1,024 / 235 / 29 / 31 / 7` | **0** (`{}`) |
| **d12** (`rank0`) | `splash_mha_fwd_residuals.19` (L, `1×2×2`) | `64 / 31 / 17 / 8` | **2,625,640 B** (2.50 MiB) | `3,374 / 3,881` | 4,059 | **27,149** | `11,365 / 10,505 / 3,904 / 1,024 / 259 / 37 / 38 / 9` | **0** (`{}`) |
| **d12** (`rank0`) | `splash_mha_dkv_no_residuals.12` (L, `1×2×2`) | `67 / 31 / 18 / 8` | **2,416,780 B** (2.30 MiB) | `4,224 / 5,028` | 6,493 | **35,448** | `13,265 / 12,159 / 8,576 / 1,072 / 267 / 41 / 47 / 11` | **0** (`{}`) |
| **d12** (`rank0`) | `splash_mha_dkv_no_residuals.20` (L, `1×2×2`) | `67 / 37 / 18 / 8` | **2,416,804 B** (2.30 MiB) | `4,224 / 5,028` | 6,535 | **35,520** | `13,265 / 12,185 / 8,576 / 1,072 / 317 / 43 / 42 / 10` | **0** (`{}`) |
| **d12** (`rank0`) | `splash_mha_dkv_no_residuals.13` (S, `1×4×4`) | `66 / 37 / 18 / 9` | **1,151,148 B** (1.10 MiB) | `577 / 723` | 2,357 | **9,482** | `4,010 / 2,305 / 2,176 / 268 / 339 / 311 / 49 / 12` | **0** (`{}`) |
| **d12** (`rank0`) | `splash_mha_dkv_no_residuals.14` (S, `1×4×4`) | `66 / 37 / 18 / 9` | **1,151,148 B** (1.10 MiB) | `577 / 723` | 2,357 | **9,482** | `4,010 / 2,305 / 2,176 / 268 / 339 / 311 / 49 / 12` | **0** (`{}`) |
| **d24** (`rank2`) | `splash_mha_fwd_residuals.24` (L, `1×2×2`) | `64 / 31 / 17 / 8` | **2,625,652 B** (2.50 MiB) | `3,374 / 3,881` | 4,063 | **27,159** | `11,365 / 10,512 / 3,904 / 1,024 / 261 / 39 / 37 / 9` | **0** (`{}`) |
| **d24** (`rank2`) | `splash_mha_fwd_residuals.25` (L, `1×2×2`) | `64 / 31 / 17 / 7` | **2,625,636 B** (2.50 MiB) | `3,374 / 3,881` | 4,022 | **27,104** | `11,365 / 10,503 / 3,904 / 1,024 / 235 / 29 / 31 / 7` | **0** (`{}`) |
| **d24** (`rank2`) | `splash_mha_dkv_no_residuals.24` (L, `1×2×2`) | `67 / 37 / 18 / 7` | **2,416,788 B** (2.30 MiB) | `4,224 / 5,028` | 6,519 | **35,516** | `13,265 / 12,180 / 8,576 / 1,072 / 317 / 42 / 43 / 11` | **0** (`{}`) |
| **d24** (`rank2`) | `splash_mha_dkv_no_residuals.25` (L, `1×2×2`) | `67 / 37 / 18 / 10` | **2,416,808 B** (2.30 MiB) | `4,224 / 5,028` | 6,584 | **35,573** | `13,265 / 12,192 / 8,576 / 1,072 / 339 / 54 / 50 / 13` | **0** (`{}`) |

---

## 6. Top Remaining Bottleneck Levers (Ranked by Share of Step Wall Time)

### 6.1 `d12_bs8_ga2_SSSL_S1024_merged` (Step Wall: `159.82 ms`, Active: `137.80 ms`)

| Rank | Lever Kind | Share of Wall | ms/step | Source Tool | Summary & Next Step |
|---:|---|---:|---:|---|---|
| 1 | `kernel-block` | **14.58%** | 23.30 | `get_hlo_stats` | Pallas Splash Attention (`7.62 ms` fwd + `15.68 ms` bwd). **Next step**: Fix S-layer backward `block_kv_dkv` from `512` (`s8[1,4,4]`, 4-slab `dQ`) to `1024` (`s8[1,4,2]`, 2-slab `dQ`) to eliminate the ~20% S-layer bwd regression (~2.1+ ms/step). |
| 2 | `host-critical-path` | **13.8%** | 22.01 | `get_overview` / `query_events_db` | Device idle (`8.14 ms` across 273 inter-XLA-module gaps + step-boundary sync). **Next step**: Fuse eager grad_accum / optimizer dispatch boundaries to reduce module launch count. |
| 3 | `exposed-collective` | **12.89%** | 20.60 | `get_hlo_stats` | Unoverlapped `all-reduce-scatter fusion` (`8.40 ms`), `reduce-scatter` (`7.83 ms`), `all-gather` (`4.11 ms`). **Next step**: Bucket/overlap ZeRO-2 / DDP collectives with backward compute. |
| 4 | `kernel-block` | **9.80%** | 15.66 | `get_hlo_stats` | Fused cross-entropy (`nanochat/chunked_ce.py` lines 92, 95, 140, 149, 150 — 5 ops in top 8). **Next step**: Increase chunk size or tune `chunked_ce` tiling/fusion to cut HBM traffic. |

### 6.2 `d24_bs4_ga4_L_L1024_merged` (Step Wall: `667.67 ms`, Active: `638.73 ms`)

| Rank | Lever Kind | Share of Wall | ms/step | Source Tool | Summary & Next Step |
|---:|---|---:|---:|---|---|
| 1 | `exposed-collective` | **15.21%** | 101.53 | `get_hlo_stats` | Exposed collectives: 3× `distributed_reduce_scatter_tensor.12` (`52.15 ms`), `all-reduce-scatter fusion` (`28.74 ms`), `all-gather` (`18.93 ms`). **Next step**: Overlap gradient `reduce-scatter` with backward pass or fuse buckets. |
| 2 | `kernel-block` | **13.09%** | 87.38 | `get_hlo_stats` | Pallas Splash Attention (`32.89 ms` fwd + `54.49 ms` bwd; uniformly 2-slab `s8[1,2,2]`). **Next step**: Near local optimum for `L=1024`; further gains require register-spill reduction (`2.42–2.63 MB` static spills) or algorithmic sparsity (e.g., SSSL once S-bwd 2-slab is fixed). |
| 3 | `host-critical-path` | **8.43%** *(4.10% `add.2` + 4.33% idle)* | 56.30 | `get_hlo_stats` / `query_events_db` | Eager `grad_accum` non-fusion elementwise `add.2` (`27.36 ms/step` in top 4 `add.2` ops alone, `3,768` occurrences) + `28.94 ms` device idle (`18.24 ms` across 785 inter-module gaps). **Next step**: Compile/fuse gradient accumulation inside a single XLA graph or `fori_loop` to eliminate eager `add.2` launches and inter-module gaps. |
| 4 | `kernel-block` | **3.80%** | 25.35 | `get_hlo_stats` | Fused cross-entropy (`nanochat/chunked_ce.py` lines 92, 95, 140, 149, 150). **Next step**: Secondary priority on d24 (`3.80%` of wall). |

---

## 7. Top HLO Operations (Measured, `get_hlo_stats`, Per-Step = Total / 8 Ranks)

### 7.1 `d12_bs8_ga2_SSSL_S1024_merged` (Top 15 + Splash Summary)

| Rank | HLO Op | Category | Occ (8r×1s) | ms/step | % Wall | Avg (µs) | Source |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | `fusion` | `all-reduce-scatter fusion` | 56 | 6.505 | 4.07% | 929.3 | `empty in trace` |
| 2 | `select_add_fusion.2` | `convolution fusion` | 128 | 4.139 | 2.59% | 258.7 | `nanochat/chunked_ce.py:150:19` |
| 3 | `multiply_convert_fusion.2` | `convolution fusion` | 128 | 3.213 | 2.01% | 200.8 | `nanochat/chunked_ce.py:140:18` |
| 4 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | 8 | 2.852 | 1.78% | 2,852.4 | `empty in trace` |
| 5 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | 8 | 2.852 | 1.78% | 2,852.3 | `empty in trace` |
| 6 | `exponential_reduce_fusion.2` | `loop fusion` | 128 | 2.753 | 1.72% | 172.1 | `nanochat/chunked_ce.py:95:39` |
| 7 | `fusion.477` | `convolution fusion` | 128 | 2.750 | 1.72% | 171.9 | `nanochat/chunked_ce.py:92:21` |
| 8 | `bitcast_dynamic-update-slice_fusion.2` | `convolution fusion` | 128 | 2.393 | 1.50% | 149.5 | `nanochat/chunked_ce.py:149:19` |
| 9 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | 8 | 2.126 | 1.33% | 2,126.4 | `empty in trace` |
| 10 | `fusion` | `all-reduce-scatter fusion` | 8 | 1.890 | 1.18% | 1,889.8 | `empty in trace` |
| 11 | `distributed_all_gather_into_tensor.2` | `all-gather` | 56 | 1.674 | 1.05% | 239.2 | `empty in trace` |
| 12–20 | `splash_mha_dkv_no_residuals.{22,18,23,21,17,19,15,14,13}` (9 S layers) | `custom-call` | 16 ea | 1.358–1.374 ea | 0.85–0.86% ea | 679.1–686.9 | `jax/.../splash_attention_kernel.py:2210` |
| 21–23 | `splash_mha_dkv_no_residuals.{16,12,20}` (3 L layers) | `custom-call` | 16 ea | 1.123–1.138 ea | 0.70–0.71% ea | 561.3–569.1 | `jax/.../splash_attention_kernel.py:2210` |

### 7.2 `d24_bs4_ga4_L_L1024_merged` (Top 20 + Splash Summary)

| Rank | HLO Op | Category | Occ (8r×1s) | ms/step | % Wall | Avg (µs) | Source |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | `fusion` | `all-reduce-scatter fusion` | 104 | 24.857 | 3.72% | 1,912.1 | `empty in trace` |
| 2 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | 8 | 17.385 | 2.60% | 17,384.6 | `empty in trace` |
| 3 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | 8 | 17.383 | 2.60% | 17,382.6 | `empty in trace` |
| 4 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | 8 | 17.380 | 2.60% | 17,379.6 | `empty in trace` |
| 5 | `add.2` | `non-fusion elementwise` | 312 | 8.743 | 1.31% | 224.2 | `empty in trace` (eager `grad_accum`) |
| 6 | `multiply_convert_fusion.2` | `convolution fusion` | 128 | 6.647 | 1.00% | 415.5 | `nanochat/chunked_ce.py:140:18` |
| 7 | `add.2` | `non-fusion elementwise` | 2,304 | 6.327 | 0.95% | 22.0 | `empty in trace` (eager `grad_accum`) |
| 8 | `distributed_all_gather_into_tensor.2` | `all-gather` | 104 | 6.177 | 0.93% | 475.1 | `empty in trace` |
| 9 | `add.2` | `non-fusion elementwise` | 576 | 6.162 | 0.92% | 85.6 | `empty in trace` (eager `grad_accum`) |
| 10 | `add.2` | `non-fusion elementwise` | 576 | 6.125 | 0.92% | 85.1 | `empty in trace` (eager `grad_accum`) |
| 11 | `select_add_fusion.2` | `convolution fusion` | 128 | 6.010 | 0.90% | 375.6 | `nanochat/chunked_ce.py:150:19` |
| 12–14 | `distributed_all_gather_into_tensor.2` (×3) | `all-gather` | 8 ea | 4.250 ea | 0.64% ea | 4,250.2 | `empty in trace` |
| 15 | `fusion.1029` | `convolution fusion` | 128 | 4.184 | 0.63% | 261.5 | `nanochat/chunked_ce.py:92:21` |
| 16 | `bitcast_dynamic-update-slice_fusion.2` | `convolution fusion` | 128 | 4.112 | 0.62% | 257.0 | `nanochat/chunked_ce.py:149:19` |
| 17 | `fusion` | `all-reduce-scatter fusion` | 8 | 3.880 | 0.58% | 3,879.8 | `empty in trace` |
| 18 | `exponential_reduce_fusion.2` | `loop fusion` | 128 | 2.750 | 0.41% | 171.9 | `nanochat/chunked_ce.py:95:39` |
| 19–30 | `splash_mha_dkv_no_residuals.{47,45,43,41,39,37,35,33,31,29,25,27}` | `custom-call` | 32 ea | 2.290–2.297 ea | 0.34% ea | 572.5–574.2 | `jax/.../splash_attention_kernel.py:2210` |

---

## 8. Raw Tool Artifacts

All raw XProf JSON and HLO dumps were saved under:
`/usr/local/google/home/wwoo/.gemini/jetski/brain/70ff9622-8ca9-4da3-acf1-950ff3e19118/scratch/ws3_xprof/{d12,d24}/`
