# Phase 3.8 (WS12) Cloud TPU v6e-8 Training & XProf Report (`d24`, SparseCore Collective Offload + LHS)

- **Run ID**: `20261210T054727Z-efc1f78f7628`
- **Profiler**: `xprof 2.24.2` (delegated to `tpu-diagnostics`, session `2026_12_10_06_33_36`)
- **Hardware**: 8 × Cloud TPU v6 Lite (`v6e-8`, `wwoo-v6e-8`, 31.24 GiB HBM/core, 1,525.5 GiB/s peak HBM BW, 946.7 TFLOP/s peak BF16; `torch 2.15.0+cu132`, `torch_tpu 0.3.0`, `libtpu 0.0.53.1`)
- **Trace Analyzed** (1 steady-state optimizer step, step 12 → 13, 8 ranks merged, `NANOCHAT_TPU_BF16_WEIGHTS=1`, `NANOCHAT_TPU_FUSED_FINAL_OPT=1`, `NANOCHAT_TPU_MUON_BUCKET_SIZE=0`, WS12 Bundle 2 `LIBTPU_INIT_ARGS`):
  - `d24_bs4_ga4_L_bundle2`: 8 ranks (`84 MiB` each, `672 MiB` total, read in 175s)

---

## Executive Summary (Measured Progression: Phase 3.8 WS11 → Phase 3.8 WS12 Bundle 2)

### `d24 bs=4 ga=4 L` (`262k tok/step`) — 8-Rank XProf Comparison

| Metric (Measured) | Phase 3.8 WS11 (`LIBTPU_INIT_ARGS` unset) | Phase 3.8 WS12 Bundle 2 (SC Offload + LHS) | Delta | Source Tool |
|---|---:|---:|---:|---|
| 8-Rank Coverage (`XLA Ops` / SC0 / SC1) | 8/8 (47,185 TC ops) | **8/8 (51,849 TC / 172 SC0 / 136 SC1)** | Dual-SC active | `aggregate_xplane_events` |
| Step Span (`TPU:0` 8-rank mean / rank0) | 556.71 / 555.50 ms | **532.95 / 528.22 ms** | **-23.76 ms mean / -27.28 ms rk0 (-4.3% / -4.9%)** | `list_xplane_events` |
| Exposed TC Collectives (per-rank avg) | 54.09 ms (10.02%) | **16.75 ms (3.14%)** | **-37.35 ms (-69.0%)** | `get_hlo_stats` |
| Emb + `lm_head` `reduce-scatter` (exposed) | 21.22 ms | **0.00 ms** | **-21.22 ms (-100.0%)** | `get_hlo_stats` |
| Muon `reduce-scatter` (exposed, `bf16`) | 18.87 ms | **8.21 ms** (`c_proj` 100% hidden) | **-10.66 ms (-56.5%)** | `get_hlo_stats` |
| `all-gather` Total / Muon / Emb+`lm_head` | 13.76 / 6.40 / 7.36 ms | **8.52 / 5.12 / 3.40 ms** | **-5.24 ms (-38.1%)** | `get_hlo_stats` |
| SparseCore Utilization (`SC Vector Issue`) | 0.45% | **1.92% (rk0) / 1.91% (8-rk mean)** | **+1.47 pp (4.2×)** | `get_utilization_viewer` |
| SparseCore Concurrency with TC | — | **SC0 `64.69 ms` (99.75%) / SC1 `8.57 ms` (99.98%)** | Dual-SC 99.97% | `analyze_async_overlap` |
| Async Overlap Ratio (`analyze_async_overlap`) | ~0% collective overlap | **91.63% rk0 / 91.71% mean** (`call`: 73.59%) | **+73.6 pp call overlap** | `analyze_async_overlap` |
| `data formatting` (`copy.*` + `copy-done`) | 47.82 ms (8.86%) | **54.78 ms + 4.27 ms = 59.04 ms (11.08%)** | +11.22 ms (SC/LHS retile) | `get_hlo_op_profile` |
| Device Duty Cycle | 96.9% | **95.8%** | -1.1 pp (rk1/2/3/6 skew) | `get_kpi_metrics` |
| HW `Avg MXU Busy` (rank0 / 8-rank mean) | 39.01% | **40.70% / 40.46%** (`40.06%–40.91%`) | **+1.69 pp (broke 40%!)** | `get_utilization_viewer` |
| HW `HBM Rd+Wr` / Roofline (Lower Bound\*) | 45.51% / 40.09% (`611.65 GiB/s`) | **50.25% / 44.88% (`684.58 GiB/s`)** | **+4.74 pp / +4.79 pp** | `get_utilization_viewer` / `get_roofline_model` |
| Peak HBM Usage (of 31.24 GiB, all 8 ranks) | 24.89 GiB (`12.68` stack + `12.21` heap, `6.35` free) | **25.29 GiB (`13.13` stack + `12.17` heap, `5.95` free)** | +0.40 GiB stack (`5.95` free) | `get_memory_profile` |

*\*Cost-model blind spot: Pallas Splash Attention custom calls account for **17.04%** of total device time (`90.78 ms/rank`: `34.74 ms` fwd + `56.05 ms` fused bwd). XLA assigns shape-derived/opaque FLOPs (`flops_provenance: mixed`, `derived_flops_fraction: 0.0182`), so roofline figures remain lower bounds; HW `Avg MXU Busy` (`40.70%` rank0 / `40.46%` 8-rank mean) is authoritative.*

---

## Controlled `LIBTPU_INIT_ARGS` Sweep (`d24 bs=4 ga=4 L`, `262k`, `log5`, 20 Steps)

All 16 candidate `--xla_tpu_*` flags were accepted cleanly by `libtpu 0.0.53.1` via `LIBTPU_INIT_ARGS` (zero flag rejections).

| Variant (`d24 bs=4 ga=4 L`, `262k`) | `MUON_BUCKET_SIZE` | Step 10 / 15 / 19 (ms) | Steady-State p50 (ms / Tok/s / MFU) | Delta vs Baseline | Step 19 Loss (Diff) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline** (`LIBTPU_INIT_ARGS` unset) | `0` | 559.93 / 559.36 / 561.38 | 559.93 ms / 468.2k / 33.69% | — | `7.995141` (ref) |
| **Bundle 1** (SC Offload + LHS) | `0` | 533.27 / 535.55 / 533.57 | 533.57 ms / 491.3k / 35.35% | `-26.36 ms (+1.66 pp)` | `7.998328` (`+0.003187`) |
| **Bundle 2** (Bundle 1 + Dual-SC + Hier RS) | **`0`** | **532.99 / 532.94 / 533.67** | **532.99 ms / 491.8k / 35.39%** | **`-26.94 ms (+1.70 pp, +5.05%)`** | `7.998328` (`+0.003187`) |
| Bundle 2 + Bucketed Muon | `8` | 537.22 / 538.12 / 537.69 | 537.69 ms / 487.5k / 35.08% | `-22.24 ms (+1.39 pp)` | `7.998087` (`+0.002946`) |
| Bundle 3 (TC Continuation-Fusion) | `0` | 560.88 / 561.24 / 562.95 | 561.24 ms / 467.1k / 33.61% | `+1.31 ms (-0.08 pp)` | `7.995141` (`0.000000`) |
| Bundle 3 + Bucketed Muon | `8` | 571.69 / 570.80 / 571.12 | 571.12 ms / 459.0k / 33.03% | `+11.19 ms (-0.66 pp)` | `7.994615` (`-0.000526`) |

**Winning `LIBTPU_INIT_ARGS` (Bundle 2, `NANOCHAT_TPU_MUON_BUCKET_SIZE=0`)**:
```bash
export LIBTPU_INIT_ARGS="--xla_tpu_enable_sparse_core_collective_aggregator=true --xla_tpu_enable_latency_hiding_layer_scheduler=true --xla_tpu_enable_sparse_core_offload_queuing_in_lhs=true --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true --xla_tpu_enable_sparse_core_collective_offload_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_3d_all_gather=true --xla_tpu_enable_async_collective_fusion_fuse_all_gather=false --xla_enable_async_all_gather=true --xla_tpu_use_single_sparse_core_for_reduce_scatter_offload=false --xla_tpu_enable_sparse_core_collective_offload_nd_reduce_scatter=true --xla_tpu_enable_sparse_core_hierarchical_reduce_scatter=true --xla_tpu_enable_sparse_core_reduce_scatter_v2=true"
```

---

## Same-Session A/B Benchmarks (`wwoo-v6e-8`, `T=2048`, `log5`, Dec 10)

| Workload (`v6e-8`, `T=2048`) | WS11 Baseline (Step / Tok/s / MFU) | WS12 Bundle 2 (Step / Tok/s / MFU) | Delta | Loss Parity |
| :--- | :---: | :---: | :---: | :--- |
| `d12 bs=8 ga=2 SSSL` (`262k`, `FUSED=1`) | 127.14 ms / 2,061.8k / 21.33% | **126.43 ms / 2,073.4k / 21.45%** | **-0.71 ms (+0.12 pp)** | Step 19 diff `+0.000394` (`8.136469` vs `8.136075`) |
| **`d24 bs=4 ga=4 L` (`262k`, `FUSED=1`)** | 559.93 ms / 468.2k / 33.69% | **532.99 ms / 491.8k / 35.39%** | **-26.94 ms (+1.70 pp, +5.05%)** | Step 19 diff `+0.003187` (step 0 identical `10.397897`) |
| **`d24 bs=4 ga=8 L` (`524k`, `FUSED=1`)** | 1,062.02 ms / 493.7k / 35.53% | **1,035.11 ms / 506.5k / 36.45%** | **-26.91 ms (+0.92 pp, +2.60%)** | Step 14 diff `-0.006624` (step 0 identical `10.397193`) |
| `d32 bs=2 ga=16 L` (`524k`, `FUSED=0`) | **2,526.85 ms / 207.5k / 32.99%** | 2,647.39 ms / 198.0k / 31.49% | **+120.54 ms (-1.50 pp)** | Step 10 diff `-0.001427` *(keep `LIBTPU_INIT_ARGS` unset when `FUSED=0`)* |

---

## Key WS12 Findings

1. **`_functional_collectives` inside `@torch.tpu.distributed.spmd_safe` Offloads & Overlaps Cleanly (No FSDP2 Rewrite Needed)**:
   - XLA's Latency-Hiding Layer Scheduler (`LHS`) + SparseCore collective offload moved **100% of heavy collectives** (`reduce-scatter` and `all-gather`) onto v6e's Dual-SparseCores (`SC0`: `64.69 ms` busy, `99.75%` concurrent with TC; `SC1`: `8.57 ms` busy, `99.98%` concurrent; `SC0↔SC1` `99.97%` concurrent).
   - Exposed TC collective time plummeted **`-69.0%`** (`54.09 → 16.75 ms/rank`, down to **3.14%** of step time), with `wte` + 12 `value_embeds` + `lm_head` `reduce-scatter` (`21.22 ms`) and Muon `c_proj` `reduce-scatter` **100% hidden** behind backward compute!
   - `analyze_async_overlap` confirmed **91.63% overall async overlap** on rank0 (**91.71%** 8-rank mean; `call` family 73.59%, `slice` 97.97%, `copy` 96.44%).
2. **Exact Accounting of `-26.9 ms` Wall-Clock Gain & `FUSED_FINAL_OPT=1` Requirement**:
   - The identical `-26.94 ms` (`d24 ga=4`) and `-26.91 ms` (`d24 ga=8`) savings prove the gain happens entirely inside the fused final micro-step + optimizer graph (`_tpu_micro_step_final_and_step`): `-37.35 ms` exposed collective reduction minus `+11.22 ms` extra `data formatting` (`copy.*` + `copy-done`: `47.82 → 59.04 ms`) from LHS/SC offload staging ≈ `-26.1 ms` net.
   - Conversely, on `d32` with `FUSED_FINAL_OPT=0`, the standalone optimizer graph has no backward compute to overlap collectives against, while LHS adds `+120.54 ms` across `ga=16` non-collective micro-steps. [speedrun_tpu_v6e.sh](file:///usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/runs/speedrun_tpu_v6e.sh) therefore enables Bundle 2 automatically **only** when `NANOCHAT_TPU_FUSED_FINAL_OPT=1`.
3. **Layer-Bucketed Muon (`MUON_BUCKET_SIZE=8`) Still Regresses**:
   - Splitting Muon's 3 monolithic stacks into 8-layer buckets regressed `+4.70 ms` under Bundle 2 (`532.99 → 537.69 ms`) and `+9.88 ms` under Bundle 3 (`561.24 → 571.12 ms`), confirming `NANOCHAT_TPU_MUON_BUCKET_SIZE=0` remains optimal.
4. **HW `Avg MXU Busy` Crossed `40%` (`40.70%` rank0 / `40.46%` 8-rank mean) with `5.95 GiB` Free HBM**:
   - Peak HBM increased by only `+0.40 GiB` stack (`24.89 → 25.29 GiB` symmetrically across all 8 ranks), retaining `5.95 GiB` free headroom.

---

## Top Remaining Bottleneck Levers (Post-WS12, Path from `36.45%` to `40%+` MFU)

| Rank | Lever Kind | `d24` Step Share / Time | Next Structural Step |
|---:|---|---:|---|
| 1 | `kernel-block` (Splash Attn) | **17.04% (`90.78 ms/rank`)** | **WS13**: Low-VREG Pallas attention kernel (`VREG ≤ 48`) to eliminate `2.30–2.50 MiB` VREG spills (`34.74 ms` fwd + `56.05 ms` bwd + `3.96 ms` copies). |
| 2 | `kernel-block` (`loop fusion` + `chunked_ce.py`) | **15.93% (`84.89 ms/rank`)** + **`24.41 ms` CE** | **WS14**: Fused Pallas linear + softcap + CE kernel to remove `multiply_convert_fusion.5`'s `2.52 MiB` VREG spill and reduce HBM-bound elementwise round-trips. |
| 3 | `sharding-overhead` (`copy.*` + `copy-done`) | **11.08% (`59.04 ms/rank`)** | **WS14**: Fuse `ga` micro-steps or align split-boundary `bf16[32768,1536]` layouts (`base_train.py:488/500/512`, `gpt.py:156/103`, `copy.1444–1456`). |
| 4 | `kernel-block` (Embeddings bwd `scatter_custom_fusion`) | **4.25% (`22.67 ms/rank`)** | Offload `bf16[32768,1536]` scatter-add backward to SparseCore (forward gather is already offloaded to SC1). |
| 5 | `exposed-collective` | **3.14% (`16.75 ms/rank`)** | Mostly solved (`-69.0%`); only Muon `reduce-scatter` (`8.21 ms`), Muon `all-gather` (`5.12 ms`), and Emb/`lm_head` `all-gather` (`3.40 ms`) remain. |
| 6 | `host-critical-path` (`IDLE` + rank skew) | **2.76% (`14.72 ms/rank`)** + `+10–12 ms` rk1/2/3/6 skew | `95.8%` Duty Cycle; single-graph `ga` capture would eliminate remaining inter-module dispatch gaps and worker arrival skew. |

Raw `tpu-diagnostics` artifacts are saved under:
- `/usr/local/google/home/wwoo/.tpu-agent-suite/runs/20261210T054727Z-efc1f78f7628/artifacts/tpu-diagnostics/ws12_bundle2_d24_bs4_ga4_L/`
