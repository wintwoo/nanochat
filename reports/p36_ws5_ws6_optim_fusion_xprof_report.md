# Phase 3.6 (WS5 + WS6) Cloud TPU v6e-8 Training Profile Report (`d12` & `d24`)

- **Run ID**: `20261207T002011Z-fbc02de093dd`
- **Profiler**: `xprof 2.24.2` (delegated to `tpu-diagnostics`)
- **Hardware**: 8 × Cloud TPU v6 Lite (`v6e-8`, `wwoo-v6e-8`, 31.24 GiB HBM/core, 1,525.5 GiB/s peak HBM BW, 946.7 TFLOP/s peak BF16; `torch 2.15.0+cu132`, `torch_tpu 0.3.0`, `libtpu 0.0.53.1`)
- **Traces Analyzed** (1 steady-state optimizer step each, step 12 → 13, 8 ranks merged):
  1. `d12_bs8_ga2_SSSL_ws5`: `/tmp/xprof_ws5_20261207/d12/merged/plugins/profile/merged` (8 ranks, 250 MiB, read in 102s)
  2. `d24_bs4_ga4_L_ws5`: `/tmp/xprof_ws5_20261207/d24/merged/plugins/profile/merged` (8 ranks, 494 MiB, read in 145s)
  3. `d12_bs8_ga2_SSSL_ws6`: `/tmp/xprof_ws6_20261207/d12/merged/plugins/profile/merged` (8 ranks, 247 MiB, read in 98s)
  4. `d24_bs4_ga4_L_ws6`: `/tmp/xprof_ws6_20261207/d24/merged/plugins/profile/merged` (8 ranks, 658 MiB, read in 145s)

---

## Executive Summary (Measured Progression: WS4 → WS5 → WS6)

Both **WS5** (compiled in-graph `MuonAdamW.step()` with `torch.distributed._functional_collectives` + `@torch.tpu.distributed.spmd_safe` + `rank_t` tensor indexing) and **WS6** (fused final micro-step `fwd + bwd + grad_accum + MuonAdamW.step()` in `_tpu_micro_step_final_and_step`) compiled into `1`-partition, `0`-CPU XLA graphs with `0` dynamic hits and symmetric 8-rank execution:

### `d12 bs=8 ga=2 SSSL` (`262k tok/step`)

| Metric (Measured) | WS4 Baseline | WS5 (`COMPILED_OPTIM=1`) | WS6 (`FUSED_FINAL_OPT=1`) | Source Tool |
|---|---:|---:|---:|---|
| 8-Rank Coverage (`XLA Ops`/rank) | 8/8 (17,096–17,266) | **8/8 (17,255 exact)** | **8/8 (16,656 exact)** | `aggregate_xplane_events` |
| XLA Module Launches (rank0) | 87 | **5 (-94.3%)** | **4 (-95.4%)** | `query_events_db` |
| Rank0 Inter-Module Idle Gap | 5.124 ms | 5.658 ms | **3.183 ms (-43.7% vs WS5)** | `query_events_db` |
| HLO `IDLE` (per-rank avg) | 17.367 ms (11.88%) | 19.308 ms (13.20%) | **13.033 ms (9.37%, -32.5%)** | `get_hlo_op_profile` |
| Exposed Collectives (per-rank avg) | 27.012 ms (19.06%) | **20.848 ms (14.25%, -22.8%)** | 21.117 ms (15.18%) | `get_hlo_op_profile` |
| `data formatting` (per-rank avg) | 11.729 ms (8.02%) | **10.421 ms (7.12%)** | **10.343 ms (7.44%)** | `get_hlo_op_profile` |
| Device Duty Cycle | 90.5% | 89.1% | **93.1% (+4.0 pp vs WS5)** | `get_kpi_metrics` |
| HW `Avg MXU Busy` (rank0) | 22.98% | 22.87% | **23.45%** | `get_utilization_viewer` |
| HW `HBM Rd+Wr` / Roofline (Lower Bound*) | 40.65% / 41.79% | 39.44% / 40.70% | 39.47% / **41.92%** | `get_utilization_viewer` / `get_roofline_model` |
| Peak HBM Usage (of 31.24 GiB) | 8.47 GiB | **8.29 GiB** (5.36 stack + 2.93 heap) | 8.61 GiB (5.67 stack + 2.93 heap) | `get_memory_profile` |

### `d24 bs=4 ga=4 L` (`262k tok/step`)

| Metric (Measured) | WS4 Baseline | WS5 (`COMPILED_OPTIM=1`) | WS6 (`FUSED_FINAL_OPT=1`) | Source Tool |
|---|---:|---:|---:|---|
| 8-Rank Coverage (`XLA Ops`/rank) | 8/8 (71,962–72,014) | **8/8 (53,059 exact)** | **8/8 (50,246 exact)** | `aggregate_xplane_events` |
| XLA Module Launches (rank0) | 119 | **9 (-92.4%)** | **8 (-93.3%)** | `query_events_db` |
| Step Span (`TPU:0` 8-rank mean / rank0) | 645.85 ms (rank0) | 642.51 / 641.04 ms | **630.90 / 626.58 ms (-11.62 ms mean)** | `query_events_db` |
| Inter-Module Idle Gap (8-rank mean / rank0) | 14.30 ms (rank0) | 16.87 / 15.37 ms | **13.16 / 11.48 ms** | `query_events_db` |
| Exposed Collectives (per-rank avg) | 118.91 ms (18.41%) | **102.10 ms (15.89%, -14.1%)** | 102.11 ms (16.19%) | `get_hlo_op_profile` |
| `data formatting` (per-rank avg) | 54.75 ms (8.43%) | **49.02 ms (7.63%)** | 49.41 ms (7.83%) | `get_hlo_op_profile` |
| Device Duty Cycle | 95.8% | 95.8% | **96.4% (+0.6 pp)** | `get_kpi_metrics` |
| HW `Avg MXU Busy` (rank0 / rank7) | 34.07% / — | 34.14% / 33.51% | **34.77% / 34.32%** | `get_utilization_viewer` |
| Roofline Efficiency (Lower Bound*) | 38.07% | 37.75% | **37.89%** | `get_roofline_model` |
| Peak HBM Usage (of 31.24 GiB, rank0 = rank7) | 23.41 GiB (7.83 free) | 23.98 GiB (7.26 free) | 28.32 GiB (14.86 stack + 13.46 heap, 2.93 free) | `get_memory_profile` |

\* **Cost-model blind spot**: Pallas Splash Attention custom calls account for **15.65%–16.51%** of device self-time on `d12` and **13.99%–14.30%** on `d24`. XLA's roofline assigns 0 cost-model FLOPs to opaque custom calls (`flops_provenance: mixed`), so roofline figures are lower bounds. Traces were captured without LLO debug info (`get_llo_analysis` returned `UNAVAILABLE: LLO_DATA_ABSENT`).

---

## Key Architectural Findings

### 1. WS5 Structural Impact (`119 → 9` Modules on `d24`, `87 → 5` on `d12`)
- Compiling `MuonAdamW.step()` inside `@torch.tpu.distributed.spmd_safe` with `torch.distributed._functional_collectives` and `rank_t` tensor indexing collapsed all `115` post-backward optimizer/collective/copy launches on `d24` into **1 single XLA module** (`compiled_optim`: `124.58 ms` pure execution).
- Exposed collective time fell **-22.8%** on `d12` (`27.01 → 20.85 ms`) and **-14.1%** on `d24` (`118.91 → 102.10 ms`), while `data formatting` dropped `-1.31 ms` (`d12`) / `-5.73 ms` (`d24`), and optimizer copy/df/concat dropped from `18.23 ms` (WS4) to `4.56 ms` (WS5) with Muon `param_stack` cleanly fused into loop fusion.
- Remaining non-GPT module launches in WS5/WS6 are tiny `tt_jit_execute_as_strided` (`0.022 ms` each, 2 on `d12`, 4 on `d24`) triggered by eager dataloader slice views between micro-steps.

### 2. WS6 Overlap & HBM Trade-Off Analysis
- Fusing the final micro-step (`fwd + bwd + grad_accum`) with `MuonAdamW.step()` eliminated the `3.16–4.25 ms` pre-optimizer host H2D/dispatch boundary gap (`hparams_dev` is now packed before the micro-step loop), cutting `d24` 8-rank mean step span by **-11.62 ms** (`642.51 → 630.90 ms`, rank0 `626.58 ms`) and lifting Duty Cycle (`95.8% → 96.4%` on `d24`, `89.1% → 93.1%` on `d12`) and HW MXU (`34.14% → 34.77%` on `d24`, `22.87% → 23.45%` on `d12`).
- **Why backward-collective overlap measured 0.0% inside `fused_final_and_step`**:
  1. **All-layer Muon grad stacking dependency**: All 3 giant `f32` Muon `reduce-scatter` ops on `d24` (`17.39 ms × 3 = 52.16 ms`, `f32[24,1536,6144]` etc.) stack all 24 layers (`h.0..h.23`) and therefore cannot begin until layer-0 backward completes (`99.73 ms` on `d24`, `45.30 ms` on `d12`).
  2. **Synchronous collective lowering**: `_functional_collectives` inside `torch_tpu`'s `spmd_safe` region lowered to synchronous HLO `reduce-scatter` / `all-reduce-scatter` ops, so even `lm_head` / `value_embeds` collectives did not overlap with earlier layers' backward matmuls.
- **HBM trade-off**: Holding final micro-step activations + `acc_grads` + `final_grads_` + Muon `f32` stacks in a single XLA module increased `d24` stack reservation by `+4.18 GiB` (`23.98 → 28.32 GiB`, `2.93 GiB` free). For `d32` (`2.82B` params), setting `NANOCHAT_TPU_FUSED_FINAL_OPT=0` (WS5) reclaims this stack headroom and enables `d32 bs=2 ga=16` (`30.17%` MFU) within 31.24 GiB HBM.

---

## Top Remaining Bottleneck Levers (Post-WS6)

| Rank | Lever Kind | `d12` Share / Time | `d24` Share / Time | Recommended Next Step |
|---:|---|---:|---:|---|
| 1 | `exposed-collective` | 15.18% (21.12 ms) | **16.19% (102.11 ms)** | Cast Muon grad `reduce_scatter` to `bf16` (halves `52.16 ms → ~26 ms` + cuts HBM stack) and/or bucket Muon stacks into layer groups with async collective lowering / FSDP2. |
| 2 | `kernel-block` (Splash Attn) | **16.51% (22.96 ms)** | 14.30% (90.21 ms) | Re-capture with `--xla_xprof_register_llo_debug_info=true` for kernel-level Splash tuning. |
| 3 | `sharding-overhead` (`data formatting`) | 7.44% (10.34 ms) | 7.83% (49.41 ms) | Audit layout-mismatch `copy.1516–1528` in `gpt_accum` (44.62 ms) and output-aliasing copies in `compiled_optim`. |
| 4 | `host-critical-path` / `load-imbalance` | 9.37% (13.03 ms IDLE) | 3.19% (13.16 ms gap + 6.99 ms barrier skew) | Fuse dataloader micro-batch slicing inside compiled `gpt_*` to remove `4× as_strided` launches and cross-rank host jitter. |
| 5 | `kernel-block` (`chunked_ce.py`) | 10.90% (~15.11 ms) | 3.38% (`scatter_custom_fusion` 21.74 ms) | Tune CE chunk size / evaluate fused Pallas linear+CE kernel. |

Raw `tpu-diagnostics` artifacts are saved under:
- `/usr/local/google/home/wwoo/.tpu-agent-suite/runs/20261207T002011Z-fbc02de093dd/artifacts/tpu-diagnostics/ws5/d12_bs8_ga2_SSSL_ws5/`
- `/usr/local/google/home/wwoo/.tpu-agent-suite/runs/20261207T002011Z-fbc02de093dd/artifacts/tpu-diagnostics/ws5/d24_bs4_ga4_L_ws5/`
- `/usr/local/google/home/wwoo/.tpu-agent-suite/runs/20261207T002011Z-fbc02de093dd/artifacts/tpu-diagnostics/ws6/d12_bs8_ga2_SSSL_ws6/`
- `/usr/local/google/home/wwoo/.tpu-agent-suite/runs/20261207T002011Z-fbc02de093dd/artifacts/tpu-diagnostics/ws6/d24_bs4_ga4_L_ws6/`
