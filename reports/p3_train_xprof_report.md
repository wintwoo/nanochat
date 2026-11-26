# Phase 3 Cloud TPU v6e-4 Training XProf Analysis: `nanochat` d12 (SDPA vs. Pallas Splash Attention & Batch Scaling)

- **Run ID**: `20261120T020727Z-32265c165243`
- **Profiler**: `xprof 2.24.2` (`/usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/.venv/bin/xprof`)
- **Hardware (measured from XProf `device_info`)**: Cloud TPU `v6e-4` (`TPU v6 Lite`, 4 chips / 4 single-core TensorCore ranks + 2 SparseCores per chip), peak compute `946,700 GFLOP/s` (`918 TFLOP/s` nominal BF16 in `nanochat/common.py`), peak HBM bandwidth `1,525.5 GiB/s` (`= 1,637.99 GB/s` after binary-to-decimal conversion `1525.5 * 2^30 / 1e9`), HBM ridge point `577.963 FLOP/byte`, HBM capacity `31.24 GiB/chip` (`merged VMEM`, `peak_vmem_read_bw = 21,696.1 GiB/s`, `peak_vmem_write_bw = 15,020.4 GiB/s`).
- **Workload**: `nanochat` GPT `d12` (`n_layer=12`, `n_head=6`, `n_kv_head=6`, `n_embd=768`, `head_dim=128`, `T=2048`, `vocab=32768`, `bfloat16`, `torch.compile(..., backend='tpu')`, `MuonAdamW` ZeRO-2 optimizer, `grad_accum_steps=1`), steady-state steps 10–11 captured across all 4 ranks.

## 1. Executive Summary (Measured vs. Inferred)

### Measured Headline Facts
1. **Pallas Splash Attention custom-calls fired in all 3 Splash traces**: Every Splash run executes **24 Pallas custom-calls per step** on each chip — 12× `splash_mha_fwd_residuals.*` (`splash_attention_kernel.py:1153`) and 12× fused `splash_mha_dkv_no_residuals.*` (`splash_attention_kernel.py:2210`, `use_fused_bwd_kernel=true`) — replacing the **36 `scaled_dot_product_cudnn_attention` / `*_backward` `tpu_custom_call` ops per step** executed by the 2 SDPA traces (`12 fwd + 24 split dQ/dKV bwd`).
2. **SDPA vs. Splash (`bs=4/chip`)**:
   - **Full causal (`L`)**: Pallas Splash (`block=1024`) cuts core attention kernel time by **1.32×** (`7.02 -> 5.31 ms/step`, `-1.71 ms/step`) and compiled `fwd + tt_jit_div + bwd` by **5.8%** (`33.30 -> 31.36 ms/step` mean across all 4 ranks). Forward is **1.50× slower** with Splash (`168.1 vs 111.9 us/layer`), but fused backward is **1.72× faster** (`274.5 vs 473.0 us/layer`).
   - **Sliding window (`SSSL`, `short_window=512`)**: SDPA **regresses** on `SSSL` vs `L` (`8.76 vs 7.02 ms/step` core attention, `fwd+div+bwd` `35.20 vs 33.30 ms/step`) because the 9 `S` layers pass an explicit dense `bf16[1,1,2048,2048]` mask (`flash_attention.py:296`), slowing SDPA forward by **+61%** (`112.2 -> 181.0 us`) and backward by **+25%** (`473 -> 596 us`). Pallas Splash (`block=512`) eliminates that regression, cutting core attention by **1.63×** (`8.76 -> 5.38 ms/step`) and `fwd+div+bwd` by **9.4%** (`35.20 -> 31.87 ms/step`).
   - **Why `SSSL Splash-512` does NOT beat `L Splash-1024`**: Although `SSSL` forward `S` layers drop to `140.3 us` (`s8[1,4,2]` grid), its 3 `L` layers slow to `198.0 us` (`block=512` vs `168.1 us` at `block=1024`), and in backward **all 12 layers run with an `s8[1,4,4]` grid and write a 4-slab partial `dQ` tensor (`bf16[B,4,6,2048,128]`) to HBM**, costing `3.53 ms/step` core + `1.25 ms/step` `dQ` reduction/prep vs `3.29 + 0.72 ms/step` on `L Splash-1024`.
3. **Batch Scaling (`bs=4/chip` -> `bs=16/chip` on `SSSL Splash-512`)**:
   - Increasing batch 4× (`32,768 -> 131,072 tok/step`) amortizes the fixed `14.07 ms/step` `MuonAdamW` collectives/optimizer and reduces host/device idle from `15.8%` to `3.9%` (`duty_cycle` `86.8% -> 96.0%` combined; `83.8% -> 95.8%` rank 0), lifting HW HBM BW utilization from **34.52% -> 57.44%**, HW MXU utilization from **13.74% -> 18.68%**, throughput from **601k -> 762k tok/s**, and BF16 MFU from **12.44% -> 15.76%** (against `918 TFLOP/s` peak).
   - However, `fwd + div + bwd` scales **4.74×** (`31.92 -> 151.34 ms/step`, worse than linear 4×) because activations and Splash inputs lose VMEM (`:S(1)`) residency at `bs=16`, spilling to HBM (`splash_mha_dkv` scales **4.80×**, `RMSNorm` **6.12×**, `RoPE/QK-norm` **7.18×**). Peak HBM reaches **29.78 / 31.24 GiB (95.33%, only 1.46 GiB free)**.
4. **Why BF16 MFU Is `~13%–16%`**:
   - Well-shaped BF16 matmuls on TPU v6e **do** reach **54%–88% MXU efficiency** (`lm_head` backward `dW`/`dX` hit `80.5%–88.0%` MXU at `bs=4` and `54.3%–76.4%` at `bs=16`).
   - Whole-program operational intensity is only **`92.7–138.1 FLOP/byte`** (rank 0) against the **`577.963 FLOP/byte`** HBM ridge point — making the training step **heavily HBM-bandwidth-bound** (`bound_by = HBM` on all 5 traces).
   - At `bs=16`, **only `18.89%` (`32.51 ms/step`) of step time is spent in Transformer QKV/O/MLP matmuls**, while **`24.99%` (`43.01 ms/step`)** goes to unchunked FP32 `lm_head` + logit softcap + cross-entropy (whose 4 FP32 elementwise/reduction kernels run at **89%–92% of peak HBM bandwidth** with `OI = 0.4–0.8 FLOP/byte`, `0.06%–0.12%` MXU, and occupy **14.0 GiB = 49% of peak HBM**!), **`24.94%` (`42.91 ms`)** to Attention (kernels + `dQ` reduce + RoPE/QK-norm), **`19.08%` (`32.84 ms`)** to RMSNorm/VE-scatter/layout copies/`tt_jit_div`, **`8.18%` (`14.08 ms`)** to `MuonAdamW`/collectives, and **`3.91%` (`6.73 ms`)** to host/device idle.

### Inferred Root Causes & Priority Recommendations
- **#1 Lever at `bs=16` (`24.99%` step time + `14.0 GiB` HBM)**: Replace unchunked FP32 `lm_head` + `softcap * tanh` + `F.cross_entropy` with **token-chunked linear + softcap + cross-entropy** (or a fused Pallas tiled linear-CE kernel). This attacks both the #1 time sink (`30.94 ms/step` of pure HBM-bound `f32[16,2048,32768]` streaming) and the #1 memory barrier (`14.0 GiB` freed, unlocking `bs=32/chip` or larger models).
- **#2 Lever at `bs=16` (`18.92%` step time, `kernel-block`)**: Tune Pallas Splash Attention backward (`block_q_dkv/block_kv_dkv=1024` on `L` layers; benchmark `use_fused_bwd_kernel=False` or `dq_reduction_steps` to avoid writing `192 MB/layer` `bf16[16,4,6,2048,128]` to HBM; investigate why SSSL backward emits an `s8[1,4,4]` grid across all 12 layers instead of exploiting window=512 sparsity).
- **#3 & #4 Levers at `bs=16` (`11.46%` RoPE/QK-norm + 50× RMSNorm, `7.66%` layout copies + `tt_jit_div`)**: Move `loss / grad_accum_steps` inside `torch.compile` (eliminates `2.34 ms/step` `tt_jit_div` `as_strided_inverse` copies), refactor `apply_rotary_emb` (`gpt.py:62–65`, `10.36 ms/step` with QK-norm) to eliminate slice+`torch.cat` layout copies, and benchmark `bs=8/chip` with `grad_accum_steps=2` to preserve VMEM (`:S(1)`) residency while still amortizing `MuonAdamW` collectives!
- **#1 Lever at `bs=4` (`24.2%–25.9%` collectives/optimizer + `13.3%–20.0%` host/idle)**: Use `grad_accum_steps >= 4` or `bs=8–16/chip`, coalesce the 7 separate `(32768, 768)` embedding/VE collectives (`14` modules/step), compile the optimizer step (eliminating `94×/step` eager 0-D TPU scalar `tt_jit_fill_` modules and `2.76 ms/step` of collective wrapper `copy`/`concatenate` ops), and stop calling `train_loss.item()` every step.

## 2. Trace Inventory, 4-Chip Coverage & Measurement Caveats

| Trace Label | Directory | Coverage | XLA Op Events (Rank 0 / 1 / 2 / 3) | Fwd+Div+Bwd / Step (R0–R3) | Duty Cycle (R0–R3) | XProf Read |
| --- | --- | --- | --- | --- | --- | --- |
| `bs4 L SDPA` | `d12_bs4_L_sdpa` | 4 / 4 chips | `8948` / `8948` / `8948` / `8884` | `33.27 / 33.34 / 33.32 / 33.25` ms | `86.6% / 86.3% / 85.1% / 88.0%` | 61.0s |
| `bs4 L Splash-1024` | `d12_bs4_L_splash_1024` | 4 / 4 chips | `10726` / `10728` / `10726` / `10664` | `31.35 / 31.45 / 31.34 / 31.29` ms | `79.6% / 87.1% / 86.2% / 85.1%` | 69.8s |
| `bs4 SSSL SDPA` | `d12_bs4_SSSL_sdpa` | 4 / 4 chips | `8844` / `8844` / `8844` / `8780` | `35.14 / 35.18 / 35.35 / 35.13` ms | `84.3% / 83.3% / 87.2% / 84.2%` | 72.0s |
| `bs4 SSSL Splash-512` | `d12_bs4_SSSL_splash_512` | 4 / 4 chips | `10733` / `10732` / `10734` / `10670` | `31.92 / 31.87 / 31.84 / 31.84` ms | `83.8% / 88.7% / 87.4% / 87.4%` | 75.2s |
| `bs16 SSSL Splash-512` | `d12_bs16_SSSL_splash_512` | 4 / 4 chips | `11066` / `11066` / `11066` / `11002` | `151.34 / 151.32 / 150.84 / 150.78` ms | `95.8% / 96.3% / 96.2% / 95.9%` | 76.2s |

- **Coverage verification (`inspect_capture` + `aggregate_xplane_events --filter='line == "XLA Ops"'`)**: All 4 ranks (`rank0`..`rank3`) carry complete `/device:TPU:0` XLA Ops timelines (counts above exclude hardware performance-counter events `VF_CHIP_*` / `*COUNTER*`) plus SparseCore 0/1 embedding offload events (`Sparse Core Ops`). Rank 3 executes exactly 10 fewer XLA modules (64 fewer XLA Ops) over 2 steps than ranks 0–2 because one `MuonAdamW` stacked parameter group does not divide evenly by 4 ranks (`num_owned` is smaller on rank 3). Forward + backward compute is tightly balanced across all 4 ranks (within `<= 0.6 ms` across all 5 runs).
- **Cross-rank collective skew caveat (`bs=4`)**: On `d12_bs4_L_splash_1024`, rank 0 entered Step 10's first `reduce_scatter` ~5 ms before rank 1 (`rank0 rs=10.86 ms, duty=79.6%` vs `rank1 rs=5.84 ms, duty=87.1%`). Therefore, **SDPA vs. Splash compute speedups must be evaluated on both `fwd + div + bwd` (deterministic across all 4 ranks) and clean latest-arriving-rank step time**, not rank 0 Step 10 raw wall span alone.
- **What XProf's cost model cannot see**:
  1. **Opaque custom calls (`flops_provenance: mixed`, `has_opaque_custom_calls: true`)**: XProf's roofline model derives shape-based contraction FLOPs for `derived_flops_fraction = 9.0%–21.8%` of rank-0 program FLOPs, while opaque custom calls (`tpu_custom_call` attention / `all-reduce-scatter` / `X64Split*`) carry `0` cost-model FLOPs. Roofline `compute_efficiency_percent` is therefore NOT an exact whole-program MFU; we report **both** XProf hardware counter utilization (`get_utilization_viewer`, which counts actual MXU & HBM cycles inside Pallas kernels!) and XLA roofline metrics side by side.
  2. **LLO debug info absent (`get_llo_analysis`: `status: UNAVAILABLE`, `reason: LLO_DATA_ABSENT`)**: All 5 traces were captured without `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"`. Pallas Splash kernels therefore read as single opaque timing blocks (no VLIW bundle utilization, register spills, or opcode mix). To enable static LLO analysis on a future capture, export `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` strictly before importing JAX/TorchTPU (do **not** add `--xla_xprof_enable_custom_call_tracing=true`, which inflates traces 6–12× and distorts kernel timings).
  3. **Missing TF step markers**: `get_kpi_metrics` reports `step_time_ms: "0.00"` and `mxu_utilization_percent: "0.0%"`, and `check_host_boundness` returns `INSUFFICIENT_DATA` because TorchTPU training steps do not emit TF `StepMarker` events. Exact step times are measured directly from the `Events` DB `TPU:0` `XLA Modules` timeline (2 complete steady-state steps: steps 10 and 11), and exact hardware MXU/HBM/ALU utilizations are measured from `get_utilization_viewer` / `get_kernel_utilization`.
  4. **SparseCore `IDLE` inside `get_top_hlo_ops`**: In `get_top_hlo_ops` and `get_hlo_op_profile`, `async-start/gather_offload_async_start.*/IDLE` (`47.2 ms` + `5–10 ms` × 6 at `bs=16`) represents **SparseCore idle time** (SparseCores run only `4.76 ms` of embedding gathers out of `330.7 ms` over 2 steps, concurrent `99.8%` with TensorCore per `analyze_async_overlap`). True **TensorCore** idle time is given by `get_overview.device_idle_time_percent` (`13.4%–15.2%` at `bs=4`, `3.7%` at `bs=16`).

## 3. Per-Trace MXU, HBM, Roofline, Memory & Throughput Summary (Measured)

| Trace | Avg Step Time (R0 2-step / 2) | Fwd+Div+Bwd (R0) | 4-Chip Tok/s | BF16 MFU (vs 918T / 946.7T) | HW MXU Util (R0 counter) | Roofline Comp Eff (R0 / 4-rank) | HW HBM BW Util (R0 counter) | Roofline HBM BW (R0) | OI (vs 578 ridge) | Duty Cycle (4-rank) | Peak HBM (R0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **bs4 L SDPA** | 54.42 ms (`56.10` S10) | 33.27 ms | 602,132 | **14.55%** (14.11%) | **18.54%** | 13.16% (11.79%) | **34.61%** | 40.20% (613 GiB/s) | 97.6 (`HBM`) | 86.5% | 9.56 / 31.24 GiB (30.6%) |
| **bs4 L Splash-1024** | 56.57 ms (`61.57` S10) | 31.35 ms | 579,266 | **13.99%** (13.57%) | **14.78%** | 12.67% (12.03%) | **31.76%** | 37.14% (567 GiB/s) | 92.7 (`HBM`) | 84.4% | 9.16 / 31.24 GiB (29.3%) |
| **bs4 SSSL SDPA** | 58.08 ms (`60.37` S10) | 35.14 ms | 564,176 | **11.67%** (11.32%) | **17.20%** | 11.70% (10.95%) | **31.97%** | 37.94% (579 GiB/s) | 93.1 (`HBM`) | 84.7% | 9.56 / 31.24 GiB (30.6%) |
| **bs4 SSSL Splash-512** | 54.48 ms (`58.06` S10) | 31.92 ms | 601,437 | **12.44%** (12.07%) | **13.74%** | 14.35% (12.54%) | **34.52%** | 39.18% (598 GiB/s) | 100.8 (`HBM`) | 86.8% | 9.16 / 31.24 GiB (29.3%) |
| **bs16 SSSL Splash-512** | 172.07 ms (`173.49` S10) | 151.34 ms | 761,715 | **15.76%** (15.28%) | **18.68%** | 17.42% (14.63%) | **57.44%** | 54.71% (835 GiB/s) | 138.1 (`HBM`) | 96.0% | 29.78 / 31.24 GiB (95.3%) |

**Hardware Counter Cross-Check (`get_utilization_viewer`, Rank 0; plus Rank 1 for Splash `bs=4`)**:
| Trace | HW MXU Busy (100% BF16) | HW HBM BW (Rd/Wr Split) | Vector ALUs | Scalar Unit | XLU Busy | VMEM Load / Store | ICI Read / Write |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bs4 L SDPA | 18.54% (`1-MXU`: 1.85%, `2-MXU`: 17.61%) | 34.61% (R 57.28% / W 42.72%) | 18.41% | 2.29% | 8.25% | 15.91% / 17.60% | 3.52% / 3.52% |
| bs4 L Splash-1024 | 14.78% (`1-MXU`: 2.02%, `2-MXU`: 13.77%) | 31.76% (R 56.36% / W 43.64%) | 17.84% | 2.40% | 6.63% | 14.31% / 15.87% | 3.42% / 3.42% |
| bs4 SSSL SDPA | 17.20% (`1-MXU`: 2.15%, `2-MXU`: 16.13%) | 31.97% (R 57.5% / W 42.5%) | 19.44% | 2.14% | 7.95% | 16.80% / 17.97% | 3.20% / 3.20% |
| bs4 SSSL Splash-512 | 13.74% (`1-MXU`: 2.13%, `2-MXU`: 12.67%) | 34.52% (R 56.19% / W 43.81%) | 18.03% | 3.18% | 6.50% | 12.88% / 14.59% | 3.64% / 3.64% |
| bs16 SSSL Splash-512 | 18.68% (`1-MXU`: 2.98%, `2-MXU`: 17.18%) | 57.44% (R 59.13% / W 40.87%) | 23.84% | 4.41% | 8.27% | 15.74% / 18.30% | 1.28% / 1.27% |

*Note on `bs=4` Splash rank-1 counter check*: `d12_bs4_L_splash_1024` rank 1 measures `MXU=14.61%, HBM=31.39%, VALU=17.63%`; `d12_bs4_SSSL_splash_512` rank 1 measures `MXU=13.54%, HBM=34.03%, VALU=17.77%` — confirming that Splash's lower HW MXU counter relative to SDPA (`13.7%–14.8%` vs `17.2%–18.5%`) is **real**, not a rank-0 skew artifact: SDPA performs extra redundant `Q@K^T` MXU FLOPs (two separate backward passes + unmasked `2048×2048` tiles on `SSSL`), whereas Splash's fused backward and forward block-skipping accomplish the exact same training step in fewer total hardware FLOPs and less device time.

## 4. Complete 100%-Accounted Step Time Breakdown (Rank 0, per Step)

Every microsecond of the rank 0 per-step wall span (`Events` DB `TPU:0` `XLA Modules` + `XLA Ops` joined with `get_hlo_stats` categories and Python source lines) is partitioned exhaustively below.

### 4.1 Headline 6-Bucket Step Breakdown
| Component | bs4 L SDPA | bs4 L Splash-1024 | bs4 SSSL SDPA | bs4 SSSL Splash-512 | bs16 SSSL Splash-512 |
| --- | --- | --- | --- | --- | --- |
| Attention (core kernel + Splash dQ reduce + RoPE/QK-norm + xpose) | 8.97 ms (16.5%) | 7.58 ms (13.4%) | 10.76 ms (18.5%) | 8.17 ms (15.0%) | 42.91 ms (24.9%) |
|   ↳ *of which Core Attention Custom-Calls (fwd + bwd)* | 7.02 ms (12.9%) | 5.31 ms (9.4%) | 8.76 ms (15.1%) | 5.38 ms (9.9%) | 26.09 ms (15.2%) |
| Transformer Matmuls (QKV / O / MLP fwd + bwd) | 7.49 ms (13.8%) | 7.16 ms (12.7%) | 7.52 ms (13.0%) | 7.12 ms (13.1%) | 32.51 ms (18.9%) |
| lm_head Matmul + FP32 Softcap & Cross-Entropy Loss | 9.16 ms (16.8%) | 9.14 ms (16.2%) | 9.16 ms (15.8%) | 9.13 ms (16.8%) | 43.01 ms (25.0%) |
|   ↳ *of which lm_head Matmuls (fwd + dW + dX)* | 2.62 ms (4.8%) | 2.62 ms (4.6%) | 2.62 ms (4.5%) | 2.62 ms (4.8%) | 12.07 ms (7.0%) |
|   ↳ *of which FP32 Softcap + Cross-Entropy Elementwise/Reduce* | 6.53 ms (12.0%) | 6.52 ms (11.5%) | 6.54 ms (11.3%) | 6.51 ms (12.0%) | 30.94 ms (18.0%) |
| Other Model Ops (RMSNorm + Emb/VE + Copies + tt_jit_div) | 7.46 ms (13.7%) | 7.30 ms (12.9%) | 7.52 ms (12.9%) | 7.39 ms (13.6%) | 32.84 ms (19.1%) |
| Collectives + MuonAdamW (ICI + wrapper copies + opt + eager) | 14.07 ms (25.9%) | 14.07 ms (24.9%) | 14.07 ms (24.2%) | 14.06 ms (25.8%) | 14.08 ms (8.2%) |
| Host / Device Idle & Module Launch Overhead | 7.26 ms (13.3%) | 11.32 ms (20.0%) | 9.05 ms (15.6%) | 8.61 ms (15.8%) | 6.73 ms (3.9%) |
| **Total Step Time (Rank 0 2-step span / 2)** | **54.42 ms (100%)** | **56.57 ms (100%)** | **58.08 ms (100%)** | **54.48 ms (100%)** | **172.07 ms (100%)** |

### 4.2 Fine-Grained 18-Subbucket Breakdown (`ms/step` & `% of step`)
| Sub-Component | bs4 L SDPA | bs4 L Splash-1024 | bs4 SSSL SDPA | bs4 SSSL Splash-512 | bs16 SSSL Splash-512 |
| --- | --- | --- | --- | --- | --- |
| Attention: Core custom-calls (`fwd + bwd`) | 7.02 (12.9%) | 5.31 (9.4%) | 8.76 (15.1%) | 5.38 (9.9%) | 26.09 (15.2%) |
| Attention: Splash `dQ` 4-slab/2-slab reduce & prep | 0.00 (0.0%) | 0.72 (1.3%) | 0.00 (0.0%) | 1.25 (2.3%) | 5.87 (3.4%) |
| Attention: Transposes & dense mask (`flash_attention.py`) | 0.48 (0.9%) | 0.10 (0.2%) | 0.52 (0.9%) | 0.10 (0.2%) | 0.59 (0.3%) |
| Attention: RoPE (`gpt.py:62–65`) & QK-norm (`gpt.py:101–104`) | 1.47 (2.7%) | 1.45 (2.6%) | 1.49 (2.6%) | 1.44 (2.6%) | 10.36 (6.0%) |
| Transformer Linear Matmuls (`gpt.py:51` QKV/O/MLP) | 7.49 (13.8%) | 7.16 (12.7%) | 7.52 (13.0%) | 7.12 (13.1%) | 32.51 (18.9%) |
| `lm_head` Matmuls (fwd `fusion.383/384`, bwd `dW`, `dX`) | 2.62 (4.8%) | 2.62 (4.6%) | 2.62 (4.5%) | 2.62 (4.8%) | 12.07 (7.0%) |
| FP32 Logit Softcap + Cross-Entropy (`gpt.py:553–559`) | 6.53 (12.0%) | 6.52 (11.5%) | 6.54 (11.3%) | 6.51 (12.0%) | 30.94 (18.0%) |
| `F.rms_norm` (`functional.py:3013`, 50 calls/step) | 1.49 (2.7%) | 1.52 (2.7%) | 1.52 (2.6%) | 1.53 (2.8%) | 9.36 (5.4%) |
| Embeddings / Value Embeddings (`wte`/`ve` gather & scatter) / Smear / Resid | 1.89 (3.5%) | 1.96 (3.5%) | 1.89 (3.2%) | 1.97 (3.6%) | 6.99 (4.1%) |
| Model Data Formatting / Layout Copies (`copy`, `copy-done`, `slice`) | 2.13 (3.9%) | 2.42 (4.3%) | 2.14 (3.7%) | 2.41 (4.4%) | 10.85 (6.3%) |
| Model Other Elementwise (`relu^2`, casts) | 0.53 (1.0%) | 0.80 (1.4%) | 0.52 (0.9%) | 0.87 (1.6%) | 3.31 (1.9%) |
| `tt_jit_div` Inter-Split `as_strided_inverse` View Copies (`base_train.py:537`) | 1.44 (2.6%) | 0.60 (1.1%) | 1.45 (2.5%) | 0.61 (1.1%) | 2.34 (1.4%) |
| Collectives: ICI (`all-gather`, `reduce-scatter`, `all-reduce-scatter`) | 8.31 (15.3%) | 8.31 (14.7%) | 8.31 (14.3%) | 8.31 (15.3%) | 8.31 (4.8%) |
| Collectives: Wrapper HBM Copies & Concats (`copy.1`, `copy.3`, `concatenate`) | 2.76 (5.1%) | 2.76 (4.9%) | 2.75 (4.7%) | 2.76 (5.1%) | 2.76 (1.6%) |
| Optimizer: `muon_step_fused` Polar Express (`optim_L133`) | 1.12 (2.1%) | 1.12 (2.0%) | 1.12 (1.9%) | 1.12 (2.1%) | 1.12 (0.6%) |
| Optimizer: `adamw_step_fused` (`optim_L46`) | 0.56 (1.0%) | 0.56 (1.0%) | 0.57 (1.0%) | 0.56 (1.0%) | 0.56 (0.3%) |
| Optimizer: Eager Prep (`foreach_copy_`, `stack`, `94× tt_jit_fill_`, `as_strided`) | 1.33 (2.4%) | 1.32 (2.3%) | 1.32 (2.3%) | 1.32 (2.4%) | 1.33 (0.8%) |
| Host / Device Idle & Intra/Inter-Module Launch Gaps | 7.26 (13.3%) | 11.32 (20.0%) | 9.05 (15.6%) | 8.61 (15.8%) | 6.73 (3.9%) |

### 4.3 Cross-Rank Module Timing & Collective Skew Table (All 4 Ranks, `ms/step`)
| Trace | Rank | Fwd | Div | Bwd | Fwd+Div+Bwd | ReduceScatter | AllGather | Opt Fused | Eager Misc | Sum Modules | Duty |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bs4 L SDPA | rank0 | 11.44 | 1.44 | 20.39 | **33.27** | 7.42 | 6.36 | 1.75 | 1.42 | 50.26 | 86.6% |
|  | rank1 | 11.45 | 1.45 | 20.45 | **33.34** | 7.34 | 6.18 | 1.76 | 1.42 | 50.08 | 86.3% |
|  | rank2 | 11.44 | 1.45 | 20.43 | **33.32** | 8.16 | 6.09 | 1.75 | 1.41 | 50.77 | 85.1% |
|  | rank3 | 11.41 | 1.45 | 20.39 | **33.25** | 5.83 | 5.28 | 1.74 | 1.41 | 47.55 | 88.0% |
| bs4 L Splash-1024 | rank0 | 12.51 | 0.61 | 18.23 | **31.35** | 10.86 | 6.49 | 1.75 | 1.42 | 51.90 | 79.6% |
|  | rank1 | 12.49 | 0.61 | 18.35 | **31.45** | 5.84 | 5.28 | 1.75 | 1.41 | 45.77 | 87.1% |
|  | rank2 | 12.50 | 0.61 | 18.23 | **31.34** | 6.86 | 6.78 | 1.75 | 1.41 | 48.18 | 86.2% |
|  | rank3 | 12.51 | 0.61 | 18.16 | **31.29** | 7.36 | 6.88 | 1.74 | 1.41 | 48.71 | 85.1% |
| bs4 SSSL SDPA | rank0 | 12.15 | 1.45 | 21.54 | **35.14** | 8.16 | 7.09 | 1.76 | 1.42 | 53.61 | 84.3% |
|  | rank1 | 12.17 | 1.45 | 21.55 | **35.18** | 8.93 | 6.91 | 1.76 | 1.42 | 54.22 | 83.3% |
|  | rank2 | 12.18 | 1.44 | 21.73 | **35.35** | 5.83 | 5.28 | 1.75 | 1.41 | 49.66 | 87.2% |
|  | rank3 | 12.16 | 1.45 | 21.52 | **35.13** | 8.21 | 7.38 | 1.74 | 1.41 | 53.91 | 84.2% |
| bs4 SSSL Splash-512 | rank0 | 12.38 | 0.61 | 18.93 | **31.92** | 9.15 | 5.95 | 1.75 | 1.41 | 50.22 | 83.8% |
|  | rank1 | 12.35 | 0.61 | 18.91 | **31.87** | 5.83 | 5.28 | 1.75 | 1.41 | 46.18 | 88.7% |
|  | rank2 | 12.35 | 0.61 | 18.88 | **31.84** | 7.02 | 5.75 | 1.76 | 1.41 | 47.81 | 87.4% |
|  | rank3 | 12.35 | 0.61 | 18.88 | **31.84** | 6.97 | 6.13 | 1.74 | 1.41 | 48.12 | 87.4% |
| bs16 SSSL Splash-512 | rank0 | 55.37 | 2.34 | 93.63 | **151.34** | 6.95 | 6.02 | 1.75 | 1.42 | 167.52 | 95.8% |
|  | rank1 | 55.41 | 2.34 | 93.57 | **151.32** | 6.12 | 5.28 | 1.75 | 1.42 | 165.93 | 96.3% |
|  | rank2 | 55.30 | 2.34 | 93.20 | **150.84** | 5.88 | 5.94 | 1.75 | 1.42 | 165.88 | 96.2% |
|  | rank3 | 55.41 | 2.34 | 93.03 | **150.78** | 6.78 | 6.19 | 1.74 | 1.41 | 166.95 | 95.9% |

## 5. Comparison 1: SDPA vs. Pallas Splash Attention (`L` and `SSSL`)

### 5.1 Verification That Pallas Splash Custom-Calls Fired
Direct inspection of the HLO `Events` DB (`TPU:0`, `XLA Ops`) and `get_hlo_stats` confirms **100% Pallas Splash execution** in all three Splash traces, with zero fallback to SDPA:

| Trace | Splash Fired? | Forward Attention Custom-Calls | Backward Attention Custom-Calls | Splash dQ Reduce/Prep | Core Attn (Total w/ Ovh) | Verified Metadata / Mask |
| --- | --- | --- | --- | --- | --- | --- |
| bs4 L SDPA | NO (SDPA) | 12× `scaled_dot_product_cudnn_attention.*` (`111.9 us` avg = `1.34 ms/step`) | 24× `scaled_dot_product_cudnn_attention_backward.*` (12× dKV `274.2 us` + 12× dQ `198.9 us` = `5.68 ms/step`) | `0.00 ms` | **7.02 ms** (`7.50 ms` w/ xpose) | Pure causal, no dense mask; `flash_attention.py:274` |
| bs4 L Splash-1024 | **YES (Pallas Splash)** | 12× `splash_mha_fwd_residuals.*` (`168.1 us` avg = `2.02 ms/step`; grid `s8[1,2,2]`) | 12× `splash_mha_dkv_no_residuals.*` (`274.5 us` avg = `3.29 ms/step`; grid `s8[1,2,2]`, fused dQ+dKV) | `0.72 ms` (`2`-slab dQ reduce + prep) | **5.31 ms** (`6.03 ms` w/ ovh) | `block_q/kv=1024`, `block_kv_compute=512`, `use_fused_bwd_kernel=true` |
| bs4 SSSL SDPA | NO (SDPA) | 3× L (`112.2 us`) + 9× S w/ `bf16[1,1,2048,2048]` mask (`181.0 us`) = `1.97 ms/step` | 3× L (`273+200 us`) + 9× S w/ dense mask (`347.7+249.1 us`) = `6.79 ms/step` | `0.00 ms` | **8.76 ms** (`9.27 ms` w/ xpose) | 9 S layers pass dense 8 MB mask (`flash_attention.py:296`) |
| bs4 SSSL Splash-512 | **YES (Pallas Splash)** | 9× S (`140.3 us`, grid `s8[1,4,2]`) + 3× L (`198.0 us`, grid `s8[1,4,4]`) = `1.86 ms/step` | 9× S (`281.1 us`, grid `s8[1,4,4]`) + 3× L (`331.8 us`, grid `s8[1,4,4]`) = `3.53 ms/step` | `1.25 ms` (`4`-slab dQ reduce + prep) | **5.38 ms** (`6.63 ms` w/ ovh) | `block_q/kv/dkv=512`, `use_fused_bwd_kernel=true` |
| bs16 SSSL Splash-512 | **YES (Pallas Splash)** | 9× S (`685.9 us`, grid `s8[1,4,2]`) + 3× L (`1006.9 us`, grid `s8[1,4,4]`) = `9.19 ms/step` | 6× even (`1384.3 us`, dV in VMEM) + 6× odd (`1432.1 us`, dV in HBM, all grid `s8[1,4,4]`) = `16.90 ms/step` | `5.87 ms` (`2.00 ms` `convert_reduce_fusion` + prep) | **26.09 ms** (`31.96 ms` w/ ovh) | `block_q/kv/dkv=512`; Q/K/V/dO/dK spill from VMEM to HBM |

### 5.2 Key Analytical Findings on SDPA vs. Splash
1. **Full Causal (`L`): Splash-1024 wins via fused backward (`-1.93 ms/step` on `fwd+div+bwd`, `-5.8%`)**:
   - In **forward**, `L Splash-1024` (`168.1 us/layer`) is **1.50× slower** than TorchTPU's built-in causal SDPA (`111.9 us/layer`), adding `+0.67 ms/step` in forward kernels (and `+1.07 ms/step` total forward module time including Splash mask/metadata setup).
   - In **backward**, `L Splash-1024` runs `use_fused_bwd_kernel=true` (`splash_mha_dkv_no_residuals`), computing `dQ`, `dK`, `dV` in a **single `274.5 us` pass** vs. SDPA's **two separate kernels** (`274.2 us` `dKV` + `198.9 us` `dQ` = `473.1 us/layer`), saving **`2.38 ms/step`** in backward kernels (and `-2.16 ms/step` net on `gpt_L492_split1_bwd` even after the `0.72 ms/step` `dQ` 2-slab reduction).
   - Splash also shrinks `tt_jit_div` inter-split view copies from `1.44 -> 0.61 ms/step` (`-0.83 ms/step`) and cuts peak HBM slightly (`9.56 -> 9.16 GiB`).
2. **Sliding Window (`SSSL`, `short_window=512`): SDPA regresses sharply, while Splash recovers `-3.33 ms/step` (`-9.4%` on `fwd+div+bwd`)**:
   - In `nanochat/flash_attention.py:287–296`, `_sdpa_attention` builds an explicit boolean `(2048, 2048)` mask for the 9 `S` layers, which lowers to a dense `bf16[1,1,2048,2048]` operand (`8 MiB`) passed into `scaled_dot_product_cudnn_attention`. That disables the fast causal kernel path, inflating every `S` layer from `112.2 -> 181.0 us` (**+61%**) in forward and `473 -> 596.8 us` (**+26%**) in backward — making `SSSL SDPA` (`35.20 ms` `fwd+div+bwd`) **1.90 ms/step slower** than full-context `L SDPA` (`33.30 ms`) despite having 56% fewer theoretical attention FLOPs!
   - `SSSL Splash-512` eliminates that dense mask penalty (`8.76 -> 5.38 ms/step` core kernels, **1.63× faster**), cutting `fwd+div+bwd` from `35.20 -> 31.87 ms/step`.
3. **Critical Discovery — Why `SSSL Splash-512` is slightly slower than `L Splash-1024` (`31.87 vs 31.36 ms/step` `fwd+div+bwd`)**:
   - **Measured**: Shrinking Splash block size from `1024` (`L_splash_1024`) to `512` (`SSSL_splash_512`) doubles the KV block count from `2` to `4` (`s8[1,2,2]` -> `s8[1,4,4]`). That penalizes the 3 `L` layers (`168.1 -> 198.0 us` fwd, `274.5 -> 331.8 us` bwd), doubles the partial `dQ` HBM output tensor from `bf16[B,2,6,2048,128]` to `bf16[B,4,6,2048,128]` (`convert_reduce_fusion` + prep grows from `0.72 -> 1.25 ms/step`), and in backward even the 9 `S` layers run at `281.1 us` (SLOWER than `L Splash-1024`'s `274.5 us`!) with an `s8[1,4,4]` grid.
   - **Inferred**: At `T=2048` and `block_dkv=512`, the 4-slab HBM `dQ` write/reduction overhead and smaller `512×512` VMEM tiles more than cancel the theoretical FLOP savings of a `512`-token sliding window in backward. For `L` layers inside an `SSSL` model, using `block=1024` (per-layer block config) and benchmarking `use_fused_bwd_kernel=False` (separate `dq` + `dkv` kernels, avoiding the `4×` `dQ` HBM slab!) is strongly indicated.

## 6. Comparison 2: Batch Size Scaling (`bs=4/chip` vs. `bs=16/chip` on `SSSL Splash-512`)

| Metric / Component | bs=4/chip (32k tok/step) | bs=16/chip (131k tok/step) | 4× Batch Scaling Factor & Mechanism |
| --- | --- | --- | --- |
| Step Time (Rank 0 2-step span / 2) | 54.48 ms | 172.07 ms | **3.16×** (ideal 4.0× -> **+26.7% tok/s**) |
| Compiled `fwd + div + bwd` (4-rank mean) | 31.87 ms | 151.07 ms | **4.74×** (super-linear! +18.5% overhead vs 4×) |
|   ↳ `gpt_L492_split0_fwd` | 12.38 ms | 55.37 ms | **4.47×** |
|   ↳ `gpt_L492_split1_bwd` | 18.93 ms | 93.63 ms | **4.95×** |
|   ↳ `splash_mha_fwd_residuals` (12 layers) | 1.86 ms | 9.19 ms | **4.95×** |
|   ↳ `splash_mha_dkv_no_residuals` (12 layers) | 3.52 ms | 16.90 ms | **4.79×** (VMEM->HBM spills!) |
|   ↳ Splash `dQ` reduce + prep | 1.25 ms | 5.87 ms | **4.69×** (`192 MB/layer` HBM `dQ` slab) |
|   ↳ Transformer Matmuls (QKV/O/MLP) | 7.12 ms | 32.51 ms | **4.57×** |
|   ↳ `lm_head` Matmuls + FP32 Softcap/CE Loss | 9.13 ms | 43.01 ms | **4.71×** (`4.0 GiB` FP32 logits) |
|   ↳ `F.rms_norm` (50 calls/step) | 1.53 ms | 9.36 ms | **6.12×** (loses VMEM residency) |
|   ↳ RoPE + QK-norm (`gpt.py:62–104`) | 1.44 ms | 10.36 ms | **7.18×** (loses VMEM residency) |
| Fixed `MuonAdamW` + Collectives | 14.06 ms (25.8%) | 14.08 ms (8.2%) | **1.00×** (completely fixed -> 3.2× share drop!) |
| Host / Device Idle & Launch Gaps | 8.61 ms (15.8%) | 6.73 ms (3.9%) | **0.78×** (duty cycle `86.8% -> 96.0%`) |
| Peak HBM Usage (Rank 0) | 9.16 / 31.24 GiB (29.3%) | 29.78 / 31.24 GiB (95.3%) | **3.25×** (`1.46 GiB` free — near OOM!) |
| HW MXU / HW HBM BW / BF16 MFU | 13.74% / 34.52% / 12.44% | 18.68% / 57.44% / 15.76% | **+4.94 pp MXU / +22.92 pp HBM / +3.32 pp MFU** |

### 6.1 Two Opposing Forces in `bs=4 -> bs=16` Scaling
1. **Fixed-cost amortization (positive)**: `MuonAdamW` collectives + optimizer compute (`14.07 ms/step`) depend solely on parameter size, not batch size. Combined with host/idle (`8.61 -> 6.73 ms/step`), fixed overhead falls from **41.6% -> 12.1%** of step time, lifting throughput by **+26.7%** (`601k -> 762k tok/s`).
2. **VMEM (`:S(1)`) residency loss & HBM cliff (negative)**: Comparing the exact HLO operand layouts proves why `fwd+bwd` scales **4.74×** instead of **<= 4.0×**:
   - At `bs=4`, activation tensors (`bf16[4,6,2048,128]` = `12 MiB`, `bf16[4,2048,768]` = `12 MiB`) fit in TPU v6e's VMEM (`S(1)`), so Splash `Q/K/V/dO/dK/dV`, `RMSNorm`, and `RoPE` avoid HBM round-trips.
   - At `bs=16`, those same tensors quadruple to **`48 MiB` each** (and `bf16[16,2048,3072]` = `192 MiB`, `bf16[16,4,6,2048,128]` = `192 MiB`), losing `:S(1)` placement and spilling to HBM. That causes **super-linear slowdowns**: `RoPE/QK-norm` **7.18×**, `RMSNorm` **6.12×**, `splash_mha_dkv` **4.80×**, `lm_head+loss` **4.71×**, and `transformer_matmuls` **4.57×**.
   - **Inferred sweet-spot hypothesis**: Because `bs=4 -> bs=16` loses ~18.5% per-token fwd+bwd efficiency to VMEM spills while gaining ~35% from amortizing fixed optimizer/collective time, **`bs=8/chip` with `grad_accum_steps=2` (or `4`)** — especially paired with chunked cross-entropy — is a high-value configuration to benchmark: it keeps per-microbatch activations 2× smaller (better VMEM residency) while still amortizing `MuonAdamW` collectives across 131k–262k tokens/step!
3. **Peak HBM Breakdown at `bs=16` (`get_peak_allocations_rank0`, `29.78 / 31.24 GiB` = `95.33%`)**:
   - **`gpt_L492_split1_bwd` (`29,312 MiB` = `28.63 GiB`)**: `param.*` (2 × `4,096 MiB` = **`8.0 GiB`** saved FP32 logits/log-softmax) + `fusion.7` (**`4.0 GiB`** FP32 logit grad) + `multiply_convert_fusion` (**`2.0 GiB`** BF16 softcap grad) = **`14.0 GiB` (49% of peak HBM!)** strictly from unchunked vocab-sized logit tensors, plus `137 × 48 MiB` (`6.4 GiB`) + `24 × 192 MiB` (`4.5 GiB`) saved transformer activations.
   - **`gpt_L492_split0_fwd` (`26,667 MiB` = `26.04 GiB`)**: 3 simultaneous `4,096 MiB` FP32 logit tensors (`fusion`, `fusion.384{1}`, `exponential_reduce_fusion{1}` = **`12.0 GiB`**).

## 7. Why BF16 MFU Is `~13%–16%`: Ranked Bottlenecks & Optimization Levers

### Roofline Proof: Silicon Is Fast, The Workload Is Starved by HBM Traffic
- **TPU v6e HBM Ridge Point**: `946,700 GFLOP/s / 1,637.99 GB/s = 577.963 FLOP/byte`.
- **Actual Program OI**: `92.7–100.8 FLOP/byte` (`bs=4`) and `138.1 FLOP/byte` (`bs=16`, rank 0) — **4.2× to 6.2× below the ridge point!**
- **Proof that the MXU itself is healthy**: On `d12_bs4_SSSL_splash_512`, `lm_head` backward matmuls (`convolution_convert_fusion`, `fusion.11`) have `OI = 634–673 FLOP/byte` (`> 578`) and achieve **`80.5%–88.0%` of peak MXU compute** (`54.3%–76.4%` at `bs=16`).
- **Why aggregate MFU collapses to `11.7%–15.8%`**: At `bs=16`, `lm_head` + FP32 softcap/CE alone eats `25.0%` of the step (`OI = 0.4–0.8` on the 4 FP32 fusions!), non-matmul elementwise/copies eat another `22.3%`, Splash kernels + `dQ` reduce eat `18.6%` (`30.4%` of compute roofline), and `MuonAdamW`/idle eat `12.1%` — leaving only **`18.9%`** of step time for Transformer QKV/O/MLP matmuls (which themselves have modest hidden width `n_embd = 768` on TPU v6e's `256×256` MXU).

### 7.1 Ranked Levers — Production Batch Regime (`d12 bs16 SSSL Splash-512`, `172.07 ms/step`)
| Rank | Kind | Step Share (Measured) | % Roofline | Measured Cost / Bottleneck | Inferred Next Step |
| --- | --- | --- | --- | --- | --- |
| #1 | `other` | **24.99%** | 90.0% | HBM-bound unchunked FP32 lm_head + softcap (15*tanh) + cross-entropy (30.94 ms elementwise/CE at 89-92% HBM BW, OI=0.4-0.8 + 12.07 ms lm_head matmuls = 43.01 ms/step) AND consumes 14.0 GiB (49% of peak HBM). | Replace materialized f32[16,2048,32768] logits with token-chunked linear+softcap+cross-entropy (e.g., 2048-token chunks or fused Pallas linear-CE) to cut ~12-14 GiB HBM and eliminate multi-GB FP32 logit streaming. |
| #2 | `kernel-block` | **18.92%** | 30.4% | Pallas Splash Attention SSSL block=512 at bs=16: fwd 9.19 ms + fused dkv bwd 16.90 ms + dQ 4-slab HBM reduce/prep 5.87 ms (scales 4.8x from bs=4 due to VMEM spills and 192 MB/layer bf16[16,4,6,2048,128] dQ scratch with s8[1,4,4] backward grid on all 12 layers). | Tune Splash backward block sizes (block_q_dkv/block_kv_dkv=1024 on L layers; test use_fused_bwd_kernel=False or dq_reduction_steps to eliminate 192 MB/layer dQ HBM writes) and fix SSSL backward mask sparsity so the 9 S layers skip out-of-window blocks. |
| #3 | `other` | **11.46%** | N/A | HBM-bound RoPE + QK-norm (10.36 ms, 7.18x scaling from bs=4) and 50x F.rms_norm (9.36 ms, 6.12x scaling from bs=4) after losing VMEM residency at bs=16. | Refactor apply_rotary_emb (gpt.py:62-65) to avoid slice+cat copies, fuse QK-norm+RoPE where possible, and benchmark bs=8/chip with grad_accum_steps=2 to retain VMEM residency. |
| #4 | `other` | **7.66%** | N/A | Model layout/data-formatting copies (10.85 ms) and tt_jit_div inter-split as_strided_inverse view copies (2.34 ms from loss / grad_accum_steps outside torch.compile). | Move loss/grad_accum_steps scaling inside torch.compile (eliminates 2.34 ms/step tt_jit_div copies) and audit transpose/view layouts around attention and smear slices. |
| #5 | `exposed-collective` | **7.21%** | 15.0% | Unoverlapped MuonAdamW collectives (8.31 ms ICI + 2.76 ms wrapper copies + 1.33 ms eager stack/94x fill_). | Use grad_accum_steps > 1 (with chunked CE or bs=8-16) and coalesce embedding/VE collectives + compile optimizer step to eliminate 115 eager dispatches/step. |
| #6 | `other` | **4.06%** | N/A | Embeddings & 6x Value Embeddings (wte/value_embeds scatter_custom_fusion backward + gather/smear/resid = 6.99 ms/step). | Consider SparseCore offload or fused/shared index lookup across the 7 (32768, 768) embedding tables if architecturally acceptable. |
| #7 | `host-critical-path` | **3.91%** | N/A | Residual device idle & module launch overhead across 173 XLA modules/step (6.73 ms/step; combined duty cycle 96.0%). | Eliminate 94 eager 0-D TPU scalar .fill_() dispatches per step in MuonAdamW and avoid per-step train_loss.item() host sync. |
| #8 | `memory-capacity` | **0.00%** | N/A | Peak HBM reaches 29.78 / 31.24 GiB (95.33%, only 1.46 GiB free), driven by 14.0 GiB of FP32 logits/loss buffers and 11.2 GiB of saved bf16 activations, forcing VMEM-to-HBM spills and blocking bs=32. | Chunked cross-entropy frees ~12-14 GiB immediately; pair with selective activation checkpointing (remat) if targeting bs=32 or larger models (d20/d24). |

### 7.2 Ranked Levers — Low-Batch Regime (`d12 bs4 SSSL Splash-512`, `54.48 ms/step`)
| Rank | Kind | Step Share (Measured) | % Roofline | Measured Cost / Bottleneck | Inferred Next Step |
| --- | --- | --- | --- | --- | --- |
| #1 | `exposed-collective` | **22.73%** | 15.0% | Unoverlapped MuonAdamW ZeRO-2 collectives (reduce-scatter/all-gather ICI 8.31 ms + wrapper copies 2.76 ms + eager stack/94x fill_ prep 1.32 ms = 12.39 ms/step fixed cost at bs=4). | Scale micro-batch size (bs=4 -> bs=16 or grad_accum > 1) to amortize fixed parameter-sized collectives, pack/coalesce the 7 separate embedding/VE reduce-scatters & all-gathers, and compile the optimizer step or avoid 94 eager 0-D TPU scalar .fill_() dispatches/step. |
| #2 | `other` | **16.77%** | 90.0% | HBM-bound unchunked FP32 lm_head + softcap (15*tanh) + cross-entropy (6.51 ms elementwise/CE at 89-92% HBM BW, OI=0.4-0.8 + 2.62 ms lm_head matmuls). | Implement token-chunked linear + softcap + cross-entropy (e.g., 1024-2048 token chunks or fused Pallas linear-CE) to avoid materializing multi-GB f32[B,T,32768] logits in HBM. |
| #3 | `host-critical-path` | **15.80%** | N/A | Device idle, cross-rank launch/collective skew, and eager module launch overhead across 173 XLA modules/step (8.61 ms/step on rank0; combined 4-rank duty cycle 86.8%). | Increase bs/chip (or grad_accum_steps) and eliminate the 115 tiny eager XLA dispatches/step in MuonAdamW (94x tt_jit_fill_ + stack/copy) plus remove the step-end train_loss.item() host sync from every step. |
| #4 | `other` | **14.61%** | N/A | HBM-bound transformer non-matmul overhead: RMSNorm (1.53 ms), RoPE/QK-norm (1.44 ms), model layout copies (2.41 ms), VE/wte scatter (1.97 ms), and tt_jit_div view copies (0.61 ms). | Move loss/grad_accum_steps scaling inside torch.compile to eliminate tt_jit_div as_strided_inverse copies; simplify RoPE to avoid slice+cat copies; fuse/reduce redundant RMSNorms if architecture allows. |
| #5 | `kernel-block` | **12.35%** | 31.8% | Pallas Splash Attention (block=512 SSSL): fwd 1.86 ms + fused dkv bwd 3.52 ms + dQ block-reduce/prep 1.25 ms. | Use larger Splash block sizes (1024 on L layers; test block_q/kv=1024 vs 512 and non-fused vs fused bwd with dq_reduction_steps to avoid 4-slab dQ HBM writes) and verify sliding-window backward mask sparsity. |

## 8. Top-30 Hot Ops & Attention Custom-Calls (Provenance, Fusion & Call Shapes)

Complete machine-readable `hot_ops` arrays (top 30 ops + every attention custom-call with exact `call_shapes`, `fusion`, `fused_with`, `source`, and `source_file`) for all 5 traces are saved in `profiling_result.json`. Representative top-30 tables for the primary `bs=16` Splash trace and `bs=4` SDPA baseline are shown below, followed by exact verified `call_shapes` for every custom-call variant.

### 8.1 `d12 bs16 SSSL Splash-512` — Top 30 XLA Ops (Rank 0, 2-Step Capture)
| # | Trace Name | HLO Category / Op | Per-Call (us) | Source (from HLO metadata) | Fusion | Fused With |
| --- | --- | --- | --- | --- | --- | --- |
| #1 | `multiply_convert_fusion` | `loop fusion` | 9707.4 us | `nanochat/gpt.py:553:0` | `fused_computation.17` | `broadcast, multiply, subtract, convert` |
| #2 | `fusion` | `loop fusion` | 8061.8 us | `nanochat/gpt.py:559:0` | `fused_computation.9` | `broadcast, subtract` |
| #3 | `fusion.384` | `convolution fusion` | 6583.3 us | `nanochat/gpt.py:51:0` | `fused_computation.700` | `fusion, convolution, convert, broadcast, multiply, sign...` |
| #4 | `fusion.7` | `loop fusion` | 6023.2 us | `nanochat/gpt.py:554:0` | `fused_computation.16` | `broadcast, iota, compare, and, select, exponential...` |
| #5 | `exponential_reduce_fusion` | `loop fusion` | 5892.2 us | `nanochat/gpt.py:559:0` | `fused_computation.10` | `broadcast, multiply, subtract, exponential, reduce` |
| #6 | `convolution_convert_fusion` | `convolution fusion` | 3206.0 us | `nanochat/gpt.py:51:0` | `fused_computation.553` | `fusion, convolution, convert` |
| #7 | `fusion` | `all-reduce-scatter fusion` | 330.2 us | `empty in trace` | `all-reduce-scatter` | `pad, all-reduce, partition-id, multiply, dynamic-slice` |
| #8 | `fusion.9` | `convolution fusion` | 2279.7 us | `nanochat/gpt.py:51:0` | `fused_computation.96` | `fusion, convolution, convert, broadcast, multiply, reduce` |
| #9 | `splash_mha_dkv_no_residuals.23` | `custom-call` | 1437.4 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210:27` | `null` | `[]` |
| #10 | `splash_mha_dkv_no_residuals.19` | `custom-call` | 1435.0 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210:27` | `null` | `[]` |
| #11 | `splash_mha_dkv_no_residuals.21` | `custom-call` | 1433.9 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210:27` | `null` | `[]` |
| #12 | `distributed_all_gather_into_tensor.2` | `all-gather` | 204.7 us | `empty in trace` | `null` | `[]` |
| #13 | `splash_mha_dkv_no_residuals.13` | `custom-call` | 1430.6 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210:27` | `null` | `[]` |
| #14 | `splash_mha_dkv_no_residuals.15` | `custom-call` | 1428.2 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210:27` | `null` | `[]` |
| #15 | `splash_mha_dkv_no_residuals.17` | `custom-call` | 1427.4 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210:27` | `null` | `[]` |
| #16 | `splash_mha_dkv_no_residuals.20` | `custom-call` | 1388.3 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210:27` | `null` | `[]` |
| #17 | `splash_mha_dkv_no_residuals.16` | `custom-call` | 1386.5 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210:27` | `null` | `[]` |
| #18 | `splash_mha_dkv_no_residuals.12` | `custom-call` | 1385.6 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210:27` | `null` | `[]` |
| #19 | `splash_mha_dkv_no_residuals.18` | `custom-call` | 1383.6 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210:27` | `null` | `[]` |
| #20 | `splash_mha_dkv_no_residuals.22` | `custom-call` | 1383.5 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210:27` | `null` | `[]` |
| #21 | `splash_mha_dkv_no_residuals.14` | `custom-call` | 1378.5 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:2210:27` | `null` | `[]` |
| #22 | `select_reduce_fusion` | `loop fusion` | 1247.0 us | `nanochat/gpt.py:559:0` | `fused_computation.15` | `broadcast, iota, compare, and, select, reduce` |
| #23 | `splash_mha_fwd_residuals.23` | `custom-call` | 1007.3 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:1153:14` | `null` | `[]` |
| #24 | `splash_mha_fwd_residuals.15` | `custom-call` | 1007.0 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:1153:14` | `null` | `[]` |
| #25 | `splash_mha_fwd_residuals.19` | `custom-call` | 1006.4 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:1153:14` | `null` | `[]` |
| #26 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | 702.8 us | `empty in trace` | `null` | `[]` |
| #27 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | 702.8 us | `empty in trace` | `null` | `[]` |
| #28 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | 702.7 us | `empty in trace` | `null` | `[]` |
| #29 | `splash_mha_fwd_residuals.20` | `custom-call` | 688.2 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:1153:14` | `null` | `[]` |
| #30 | `splash_mha_fwd_residuals.14` | `custom-call` | 687.0 us | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py:1153:14` | `null` | `[]` |

### 8.2 `d12 bs4 L SDPA` — Top 30 XLA Ops (Rank 0, 2-Step Capture)
| # | Trace Name | HLO Category / Op | Per-Call (us) | Source (from HLO metadata) | Fusion | Fused With |
| --- | --- | --- | --- | --- | --- | --- |
| #1 | `fusion` | `all-reduce-scatter fusion` | 329.9 us | `empty in trace` | `all-reduce-scatter` | `pad, all-reduce, partition-id, multiply, dynamic-slice` |
| #2 | `multiply_convert_fusion` | `loop fusion` | 1789.8 us | `nanochat/gpt.py:553:0` | `fused_computation.17` | `broadcast, multiply, subtract, convert` |
| #3 | `fusion.383` | `convolution fusion` | 1585.0 us | `nanochat/gpt.py:51:0` | `fused_computation.687` | `fusion, convolution, convert, broadcast, multiply, sign...` |
| #4 | `fusion.7` | `loop fusion` | 1475.4 us | `nanochat/gpt.py:554:0` | `fused_computation.16` | `broadcast, iota, compare, and, select, exponential...` |
| #5 | `exponential_reduce_fusion` | `loop fusion` | 1475.0 us | `nanochat/gpt.py:559:0` | `fused_computation.10` | `broadcast, multiply, subtract, exponential, reduce` |
| #6 | `fusion` | `loop fusion` | 1472.6 us | `nanochat/gpt.py:559:0` | `fused_computation.9` | `broadcast, subtract` |
| #7 | `distributed_all_gather_into_tensor.2` | `all-gather` | 204.7 us | `empty in trace` | `null` | `[]` |
| #8 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | 703.6 us | `empty in trace` | `null` | `[]` |
| #9 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | 703.2 us | `empty in trace` | `null` | `[]` |
| #10 | `distributed_reduce_scatter_tensor.12` | `reduce-scatter` | 702.5 us | `empty in trace` | `null` | `[]` |
| #11 | `fusion` | `all-reduce-scatter fusion` | 626.7 us | `empty in trace` | `all-reduce-scatter` | `pad, all-reduce, partition-id, multiply, dynamic-slice` |
| #12 | `convolution_convert_fusion` | `convolution fusion` | 541.2 us | `nanochat/gpt.py:51:0` | `fused_computation.34` | `fusion, convolution, convert` |
| #13 | `fusion.11` | `convolution fusion` | 495.1 us | `nanochat/gpt.py:51:0` | `fused_computation.87` | `fusion, convolution, convert, broadcast, multiply, reduce` |
| #14 | `copy.3` | `data formatting` | 69.1 us | `empty in trace` | `null` | `[]` |
| #15 | `copy.1` | `data formatting` | 68.8 us | `empty in trace` | `null` | `[]` |
| #16 | `distributed_all_gather_into_tensor.2` | `all-gather` | 457.6 us | `empty in trace` | `null` | `[]` |
| #17 | `distributed_all_gather_into_tensor.2` | `all-gather` | 457.5 us | `empty in trace` | `null` | `[]` |
| #18 | `distributed_all_gather_into_tensor.2` | `all-gather` | 457.5 us | `empty in trace` | `null` | `[]` |
| #19 | `fusion.3` | `loop fusion` | 62.1 us | `nanochat/optim.py:66:0` | `fused_computation.9` | `convert, broadcast, multiply, subtract, add, divide...` |
| #20 | `distributed_all_gather_into_tensor.2` | `all-gather` | 407.1 us | `empty in trace` | `null` | `[]` |
| #21 | `concatenate` | `concatenate` | 51.2 us | `empty in trace` | `null` | `[]` |
| #22 | `select_reduce_fusion` | `loop fusion` | 312.0 us | `nanochat/gpt.py:559:0` | `fused_computation.15` | `broadcast, iota, compare, and, select, reduce` |
| #23 | `scaled_dot_product_cudnn_attention_backward.582` | `custom-call` | 275.9 us | `nanochat/flash_attention.py:274:0` | `null` | `[]` |
| #24 | `scaled_dot_product_cudnn_attention_backward.594` | `custom-call` | 275.5 us | `nanochat/flash_attention.py:274:0` | `null` | `[]` |
| #25 | `scaled_dot_product_cudnn_attention_backward.578` | `custom-call` | 275.4 us | `nanochat/flash_attention.py:274:0` | `null` | `[]` |
| #26 | `scaled_dot_product_cudnn_attention_backward.576` | `custom-call` | 275.4 us | `nanochat/flash_attention.py:274:0` | `null` | `[]` |
| #27 | `scaled_dot_product_cudnn_attention_backward.586` | `custom-call` | 275.4 us | `nanochat/flash_attention.py:274:0` | `null` | `[]` |
| #28 | `scaled_dot_product_cudnn_attention_backward.598` | `custom-call` | 275.2 us | `nanochat/flash_attention.py:274:0` | `null` | `[]` |
| #29 | `scaled_dot_product_cudnn_attention_backward.590` | `custom-call` | 275.0 us | `nanochat/flash_attention.py:274:0` | `null` | `[]` |
| #30 | `scaled_dot_product_cudnn_attention_backward.588` | `custom-call` | 272.3 us | `nanochat/flash_attention.py:274:0` | `null` | `[]` |

### 8.3 Verified Custom-Call Shapes (`call_shapes`, Verbatim with Layouts)
| Trace | Sample Custom-Call Op | Per-Call | Operands (with layout) | Outputs (with layout) | Kernel File / Dispatcher |
| --- | --- | --- | --- | --- | --- |
| d12 bs4 L SDPA | `scaled_dot_product_cudnn_attention_backward.582` | 275.9 us | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}` | `torch_tpu internal (dispatched via flash_attention.py:274:0)` |
| d12 bs4 L SDPA | `scaled_dot_product_cudnn_attention_backward.576` | 275.4 us | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `torch_tpu internal (dispatched via flash_attention.py:274:0)` |
| d12 bs4 L SDPA | `scaled_dot_product_cudnn_attention_backward.588` | 272.3 us | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `torch_tpu internal (dispatched via flash_attention.py:274:0)` |
| d12 bs4 L SDPA | `scaled_dot_product_cudnn_attention_backward.585` | 200.1 us | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `torch_tpu internal (dispatched via flash_attention.py:274:0)` |
| d12 bs4 L SDPA | `scaled_dot_product_cudnn_attention_backward.577` | 199.1 us | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `torch_tpu internal (dispatched via flash_attention.py:274:0)` |
| d12 bs4 L SDPA | `scaled_dot_product_cudnn_attention.161` | 112.2 us | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)}` | `torch_tpu internal (dispatched via flash_attention.py:274:0)` |
| d12 bs4 L Splash-1024 | `splash_mha_dkv_no_residuals.13` | 276.9 us | `s8[1,2,2]{2,1,0:T(4,128)(4,1)S(1)}, s8[1,2,2]{2,1,0:T(4,128)(4,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,8,2048]{3,2,1,0:T(8,128)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,8,2048]{3,2,1,0:T(8,128)S(1)}, s32[8,2048]{1,0:T(8,128)S(1)}` | `bf16[4,2,6,2048,128]{4,3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `/mnt/disks/data/tpu_venv/lib/python3.12/site-packages/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py` |
| d12 bs4 L Splash-1024 | `splash_mha_dkv_no_residuals.12` | 270.3 us | `s8[1,2,2]{2,1,0:T(4,128)(4,1)S(1)}, s8[1,2,2]{2,1,0:T(4,128)(4,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, f32[4,6,8,2048]{3,2,1,0:T(8,128)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,8,2048]{3,2,1,0:T(8,128)S(1)}, s32[8,2048]{1,0:T(8,128)S(1)}` | `bf16[4,2,6,2048,128]{4,3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `/mnt/disks/data/tpu_venv/lib/python3.12/site-packages/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py` |
| d12 bs4 L Splash-1024 | `splash_mha_fwd_residuals.21` | 168.2 us | `s8[1,2,2]{2,1,0:T(4,128)(4,1)S(1)}, s8[1,2,2]{2,1,0:T(4,128)(4,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, s32[2048,128]{1,0:T(8,128)S(1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,2048,128]{3,2,1,0:T(8,128)}` | `/mnt/disks/data/tpu_venv/lib/python3.12/site-packages/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py` |
| d12 bs4 SSSL SDPA | `scaled_dot_product_cudnn_attention_backward.590` | 348.7 us | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, bf16[1,1,2048,2048]{3,2,1,0:T(8,128)(2,1)S(1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}` | `torch_tpu internal (dispatched via flash_attention.py:296:0)` |
| d12 bs4 SSSL SDPA | `scaled_dot_product_cudnn_attention_backward.600` | 345.9 us | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, bf16[1,1,2048,2048]{3,2,1,0:T(8,128)(2,1)S(1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `torch_tpu internal (dispatched via flash_attention.py:296:0)` |
| d12 bs4 SSSL SDPA | `scaled_dot_product_cudnn_attention_backward.580` | 275.4 us | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `torch_tpu internal (dispatched via flash_attention.py:274:0)` |
| d12 bs4 SSSL SDPA | `scaled_dot_product_cudnn_attention_backward.596` | 272.2 us | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `torch_tpu internal (dispatched via flash_attention.py:274:0)` |
| d12 bs4 SSSL SDPA | `scaled_dot_product_cudnn_attention_backward.603` | 249.5 us | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, bf16[1,1,2048,2048]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `torch_tpu internal (dispatched via flash_attention.py:296:0)` |
| d12 bs4 SSSL SDPA | `scaled_dot_product_cudnn_attention_backward.597` | 200.1 us | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `torch_tpu internal (dispatched via flash_attention.py:274:0)` |
| d12 bs4 SSSL SDPA | `scaled_dot_product_cudnn_attention_backward.581` | 199.0 us | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `torch_tpu internal (dispatched via flash_attention.py:274:0)` |
| d12 bs4 SSSL SDPA | `scaled_dot_product_cudnn_attention.159` | 181.8 us | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[1,1,2048,2048]{3,2,1,0:T(8,128)(2,1)S(1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)}` | `torch_tpu internal (dispatched via flash_attention.py:296:0)` |
| d12 bs4 SSSL SDPA | `scaled_dot_product_cudnn_attention.165` | 112.3 us | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,1,2048]{3,2,1,0:T(1,128)}` | `torch_tpu internal (dispatched via flash_attention.py:274:0)` |
| d12 bs4 SSSL Splash-512 | `splash_mha_dkv_no_residuals.20` | 331.8 us | `s8[1,4,4]{2,1,0:T(4,128)(4,1)S(1)}, s8[1,4,4]{2,1,0:T(4,128)(4,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,8,2048]{3,2,1,0:T(8,128)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,8,2048]{3,2,1,0:T(8,128)S(1)}, s32[8,2048]{1,0:T(8,128)S(1)}` | `bf16[4,4,6,2048,128]{4,3,2,1,0:T(8,128)(2,1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `/mnt/disks/data/tpu_venv/lib/python3.12/site-packages/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py` |
| d12 bs4 SSSL Splash-512 | `splash_mha_fwd_residuals.15` | 198.1 us | `s8[1,4,4]{2,1,0:T(4,128)(4,1)S(1)}, s8[1,4,4]{2,1,0:T(4,128)(4,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, s32[2048,128]{1,0:T(8,128)S(1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,2048,128]{3,2,1,0:T(8,128)}` | `/mnt/disks/data/tpu_venv/lib/python3.12/site-packages/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py` |
| d12 bs4 SSSL Splash-512 | `splash_mha_fwd_residuals.22` | 140.4 us | `s8[1,4,2]{2,1,0:T(4,128)(4,1)S(1)}, s8[1,4,2]{2,1,0:T(4,128)(4,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, s32[2048,128]{1,0:T(8,128)S(1)}` | `bf16[4,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, f32[4,6,2048,128]{3,2,1,0:T(8,128)}` | `/mnt/disks/data/tpu_venv/lib/python3.12/site-packages/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py` |
| d12 bs16 SSSL Splash-512 | `splash_mha_dkv_no_residuals.23` | 1437.4 us | `s8[1,4,4]{2,1,0:T(4,128)(4,1)S(1)}, s8[1,4,4]{2,1,0:T(4,128)(4,1)S(1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, f32[16,6,8,2048]{3,2,1,0:T(8,128)S(1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, f32[16,6,8,2048]{3,2,1,0:T(8,128)S(1)}, s32[8,2048]{1,0:T(8,128)S(1)}` | `bf16[16,4,6,2048,128]{4,3,2,1,0:T(8,128)(2,1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}` | `/mnt/disks/data/tpu_venv/lib/python3.12/site-packages/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py` |
| d12 bs16 SSSL Splash-512 | `splash_mha_dkv_no_residuals.20` | 1388.3 us | `s8[1,4,4]{2,1,0:T(4,128)(4,1)S(1)}, s8[1,4,4]{2,1,0:T(4,128)(4,1)S(1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, f32[16,6,8,2048]{3,2,1,0:T(8,128)S(1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, f32[16,6,8,2048]{3,2,1,0:T(8,128)S(1)}, s32[8,2048]{1,0:T(8,128)S(1)}` | `bf16[16,4,6,2048,128]{4,3,2,1,0:T(8,128)(2,1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}` | `/mnt/disks/data/tpu_venv/lib/python3.12/site-packages/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py` |
| d12 bs16 SSSL Splash-512 | `splash_mha_fwd_residuals.23` | 1007.3 us | `s8[1,4,4]{2,1,0:T(4,128)(4,1)S(1)}, s8[1,4,4]{2,1,0:T(4,128)(4,1)S(1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, s32[2048,128]{1,0:T(8,128)S(1)}` | `bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, f32[16,6,2048,128]{3,2,1,0:T(8,128)}` | `/mnt/disks/data/tpu_venv/lib/python3.12/site-packages/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py` |
| d12 bs16 SSSL Splash-512 | `splash_mha_fwd_residuals.20` | 688.2 us | `s8[1,4,2]{2,1,0:T(4,128)(4,1)S(1)}, s8[1,4,2]{2,1,0:T(4,128)(4,1)S(1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)S(1)}, bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, s32[2048,128]{1,0:T(8,128)S(1)}` | `bf16[16,6,2048,128]{3,2,1,0:T(8,128)(2,1)}, f32[16,6,2048,128]{3,2,1,0:T(8,128)}` | `/mnt/disks/data/tpu_venv/lib/python3.12/site-packages/jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py` |

## 9. Raw XProf Artifacts Index

All raw XProf CLI JSON outputs (40–41 JSON files per trace: combined & rank 0 `get_overview`, `get_kpi_metrics`, `get_roofline_model`, `get_hlo_op_profile`, `get_top_hlo_ops`, `get_hlo_stats --limit=0`, `get_kernel_stats`, `get_memory_profile`, `get_peak_allocations`, `get_utilization_viewer`, `get_kernel_utilization`, `get_llo_analysis`, `analyze_async_overlap`, `get_device_time_attribution`, `list_hlo_modules`, plus per-rank `inspect_capture` and `aggregate_xplane_events` across all 4 ranks) are archived at:
- Root directory: `/usr/local/google/home/wwoo/.gemini/jetski/brain/c26815bd-8625-47e7-9453-be1526a232be/tpu-diagnostics`
  - `bs4 L SDPA`: `/usr/local/google/home/wwoo/.gemini/jetski/brain/c26815bd-8625-47e7-9453-be1526a232be/tpu-diagnostics/d12_bs4_L_sdpa`
  - `bs4 L Splash-1024`: `/usr/local/google/home/wwoo/.gemini/jetski/brain/c26815bd-8625-47e7-9453-be1526a232be/tpu-diagnostics/d12_bs4_L_splash_1024`
  - `bs4 SSSL SDPA`: `/usr/local/google/home/wwoo/.gemini/jetski/brain/c26815bd-8625-47e7-9453-be1526a232be/tpu-diagnostics/d12_bs4_SSSL_sdpa`
  - `bs4 SSSL Splash-512`: `/usr/local/google/home/wwoo/.gemini/jetski/brain/c26815bd-8625-47e7-9453-be1526a232be/tpu-diagnostics/d12_bs4_SSSL_splash_512`
  - `bs16 SSSL Splash-512`: `/usr/local/google/home/wwoo/.gemini/jetski/brain/c26815bd-8625-47e7-9453-be1526a232be/tpu-diagnostics/d12_bs16_SSSL_splash_512`
- Validated `profiling-result.json`: `/usr/local/google/home/wwoo/.gemini/jetski/brain/c26815bd-8625-47e7-9453-be1526a232be/tpu-diagnostics/profiling_result.json`
