# Phase 3.8 (WS13b) Cloud TPU v6e-8 Training & XProf Report (`d24`, Native 3D `(B, T, H*D)` Attention Layout)

- **Run ID**: `20261216T024520Z-4ee7a3c9fb13`
- **Hardware / Stack**: 8 × Cloud TPU v6 Lite (`v6e-8`, `wwoo-v6e-8`, `2x4` topology, `31.24 GiB` HBM/core, `1,638 GB/s` peak HBM BW, `918 TFLOP/s` published BF16 peak; `torch 2.15.0+cu132`, `torch_tpu 0.3.0`, `jax 0.12.1`, `jaxlib 0.12.1`, `libtpu 0.0.53.1`)
- **Trace Analyzed**: 1 steady-state optimizer step (step 12 → 13), all 8 ranks (`t1v-n-7034183e-w-0_rank{0..7}.xplane.pb`, `~76.02 MB` each, `/tmp/xprof_ws13b_d24_btd`), parsed directly from `XSpace` `/device:TPU:0` `XLA Ops` protobufs. Settings: `NANOCHAT_TPU_CAUSAL_ATTN=1`, `NANOCHAT_TPU_CAUSAL_ATTN_LAYOUT=auto` (`btd` on `d24` `H=12`), `NANOCHAT_TPU_BF16_WEIGHTS=1`, `NANOCHAT_TPU_FUSED_FINAL_OPT=1`, `NANOCHAT_TPU_MUON_BUCKET_SIZE=0`, WS12 Bundle 2 `LIBTPU_INIT_ARGS`.
- **Implementation**: Native 3D `(B, T, H*D)` `BlockSpec((1, T, hp * D), lambda b, h: (b, 0, h))` entry points (`attn_fwd_btd` / `attn_bwd_btd` + `hybrid` option) in [tpu_causal_attn.py](file:///usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/nanochat/tpu_causal_attn.py), wired via `NANOCHAT_TPU_CAUSAL_ATTN_LAYOUT=auto` (`btd` when `H % 8 != 0`, `bhtd` when `H % 8 == 0`) in [flash_attention.py](file:///usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/nanochat/flash_attention.py), plus in-place `a_.add_(...)` in `split2` ([base_train.py](file:///usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/scripts/base_train.py#L515-L520)).

---

## Executive Summary (Measured Progression: WS13 `bhtd` → WS13b `btd` + `split2` `add_`)

### 1. Same-Session 8-Chip A/B Benchmarks (`wwoo-v6e-8`, `T=2048`, `L`, `log5`, Dec 16)

All 6 runs logged `0/8` unbounded dynamic hits and `0/24` CPU graph splits. Unit suite [test_attention_fallback.py](file:///usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/tests/test_attention_fallback.py) passed **`33 passed, 10 skipped`** on `wwoo-v6e-8`, including **`6/6`** bitwise (`torch.equal`) forward + backward parity checks for `btd` and `hybrid` vs. `bhtd`.

| Workload (`v6e-8`, `T=2048`, `L`) | WS13 `bhtd` Baseline (Step / Tok/s / MFU) | WS13b `btd` (Step / Tok/s / MFU) | Delta | Loss Parity |
| :--- | :---: | :---: | :---: | :--- |
| **`d24 bs=4 ga=4 L` (`262k`, `FUSED=1`)** | `480.43 ms` / `545.6k` / `39.27%` | **`462.24 ms` / `567.1k` / `40.81%`** | **`-18.19 ms` (`+1.54 pp`, `+3.94%` tok/s)** | Step 0 identical (`10.397613`), step 19 diff `-0.000506` |
| **`d24 bs=4 ga=8 L` (`524k`, `FUSED=1`)** | `928.62 ms` / `564.6k` / `40.62%` | **`887.55 ms` / `590.7k` / `42.51%`** | **`-41.07 ms` (`+1.89 pp`, `+4.63%` tok/s)** | Step 0 identical (`10.398250`), step 15 diff `+0.004024` |
| `d32 bs=2 ga=16 L` (`524k`, `FUSED=0`) | **`2,370.89 ms` / `221.1k` / `35.16%`** | `2,481.68 ms` / `211.3k` / `33.59%` | `+110.79 ms` (`-1.57 pp` → guarded via `auto`) | Step 0 identical (`10.397649`), step 15 diff `+0.003155` |

- **Why `NANOCHAT_TPU_CAUSAL_ATTN_LAYOUT=auto` guards `H % 8 == 0`**: On `d24` (`H=12`) and `d12` (`H=6`), `H % 8 != 0` causes 4D `(B, T, H, D)` tensors to suffer sublane padding (`12 → 16`, `6 → 8`) and expensive 2-hop retiling, so native 3D `(B, T, H*D)` (`btd`) wins decisively (`-18.19 / -41.07 ms` on `d24`; `-13.3 µs/layer` on `d12` full attention block). On `d32` (`H=16`, `H % 8 == 0`), 4D `(B, H, T, D)` has no sublane padding waste and avoids 32-layer strided-column DMA pressure (`+110.79 ms` in full 32-layer `btd`), so `auto` routes `H % 8 == 0` to `bhtd`, preserving `35.16%` MFU on `d32`.

---

### 2. 8-Rank XPlane Breakdown (`d24 bs=4 ga=4 L`, Step 12 → 13)

| Metric (Measured) | WS13 (`bhtd`)\* | **WS13b (`btd` + `split2` `add_`)** | Delta |
| :--- | ---: | ---: | :--- |
| **Step Span (`TPU:0` 8-rank mean / rank 0)** | `480.75 / 478.71 ms` | **`460.45 / 461.28 ms`** (range `456.41–464.34 ms`) | **`-20.30 ms` mean (`-4.22%`)** |
| **TC `XLA Ops` Events / rank** | `46,056` | **`42,401`** | **`-3,655` ops/rank (`-7.94%`)** |
| **`loop fusion` (8-rank mean / rank 0)** | `84.90 / 84.89 ms` | **`62.23 / 62.23 ms`** | **`-22.67 ms` (`-26.7%`)** |
| **Attention Custom Calls (96 fwd + 96 bwd/rank)** | `42.29 ms` (`15.81 + 26.48 ms`) | **`43.15 ms`** (`16.02 + 27.14 ms`) | `+0.86 ms` (`+2.0%`; strided 2D DMA ~98% hidden) |
| **`data formatting` + `copy-done` (rank 0)** | `46.84 + 5.35 = 52.19 ms` | **`48.61 + 3.33 = 51.94 ms`** | `-0.25 ms` (reclassified; see breakdown below) |
| — `bf16[4,2048,12,128]` 4D attention copies (rk0) | `24.43 ms` (`768` occ) | **`10.36 ms`** (`192` occ, post-RoPE/norm `dq`/`dk` only) | **`-14.07 ms` (`-576` copies, `-57.6%`)** |
| — `bf16[192,8,4,2048]` Hop-2 retile copies (rk0) | `11.13 ms` (`432` occ) | **`6.80 ms`** (`239` occ) | **`-4.33 ms` (`-193` copies, `-38.9%`)** |
| — `reshape.*` (`gpt.py:108`, rk0) | `1.89 ms` (`48+` occ) | **`0.32 ms`** (`48` occ) | **`-1.57 ms` (`-83.1%`)** |
| — `copy-done` (rk0) | `5.35 ms` | **`3.33 ms`** | **`-2.02 ms` (`-37.8%`)** |
| — `[32768,1536]` identity HBM→HBM copies (rk0) | `7.51 ms` (`53` occ: `52` bf16 + `1` f32) | **`7.51 ms`** (`53` occ: `52` bf16 + `1` f32) | `0.00 ms` (structural to `scatter_custom_fusion` / SC AG) |
| **`convolution fusion` (8-rank mean)** | `225.85 ms` | **`228.80 ms`** | `+2.95 ms` |
| **`scatter_custom_fusion` (8-rank mean)** | `22.32 ms` | **`22.54 ms`** | `+0.22 ms` |
| **Exposed Collectives (`OFFLOAD_COLLECTIVE`, rk0)** | `20.56 ms` | **`24.53 ms`** | `+3.97 ms` (shorter bwd exposed more SC0 Muon RS) |

*\*WS13 baseline columns from [p38_ws13_pallas_attn_xprof_report.md](file:///usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/reports/p38_ws13_pallas_attn_xprof_report.md).*

---

## Key Diagnostic Findings

1. **4D Attention-Adjacent Retiling Cut in Half (`35.56 → 17.17 ms`, `-18.39 ms`)**:
   - Eliminating `(B, T, H, D) ↔ (B, H, T, D)` transposes around `tpu_causal_attn` wiped out **100% of `out` and `dv` 4D copies** (`768 → 192` `bf16[4,2048,12,128]` copies, **`-14.07 ms`**), cut `bf16[192,8,4,2048]` Hop-2 copies from `432 → 239` (**`-4.33 ms`**), cut `reshape.*` from `1.89 → 0.32 ms` (**`-1.57 ms`**), and cut `copy-done` from `5.35 → 3.33 ms` (**`-2.02 ms`**).
   - Only `192` `bf16[4,2048,12,128]` copies remain (`10.36 ms`), coming from the 4D `apply_rotary_emb` + QK-RMSNorm `dq`/`dk` backward boundary.
2. **Huge `-22.67 ms` Drop in `loop fusion` (`84.90 → 62.23 ms`, `-26.7%`)**:
   - Removing the 4D attention transposes drastically simplified the surrounding QK-RMSNorm, RoPE, and residual elementwise fusions (`-3,655` TC `XLA Ops` per rank). XLA concurrently moved `9.85 ms` of `f32[4,2048,1536]{2,1,0}→{1,2,0}` and `~6.79 ms` of `bf16[4,2048,1536]` layout copies into explicit `data formatting`, netting **`-20.30 ms`** on the 8-rank mean step span (`480.75 → 460.45 ms`).
3. **Standalone Microbenchmark Insight (`bhtd` vs. `hybrid` vs. `btd`)**:
   - In full 4-layer attention blocks (`QKV + QK-Norm + Attn + c_proj`, fwd+bwd, µs/layer), `btd` beat `bhtd` across all three models (`d24`: `1,678.6 → 1,618.7 µs`, `-59.9 µs/layer`; `d12`: `1,450.2 → 1,436.9 µs`, `-13.3 µs/layer`; `d32`: `1,309.9 → 1,231.0 µs`, `-78.9 µs/layer`), while `hybrid` was slower (`+72–96 µs/layer`) because mixed 4D/3D I/O prevented XLA from simplifying the surrounding fusions.
4. **Definitive Finding on the `53` Identity `[32768, 1536]` Copies (`7.51 ms`)**:
   - Switching `split2` from `a_ + g_` to in-place `a_.add_(g_)` left all **`53`** `[32768, 1536]` identity copies (`52 × bf16` `7.231 ms` + `1 × f32` `0.282 ms`) completely unchanged — confirming these copies are structural to XLA's `scatter_custom_fusion` parameter aliasing and SparseCore `all-gather` → root-tuple writeback (so they should be treated as a closed probe unless embedding backward moves to `sparse_gather_backward` or `ga` consolidation).
