# Porting & Optimizing `nanochat` on Cloud TPU v6e: A Complete Journey

> **Audience**: Engineers and ML practitioners who are new to `nanochat` and have a basic-to-intermediate background in deep learning performance optimization. Every optimization workstream starts from *what the model is actually doing* and explains *why* the hardware behaved the way it did—including the experiments that **lost** performance and were reverted.
>
> **Companion Reference**: For exhaustive per-file details, raw tables, and all 12 XProf reports, see [torchtpu_v6e_porting_report.md](./torchtpu_v6e_porting_report.md) and the latest [WS13b XProf report](./p38_ws13b_btd_layout_xprof_report.md). All work targets **TorchTPU** (`torch_tpu`, `torch.device("tpu")`, `torch.accelerator.*`, `torch.compile(..., backend="tpu")`); deprecated `torch_xla` is never used.

---

## Executive Summary

Between **November 20 and December 17, 2026**, we ported `nanochat`—a minimal, single-node PyTorch LLM training and inference harness originally built for 8×H100 GPUs—onto **Cloud TPU v6e (Trillium)** and tuned it across **Phases 1–3.8 (Workstreams 1–14, plus negative probes WS12b–WS12d & Probe #4)**.

On our primary `1.38B`-parameter benchmark model (`d24`), measured **BF16 Model FLOPs Utilization (MFU)** climbed from **16.95%** (first unoptimized 8-chip run) to **43.42%** at `262k` and **47.42%** at `524k` (`659.0k tok/s`) on full-context `L` layers—while our default **`SSSL` speedrun** (`524k`) reached **`43.97%`–`44.08%` MFU (`676–678k tok/s`**, faster in wall time than `d24 L`, with `262k SSSL` at `40.89%`!) and `d12 SSSL` crossed **30% MFU** at **`30.11%` (`2.91M tok/s`)**. To validate the entire stack end-to-end, we ran the **full default `d24 SSSL` speedrun** (`runs/speedrun_tpu_v6e.sh`) on `wwoo-v6e-8`: it completed in **`3h 51m 36s`** wall time (`160.38m` `base_train` across `11,136` steps at `~44.08%` MFU → Val BPB **`0.715351`**, CORE **`0.2654`** / `base_eval` **`0.2543`** → `12.49m` `chat_sft` → **`0.2320` ChatCORE** across ARC-Easy/Challenge, MMLU, HumanEval, and GSM8K).

| Workload | Starting Point | Final (WS14) | Throughput Change | Peak HBM / `31.24 GiB` |
| :--- | :--- | :--- | :--- | :--- |
| **`d24` `L` (`1.384B`, `524k` tok/step, `v6e-8`)** | `32.83%` MFU (`1,149.3 ms`, WS7) | **`47.42%` MFU (`795.6 ms`, WS14)** | `456.2k → 659.0k tok/s` (`+44.5%`) | Fits with `FUSED=1` |
| **`d24` `L` (`1.384B`, `262k` tok/step, `v6e-8`)** | `29.31%` MFU (`643.6 ms`, WS1)\* | **`43.42%` MFU (`434.5 ms`, WS13e)** | `407.3k → 603.3k tok/s` (`+48.1%`) | `27.77 → 24.11 GiB` (WS13) |
| **`d24` `SSSL` (`1.384B`, `524k` default speedrun)** | `29.69%` MFU (`1,148.1 ms`, WS7) | **`43.97%` MFU (`775.2 ms`, WS14)** | `456.7k → 676.3k tok/s` (`+48.1%`) | Fits with `FUSED=1` |
| **`d24` `SSSL` (`1.384B`, `65k → 262k`, `v6e-8`)** | `16.95%` MFU (`251.4 ms`, `ga=1`) | **`40.89%` MFU (`416.8 ms`, WS14)** | `260.7k → 628.9k tok/s` (`+141.3%`) | Fits with `FUSED=1` |
| **`d12` `SSSL` (`286.3M`, `32k → 262k`)** | `12.31%` (`v6e-4`) / `15.26%` (`v6e-8`) | **`30.11%` MFU (`90.1 ms`, WS14)** | `1.48M → 2.91M tok/s` (`+96.6%` on `v6e-8`) | `29.78 → 8.60 GiB` (WS8) |
| **`d32` `L` (`2.819B`, `524k`, `FUSED=0`, `v6e-8`)** | `30.17%` MFU (`2,762.7 ms`, WS7) | **`35.16%` MFU (`2,370.9 ms`)** | `189.8k → 221.1k tok/s` (`+16.5%`) | Fits with `FUSED=0` (`auto` → `bhtd`) |
| **`d12` Decode (`B=1` / `B=64`, `v6e-1`)** | `30 tok/s` eager (`B=1`) / `1,895 tok/s` (`B=64`) | **`617 tok/s`** (`B=1`) / **`12,404 tok/s`** (`B=64`) | **`20.8×`** vs. eager / **`6.55×`** vs. pre-fix | `7.58 → 3.89 GiB` (Paged-RPA, `B=32`) |

*\*Before WS1's chunked cross-entropy and `ga=4` gradient accumulation, `d24` started at `17.96%` (`v6e-4`, SDPA, `SSSL`, `ga=1`) and `16.95%` (`v6e-8`, Splash, `SSSL`, `ga=1`). Note that `d12` also reached `21.59%` at `524k` in WS7 (not re-run in WS13).*

### How to Read This Document

- **New to `nanochat`?** Start at [Part 1](#part-1--meet-nanochat-how-the-model--training-stack-work) to see why `nanochat`'s architecture (especially its 13 embedding tables and `MuonAdamW` optimizer) works well on H100 GPUs yet creates friction on TPU v6e ([Section 1.4](#14-why-nanochats-design-fits-gpus-better-than-tpu-v6e-out-of-the-box)).
- **New to TPUs?** Read [Part 2](#part-2--meet-cloud-tpu-v6e--torchtpu-a-5-minute-mental-model) for the mental model (and [the Glossary](#glossary) anytime a term pops up).
- **Want the full score sheet right away?** Jump to [Part 3](#part-3--the-mfu-journey-at-a-glance-charts--scorecard) for the incremental MFU charts and master table.
- **Want the step-by-step engineering story?** Read [Part 4](#part-4--workstream-by-workstream-breakdown).
- **Want to know what is still on the table?** See [Part 5](#part-5--where-the-time-goes-now--whats-next) and [Part 6](#part-6--six-takeaways--glossary).

---

## How We Measure Progress (and Two Subtle Traps)

The primary training efficiency metric in this document is **MFU (Model FLOPs Utilization)**: the percentage of the chip's theoretical peak math speed spent on *useful* model math (excluding overhead like waiting on memory, copying tensors, talking over the network, or running Python). In [scripts/base_train.py](../scripts/base_train.py#L774-L775):

```text
flops_per_sec = num_flops_per_token * total_batch_size / dt
mfu (%)       = 100 * flops_per_sec / (918e12 * world_size)
```

where `dt` is the measured wall-clock time per optimizer step and `918e12` (`918 TFLOP/s`) is TPU v6e's published peak `bfloat16` throughput per chip[^1][^3].

Before comparing two MFU numbers, watch out for **two subtleties**:

1. **Why `SSSL` reports *lower* MFU than `L` at the same tokens/sec.**
   In [nanochat/gpt.py](../nanochat/gpt.py#L366-L386), `GPT.estimate_flops()` uses `6 * num_matmul_params + sum(12 * n_head * head_dim * effective_seq)` (following the PaLM convention; embedding lookups count as **0 FLOPs**). On `SSSL` models, 3 out of 4 layers use a short sliding window (`512` tokens) instead of full context (`2048` tokens), so the formula credits `d24 SSSL` with **4.775 GFLOP/tok** versus **5.285 GFLOP/tok** for `d24 L` (`9.65%` less). In WS7, `d24 SSSL` (`456,665 tok/s`) and `d24 L` (`456,192 tok/s`) processed nearly identical tokens/sec, yet reported **`29.69%`** vs. **`32.83%`** MFU! Switching `SSSL → L` inflates the *MFU formula's numerator*—which is why our charts separate **window/batch config changes** (blue) from **true code/flag speedups** (green).
2. **Why we only trust *same-session* A/B deltas.**
   Between Nov 26 and Nov 30, the TPU VM rebooted and identical `HEAD` code on `d24 bs=4 ga=1 L` shifted from `19.59%` to `18.26%` (and `d24 262k L` shifted `29.31% → 28.35%`, `-0.96 pp`). Smaller shifts (`-0.04` to `+0.84 pp`) also appeared across other days (and `d24` `WS13` used freshly bootstrapped ClimbMix shards). We therefore ran **both the before and after arms back-to-back in the same session** for every workstream and report those deltas in **percentage points (`pp`)** (e.g., `30.0% → 31.0%` is `+1.0 pp`).

> **Note on runtime stack**: Unless stated otherwise, all measurements used `torch 2.15.0+cu132`, `torch_tpu 0.3.0`, `jax 0.12.1`, `jaxlib 0.12.1`, `libtpu 0.0.53.1`, and `xprof 2.24.2` in native `bfloat16` on `wwoo-v6e-4-dev` (4 chips, Phases 1–3) or `wwoo-v6e-8` (8 chips, Phases 3.5–3.8).

---

## Part 1 — Meet `nanochat`: How the Model & Training Stack Work

`nanochat` is a compact, self-contained GPT harness designed to train a GPT-2-grade chat model on a single 8×H100 node—covering tokenization, pretraining, supervised fine-tuning (SFT), evaluation, reinforcement learning (RL), and CLI inference. Rather than exposing dozens of architecture knobs, it scales from a single dial, `--depth` (`n_layer`), deriving width, head count, batch size, learning rates, and training horizon automatically (`n_embd = depth * 64`, `head_dim = 128`, `vocab_size = 32,768`, `sequence_len = 2,048` for our benchmarks).

### Repository Map (Files Referenced in This Journey)

| File | Role |
| :--- | :--- |
| [nanochat/gpt.py](../nanochat/gpt.py) | `GPT` model, `Block`, `CausalSelfAttention`, `MLP`, RoPE, `estimate_flops()`, and `forward_decode()`. |
| [nanochat/flash_attention.py](../nanochat/flash_attention.py) | Attention dispatcher: CUDA FA3, TPU WS13 Pallas, TPU Splash Attention, TPU paged/static KV-cache decode, or PyTorch SDPA fallback. |
| [nanochat/tpu_causal_attn.py](../nanochat/tpu_causal_attn.py) | Custom JAX Pallas causal strip-attention kernel added in **WS13** (full-context `L` layers). |
| [nanochat/chunked_ce.py](../nanochat/chunked_ce.py) | Token-chunked `lm_head` + softcap + cross-entropy loss (`jax.lax.scan`) added in **WS1**. |
| [nanochat/optim.py](../nanochat/optim.py) | Combined `MuonAdamW` optimizer with built-in ZeRO-2 gradient sync and state sharding. |
| [nanochat/common.py](../nanochat/common.py) | Device detection, `tpu_dist` init, cache-safety guard, v6e roofline tables, length bucketing, and XProf helper. |
| [nanochat/dataloader.py](../nanochat/dataloader.py) | Streaming tokenized document packer with BOS-aligned batches. |
| [nanochat/engine.py](../nanochat/engine.py) | Autoregressive inference `Engine` and `KVCache` (prefill + token-by-token decode). |
| [nanochat/fp8.py](../nanochat/fp8.py) | Minimal tensorwise FP8 linear layer (`e4m3fn` / `e5m2`); disabled on v6e, reserved for TPU7x Phase 4. |
| [scripts/base_train.py](../scripts/base_train.py) | Pretraining loop, compiled micro-steps, checkpointing, and MFU logging. |
| [runs/speedrun_tpu_v6e.sh](../runs/speedrun_tpu_v6e.sh) | End-to-end TPU v6e launcher (leaves NVIDIA's [runs/speedrun.sh](../runs/speedrun.sh) untouched). |

### 1.1 Inside `GPT` (`nanochat/gpt.py`)

If you know a standard decoder-only Transformer (like GPT-2 or Llama), `nanochat`'s `GPT` looks familiar—but it borrows several modern speedrun tricks (from `modded-nanogpt` and ResFormer) that directly shaped our TPU bottlenecks:

```mermaid
flowchart TD
    IN["Input token IDs (B, T)"] --> WTE["wte Embedding (32768 x C) + RMSNorm"]
    WTE --> SMEAR["Smear: mix previous token via smear_gate (24 -> 1)"]
    SMEAR --> X0["Save x0; enter n_layer Blocks (i = 0 .. L-1)"]
    X0 --> MIX["x = resid_lambda[i] * x + x0_lambda[i] * x0"]
    MIX --> ATTN["CausalSelfAttention: RMSNorm -> Q,K,V -> + gated VE -> RoPE -> QK-Norm x1.2 -> SSSL Attn -> c_proj"]
    IN -. "every other layer (incl. last)" .-> VE["value_embeds[i] (32768 x C)"]
    VE -. "3 * sigmoid(ve_gate)" .-> ATTN
    ATTN --> RES1["Residual add: x = x + attn_out"]
    RES1 --> MLP["MLP: RMSNorm -> c_fc (C -> 4C) -> ReLU^2 -> c_proj (4C -> C)"]
    MLP --> RES2["Residual add: x = x + mlp_out"]
    RES2 -. "cache at i = L // 2" .-> BACK["backout: x = x - backout_lambda * x_backout"]
    RES2 --> BACK
    BACK --> FNORM["Final RMSNorm (no learnable weights)"]
    FNORM --> HEAD["Untied lm_head (C -> 32768) -> FP32 -> 15 * tanh(logits / 15) -> Cross-Entropy"]
```

Six implementation details matter throughout the rest of this document—each makes complete sense on `nanochat`'s original 8×H100 target, yet hits a sharper tradeoff on TPU v6e:

1. **No `torch.autocast`—explicit `Linear` casting.** `nanochat`'s custom `Linear` subclass ([gpt.py](../nanochat/gpt.py#L55-L60)) does `F.linear(x, self.weight.to(dtype=x.dtype))`, keeping weights in `float32` (4 bytes) and casting to `bfloat16` (2 bytes) on every pass. On H100 (where `runs/speedrun.sh` runs `d24` at `bs=16` with `3.35 TB/s` HBM bandwidth), casting avoids `autocast` surprises for minimal cost. On TPU v6e (half the HBM bandwidth and `bs=4`, requiring `4×` more gradient-accumulation micro-steps), re-reading `2.53 GiB` of FP32 `transformer.h` weights instead of `1.27 GiB` of BF16 every micro-step—and `all_gather`ing them in FP32—became expensive, driving **WS11**.
2. **Untied `lm_head` + FP32 logit `softcap` + cross-entropy.** Unlike GPT-2, the output projection `lm_head` does *not* share weights with `wte`. Its outputs `(B, T, 32768)` are cast to `float32` and smoothly capped via `15 * tanh(logits / 15)` before `F.cross_entropy`. An `80 GB` H100 absorbs those multi-GB logits easily, so keeping `lm_head` simple avoids chunking code. On `32 GiB` (`31.24 GiB` usable) TPU v6e, the raw FP32 logit tensor at `d12 bs=16, T=2048` is **4.0 GiB**, and materializing the whole unchunked logit + softcap + softmax + backward graph consumed **14.0 GiB** of peak HBM (and crashed `d24 bs=8` with OOM)—the exact target of **WS1**.
3. **Lots of embedding tables (ResFormer `value_embeds`).** Alternating layers (always including the last layer) each own a **separate** `[32768, n_embd]` embedding table (`value_embeds`), mixed into attention's `V` vector through a tiny input-dependent `ve_gate` (`12 → n_kv_head`). As the table below shows, **nearly half of `d24`—and over 60% of `d12`—is embedding lookup tables, not matrix-multiply weights!** On GPU, high HBM bandwidth and hardware scatter-add throughput across streaming multiprocessors absorb these tables relatively cheaply; on TPU v6e's steeper compute-to-bandwidth ratio, they represent a major HBM-bound tax.

| Model (`T=2048`, `V=32,768`) | Layers / Width / Heads | Total Params | `wte` + `value_embeds` (Tables) | Embedding Share | `lm_head` | Transformer Matrices | FLOPs/tok (`L` / `SSSL`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`d12`** | `12` / `768` / `6` | `286.3M` | `176.2M` (`1 + 6 = 7`) | **61.5%** | `25.2M` | `84.9M` (`29.7%`) | `0.887` / `0.760 GF` |
| **`d24`** | `24` / `1536` / `12` | `1.384B` | `654.3M` (`1 + 12 = 13`) | **47.3%** | `50.3M` | `679.5M` (`49.1%`) | `5.285` / `4.775 GF` |
| **`d32`** | `32` / `2048` / `16` | `2.819B` | `1.141B` (`1 + 16 = 17`) | **40.5%** | `67.1M` | `1.611B` (`57.1%`) | `11.677` / `10.771 GF` |

> **Why this explains `d12`'s MFU ceiling**: Embedding lookups and their backward `scatter` updates move huge tensors through memory and across chips, yet perform **0** FLOPs counted toward MFU. On `d12`, 61.5% of parameters live in lookup tables, so even after all optimizations `d12` tops out at `21.72%` MFU—whereas `d24` (49.1% matrix weights) reaches `40.78%`.

4. **`SSSL` sliding-window attention & `(B, T, H, D)` layout.** By default (`window_pattern="SSSL"`), 3 layers attend only to the last `512` tokens (`S`), followed by 1 full-context layer (`L`, `2048` tokens); the final layer is always `L`. (Setting `--window-pattern=L` makes every layer full context.) Inside `CausalSelfAttention`, `q, k, v` stay in `(B, T, H, D)` layout **specifically because Flash Attention 3 (FA3) on H100 expects it**—making `QKV → attn → c_proj` a zero-transpose `.view()`—and FA3 natively skips out-of-window `S` blocks in both directions. On TPU, Pallas attention kernels expect `(B, H, T, D)` (placing `T` and `D` in the two minor tiled dimensions), and Splash `S` backward is actually *slower* than Splash `L` backward (`742.4` vs. `664.6 µs`). Avoiding HBM transposes between those two layouts became a recurring theme in **WS12c** and **WS13**.
5. **Small structural ops.** `RMSNorm` has no learnable scale/bias, MLPs use `ReLU(x)²` (no bias), and `smear`, `resid_lambdas`, `x0_lambdas`, and `backout_lambda` are tiny scalars/gates (`<1 KiB` total). On GPU, TorchInductor/Triton fuses pointwise chains tightly over `3.35 TB/s` HBM and a large L2 cache. In our final post-WS13 TPU profile, these "small" elementwise ops and `ReLU²` backward masks collectively remain the single largest slice of non-matmul time (`loop fusion`, `17.66%`).
6. **FP8 (`nanochat/fp8.py`) stays off on v6e.** `fp8.py` wraps `torch._scaled_mm` with dynamic **tensorwise** scaling only (`float8_e4m3fn` forward, `float8_e5m2` backward; `Float8LinearConfig.from_recipe_name()` rejects `"rowwise"` with `ValueError`, though `base_train.py` still exposes the CLI choice). It is tuned directly for H100 cuBLASLt (which delivers ~2× BF16 throughput in FP8, requires a column-major second operand via `_to_col_major()`, and supports `float64` `amax.double()` for compile/eager scale parity). On TPU v6e, FP8 offers **no** peak FLOPs multiplier over BF16 (`918` vs. `918 TFLOP/s`) and XLA-compiled FP8 matmuls run **6–7× slower** due to `T(32,128)(4,1) → T(8,128)(4,1)` layout copies[^3][^5][^6]. We keep `--fp8` disabled on v6e and preserve `fp8.py` for **Phase 4 on TPU7x (Ironwood)**, where FP8 runs natively at **2× BF16 peak** (`4,614` vs. `2,307 TFLOP/s` per physical chip)[^11][^12].

### 1.2 Inside `MuonAdamW` (`nanochat/optim.py`)

Most PyTorch scripts wrap a model in `DistributedDataParallel` (DDP) to average gradients across chips. `nanochat` does **not** use DDP—instead, **`MuonAdamW` performs distributed gradient synchronization itself, ZeRO-2 style**:

1. **Forward & backward**: Every chip holds a full copy of the model's weights and processes a different slice of the batch.
2. **`reduce_scatter`**: Chips average their gradients together *and immediately split the result* so each chip receives only `1 / world_size` of the averaged gradients.
3. **Local update**: Each chip updates—and stores optimizer state (momentum/variance buffers) for—only its own `1 / world_size` shard.
4. **`all_gather`**: Each chip broadcasts its freshly updated shard so everyone starts the next step with identical weights.

It is also a **hybrid** optimizer:
- **AdamW** updates embeddings (`wte`, `value_embeds`), `lm_head`, and tiny scalars (`eps = 1e-10`). Tiny tensors (`< 1024` elements) use a plain `all_reduce` instead of sharding; large tables (`[32768, C]`) shard along dimension 0.
- **Muon** (*MomentUm Orthogonalized by Newton-schulz*, using Polar Express orthogonalization and NorMuon variance reduction) updates the 2D weight matrices inside `transformer.h`. To minimize the number of network calls, Muon **stacks all matrices of identical shape** into a single 3D tensor `(K, rows, cols)`—on `d24`, that creates **3 large stacked groups** (`[96, 1536, 1536]` for Q/K/V/O, `[24, 6144, 1536]` for MLP `c_fc`, `[24, 1536, 6144]` for MLP `c_proj`, each `432 MiB` in BF16!) plus one tiny group for `ve_gate` (`[12, 12, 12]`, padded to `[16, 12, 12]`).

On GPU, `MuonAdamW` overlaps communication with optimizer math in plain Python using a **3-phase async loop**: launch all `async_op=True` reduces (which run on a separate NCCL CUDA stream), wait one group at a time while computing updates and launching gathers, then wait on all gathers. That pattern breaks down on TPU unless moved inside a single compiled graph (**WS5–WS6**), because eager Python launches between steps add dispatch overhead and OpenXLA cannot overlap eager `dist.*` calls with the preceding compiled backward graph.

### 1.3 Training Loop & Inference Engine

- **Gradient accumulation (`ga`)**: One optimizer step processes `total_batch_size = device_batch_size × seq_len × world_size × grad_accum_steps` tokens. On `d24` with `bs=4, T=2048, 8 chips`: `ga=4` gives **`262,144`** tokens/step, and `ga=8` gives **`524,288`** tokens/step (`B_REF`, `nanochat`'s reference batch size). Larger `ga` does more forward/backward math before paying the once-per-step cost of optimizer sync (`reduce_scatter` + `all_gather`).
- **Two inference phases (`nanochat/engine.py`)**: **Prefill** processes the whole prompt in parallel (looks like training forward, compute-heavy). **Decode** generates **one token at a time** (`T = 1`), reading every model weight and the entire cached key/value history (**KV cache**) just to produce a single token per sequence—so decode is overwhelmingly **memory-bandwidth bound** and measured in **MBU** (Model Bandwidth Utilization), not MFU.

### 1.4 Why `nanochat`'s Design Fits GPUs Better Than TPU v6e (Out of the Box)

None of the bottlenecks we hit in Parts 3–4 were "bugs" in `nanochat`—they were deliberate **GPU-first** choices meeting a different accelerator. Two structural differences explain almost all of them:

1. **Compute-to-bandwidth ratio & HBM capacity** (from `nanochat`'s own roofline table in [common.py](../nanochat/common.py#L380-L463)): An **NVIDIA H100 SXM** and a **Cloud TPU v6e** have nearly identical peak BF16 math (`989` vs. `918 TFLOP/s`), **but H100 SXM has more than 2× the HBM bandwidth (`3.35` vs. `1.638 TB/s`)** and **`80 GB` vs. `32 GiB` (`31.24 GiB` usable) of HBM**[^1][^3]. That gives TPU v6e a **`1.90×` steeper HBM ridge point** (`560.4 FLOP/byte` published / `577.96` in XProf vs. `295.2 FLOP/byte` on H100 SXM). Every extra byte of HBM traffic—FP32 logits, FP32 weight casts, embedding scatters, or transpose copies—hurts roughly twice as much on v6e relative to peak compute, while smaller HBM forces smaller micro-batches (`bs=4` instead of [runs/speedrun.sh](../runs/speedrun.sh#L67)'s `bs=16`, needing `ga=8` instead of `ga=2` to hit `524k` tokens/step).
2. **Execution & memory model**: PyTorch on CUDA executes fast, asynchronous **eager** kernel launches on independent CUDA streams (including a separate NCCL stream for collectives) over **pointer-addressed, mutable flat HBM** (where slicing just adds an offset and writing `tensor[i] = ...` is zero-copy). PyTorch on TPU (`torch_tpu`) lowers static graphs through **OpenXLA** into **hardware-tiled** memory layouts (`(8,128)(2,1)` for BF16) with **functional (immutable-by-default) tensor semantics**[^4][^8][^9]. Anything that relies on tiny eager launches, dynamic shapes, in-place mutation of slices, or mid-step CPU checks is cheap on GPU and expensive on TPU.

| `nanochat` Nuance | Why It Works Well (or Is Optimized) on GPU / H100 | Why It Is an Issue on TPU v6e | How We Handled It |
| :--- | :--- | :--- | :--- |
| **Unchunked FP32 `lm_head` + softcap + CE** (`gpt.py`) | `80 GB` HBM absorbs multi-GB logits (`4.0 GiB` raw / `14.0 GiB` peak graph on `d12 bs=16`); `3.35 TB/s` HBM streams them ~2× faster. | Ate `25.0%` (`43.0 ms`) of `d12 bs=16` time and `14.0 GiB` of `31.24 GiB` HBM; OOMed `d24 bs=8` (`34.66 GiB`). | **WS1** (`chunked_ce.py` `jax.lax.scan`, `C=2048`); future **WS14** Pallas kernel. |
| **FP32 stored weights with `.to(x.dtype)` in `Linear`** (`gpt.py:55–60`) | Clean alternative to `autocast`; at `bs=16` (`ga=2`) and `3.35 TB/s` HBM (with L2 cache reuse), reading 4-byte weights once per step is modest. | At `bs=4` (`ga=4–8`) and `1.638 TB/s`, re-reading `2.53 GiB` FP32 vs. `1.27 GiB` BF16 weights 4–8× per step and `all_gather`ing FP32 wastes BW and HBM. | **WS11** (BF16 `transformer.h` + sharded FP32 `master_params` & FP32 `acc_grads`). |
| **13+ separate embedding tables (`wte` + `value_embeds`)** (`gpt.py:235`) | High HBM bandwidth and parallel SM atomic-adds absorb random `scatter_add` gradients; NCCL queues 13 async `reduce_scatter`s cheaply on a side stream. | 0 counted FLOPs, hits the `1.90×` steeper HBM wall (`22.32 ms/rank` `scatter_custom_fusion` on `d24`), didn't offload to SparseCore via flags alone, plus `7.23 ms` of identity `[32768,1536]` copies. | **WS12b** (flags neutral); future `sparse_gather_backward` / `ga` consolidation. |
| **`(B, T, H, D)` attention layout** (`gpt.py:98–101`) | **Explicitly optimized for FA3** on Hopper: `QKV → attn → c_proj` uses zero-copy `.view()` with no transposes. | Splash and `tpu_causal_attn.py` expect `(B, H, T, D)` (putting `T, D` in the tiled minor axes); PyTorch transposes force HBM copies, and output retiling still costs `35.56 ms` (rk0) post-WS13. | **WS12c** (reverted); **WS13** (in-`jax_op` transposes); future native `(B,T,H,D)` output. |
| **Tile sizes: `pad_vocab_size_to=64`, `head_dim=128`, odd depths** (`gpt.py:198`) | GPU Tensor Cores and cuBLASLt align cleanly to multiples of `16`/`64` (see [fp8.py](../nanochat/fp8.py#L254-L255)); `128` is a full FA3/FP8 tile width. | v6e's MXU is **`256×256`**[^4][^9] (and Paged-RPA pads `H_kv` `6 → 8`, `+33.3%` KV traffic on `d12`). Sub-`256` widths (e.g., WS12c's `N=128` batched `einsum` or `d14/d18/d22/d26`) underfill the MXU. | **Phase 1** (`pad_vocab_size_to=256`); **WS12c** reverted back to `F.linear`. |
| **`SSSL` sliding-window attention (`window=512`)** (`gpt.py:49, 348–353`) | FA3's warp-specialized kernel skips masked-out blocks natively in both fwd and bwd, making `SSSL` strictly faster than `L`. | Splash `S` backward (`742.4 µs`) is *slower* than Splash `L` backward (`664.6 µs`) due to masking/slab overhead; Paged-RPA decode doesn't skip leading out-of-window blocks (`243.9` vs. `243.6 µs`). | **WS3** (2-slab `S` bwd); future banded `S`-layer strip kernel & `512` decode ring buffer. |
| **FP8 helpers (`fp8.py`)** | H100 cuBLASLt runs FP8 at `~2×` BF16, *requires* `_to_col_major()` on operand `B`, and handles `float64` `amax.double()` cheaply. | v6e has **1×** BF16 FP8 peak and runs **6–7× slower** due to `T(32,128) → T(8,128)` copies[^3][^5][^6]; `float64` is slow on TPU VPU and `_to_col_major()` fights XLA tiling[^5][^12]. | Disabled on v6e; preserved for **Phase 4** on TPU7x (Ironwood)[^11][^12]. |
| **Many tiny pointwise ops (`smear`, `RMSNorm`, RoPE, `ReLU²`, lambdas)** | TorchInductor/Triton fuses pointwise chains tightly; `3.35 TB/s` HBM and L2 cache absorb the rest (`295 FLOP/byte` ridge point). | Against v6e's `560–578 FLOP/byte` ridge point, XLA's `loop fusion`s take `84.90 ms` (`17.66%` of step, `95.6%` HBM-bound), incl. `8.04 ms` for bit-packed `u8` `ReLU²` masks. | Highest remaining post-WS13 share (fuse adjacent stages in future work). |
| **Eager Python loops, `94× .fill_()`, `loss / ga`, async `dist.*` hooks** (`optim.py`, `base_train.py`) | Microsecond async CUDA kernel launches + separate NCCL stream let Python orchestrate `grad_accum` and 3-phase `MuonAdamW` with natural overlap. | Each eager op becomes a separate PJRT/XLA launch (**785 modules/step** in WS1), and Python hooks cannot fire inside a compiled monolithic `gpt_bwd` graph. | **WS2** (packed `hparams`), **WS4** (compiled `ga`), **WS5–WS6** (compiled/fused opt), **WS12** (LHS + SC offload). |
| **In-place mutation & pointer-offset slicing** (`dataloader.py`, `engine.py`) | Flat pointer-addressed HBM makes `gpu_buffer.copy_(non_blocking=True)`, `k_cache[i, :, pos] = ...`, and `dev_buffer[B*T:]` zero-copy. | XLA's functional, tiled tensors make slicing emit eager `tt_jit_execute_as_strided` launches, async overwrite of `gpu_buffer` unsafe, and 5D `KVCache` slice mutation trigger **3 full-KV copies/step** (`14.64 ms` = `72.8%`). | **Phase 1** (per-batch transfer), **Phase 3** (per-layer 4D KV + `donate_argnums`), **WS9** (separate `cpu_inputs`/`cpu_targets`). |
| **Dynamic shapes, tiny D2H syncs & PyTorch disk cache** (`engine.py`, `loss_eval.py`, `core_eval.py`, `common.py`) | Eager decode slices `k_cache[:, :end_pos]` and runs `.any()` / `.tolist()` cheaply; `/tmp/torchinductor` keys cleanly on single-GPU code. | Every new sequence length triggers an XLA **recompilation**; every `.any()` / `.item()` / `.tolist()` drains the async queue (`1.38–1.39 ms/step` IDLE in decode); PyTorch's disk cache omitted TPU topology/`WORLD_SIZE`/`LIBTPU_INIT_ARGS`. | **Phase 2** (disable PyTorch disk caches, keep Tier-1/2), **Phase 3** (power-of-2 bucketing, branchless `torch.where`). |

> **Where TPU v6e works *in our favor***: The tradeoff cuts both ways. Once the optimizer lived inside XLA's graph, v6e's two **SparseCores** offloaded **69.0%** of exposed collectives in **WS12** with *zero* Python code changes (no FSDP2 rewrite needed). Its **127.94 MiB** on-chip VMEM let `WS13` stage whole attention heads double-buffered inside the chip (and gave `d12 bs=8 ga=2` an extra `+1.02 pp` residency win in **WS1**), and its **800 GB/s** dedicated ICI ran `tpu_dist` ZeRO-2 collectives natively across all 8 chips inside a single `32 GiB`-per-chip slice[^2][^3][^4].

---

## Part 2 — Meet Cloud TPU v6e & TorchTPU: A 5-Minute Mental Model

A single **Cloud TPU v6e (Trillium)** chip contains three distinct engines sitting next to a two-tier memory system[^1][^3][^4]:

| Component | v6e Specification | Plain-English Analogy |
| :--- | :--- | :--- |
| **TensorCore (2 MXUs)** | `256 × 256` systolic arrays; **918 TFLOP/s** BF16[^1][^3][^4] | The two giant stoves that do matrix multiplication blindingly fast—*if* fed full `256×256` pans. |
| **Vector & Scalar Units (VPU/SPU)** | `8 × 128` vector register (`VREG`) tile[^4][^9][^10] | Prep cooks handling softmax, `RMSNorm`, `exp`, `ReLU²`, and masks. |
| **2 SparseCores (SC0, SC1)** | 2 per chip (8-wide SIMD, observed via device properties)[^1][^3] | Dedicated delivery/lookup runners for embedding gathers/scatters—and, in **WS12**, offloading network collectives! |
| **HBM (main memory)** | **32 GiB** (`31.24 GiB` usable in XProf) at **1,638 GB/s** (`1,525.5 GiB/s`)[^1][^3] | The walk-in pantry: huge, holds the whole model, relatively slow to walk to. |
| **VMEM (on-chip scratchpad)** | **127.94 MiB** scoped (`131,008 KiB`)[^3][^4] | The cutting board right next to the stove: tiny, blazingly fast. |
| **ICI (inter-chip link)** | **800 GB/s** bidirectional per chip (`v6e-4`: `2×2`, `v6e-8`: `2×4`)[^2][^3] | Dedicated high-speed conveyor belts linking chips inside a slice. |

> **The Roofline Rule of Thumb**: Dividing peak compute by peak HBM bandwidth gives v6e's **HBM ridge point: `577.96 FLOP/byte`** (from XProf's `946.7 TFLOP/s` device peak ÷ `1,638 GB/s`, or `560.4 FLOP/byte` using the `918 TFLOP/s` published spec—nearly **2× higher** than H100 SXM's `295.2 FLOP/byte`, as noted in Section 1.4). In plain terms, every time you fetch 1 byte from HBM, you must perform roughly **578** math operations on it to keep the MXUs 100% busy. If you do fewer—like reading a giant tensor just to add `1`, cast FP32→BF16, or transpose its layout—you are **memory-bandwidth bound** and the MXUs sit idle. When we started Phase 3, `nanochat`'s whole-program ratio was only **`92.7–138.1 FLOP/byte`**—so MFU sat at `13%–21%` even though individual matmuls already ran at `54%–88%` MXU efficiency!

### Five Rules That Govern Every Optimization Below

1. **Compile big, static graphs (`torch.compile(..., backend="tpu", dynamic=False)`).** TorchTPU hands traced PyTorch graphs to the **OpenXLA** compiler[^8]. Running hundreds of tiny eager ops stalls the TPU waiting on Python; changing tensor shapes triggers slow recompilations.
2. **One process owns one chip.** Under `torch_tpu 0.3.0`, each `torchrun` worker calls `dist.init_process_group(backend="tpu_dist")` and binds to `torch.device("tpu")` (device index `0`; `torch.accelerator.device_count() == 1`)[^13][^14]. Always use `torch.accelerator.*` for availability/sync rather than `torch.tpu.synchronize()` (which raises `RuntimeError`)[^13].
3. **Align dimensions to `256` and guard against hidden layout copies.** XLA stores tensors in tiled hardware layouts (e.g., `(8,128)(2,1)` for BF16)[^4][^9]. Dimensions that aren't multiples of `256` waste part of the `256×256` MXU (and shrinking a matmul below `256`—as in **WS12c**—hurts badly). Meanwhile, an innocent `.transpose().contiguous()` forces a full HBM read + write just to rearrange tiles.
4. **Stay in `bfloat16` for bulk compute, `float32` for accumulation & optimizer state.** `bfloat16` is 2× smaller and ~`1.99×` faster than `float32` on v6e matmuls (`2048³`: `1.30 ms` vs. `2.59 ms`)[^6], while keeping the same exponent range as `float32` (so no `GradScaler` is needed). Avoid `float64` on the TPU VPU[^12].
5. **Drop to Pallas when XLA's generic fusion hits a wall.** **JAX Pallas** lets us write custom, tiled TPU kernels that explicitly orchestrate HBM ↔ VMEM DMA transfers and MXU/VPU math, wrapped back into PyTorch via `@torch.tpu.pallas.jax_op` (including `donate_argnums` to mutate buffers in place with zero copies)[^15].

---

## Part 3 — The MFU Journey at a Glance: Charts & Scorecard

### Figure 1: Incremental MFU Gains & Losses (`d24`, 1.38B)

![Nanochat d24 incremental MFU gains and losses across every workstream](figures/mfu_incremental_journey.png)

**How to read Figure 1**:
- **Panel A (Pure-Delta Waterfall)** starts at the Phase 3 4-chip baseline (`17.96%`), shows **only deltas** for every intermediate step—including `P3 Splash` (`+1.04 pp`), scaling `4 → 8` chips at `ga=1` (`-2.05 pp` collective overhead), every kept same-session gain through **WS13b** (`+1.54 pp`), batch scaling `262k → 524k` (`+1.70 pp`), and `+0.20 pp` net cross-session VM drift across 8 benchmark dates—and ends at the single final total bar (**`42.51%`** on `d24 L 524k`).
  - Notice the split between **configuration/batch changes** (blue: `WS1 ga 1→4` `+9.72 pp`, `WS1 SSSL→L` `+2.04 pp*`, `262k→524k` `+1.70 pp`) and **pure code/flag optimizations** (green: `P3 Splash` + `WS1 CE=2048` through `WS13b` total **`+12.94 pp`**—`+11.90 pp` on 8-chip `v6e-8`!).
- **Panel B (Same-Session Deltas)** shows *every* kept gain (solid green/blue)—including **WS13c's** `+3.74` (`d12`), `+5.54` (`d24 262k SSSL`), and `+6.05 pp` (`d24 524k SSSL`) jumps—alongside *every* negative regression and reverted/guarded probe (hatched red, **not** included in the final stack), each measured strictly against its own same-session baseline.

### Figure 1b: Default Speedrun (`d24 SSSL`, 1.38B) — Pure-Delta MFU Waterfall & Throughput Check

![Nanochat d24 SSSL default speedrun MFU waterfall and throughput comparison](figures/mfu_incremental_d24_sssl.png)

**Why a dedicated `d24 SSSL` chart matters**: Both NVIDIA's [runs/speedrun.sh](../runs/speedrun.sh#L67) and our Cloud TPU [runs/speedrun_tpu_v6e.sh](../runs/speedrun_tpu_v6e.sh#L70-L74) default to **`--depth=24 --window-pattern=SSSL`** (`18` sliding-window `S@512` layers + `6` full-context `L` layers, `524k` tok/step).
- **Panel A (Pure-Delta Waterfall)** tracks `d24 SSSL` from `17.96%` (`P3 Base`, `v6e-4`) through `P3 Splash` (`+1.04`), `4→8` chip scaling at `ga=1` (`-2.05`), `WS1 CE=2048` (`+0.60`), `WS1–WS7` (`+12.14` to `29.69%` at `524k`), `WS8–WS13b` (`+3.46` to `33.15%`, where WS13/13b accelerated only the `6/24` `L` layers), and finally **WS13c's banded `S`-layer Pallas kernel (`+6.05 pp`)** to **`39.20%` MFU (`869.56 ms`, `602.9k tok/s`)**.
- **Panel C (Throughput Reality Check)** resolves the `SSSL` vs. `L` FLOP-formula quirk: because `GPT.estimate_flops()` credits `d24 SSSL` with `4.775 GFLOP/tok` vs. `5.285 GFLOP/tok` for `d24 L` (`-9.65%`), **WS13c `d24 SSSL` now runs faster wall-clock (`602.9k tok/s` / `869.6 ms` at `524k`; `578.6k tok/s` / `453.1 ms` at `262k`) than WS13b `d24 L` (`590.7k tok/s` / `887.6 ms` at `524k`)** even though its reported MFU percentage (`39.20%`) sits below `d24 L`'s `42.51%`.

### Figure 2: Trajectory Across Model Sizes & What Dropped Under the Hood

![MFU trajectory across model sizes and d24 system bottlenecks](figures/mfu_models_and_bottlenecks.png)

Panel A compares all five tracked workloads (`d24 L 524k` at **`42.5%`**, `d24 L 262k` crossing the 40% target at **`40.8%`**, the default **`d24 SSSL 524k` speedrun** jumping to **`39.2%` / `602.9k tok/s`** in **WS13c**, `d32 L 524k` at **`35.2%`**, and `d12 SSSL 262k` jumping to **`25.4%` / `2.46M tok/s`** in **WS13c**). Panels B and C show the two mechanical stories behind `d24 262k`'s speedup: **exposed collective waits plunged from `118.9 ms` to `16.8 ms` (`20.5 ms` after WS13, `24.5 ms` after WS13b as shorter backward uncovered ~`4 ms` more of SC0 RS)** while XLA module launches dropped **`785 → 8` (`-99.0%`)**, and **peak HBM fell from `27.77 GiB` to `24.11 GiB`** (even absorbing WS6's `+4.34 GiB` fusion spike!).

### Master Workstream Scorecard

| Phase / WS | Date (Commit) | Primary Objective | Outcome | `d24` Same-Session Δ MFU | Headline Impact |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Phase 1** | Nov 20 (`eea86a9`) | Single-chip (`v6e-1`) bring-up | **Kept** | *bring-up* | `0` CPU partitions, `BF16`, `pad_vocab=256`, resume verified |
| **Phase 2** | Nov 20 (`eea86a9`) | 4-chip (`v6e-4`) distributed + cache fix | **Kept** | *bring-up* | `tpu_dist`, `0.00e+00` rank diff, disk-cache hazard fixed |
| **Phase 3** | Nov 26 (`c570f3d`) | Splash Attention, eval bucketing, donated KV decode | **Kept** | **`+1.04 pp`** (`v6e-4 SSSL`) | `d24 SSSL` `17.96→19.00%`; decode `20.8×` (`B=1`), `12.4k tok/s` (`B=64`) |
| **WS1** | Nov 26 (`c570f3d`) | Chunked `lm_head` + softcap + CE (`C=2048`) | **Kept** | **`+0.60 pp`** (code) / **`+9.72 pp`** (`ga 1→4`) | `d12 bs=16` HBM `-46.5%`; `d24 L 262k` reaches `29.31%` |
| **WS2** | Nov 30 (`177fdfb`) | Packed `hparams`, 0-copy Muon staging, `--log-every` | **Kept** *(2 probes reverted)* | **`+0.01 pp`** *(rej: `-0.80`, `-0.08`)* | Cuts `94×` `.fill_()` & ~`2.7 GiB/step` copies; enables WS5 |
| **WS3** | Dec 4 (`177fdfb`) | Splash `S`-layer 2-slab backward (`kv_dkv=1024`) | **Kept** *(1 probe reverted)* | *`S`-only* (`d12`: **`+0.11 pp`** / rej: `-0.18`) | 4-slab → 2-slab `dQ` on `S` layers (`640.7 µs/call`) |
| **WS4** | Dec 4 (`177fdfb`) | Compiled `grad_accum` fusion | **Kept** | **`+1.01 pp`** (`262k`) | Launches `785→119` (`-84.8%`), HBM `-4.36 GiB`, `add.2` → `0 ms` |
| **WS5** | Dec 7 (`8fd3126`) | Compiled in-graph `MuonAdamW.step()` | **Kept** | **`+0.15 pp`** (`262k`) | Launches `119→9`, exposed coll. `118.9→102.1 ms` |
| **WS6** | Dec 7 (`8fd3126`) | Fuse final micro-step + optimizer | **Kept** | **`+0.27 pp`** (`262k`, `log5`) | Launches `9→8`, `29.87%` (`30.00%` s10); enables WS12 |
| **WS7** | Dec 7 (`8fd3126`) | Scale to `524k` batch (`ga=8`) & `d32` | **Kept** *(config)* | **`+2.96 pp`** (`262→524k`) | `d24 524k L` `32.83%`; `d32` (`FUSED=0`) `30.17%` |
| **WS8** | Dec 8 (`25f3309`) | BF16 Muon `reduce_scatter` (wire only) | **Kept** *(bucket=8 rej.)* | **`+1.13 pp`** (`262k`) / **`+0.64 pp`** (`524k`) | Exposed coll. `-36.8%` (`102.1→64.6 ms`), HBM `-1.31 GiB` |
| **WS9** | Dec 8 (`25f3309`) | Zero-`as_strided` DL + async DL probe | **Kept** *(async opt-in)* | *neutral* (`d12` WS9+10: `-0.13 pp`) | Separate `cpu_inputs`/`cpu_targets`; async GIL-bound |
| **WS10** | Dec 8 (`25f3309`) | LLO static schedule audit + block sweeps | **Diagnostic** *(defaults kept)* | *audit* *(rej: `-0.10`, `-2.01`)* | Found Splash `2.3–2.5 MiB` & CE `2.52 MiB` VREG spills |
| **WS11** | Dec 10 (`25f3309`) | BF16 `transformer.h` weights + sharded FP32 masters | **Kept** | **`+1.66 pp`** (`262k`) / **`+1.39 pp`** (`524k`) | HBM `-2.12 GiB`; `d32` **`+2.13 pp`** (`33.03%`) |
| **WS12** | Dec 10 (`f0ec8ed`) | SparseCore collective offload + LHS (Bundle 2) | **Kept** *(guarded to `FUSED=1`)* | **`+1.70 pp`** (`262k`) / **`+0.92 pp`** (`524k`) | Exposed coll. **`-69.0%`** (`54.1→16.8 ms`), `91.71%` overlap |
| **WS12b** | Dec 11 (`fe60135`) | SC scatter offload & dual-SC AG flags | **Closed (neutral/rej.)** | `-0.09 pp` (`524k` AG, rej.) | `scatter_custom_fusion` didn't offload via flags alone |
| **WS12c** | Dec 11 (`fe60135`) | Direct `(B,H,T,D)` 4D `einsum` projections | **Reverted** | **`-1.87 pp`** (`262k`) / **`-1.81 pp`** (`524k`) | Split matmuls to `N=128` (half MXU width) |
| **WS12d** | Dec 11 (`9e0c099`) | Single-graph unrolled full-step `ga` loop | **Reverted** | **`-2.13 pp`** (`262k`) / `d12`: **`-1.89 pp`** | Monolithic VMEM/HBM pressure + lost DL overlap |
| **WS13** | Dec 14 (`958864a`) | Custom Pallas causal attention (`L` layers) | **Kept** | **`+3.83 pp`** (`262k`) / **`+4.41 pp`** (`524k`) | Attn **`-53.4%`** (`90.8→42.3 ms`), HBM `-1.18 GiB`, **`40.78%` MFU** |
| **WS13b** | Dec 16 (`056df2f`) | Native 3D `(B, T, H*D)` attention layout (`auto`) | **Kept** *(`H%8==0` → `bhtd`)* | **`+1.54 pp`** (`262k`) / **`+1.89 pp`** (`524k`) | 4D retiles **`-51.7%`**, `loop fusion` **`-26.7%`**, **`42.51%` MFU** |
| **WS13c** | Dec 17 *(this commit)* | Banded sliding-window `S`-layer Pallas kernel (`SSSL`) | **Kept** | `SSSL`: **`+5.54 pp`** (`262k`) / **`+6.05 pp`** (`524k`) | **`602.9k tok/s`** (`39.20%` MFU) on `d24 524k SSSL`; `d12`: **`+3.74 pp`** (`25.41%`) |

---

## Part 4 — Workstream-by-Workstream Breakdown

### Chapter A — Getting It Running Correctly (Phases 1–3)

#### Phase 1: Single-Chip Bring-Up (`v6e-1`)
- **Model anchor**: Device init (`common.py`), vocabulary padding (`gpt.py`), dataloader (`dataloader.py`), checkpointing (`checkpoint_manager.py`).
- **Objective**: Make a single TPU v6e chip run training, backward gradients, unit tests, and checkpoint resume with **zero CPU fallbacks** and zero `torch_xla`.
- **What we changed**:
  - Auto-imported `torch_tpu` when CUDA is absent, routed device detection and sync through `torch.accelerator.*`, defaulted `COMPUTE_DTYPE = torch.bfloat16`, and added v6e roofline entries (`918e12` FLOP/s, `1638e9` B/s, `32 GiB`)[^1][^3][^7][^13].
  - Switched `torch.compile` to `backend="tpu", dynamic=False` in `base_train.py` and `optim.py`[^8].
  - Raised `pad_vocab_size_to` from `64` → **`256`** to match v6e's `256×256` MXU[^9] (default `32,768` is already `128 × 256`; small toy vocabs like `300` pad to `512`).
  - Replaced `dataloader.py`'s persistent `gpu_buffer` (which mutated one buffer in place via `.copy_()` while prefetching—unsafe under async TPU execution) with fresh per-batch contiguous transfers.
  - Added recursive CPU staging for checkpoint save/load (`map_location="cpu"` then move to TPU) and guarded `torch.Generator(device=device)`.
- **Result**: `d4` smoke test ran with **`0` CPU partitions**, `95.8%` compile cache hit rate, `0` unbounded dynamic hits, steady-state `7.32–7.96 ms/step`, and clean save/resume (`20 → 22`).

#### Phase 2: 4-Chip Distributed Training (`v6e-4`) & the Stale-Cache Bug
- **Model anchor**: `MuonAdamW` distributed sync (`optim.py`), launcher (`runs/speedrun_tpu_v6e.sh`), and TorchTPU compiler caching (`common.py`).
- **Objective**: Scale cleanly to 4 chips (`ct6e-standard-4t`, `2×2` topology) with mathematically verified cross-rank parity.
- **What we changed**:
  - Initialized `dist.init_process_group(backend="tpu_dist")` with 1 process per core (every rank binds to `torch.device("tpu")`, calls `dist.barrier()`, and seeds via `torch.tpu.manual_seed_all(42)`)[^13][^14]. Verified `tpu_dist` natively supports `ReduceOp.AVG` (no manual division needed), and replaced `.get_future().wait()` with `work.wait()`.
  - Created [runs/speedrun_tpu_v6e.sh](../runs/speedrun_tpu_v6e.sh) to export slice topology from `python3 -m torch.tpu.distributed` plus `TORCH_TPU_DEVICES_PER_HOST` before `torchrun --standalone --nproc_per_node=4`[^14].
  - **Caught and fixed a nasty cache hazard**: Switching from 1 chip to 4 chips on the same VM crashed 3 of 4 ranks with `INVALID_ARGUMENT: ... total replica count: 1`. PyTorch's on-disk cache (`/tmp/torchinductor_<user>`) pickles compiled TPU executables without hashing `WORLD_SIZE`, topology, `XLA_FLAGS`, or `LIBTPU_INIT_ARGS`. `_disable_tpu_torch_disk_caches()` disables PyTorch's disk caches on TPU while keeping TorchTPU's own Tier-1 (in-process) and Tier-2 (`/dev/shm`) caches, which *do* hash those keys (`num_compilations = 0` on warm repeat runs).
- **Result**: 26-step 4-chip TPU vs. 1-rank CPU BF16 parity passed with **`0.00e+00` max cross-rank weight difference**; 4-chip `d12` toy smoke (256-vocab, `88.1M` params) hit `16.39%–16.68%` MFU (`815k–829k tok/s`).

#### Phase 3: Pallas Splash Attention, Eval Bucketing & Donated-KV Decode
- **Model anchor**: `CausalSelfAttention` (`flash_attention.py`), eval/RL scripts (`core_eval.py`, `chat_eval.py`, `chat_rl.py`), and `KVCache` / `forward_decode()` (`engine.py`, `gpt.py`).
- **Objective**: Make every remaining stage of `nanochat` (training with the real `32,768` vocab, SFT, eval, RL, and decode) fast and static-shape safe, then run our first XProf baseline.
- **What we changed**:
  - **Power-of-2 length bucketing** (`128, 256, 512, 1024, 2048`) in eval, RL, and `Engine` so variable-length prompts reuse 5 compiled graphs instead of recompiling on every length[^8].
  - **Pallas Splash Attention (`torch.tpu.ops.splash_sdpa`)** for training[^13][^15]. Naive PyTorch SDPA materializes dense masks and `T × T` intermediates; Splash tiles attention in VMEM and skips masked-out blocks. XProf showed `block = 1024` on `L` layers (`512` on `S` layers) was faster than the default `512` (`1.18×` fwd, `1.21×` bwd) because it cut backward `dQ` HBM reduction slabs in half (`2` vs. `4`).
  - **Buffer-donating KV-cache decode** (a huge inference win!). Initially, mutating `k_cache[i]` slices inside a stacked 5D `[n_layers, ...]` tensor caused XLA to make **3 full-KV-cache HBM copy passes every single decode step** (`14.64 ms/step` = `72.8%` of wall time at `B=32`!). Splitting the cache into **independent per-layer 4D tensors** passed through `GPT.forward_decode()` with buffer-donating `@torch.tpu.pallas.jax_op` (`donate_argnums`) let XLA update every cache slot *in place* with zero copies:
    - Paged-RPA (`ragged_paged_attention`, default ON): `12/12` aliased, **`14.64 → 0.00 ms`** KV copies, peak HBM **`7.58 → 3.89 GiB`**, **`617 tok/s` at `B=1` (`20.8×` vs. eager `30 tok/s`, `31.0%` MBU)** and `8,488 tok/s` at `B=64`.
    - Static-SDPA (`--no-paged-attention`): XProf caught that returning grouped `(K0..K11, V0..V11)` while `input_output_alias` expected interleaved `(K0, V0, ..., K11, V11)` left `3.55 ms/step` of permutation copies; a 2-line interleaved return fix gave `24/24` aliasing and **`9,293 tok/s` (`B=32`) / `12,404 tok/s` (`B=64`, `27.7%` MBU)**.
- **Result (`v6e-4`, production `32,768` vocab)**: Splash lifted `d12 bs=4 SSSL` `12.31% → 13.39%` (`+1.08 pp`; `bs=16` reached `16.05%` at `29.5–29.8 GiB` HBM), `d24 bs=4 SSSL` **`17.96% → 19.00%` (`+1.04 pp`)**, and `d24 bs=4 L` to **`21.19%`**. All 22 CORE tasks, `chat_eval`, `chat_sft --load-optimizer=1`, `chat_cli`, and `chat_rl` passed.
- **What the first XProf told us**: `d24 bs=8` OOMed (`34.66 > 31.24 GiB`) because of unchunked FP32 logits; on `d12 bs=16`, `lm_head` + CE alone took **`24.99%`** of step time (`43.0 ms`) and **`14.0 GiB`** HBM. That became WS1.

---

### Chapter B — Taming Memory & Python Overhead (Phase 3.5: WS1–WS4)

*(From WS1 onward, training moved to `wwoo-v6e-8`: 8 chips in a `2×4` topology.)*

#### WS1: Token-Chunked `lm_head` + Softcap + Cross-Entropy
- **Model anchor**: `GPT.forward()` output head (`gpt.py`) → new [nanochat/chunked_ce.py](../nanochat/chunked_ce.py).
- **Objective**: Stop materializing the entire `[B*T, 32768]` FP32 logit tensor at once.
- **What we changed**: Wrapped a rolled `jax.lax.scan` loop (`nanochat::chunked_lm_head_ce_fwd` / `bwd`, default `NANOCHAT_CHUNKED_CE_SIZE=2048` on TPU) inside `@torch.tpu.pallas.jax_op`. Instead of projecting all `32,768` tokens (`d12 bs=16`) or `8,192` tokens (`d24 bs=4`) simultaneously, it processes **2,048 tokens at a time** in an `O(1)`-memory XLA `while` loop, saving only the tiny 1D per-token `logsumexp` so the backward pass computes softmax probabilities elementwise without re-reducing over the 32k vocabulary.
- **Result (`v6e-8`, Nov 26)**:
  - `d12 bs=16 SSSL`: Peak HBM dropped **`-46.5%`** (`29.78 → 15.92 GiB`), `lm_head`+CE ran **`2.58×` faster** (`43.01 → 16.68 ms`), and MFU rose `15.26% → 17.84%` (**`+2.58 pp`**).
  - **Bonus VMEM win on `d12`**: Splitting `bs=16, ga=1` into `bs=8, ga=2` (same `262k` batch!) kept activations small enough to stay resident in fast VMEM instead of spilling to HBM—pushing `d12` to **`18.86%` (`+1.02 pp` more, `9.81 GiB` HBM, `-67.1%` vs. baseline)**.
  - `d24`: At `bs=4 ga=1 SSSL`, `CE=2048` gave `16.95% → 17.55%` (**`+0.60 pp`**). Switching `SSSL → L` moved reported MFU to `19.59%` (`+2.04 pp*`, step time `242.78 → 240.76 ms`), and raising `ga=1 → ga=4` (`262k` tok/step) amortized per-step collectives for **`+9.72 pp`** → **`29.31%` MFU** (`643.64 ms`, `27.77 GiB` HBM). *(Why didn't `d24 bs=8` fit? Chunked CE cleared the logit spike, but `19.10 GiB` of saved 24-layer activations at `bs=4` still doubles past `31.24 GiB` at `bs=8`.)*
- **Takeaway**: Smaller micro-batch + `ga=2` can *beat* larger micro-batch on TPU when it keeps tensors inside VMEM.

#### WS2: `MuonAdamW` Cleanup & Hyperparameter Packing *(Enabler)*
- **Model anchor**: `MuonAdamW` scalar updates and gradient staging (`optim.py`), logging (`base_train.py`).
- **Objective**: Clear eager scalar launches and redundant copies blocking optimizer compilation, and add async logging (`--log-every`).
- **What we changed**:
  - Replaced `94×/step` eager 0-D `.fill_()` scalar dispatches with **one** packed `(num_groups, 6)` H2D `hparams` buffer copied once per step.
  - Added zero-copy Muon staging when `len(params)` divides evenly by `world_size` (saving ~`2.7 GiB/step` of redundant copies on `d24`).
  - Added `--log-every` (e.g., `log5`) so `.item()` + `synchronize()` only stalls the TPU once every 5 steps instead of every step.
- **What we reverted**:
  - Creating per-param `torch.tensor(..., device="tpu")` scalars: **`-0.80 pp`** (`18.26% → 17.46%` on `d24 ga=1 L`, `+6.5–7.2 ms` of blocking H2D transfers).
  - Stacking 12 `value_embeds` tables along `dim=1` to coalesce collectives: **`-0.08 pp`** (`18.26% → 18.18%`, `+0.9 ms`—the strided `1.15 GiB` transpose copy cost more than the saved launches).
- **Result (Nov 30)**: Neutral on wall time (`+0.01 pp` on `d24 262k L`: `28.35% → 28.36%`; `+0.09 pp` on `d12`), **but crucial**: it also proved that Python backward hooks can't overlap `reduce_scatter` with a compiled monolithic `gpt_bwd` graph—setting up WS5.

#### WS3: Splash Attention `S`-Layer 2-Slab Backward
- **Model anchor**: Sliding-window `S` layers in `flash_attention.py`.
- **Objective**: Cut Splash backward's `dQ` HBM traffic on `S` layers (`512` window).
- **What we changed**: Raised `block_kv_dkv` from `512` → **`1024`** on `T >= 1024` `S` layers while keeping *forward* `block_q = block_kv = 512`. That switched backward's `dQ` reduction mask from 4 slabs (`s8[1,4,4]`) to **2 slabs** (`s8[1,4,2]`, `640.7 µs/call` vs. `679–687 µs`).
- **What we reverted**: Also raising *forward* `block_kv` to `1024` **lost `-0.18 pp`** on `d12 SSSL` (`18.30% → 18.12%`) because bigger forward blocks can no longer skip as many empty masked-out corners of the `512`-token window.
- **Result (Dec 4)**: **`+0.11 pp`** on `d12 SSSL` (`18.30% → 18.41%`, `-0.85 ms`). *(Doesn't affect all-`L` `d24` runs, which already used `1024`.)*

#### WS4: Compiled `grad_accum` Fusion
- **Model anchor**: The micro-step loop in [scripts/base_train.py](../scripts/base_train.py#L485-L508).
- **Objective**: Eliminate the hundreds of tiny eager XLA launches happening *between* micro-steps (`loss / ga`, `p.grad += g`).
- **What we changed**: Fused `forward + loss / ga + torch.autograd.grad + in-place a_.add_(g_)` into compiled `fullgraph=True` functions (`_tpu_micro_step_first` and `_tpu_micro_step_accum`, `NANOCHAT_TPU_COMPILED_GRAD_ACCUM=1`). Also microbenchmarked `apply_rotary_emb` (`slice + cat`: `0.259 ms`) against `torch.roll` (`0.639 ms`) and `view.flip` (`0.685 ms`) and kept the original untouched.
- **Result (Dec 4)**:
  - XLA module launches/step fell **`-84.8%`** on `d24` (`785 → 119`) and **`-68.1%`** on `d12` (`273 → 87`).
  - Eager `add.2` dropped from **`27.36 ms → 0.000 ms`**.
  - Peak HBM dropped **`-4.36 GiB`** on `d24` (`27.77 → 23.41 GiB`, `7.83 GiB` free!) and `-13.7%` on `d12` (`9.81 → 8.47 GiB`).
  - MFU rose **`+1.01 pp`** on `d24` (`28.48% → 29.49%` `log5`) and **`+1.10 pp`** on `d12` (`18.41% → 19.51%` `log5`).

---

### Chapter C — Compiling the Optimizer & Scaling Batch Size (Phase 3.6: WS5–WS7)

After WS4, XProf showed `118.9 ms` of exposed ZeRO-2 collectives and `115` tiny post-backward optimizer launches on `d24`. WS5 and WS6 pulled the entire optimizer—and then the final micro-step—into one compiled graph:

```mermaid
flowchart LR
    subgraph BEFORE["WS1 (785 XLA modules/step)"]
        B1["4x eager-wrapped micro-steps + loss/ga + eager add.2"] --> B2["115+ eager optimizer & dist.* launches"]
    end
    subgraph MID["WS4 (119 modules)"]
        M1["split0 + 3x split1 (compiled)"] --> M2["115 eager opt/comm launches"]
    end
    subgraph AFTER["WS6 -> WS13 (8 modules/step: 4 compute + 4 tiny as_strided)"]
        A1["split0 (micro 0)"] --> A2["split1 (micro 1)"] --> A3["split1 (micro 2)"] --> A4["split2 (micro 3 + MuonAdamW + SC-offloaded collectives)"]
    end
    BEFORE --> MID --> AFTER
```

#### WS5: Compiled In-Graph `MuonAdamW.step()`
- **Model anchor**: `MuonAdamW` (`optim.py`).
- **Objective**: Collapse `115` eager post-backward optimizer and `dist.*` launches into **1** compiled XLA graph.
- **What we changed**: Implemented `_run_tpu_step_in_graph` (`NANOCHAT_TPU_COMPILED_OPTIM=1`) using `torch.distributed._functional_collectives` (which XLA can see and schedule inside a graph), `@torch.tpu.distributed.spmd_safe` (so all 8 ranks trace the exact same single-partition executable), and a `rank_t` tensor index instead of Python `if rank == ...` branches. Kept full bidirectional `optim_*_rank{r}.pt` checkpoint compatibility.
- **Result (Dec 7)**: Launches fell `119 → 9` on `d24` (`-92.4%`) and `87 → 5` on `d12` (`-94.3%`). Exposed collectives dropped `118.91 → 102.10 ms` (`-14.1%`) on `d24` (`27.01 → 20.85 ms` on `d12`). MFU rose **`+0.15 pp`** on `d24` (`29.45% → 29.60%`) and **`+0.14 pp`** on `d12` (`19.58% → 19.72%`).

#### WS6: Fused Final Micro-Step + Optimizer *(Critical Enabler for WS12)*
- **Model anchor**: Last iteration of the `ga` loop in [scripts/base_train.py](../scripts/base_train.py#L509-L540).
- **Objective**: Let OpenXLA see the final backward pass and the optimizer's `reduce_scatter` calls inside the **same** graph so it can overlap communication with compute.
- **What we changed**: Fused micro-step `ga - 1` (`fwd + bwd + grad_accum`) directly with `MuonAdamW._run_tpu_step_in_graph` into `_tpu_micro_step_final_and_step` (`NANOCHAT_TPU_FUSED_FINAL_OPT=1`, pre-packing `hparams_dev` beforehand).
- **Result (Dec 7)**: Launches fell `9 → 8` (`d24`) / `5 → 4` (`d12`). MFU rose **`+0.27 pp`** on `d24` (`29.60% → 29.87%` `log5`; `30.00%` on step 10, `96.4%` duty cycle) and **`+0.16 pp`** on `d12` (`19.72% → 19.88%`), at a cost of **`+4.34 GiB`** stack HBM (`23.98 → 28.32 GiB` on `d24`).
- **The surprise**: Under default XLA flags, WS6 achieved **`0.0%`** backward-collective overlap! Why? Because Muon stacks all 24 layers' gradients before calling `reduce_scatter` (waiting for layer 0 to finish) and XLA kept collectives synchronous. Even so, **WS6 paid off hugely in WS12**, when SparseCore offload finally exploited that single fused graph. *(Also tested: `d12 bs=16 ga=1` single-graph full step scored `18.20%` vs. `19.88%` at `bs=8 ga=2`—confirming again that VMEM residency beats fewer launches on `d12`.)*

#### WS7: Scaling to `524k` Tokens/Step (`B_REF`) & First `d32` (2.82B) Runs
- **Model anchor**: Batch-size config in [runs/speedrun_tpu_v6e.sh](../runs/speedrun_tpu_v6e.sh).
- **Objective**: Match `nanochat`'s reference batch size (`524,288` tokens, `B_REF`) to halve the per-token cost of the once-per-step optimizer & collectives, and test a `2.819B`-parameter `d32` model.
- **Result (Dec 7)**:
  - `d24 bs=4 ga=8 L` (`524k`): **`+2.96 pp`** (`29.87% → 32.83%`, `1,149.27 ms`, `456,192 tok/s`).
  - `d24 bs=4 ga=8 SSSL` (`524k`): `29.69%` MFU (`1,148.08 ms`, `456,665 tok/s`—the same throughput as `L`, illustrating the FLOP-formula caveat!).
  - `d12 bs=8 ga=4 SSSL` (`524k`): **`+1.71 pp`** (`19.88% → 21.59%`, `2.09M tok/s`).
  - `d32 bs=2 ga=16 L` (`2.819B`, `524k`): OOMed with `FUSED_FINAL_OPT=1` (`32.16 > 31.24 GiB`), fit cleanly with `FUSED_FINAL_OPT=0` (WS5) at **`30.17%` MFU** (`2,762.65 ms`, `189,777 tok/s`).

---

### Chapter D — Shrinking Bytes, Offloading Collectives & Replacing Attention (Phases 3.7–3.8: WS8–WS13)

At `32.83%` MFU, two bottlenecks dominated `d24`: **exposed collectives (`102.1 ms`)** and **Splash Attention (`90.2 ms`)**, followed by layout copies (`49.4 ms`).

#### WS8: BF16 Muon Gradient `reduce_scatter`
- **Model anchor**: Muon collective path in `optim.py`.
- **Objective**: Cut Muon gradient network traffic in half without hurting optimizer accuracy.
- **What we changed**: Enabled `NANOCHAT_TPU_BF16_MUON_REDUCE_SCATTER=1`—casting Muon's 3 stacked gradient tensors to `bfloat16` right before `reduce_scatter_tensor`, then immediately upcasting the reduced shard back to `float32` for `momentum_buffer` (keeping FP32 optimizer checkpoints 100% unchanged).
- **What we rejected**:
  - **BF16 `reduce_scatter` on `lm_head` (AdamW)**: `test_optim_distributed.py` caught **`±0.04` near-zero sign-flip divergence** because `lm_head` uses AdamW with `eps = 1e-10`. Reverted—`lm_head` stays strictly FP32.
  - **Layer-bucketed Muon (`NANOCHAT_TPU_MUON_BUCKET_SIZE=8`)**: Tested splitting the stacked 24-layer tensors into smaller buckets of 8 layers; **lost `-0.30 pp`** (`31.84% → 31.54%`, `+5.7 ms`) under synchronous `spmd_safe` lowering. Kept default `0`.
- **Result (Dec 8)**: Exposed collectives fell **`-36.8%`** on `d24` (`102.11 → 64.58 ms`; Muon RS `52.16 → 20.65 ms`, `2.53×` faster) and `-31.3%` on `d12`, peak HBM dropped **`-1.31 GiB`** (`28.32 → 27.01 GiB`), and MFU rose **`+1.13 pp`** on `d24 262k` (`30.71% → 31.84%`) and **`+0.64 pp`** on `d24 524k` (`33.36% → 34.00%`).

#### WS9: Zero-`as_strided` TPU Dataloading
- **Model anchor**: `dataloader.py`.
- **Objective**: Remove eager `tt_jit_execute_as_strided` view launches caused by slicing `inputs` and `targets` out of a single `dev_buffer`, and evaluate background CPU prefetching.
- **What we changed**: Switched TPU staging to separate zero-storage-offset `cpu_inputs` and `cpu_targets` allocations. Added opt-in `NANOCHAT_TPU_ASYNC_DATALOADER=1` (bitwise-identical loss), **kept default `0`** after measuring `+0.3–1.3 ms` of Python GIL contention across 8 `torchrun` processes.
- **Result (Dec 8)**: Neutral (`d12` combined WS9+WS10 `CE=2048` read `20.75%` vs. `20.88%`, `-0.13 pp` noise). *(Caveat: 4 tiny `~8.4–8.7 µs` `tt_jit_execute_as_strided` modules still appear before each micro-step in WS13's `d24` trace—see Part 5.)*

#### WS10: LLO Static Schedule Audit *(Diagnostic Milestone)*
- **Model anchor**: Whole-step `d24` XProf trace with `--xla_xprof_register_llo_debug_info=true`.
- **Objective**: Look *inside* compiled TPU kernels (register pressure and spills) to decide whether flag tuning or custom Pallas kernels would unlock `40%` MFU.
- **What we found**:
  - **Splash Attention** spilled **`2.50 MiB`** (fwd, `peak VREG=64`) and **`2.30 MiB`** (bwd, `peak VREG=67`) out of vector registers into VMEM.
  - **`chunked_ce`**'s `multiply_convert_fusion.5` spilled **`2.52 MiB`** (`peak VREG=68`).
  - **`data formatting` `copy.*`** (`48.10 ms/rank`) had **`0` spills** (`VREG=4`, ~`95%` HBM BW)—already running at line rate, so only *eliminating* copies could speed it up.
  - Sweeping Splash/CE knobs confirmed existing defaults are at their local optimum: `block_kv_compute=256` was **`-0.10 pp`** (`31.84% → 31.74%`), and `block_q_dkv=256` **lost `-2.01 pp`** (`31.84% → 29.83%`, `+38 ms`).
- **Takeaway**: Config knobs were exhausted; the remaining attention and CE wins needed **custom Pallas kernels** (WS13 and WS14).

#### WS11: BF16 Model Weights + Sharded FP32 Master Weights
- **Model anchor**: `transformer.h` weights (`gpt.py`), `MuonAdamW.state` (`optim.py`), and `acc_grads` (`base_train.py`).
- **Objective**: Stop storing and broadcasting `transformer.h` weights in 4-byte `float32` when every matmul immediately casts them to 2-byte `bfloat16` (WS8 shrunk `reduce_scatter` in half; WS11 shrinks `all_gather` and every micro-step's weight reads in half!).
- **What we changed**: Enabled `NANOCHAT_TPU_BF16_WEIGHTS=1` with strict **mathematical equivalence guardrails**:
  1. Store live `transformer.h` matrices in `bfloat16` (for forward/backward and `all_gather`).
  2. Keep sharded **`1 / world_size` FP32 `master_params`** and FP32 optimizer states inside `MuonAdamW.state` so tiny `lr * update` steps are never rounded away; cast `master_params → bf16` once after each FP32 update.
  3. Keep gradient accumulation (`acc_grads`) in `float32` across all `ga` micro-steps, and keep `lm_head` and tiny scalars strictly in `float32`.
  4. Preserve full compatibility with legacy FP32 checkpoints (seeding `master_params` on resume).
- **Result (Dec 10)**:
  - Peak HBM dropped **`-2.12 GiB`** on `d24` (`27.01 → 24.89 GiB`); exposed collectives dropped `-16.2%` (`64.58 → 54.09 ms`; `all-gather` `20.28 → 13.76 ms`).
  - MFU rose **`+1.66 pp`** on `d24 262k` (`32.07% → 33.73%`), **`+1.39 pp`** on `d24 524k` (`34.00% → 35.39%`), **`+0.46 pp`** on `d12` (`20.94% → 21.40%`), and **`+2.13 pp`** on `d32` (`30.90% → 33.03%`, `-173.78 ms`!).
  - `d32` with `FUSED=1` dropped from `32.16` to **`31.80 GiB`**—just `0.56 GiB` short of fitting!
  - Loss parity: `d24 262k` step 0 identical (`10.397897`), step 19 diff `-0.000289`; `5/5` `test_optim_distributed.py` passed.

#### WS12: SparseCore Collective Offload + Latency-Hiding Scheduler (LHS)
- **Model anchor**: XLA compiler flags (`LIBTPU_INIT_ARGS`) applied to WS6's fused `split2` graph ([speedrun_tpu_v6e.sh](../runs/speedrun_tpu_v6e.sh#L57-L59)).
- **Objective**: Hide the remaining `54.09 ms` of exposed `reduce_scatter` and `all_gather` behind the final backward pass—*without* rewriting `nanochat` to FSDP2.
- **What we changed**: Tested 16 `--xla_tpu_*` flags accepted by `libtpu 0.0.53.1`. **Bundle 2** enables the **Latency-Hiding Scheduler (LHS)** plus **SparseCore collective offload** (including dual-SparseCore hierarchical `reduce_scatter`), letting v6e's otherwise mostly idle SparseCores (`0.45%` utilization!) execute network collectives while the TensorCore keeps crunching WS6's backward matmuls.
- **What we rejected / guarded**:
  - `Bundle 2` + `MUON_BUCKET_SIZE=8`: **`-0.31 pp`** vs. `bucket=0` (`35.39% → 35.08%`, `+4.70 ms`).
  - `Bundle 3` (TensorCore collective fusion): **`-0.08 pp`** vs. WS11 baseline (`33.69% → 33.61%`, `+1.31 ms`).
  - **`d32` with `FUSED_FINAL_OPT=0`**: **`-1.50 pp`** (`32.99% → 31.49%`, **`+120.54 ms`**) because without WS6's fused graph there is no backward pass inside the optimizer graph to overlap with, and LHS added scheduling overhead across `ga=16` non-collective micro-steps. Therefore `speedrun_tpu_v6e.sh` exports Bundle 2 **only** when `FUSED_FINAL_OPT=1`.
- **Result (Dec 10)**: Exposed TC collectives crashed **`-69.0%`** (`54.09 → 16.75 ms/rank`), `SC Vector Issue` rose `0.45% → 1.92%`, async overlap hit **`91.71%`**, and HW `Avg MXU Busy` crossed `40%` (`40.70%` rank 0). MFU jumped **`+1.70 pp`** on `d24 262k` (`33.69% → 35.39%`), **`+0.92 pp`** on `d24 524k` (`35.53% → 36.45%`, `506.5k tok/s`), and `+0.12 pp` on `d12` (`21.45%`). **Zero Python model code changed.**

#### WS12b, WS12c & WS12d: Three Negative Probes (Why We Always A/B Test)
Before authoring a custom attention kernel, we tested three intuitive low-effort ideas—and rejected all three:
- **WS12b (SparseCore scatter offload flags, *closed — neutral/reverted*)**: Embedding backward `scatter_custom_fusion` (`22.67 ms/rank`) did *not* offload via XLA flags alone (`532.89 ms`). Turning on dual-SC `all_gather` was neutral at `262k` and **`-0.09 pp`** slower at `524k` (`1,037.75` vs. `1,035.11 ms`, reverted).
- **WS12c (Native `(B, H, T, D)` 4D `einsum` projections, *reverted*)**: To skip `4×` per-layer `.transpose(1, 2).contiguous()` copies (`13.1 ms`), we projected directly with `torch.einsum("btc,hdc->bhtd")`. It **regressed `-1.87 pp` (`+29.8 ms`) at `262k` and `-1.81 pp` (`+54.4 ms`) at `524k`**! XLA lowered the 4D `einsum` to `H=12` batched matmuls of width **`N = 128`**—half of v6e's `256×256` MXU width—losing far more compute efficiency than the transpose copies saved.
- **WS12d (Single-graph unrolled full-step `ga` loop, *reverted*)**: Compiling *all* `ga=4` micro-steps + optimizer into one giant XLA graph **regressed `-2.13 pp` (`+34.30 ms`) on `d24`** and **`-1.89 pp` (`+12.16 ms`) on `d12`** due to monolithic VMEM/HBM scheduling pressure, LHS overhead on non-collective micro-steps, and losing CPU dataloader overlap between micro-steps.

#### WS13: Custom Pallas Causal Attention Kernel (`L` Layers) — Crossing 40% MFU
- **Model anchor**: Full-context `L` layers in `flash_attention.py` → new [nanochat/tpu_causal_attn.py](../nanochat/tpu_causal_attn.py) (warmed up in `gpt.py:220`).
- **Objective**: Replace Splash Attention (`90.78 ms/rank`, `17.04%` of step time) on full-causal `L` layers (`bfloat16`, MHA, `D=128`, `128 ≤ T ≤ 2048`, `T % 128 == 0`) with a faster custom Pallas kernel, keeping Splash for `S` layers, GQA, and other shapes.
- **How the kernel was built (`tpu-kernel-development`, slot `k02`)**: Across 4 iterations (`baseline_verified = null`, JAX primary; Setup 1b KB lookup returned `partial` with 5/8 remote URLs HTTP 403), paired fwd+bwd latency on `d24` `(4, 12, 2048, 128)` dropped from fixed Splash `L` baseline **`1.091138 ms`** → `0.877050 ms` (iter 1) → `0.603702 ms` (iter 2) → `0.526911 ms` (iter 3) → **`0.514836 ms` (iter 4, `2.1190×` paired / `2.1194×` vs. fixed baseline)**.
- **The surprise behind the speedup**: Based on WS10, we initially hypothesized that keeping `VREG ≤ 48` would drive the win. Standalone `k02/iter4` XProf proved the winner **still** peaks at `VREG = 67 / 66` with `6.93 / 9.08 MiB` static spills! Instead, the win came from:
  1. **Whole-head double-buffered VMEM staging** `(1, hp, T, D)` (`hp=3` fwd, `hp=2` bwd; `12.93 / 19.08 MiB` scoped `S(1)`), achieving zero mid-kernel `SyncWait`.
  2. **Single-shot `256`-wide causal strips** (`56.25%` live vs. Splash's `75%`), eliminating online-softmax rescaling overhead in forward and multi-slab `dQ` HBM reductions in backward.
  3. **Transposed-output MXU matmuls**, explicit `ds_t_sc` VMEM scratch, **MXU-augmented `[V^T; ones(16, T)]`** (fusing the softmax denominator sum directly into a matmul!), pre-scaling operands by `log2(e) / sqrt(D)`, and early `p_bf16` compression—reaching **`75.32%` active avg MXU busy** (`70.20%` dual-MXU).
- **The in-`jax_op` transpose trick**: Doing `(B, T, H, D) ↔ (B, H, T, D)` in PyTorch forced extra copies around the kernel (`1,579.3 µs` Splash → `858.0 µs` PyTorch transpose). Moving those transposes **inside** `@torch.tpu.pallas.jax_op` let XLA fold `v` and `do` transposes as zero-cost bitcasts into adjacent matmuls and `q`/`k` into QK-RMSNorm fusions—dropping standalone `d24` fwd+bwd to **`523.4 µs/call` (`3.018×` vs. Splash!)**, and **`1.729×–4.779×`** across unhoisted `N_STACK=8` cross-shape checks (`T = 128..2048`).
- **End-to-end 8-chip results (Dec 14, same-session A/B)**:
  - **`d24 524k L`**: `1,037.31 → 925.38 ms` (**`-111.93 ms`**, **`+4.41 pp`**, `36.37% →` **`40.78%` MFU**, **`566.6k tok/s`**).
  - **`d24 262k L`**: `531.28 → 479.49 ms` (**`-51.79 ms`**, **`+3.83 pp`**, `35.51% →` **`39.34%` MFU**, **`546.7k tok/s`**).
  - **`d24 262k SSSL`**: `534.18 → 520.04 ms` (`-14.14 ms`, **`+0.87 pp`**, `31.91% → 32.78%`—only the 6/24 `L` layers changed!).
  - **`d12 262k SSSL`**: `125.82 → 124.84 ms` (`-0.98 ms`, **`+0.17 pp`**, `21.55% → 21.72%`).
  - **`d32 524k L` (`FUSED=0`)**: `2,521.15 → 2,374.76 ms` (`-146.39 ms`, **`+2.04 pp`**, `33.07% →` **`35.10%` MFU**).
  - **Loss parity & tests**: Step-0 loss was identical across all 5 workloads (final-step diffs `-0.000801` to `+0.003228`); `26 passed, 10 skipped` in [test_attention_fallback.py](../tests/test_attention_fallback.py); `88/88` ranks logged `0` unbounded dynamic hits and `248/248` zero-CPU graph splits.
  - **8-rank XProf accounting (`-52.20 ms` mean step span)**: Attention dropped **`-48.49 ms`** (`90.78 → 42.29 ms`, `-53.4%`, `0` Splash calls remaining), `copy.* + copy-done` dropped **`-8.61 ms`** (`59.04 → 50.43 ms`), and exposed Muon `reduce-scatter` rose **`+3.74 ms`** (`8.21 → 11.95 ms`) simply because shorter backward compute uncovered slightly more of the 3 stacked `432 MiB` collectives (`-48.49 - 8.61 + 3.74 = -53.36 ms`, matching `-52.20 ms` within single-step `barrier-cores` skew). Peak HBM dropped **`-1.18 GiB`** (`25.29 → 24.11 GiB`, **`7.13 GiB` free**). *(Trace caveats: captured without LLO debug info [`LLO_DATA_ABSENT`] or step markers; whole-capture HW `Avg MXU Busy` reads `39.81%` unrescaled because it includes pre/post-step idle; XLA roofline `50.62%` is a lower bound because opaque custom calls carry `0` FLOPs/bytes in the roofline model.)*

#### WS13b: Native 3D `(B, T, H*D)` Attention Layout & the `H % 8` Guardrail
- **Model anchor**: [tpu_causal_attn.py](../nanochat/tpu_causal_attn.py), [flash_attention.py](../nanochat/flash_attention.py#L359-L530), and `split2` accumulation in [base_train.py](../scripts/base_train.py#L515-L520).
- **Objective**: Eliminate the **`35.56 ms`** attention-output 2-copy / 2-hop retile chain and probe the **`7.51 ms`** (`53` copies) of `[32768, 1536]` identity HBM copies exposed by WS13's XProf trace.
- **Why WS13 still retiled outputs**: WS13 emitted `out, dq, dk, dv` in 4D `(B, H, T, D){3, 2, 1, 0}` and bitcast-transposed them to `(B, T, H, D){3, 1, 2, 0}`—putting `T` physically between `H` and `D` so merging `(H, D) → C=1536` into `c_proj` / `dX` / `dW` required two copies per tensor plus a 2-hop `T(8,128) → T(4,128) → T(8,128)` retile into `dW` matmuls. Meanwhile, raw 4D `(B, T, H, D){3, 2, 1, 0}` pads `H=12 → 16` on `d24` (`33%` sublane padding waste).
- **What we changed**:
  - Added native **3D `(B, T, H*D)`** entry points (`attn_fwd_btd` / `attn_bwd_btd`, plus a `hybrid` probe) using `pl.BlockSpec((1, T, hp * D), lambda b, h: (b, 0, h))`—exact 128-lane slices with zero sublane padding, identical VMEM footprint, and **bitwise-identical (`torch.equal`)** outputs (`6/6` parity tests passing in [test_attention_fallback.py](../tests/test_attention_fallback.py), `33 passed, 10 skipped` on `v6e-8`).
  - Wired `NANOCHAT_TPU_CAUSAL_ATTN_LAYOUT=auto` to replace all `(B, T, H, D) ↔ (B, H, T, D)` transposes with zero-cost `(B, T, H, D) ↔ (B, T, H*D)` reshapes, and switched `split2` from `a_ + g_` to in-place `a_.add_(g_)`.
- **End-to-end 8-chip results (Dec 16, same-session A/B)**:
  - **`d24 524k L`**: `928.62 → 887.55 ms` (**`-41.07 ms`**, **`+1.89 pp`**, `40.62% →` **`42.51%` MFU**, **`590.7k tok/s`**), step-0 loss identical (`10.398250`), step-15 diff `+0.004024`.
  - **`d24 262k L`**: `480.43 → 462.24 ms` (**`-18.19 ms`**, **`+1.54 pp`**, `39.27% →` **`40.81%` MFU**, **`567.1k tok/s`**), step-0 loss identical (`10.397613`), step-19 diff `-0.000506`.
  - **The `d32` (`H=16`) surprise & `auto` guard**: On `d32` (`H=16`, `FUSED=0`), `btd` regressed `+110.79 ms` (`35.16% → 33.59%` MFU) because `H=16` is already a multiple of `8` (no sublane padding) and 32-layer strided-column DMA added overhead—so `auto` selects `btd` when `H % 8 != 0` (`d12`, `d24`) and `bhtd` when `H % 8 == 0` (`d32`), preserving `35.16%` MFU. (`hybrid` also regressed `+72–96 µs/layer` in block microbenchmarks.)
  - **8-rank XPlane accounting (`-20.30 ms` mean step span: `480.75 → 460.45 ms`, [p38_ws13b_btd_layout_xprof_report.md](./p38_ws13b_btd_layout_xprof_report.md))**: 4D attention-adjacent retiles plunged **`-51.7%`** (`35.56 → 17.17 ms`: all `out`/`dv` 4D copies eliminated, `768 → 192` copies; Hop-2 `[192,8,4,2048]` copies `432 → 239`), `reshape.*` dropped `1.89 → 0.32 ms`, `copy-done` dropped `5.35 → 3.33 ms`, and **`loop fusion` plunged `-22.67 ms` (`84.90 → 62.23 ms`, `-26.7%`)** as removing transposes simplified QK-norm/RoPE/residual fusions (`-3,655` TC `XLA Ops`/rank), while attention itself moved only `+0.86 ms` (`42.29 → 43.15 ms`). Meanwhile, `split2` `a_.add_(g_)` left all `53` identity `[32768,1536]` copies (`7.51 ms`) unchanged—proving they are structural to `scatter_custom_fusion` / SparseCore `all-gather` aliasing.

#### WS13c: Banded Sliding-Window `S`-Layer Pallas Strip Kernel (`SSSL` Default Speedrun)
- **Model anchor**: [tpu_causal_attn.py](../nanochat/tpu_causal_attn.py) and [flash_attention.py](../nanochat/flash_attention.py) (`NANOCHAT_TPU_CAUSAL_ATTN_WINDOW=1`).
- **Objective**: Extend WS13/WS13b's strip kernel to the **75% `S` layers** (`window = 512`) in `runs/speedrun_tpu_v6e.sh`'s default `--window-pattern=SSSL`, where Splash `S` (`1,063.9 µs/call`) was actually *slower* than Splash `L` (`1,019.4 µs`).
- **What we changed**:
  - Restricted each forward row-strip `[q0, q0 + 256)` to live keys `[max(0, q0 - W), q0 + 256)` and each backward column-strip `[k0, k0 + 256)` to live queries `[k0, min(T, k0 + 256 + W))`—cutting live `(q, k)` strip area from `56.25%` (`L`) to **`32.81%`** at `W = 512` (`41.7%` fewer FLOPs!).
  - Added split leading/trailing boundary masking (with exact bitwise `bf16` post-`exp2` zeroing on both sides of the band), exact first-touch `dq_t_acc` initialization (zero `zeros()` overhead), compact `(strip_b, max_qlen)` `ds_t_sc` VMEM scratch, and exact banded `pl.CostEstimate` across all 3 layout modes.
  - Verified **`39 passed, 10 skipped`** in [test_attention_fallback.py](../tests/test_attention_fallback.py) (including `W < strip_b`, `W == strip_b`, `d24`/`d32` `S@512`, dual-sided `+100` overflow spikes, and exact bitwise zero-leakage outside the window).
- **End-to-end 8-chip results (Dec 17, same-session A/B)**:
  - **Standalone `S@512` attention block (`QKV + Norm + Attn + c_proj`)**: Splash `2,260.2 µs` → **Pallas `btd` `1,472.0 µs/layer`** (**`-788.2 µs/layer`**, `1.535×` faster whole block!).
  - **`d24 524k SSSL` (default speedrun)**: `1,028.33 → 869.56 ms` (**`-158.77 ms`**, **`+6.05 pp`**, **`+18.26%` tok/s**, **`39.20%` MFU**, **`602.9k tok/s`**—breaking 600k tok/s and beating `d24 L`'s `590.7k tok/s`!).
  - **`d24 262k SSSL`**: `531.26 → 453.09 ms` (**`-78.17 ms`**, **`+5.54 pp`**, **`+17.25%` tok/s**, **`37.62%` MFU**, **`578.6k tok/s`**).
  - **`d12 262k SSSL`**: `125.13 → 106.73 ms` (**`-18.40 ms`**, **`+3.74 pp`**, **`+17.24%` tok/s**, **`25.41%` MFU**, **`2.46M tok/s`**).
  - Step-0 loss was identical across all 3 workloads (final-step diffs `+0.000610` to `+0.001697`), with `0/8` unbounded dynamic hits and `0` CPU splits across all 6 runs.

#### Probe #4 & WS13d: Dual-SparseCore `all_gather` + Fused 3D-Native RoPE & QK-RMSNorm (`41.19%` SSSL / `44.50%` L!)
- **Model anchor**: [runs/speedrun_tpu_v6e.sh](../runs/speedrun_tpu_v6e.sh#L58), new [nanochat/tpu_rope_norm.py](../nanochat/tpu_rope_norm.py), [flash_attention.py](../nanochat/flash_attention.py), and `CausalSelfAttention.forward` in [gpt.py](../nanochat/gpt.py#L94-L115).
- **Objective**: (1) Re-check `NANOCHAT_TPU_MUON_BUCKET_SIZE=8` and Dual-SparseCore `all_gather` post-WS13c, and (2) eliminate the remaining `17.17 ms` of 4D post-RoPE `dq`/`dk` copies and half-lane `(..., 64)` RoPE splits by keeping Q/K/V, VE, RoPE, QK-RMSNorm, and attention **100% in 3D `(B, T, H*128)`**.
- **What we changed**:
  - **Probe #4**: Confirmed `MUON_BUCKET_SIZE=8` still regresses (`+5.45 ms` / `-0.45 pp` on `SSSL`, `+5.84 ms` / `-0.51 pp` on `L`; kept `0`), while `--xla_tpu_use_single_sparse_core_for_all_gather_offload=false` gave a clean **`-1.81 ms` (`+0.15 pp` at `262k`)** with bit-identical `loss19` and was enabled in `runs/speedrun_tpu_v6e.sh`.
  - **WS13d (`tpu_rope_norm.py` + `NANOCHAT_TPU_3D_ATTN=1`)**: Authored a fused 3D Pallas kernel operating on contiguous `(1, BT, H*128)` tiles using in-register `pltpu.roll(..., 64, axis=1)` (100% 128-lane VPU utilization, zero 4D `(B, T, 12, 128)` sublane padding), exploiting RoPE orthogonality (`||RoPE(x)|| == ||x||`) so backward reuses attention's saved `y` + tiny `rstd` instead of saving pre-RoPE `q`/`k`, and routed directly into 3D `tpu_causal_attn_btd_3d`.
- **End-to-end 8-chip results (Dec 17, `44 passed, 10 skipped` in [test_attention_fallback.py](../tests/test_attention_fallback.py))**:
  - **`d24 524k SSSL` (default speedrun)**: `869.56 →` **`827.63 ms`** (**`-41.93 ms`**, **`+1.99 pp`**, **`41.19%` MFU**, **`633.5k tok/s`**—crossing 41% MFU!).
  - **`d24 524k L`**: `887.55 →` **`847.94 ms`** (**`-39.61 ms`**, **`+1.99 pp`**, **`44.50%` MFU**, **`618.3k tok/s`**).
  - **`d24 262k SSSL` (same-session 4D vs 3D A/B)**: `451.35 →` **`438.29 ms`** (**`-13.06 ms`**, **`+1.13 pp`**, **`38.89%` MFU**, **`598.1k tok/s`**).
  - **`d24 262k L` (same-session 4D vs 3D A/B)**: `460.62 →` **`447.42 ms`** (**`-13.20 ms`**, **`+1.21 pp`**, **`42.16%` MFU**, **`585.9k tok/s`**).
  - **`d12 262k SSSL`**: `106.73 →` **`95.67 ms`** (**`-11.06 ms`**, **`+2.94 pp`**, **`28.35%` MFU**, **`2.74M tok/s`**).
  - Step-0 compile time also fell **`-12.6 to -15.0 s`** (`109.0 → 96.4 s` on `SSSL`, `111.0 → 96.0 s` on `L`), with identical step-0 loss and `< 0.0005` step-19 diff.

#### WS13e: Deferred `ga` Embedding Backward Scatter Consolidation (`43.08%` SSSL / `46.27%` L!)
- **Model anchor**: `emb_out_list` in [gpt.py](../nanochat/gpt.py) and `NANOCHAT_TPU_DEFERRED_EMB_SCATTER` in [base_train.py](../scripts/base_train.py).
- **Objective**: Cut the `22.54 ms` `scatter_custom_fusion` + `5.43 ms` pre-scatter `[32768, 1536]` identity copies across `d24`'s 13 embedding tables (`wte` + 12 `value_embeds`).
- **What we tested & changed**:
  - **Rejected `torch.tpu.ops.sparse_gather_backward`**: Standalone Zipfian BPE benchmarking across 13 `[32768, 1536]` tables showed `sparse_gather_backward` was *slower* than `F.embedding` backward (`5.062` vs. `4.743 ms` zero-init; `7.933` vs. `7.488 ms` into `acc`).
  - **Consolidated `ga` scatters**: Stopped `torch.autograd.grad` at the 13 `(B, T, C)` embedding outputs during micro-steps `0 .. ga-2` (zeroing out `(ga - 1) × 13` scatters and `[32768, 1536]` pre-scatter copies) and ran **one** consolidated `embedding_dense_backward` per table over all `ga × B × T` tokens inside the final fused micro-step (`split2`). Auto-gated to `3 <= ga <= 8` after `d12 ga=2` regressed `+1.86 ms` (`-0.54 pp`) because `2×` `cat` equals full table size.
- **End-to-end 8-chip results (Dec 17, same-session A/B)**:
  - **`d24 524k SSSL` (default speedrun)**: `829.14 →` **`791.40 ms`** (**`-37.74 ms`**, **`+1.96 pp`**, **`43.08%` MFU**, **`662.5k tok/s`**—`l0` identical, `l15` diff `+0.000142`!).
  - **`d24 524k L`**: `847.94 →` **`815.41 ms`** (**`-32.53 ms`**, **`+1.77 pp`**, **`46.27%` MFU**, **`643.0k tok/s`**).
  - **`d24 262k SSSL`**: `438.92 →` **`425.47 ms`** (**`-13.45 ms`**, **`+1.23 pp`**, **`40.06%` MFU**, **`616.1k tok/s`**—even `262k SSSL` crossed 40% MFU!).
  - **`d24 262k L`**: `448.54 →` **`434.48 ms`** (**`-14.06 ms`**, **`+1.36 pp`**, **`43.42%` MFU**, **`603.3k tok/s`**).

#### WS13f: NUMA-Aligned Per-Rank CPU Pinning (Host-Gap Ablation)
- **Model anchor**: `compute_init()` in [common.py](../nanochat/common.py#L315-L343) (`NANOCHAT_TPU_PIN_CPU=1`).
- **What we tested**: On `wwoo-v6e-8` (`180` EPYC cores, 2×90 sockets), we ablated NUMA-aligned per-rank CPU pinning (`22` disjoint cores/rank, ranks `0–3` on Socket 0 and `4–7` on Socket 1) vs. a standalone zero-GIL subprocess pipe dataloader.
- **Result (Dec 17)**:
  - **NUMA CPU pinning alone (`pin=1`)** delivered **`-2.47 to -3.27 ms`** on `d24 524k SSSL` (**`788.76 ms`**, **`43.22%` MFU**, **`664.7k tok/s`**, `0.47 ms` step-to-step spread, bit-identical loss `7.809208`), **`-4.07 ms`** on `d24 524k L` (**`811.58 ms`**, **`46.49%` MFU**, **`646.0k tok/s`**), and `-0.42 ms` on `d12 262k SSSL`.
  - **Subprocess pipe dataloader (`mp=1`)** added `+1.5–2.0 ms` over `pin` alone (the TPU execution queue at `ga=8` already hides sync `next(train_loader)`) and was reverted, keeping only the zero-risk 28-line CPU pinning in `common.py`.

#### WS14: Fused Pallas Linear + Softcap + Online-Softmax Cross-Entropy (`43.97%` SSSL / `47.42%` L / `30.11%` d12!)
- **Model anchor**: New [nanochat/tpu_chunked_ce.py](../nanochat/tpu_chunked_ce.py) wired into [nanochat/chunked_ce.py](../nanochat/chunked_ce.py) (`NANOCHAT_TPU_PALLAS_CE=1`).
- **Objective**: Eliminate `[2048, 32768]` HBM logit (`268 MB`) and `d_raw` (`134 MB`) materialization, `num_chunks` `dw_accum` HBM read-modify-writes, WS10's `2.52 MiB` VREG spill, and the duplicate `lm_head.weight` `f32→bf16` cast in backward.
- **What we built**: 2D `(BN=1024, BV=1024/2048)` tiled Pallas fwd (online-softmax + target compare in VMEM) and bwd (`BV=2048, sub_v=512` VMEM-resident `dw_acc` written once per vocab shard + donated `dx` accumulation, reusing `w_act` from forward). Standalone parity hit `1.9e-6` (`loss/lse`), `3e-8` (`dx`), and `1.8e-10` (`dw`), and **`21/21`** tests passed in [test_chunked_ce.py](../tests/test_chunked_ce.py).
- **End-to-end 8-chip results (Dec 17, same-session A/B)**:
  - **`d24 524k L`**: `811.16 →` **`795.60 ms`** (**`-15.56 ms`**, **`+0.91 pp`**, **`47.42%` MFU**, **`659.0k tok/s`**—under 800 ms!).
  - **`d24 524k SSSL` (default speedrun)**: `790.22 →` **`775.23 ms`** (**`-14.99 ms`**, **`+0.83 pp`**, **`43.97%` MFU**, **`676.3k tok/s`**).
  - **`d24 262k SSSL`**: **`416.82 ms`** (**`40.89%` MFU**, **`628.9k tok/s`**).
  - **`d12 262k SSSL`**: `95.19 →` **`90.07 ms`** (**`-5.12 ms`**, **`+1.62 pp`**, **`30.11%` MFU**, **`2.91M tok/s`**—crossing 30% MFU!).

#### Full End-to-End Default `d24 SSSL` Speedrun (`wwoo-v6e-8`, Dec 17)
- **What we ran**: The full default `runs/speedrun_tpu_v6e.sh` pipeline (`--depth=24 --window-pattern=SSSL --target-param-data-ratio=8 --device-batch-size=4 --total-batch-size=524288`, `NPROC_PER_NODE=8`, commit `f8fe4c0`, W&B run `v6e-8-d24-sssl-speedrun-20261217-1626`) from BPE tokenizer training through `base_train`, `base_eval`, `chat_sft`, and the full `chat_eval` suite.
- **One real-world bug caught at step 2,000**: Our initial launch hit a `NameError: name 'emb_out_list' is not defined` inside `GPT.forward_decode()` when step 2,000 triggered `--sample-every=2000` autoregressive decode sampling (WS13e's `edit_file` had replaced a duplicate `value_embeds` line in both `forward()` and `forward_decode()`). We fixed it in commit `f8fe4c0`, verified `9 passed, 1 skipped` in [tests/test_engine.py](../tests/test_engine.py), and relaunched cleanly (`job-20261217052736-7d08be`).
- **End-to-end outcome (`exit_code: 0`, total wall time `3h 51m 36s`)**:
  - **`base_train` (`11,136` steps)**: Finished in **`160.38 min` (`2h 40m 23s`)** at rock-steady **`~773.3 ms/step`** (**`678.0k tok/s`**, **`~44.08%` BF16 MFU** from step 800 through step 11,136). Validation BPB fell smoothly from `3.1689` (step 0) → `0.8365` (2k) → `0.8050` (4k) → `0.7701` (6k) → `0.7438` (8k) → `0.7233` (10k) → **`0.715351`** (11,136), while CORE climbed `0.1803` (2k) → `0.1915` (4k) → `0.2212` (6k) → `0.2418` (8k) → `0.2551` (10k) → **`0.2654`** (11,136).
  - **`base_eval`**: `train bpb: 0.714443`, `val bpb: 0.712606`, full `base_eval` **CORE: `0.2543`**.
  - **`chat_sft` (`932` steps)**: Finished in **`12.49 min`** at **`~812 ms/step`** (**`645.6k tok/s`**, **`~41.98%` MFU**); Validation BPB dropped `0.4389` → **`0.2712`**.
  - **Full `chat_eval`**: **ARC-Easy `62.96%`** (`1496/2376`), **ARC-Challenge `50.43%`** (`591/1172`), **MMLU `36.63%`** (`5143/14042`), **HumanEval `13.41%`** (`22/164`), **GSM8K `2.58%`** (`34/1319`), and **`ChatCORE: 0.2320`**.

---

## Part 5 — Where the Time Goes Now & What's Next

On a post-WS13b `d24 bs=4 ga=4 L` step (`460.45 ms` 8-rank mean), **half** of wall time is now productive dense matrix multiplication—up from under a fifth on Phase 3's `d12` baseline:

| Bucket | Share of `460.45 ms` | 8-Rank Mean | What It Is |
| :--- | ---: | ---: | :--- |
| **`convolution fusion`** *(baseline math)* | **49.69%** | `228.80 ms` | Productive dense matmuls (`QKV/O`, `MLP`, `chunked_ce` matmuls, Muon Newton-Schulz). |
| **`loop fusion`** | **13.51%** | `62.23 ms` | Elementwise & reduction ops (down **`-22.67 ms` / `-26.7%`** after WS13b removed 4D attention transposes). |
| **`data formatting` + `copy-done`** | **11.28%** *(rk0)* | `51.94 ms` *(rk0)* | `48.61 ms` `data formatting` + `3.33 ms` `copy-done`: `17.17 ms` remaining post-RoPE `dq`/`dk` 4D+Hop-2 copies, `9.85 ms` `f32[4,2048,1536]`, `~6.79 ms` `bf16[4,2048,1536]`, `7.51 ms` structural `[32768,1536]` identity copies. |
| **WS13b Pallas attention (`btd`)** | **9.37%** | `43.15 ms` | `causal_attn_fwd` `16.02 ms` + `causal_attn_bwd` `27.14 ms` (96 calls each; `+0.86 ms` vs. `bhtd`). |
| **Exposed TC collectives** | **5.33%** *(rk0)* | `24.53 ms` *(rk0)* | `async-done (OFFLOAD_COLLECTIVE)`: shorter backward in WS13b uncovered ~`4 ms` more of the 3 serialized SC0 Muon RS. |
| **`scatter_custom_fusion`** | **4.90%** | `22.54 ms` | Embedding & `value_embeds` backward scatters (`13` `[32768,1536]` tables × 4 micro-steps, 100% HBM-bound on TC). |
| **`while` (`chunked_ce`) & misc** | **5.92%** | `~27.26 ms` | `chunked_ce` loop overhead, non-fusion elementwise (`3.58 ms`), `OFFLOAD_GATHER` waits (`2.06 ms`), `dynamic-update-slice` (`1.12 ms`), host gaps. |

### Highest-Leverage Next Steps

*(See Section 5.12 of [torchtpu_v6e_porting_report.md](./torchtpu_v6e_porting_report.md#512-identified-optimization-opportunities--follow-up-catalog-post-ws13) for the complete catalog, including decode levers and low-priority kernel notes.)*

1. **WS15 (`d32`-only) — Re-test `FUSED_FINAL_OPT=1` + Bundle 2 *without* remat**: Pre-WS13 `d32` missed by only `0.56 GiB` (`31.80 > 31.24 GiB`), and WS13 saved `1.18 GiB` on `d24`—`d32` may now fit without activation checkpointing (projected `35.16% → ~36.7%–37.2%` MFU).
2. **Remaining host gaps & `as_strided` cleanup**: Isolate and remove the 4 tiny `~8.4–8.7 µs` `tt_jit_execute_as_strided` dispatches preceding each micro-step, and re-profile post-WS14 `d24` with XProf step markers to measure the new `loop fusion` / `data formatting` breakdown.
3. **Decode & Phase 4 (Ironwood)**: In decode, three Phase 3 levers remain (fusing a multi-step on-device decode loop to cut `1.38–1.39 ms/step` host sync, `512`-token ring buffers / active-page windows for `S` layers, and pre-casting remaining FP32 eval weights to BF16). In Phase 4 on **TPU7x (Ironwood)**, port `nanochat/fp8.py` by replacing `amax.double()` (line 97) with `float32`, bypassing `_to_col_major()` / `go_fp8.t().contiguous()`, and verifying `torch._scaled_mm` lowering[^11][^12].

---

## Part 6 — Six Takeaways & Glossary

### Six Practical Lessons for TPU Porting

1. **Enabler workstreams are worth doing even at `+0.01 pp`.** WS2 (`+0.01 pp`), WS5 (`+0.15 pp`), and WS6 (`+0.27 pp`) looked modest alone—and WS6 even cost `+4.34 GiB` HBM—yet together they unlocked WS8 (`+1.13 pp`), WS11 (`+1.66 pp`), and WS12 (`+1.70 pp`).
2. **Profile first; expect your hypothesis to be wrong half the time.** WS10 said Splash spilled registers, yet WS13's winning kernel still spilled registers (`VREG=67/66`) and won via VMEM staging and `256`-wide strip geometry. WS12c looked like a free `13.1 ms` win and *lost* `29.8 ms`.
3. **Respect the `256×256` MXU and VMEM residency.** Cutting `d12` micro-batch `16 → 8` (`ga=2`) gained `+1.02 pp` by staying in VMEM; cutting matmul width `1536 → 128` (WS12c) lost `-1.87 pp`.
4. **Separate config/metric changes from code changes.** Switching `SSSL → L` added `+2.04 pp` to reported MFU without speeding up tokens/sec, and scaling `ga` added `+9.72 pp` by amortizing fixed step costs. Keeping those separate tells you what actually got faster.
5. **Always run same-session A/B comparisons.** Cross-day VM drift (`-0.96 pp` to `+0.84 pp`) is larger than several real optimizations (WS3, WS5, WS6).
6. **Keep narrow FP32 guardrails and test them.** Moving Muon gradients and `transformer.h` weights to BF16 saved gigabytes and milliseconds with `~1e-3` loss parity—while the exact same trick on `lm_head` (`eps=1e-10`) broke numerical parity in `test_optim_distributed.py` and was caught immediately.

### Glossary

- **`all_gather` / `reduce_scatter` / `all_reduce`**: Multi-chip **collective** operations. `all_reduce` sums/averages a tensor so every chip gets the full result; `reduce_scatter` averages *and* splits it so each chip gets `1/N`; `all_gather` concatenates everyone's `1/N` shards back into the full tensor.
- **`bfloat16` (BF16) vs. `float32` (FP32)**: 16-bit vs. 32-bit floating-point numbers. BF16 keeps FP32's wide dynamic range (exponent bits) with fewer precision (mantissa) bits—2× smaller and ~2× faster on TPU MXUs, though tiny optimizer updates still need FP32.
- **Buffer donation (`donate_argnums`)**: Telling XLA "I won't read this input tensor again; overwrite its memory in place for the output" (`input_output_alias`), avoiding full-tensor HBM copies (crucial for KV-cache decode).
- **Gradient accumulation (`ga`)**: Running `ga` smaller micro-steps, summing their gradients, and doing only 1 optimizer/collective update to simulate a larger batch size without running out of HBM.
- **HBM (High Bandwidth Memory)**: Main off-chip accelerator memory (`32 GiB` nominal / `31.24 GiB` usable, `1,638 GB/s` on v6e).
- **ICI (Inter-Chip Interconnect)**: High-speed links directly connecting TPU chips (`800 GB/s` bidirectional per chip on v6e).
- **KV cache**: Stored key and value vectors from prior tokens during autoregressive generation so the model doesn't recompute them on every new token.
- **LHS (Latency-Hiding Scheduler)**: An OpenXLA compiler pass that reorders instructions to start async work (like collectives or memory transfers) early and hide its latency behind math.
- **MBU / MFU**: Model Bandwidth Utilization (% of peak HBM bandwidth used—key for decode) and Model FLOPs Utilization (% of peak compute used—key for training).
- **MXU (Matrix Multiply Unit)**: TPU's `256×256` systolic-array hardware dedicated to matrix multiplication.
- **OpenXLA**: The ahead-of-time/just-in-time compiler backend that lowers PyTorch graphs (via TorchTPU) into optimized TPU executables.
- **Pallas**: JAX's kernel language for writing custom tiled TPU (or GPU) kernels with explicit control over VMEM DMA transfers and MXU/VPU ops.
- **Roofline / Ridge point**: A performance model comparing compute speed against memory bandwidth; the ridge point (`peak FLOP/s ÷ peak HBM B/s ≈ 578 FLOP/byte` on v6e) is the minimum math per byte needed to saturate compute.
- **SparseCore (SC)**: Specialized secondary processor on TPU v6e (2 per chip) designed for irregular gathers/scatters and—via XLA flags—offloaded collectives.
- **VMEM / VREG spill**: VMEM is fast on-chip scratchpad memory (`127.94 MiB` scoped on v6e); when a kernel holds more live intermediate values than fit in the VPU's vector registers (`VREG`s), the compiler "spills" extras out to VMEM and reloads them later.
- **ZeRO-2**: A distributed training pattern where optimizer states (and averaged gradient slices) are sharded `1/N` across `N` chips while full weights are kept during forward/backward.

---

## References & Provenance

Public TPU hardware, runtime, and software specifications are sourced from the `tpu-knowledge-base` index, local knowledge-base pages (`~/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0.dev202611120702/data/tpu-knowledge-base/pages/`), and official `google-pytorch/torch_tpu` / JAX Pallas documentation (matching [torchtpu_v6e_porting_report.md](./torchtpu_v6e_porting_report.md)):

[^1]: Cloud TPU v6e (Trillium) documentation: https://docs.cloud.google.com/tpu/docs/v6e (via `tpu-knowledge-base` entry `v6e` and `hw/v6e/overview.md`).
[^2]: Cloud TPU VM system architecture documentation: https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm (via `tpu-knowledge-base` entry `tpu` and `hw/v6e/overview.md`).
[^3]: Local KB page `hw/v6e/overview.md` (citing https://docs.cloud.google.com/tpu/docs/v6e, https://docs.cloud.google.com/tpu/docs/tpu7x, and https://docs.jax.dev/en/latest/pallas/tpu/details.html).
[^4]: Local KB page `hw/v6e/memory-buffers.md` (citing https://docs.cloud.google.com/tpu/docs/v6e, https://docs.jax.dev/en/latest/pallas/tpu/details.html, and https://openxla.org/xla/tiled_layout).
[^5]: Local KB page `xla-8bit-layout-copies.md` (citing https://openxla.org/xla/tiled_layout and https://docs.cloud.google.com/tpu/docs/v6e).
[^6]: Local KB pages `v6e-measured-matmul-quantization.md` and `v6e-measured-attention-serving.md` (empirical v6e-1 measurements on `torch 2.13.0`, `jax 0.11.2`, `libtpu 0.0.46`; citing https://github.com/google-pytorch/torch_tpu/blob/main/docs/getting-started.md).
[^7]: Local KB page `cuda-api-stripping-and-runtime.md` (citing https://github.com/google-pytorch/torch_tpu/blob/main/docs/getting-started.md and https://docs.pytorch.org/docs/2.11/accelerator.html).
[^8]: Local KB page `playbook-static-shapes-and-tracing.md` (citing https://github.com/google-pytorch/torch_tpu/blob/main/docs/compiler.md and https://github.com/google-pytorch/torch_tpu/blob/main/docs/architecture.md).
[^9]: Local KB page `padding.md` (citing https://docs.jax.dev/en/latest/pallas/tpu/matmul.html, https://docs.jax.dev/en/latest/pallas/tpu/details.html, and https://openxla.org/xla/tiled_layout).
[^10]: Local KB page `kernel-optimization-index.md` (citing https://docs.cloud.google.com/tpu/docs/v6e and https://docs.jax.dev/en/latest/pallas/tpu/details.html).
[^11]: Local KB pages `hw/v7x/overview.md` and `hw/v7x/memory-buffers.md` (citing https://docs.cloud.google.com/tpu/docs/tpu7x and https://github.com/openxla/xla/blob/main/docs/tiled_layout.md).
[^12]: Local KB page `precision_ladder.md` (citing https://docs.cloud.google.com/tpu/docs/tpu7x and https://docs.cloud.google.com/tpu/docs/v6e; TPU7x `torch._scaled_mm` FP8 lowering pending on-device verification in Phase 4).
[^13]: TorchTPU API Reference: https://github.com/google-pytorch/torch_tpu/blob/main/docs/api_reference.md (verified alongside `torch_tpu 0.3.0`).
[^14]: TorchTPU Distributed Support & Launch Environment Guides: https://github.com/google-pytorch/torch_tpu/blob/main/docs/distributed_support.md and https://github.com/google-pytorch/torch_tpu/blob/main/docs/internals/distributed-launch-environment.md.
[^15]: TorchTPU Pallas & Splash Attention documentation (`torch.tpu.ops.splash_sdpa`, `torch.tpu.pallas.jax_op`, `donate_argnums`) and JAX Pallas TPU docs (via `kernel-attention.md`, `v6e-measured-attention-serving.md`, https://docs.jax.dev/en/latest/pallas/tpu/details.html, and https://github.com/google-pytorch/torch_tpu/blob/main/docs/api_reference.md).
