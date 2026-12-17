"""
Train model. From root directory of the project, run as:

python -m scripts.base_train

or distributed as:

torchrun --nproc_per_node=8 -m scripts.base_train

If you are only on CPU/Macbook, you'll want to train a much much smaller LLM. Example:
python -m scripts.base_train --depth=4 --max-seq-len=512 --device-batch-size=1 --eval-tokens=512 --core-metric-every=-1 --total-batch-size=512 --num-iterations=20
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import gc
import json
import time
import math
import argparse
from dataclasses import asdict
from contextlib import contextmanager

import wandb
import torch
import torch.distributed as dist

from nanochat.gpt import GPT, GPTConfig, Linear
from nanochat.optim import MuonAdamW, _spmd_safe_decorator
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit, tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, print_banner, get_base_dir, autodetect_device_type, get_peak_flops, get_tpu_device_name, COMPUTE_DTYPE, COMPUTE_DTYPE_REASON, is_ddp_initialized, create_tpu_profiler, tpu_bf16_weights_enabled
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.checkpoint_manager import save_checkpoint, load_checkpoint
from nanochat.loss_eval import evaluate_bpb
from nanochat.engine import Engine
from nanochat.flash_attention import HAS_FA3, USE_FA3, USE_SPLASH, USE_TPU_CAUSAL_ATTN
from scripts.base_eval import evaluate_core
print_banner()

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="Pretrain base model")
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|tpu|cpu|mps (empty = autodetect)")
# FP8 training
parser.add_argument("--fp8", action="store_true", help="enable FP8 training (requires H100+ GPU)")
parser.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["rowwise", "tensorwise"], help="FP8 scaling recipe: tensorwise (faster, recommended) or rowwise (more accurate but slower)")
# Model architecture
parser.add_argument("--depth", type=int, default=20, help="depth of the Transformer model")
parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
parser.add_argument("--head-dim", type=int, default=128, help="target head dimension for attention")
parser.add_argument("--max-seq-len", type=int, default=2048, help="max context length")
parser.add_argument("--window-pattern", type=str, default="SSSL", help="sliding window pattern tiled across layers: L=full, S=half context (e.g. 'SSL')")
# Training horizon (only one used, in order of precedence)
parser.add_argument("--num-iterations", type=int, default=-1, help="explicit number of optimization steps (-1 = disable)")
parser.add_argument("--target-flops", type=float, default=-1.0, help="calculate num_iterations to reach target_flops (-1 = disable)")
parser.add_argument("--target-param-data-ratio", type=float, default=12, help="calculate num_iterations to maintain data:param ratio (Chinchilla=20, -1 = disable)")
# Optimization
parser.add_argument("--device-batch-size", type=int, default=32, help="per-device batch size. good number to reduce to 16,8,4,... if you OOM on VRAM.")
parser.add_argument("--total-batch-size", type=int, default=-1, help="total batch size in tokens. decent numbers are e.g. 524288. (-1 = auto-compute optimal)")
parser.add_argument("--embedding-lr", type=float, default=0.3, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=float, default=0.008, help="learning rate for unembedding parameters (Adam)")
parser.add_argument("--weight-decay", type=float, default=0.28, help="cautious weight decay for the Muon optimizer (for weights)")
parser.add_argument("--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)")
parser.add_argument("--scalar-lr", type=float, default=0.5, help="learning rate for scalars (resid_lambdas, x0_lambdas)")
parser.add_argument("--warmup-steps", type=int, default=40, help="number of steps for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR as fraction of initial LR")
parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)")
# Evaluation
parser.add_argument("--eval-every", type=int, default=250, help="evaluate val bpb every N steps (-1 = disable)")
parser.add_argument("--eval-tokens", type=int, default=80*524288, help="number of tokens to evaluate val loss on")
parser.add_argument("--core-metric-every", type=int, default=2000, help="evaluate CORE metric every N steps (-1 = disable)")
parser.add_argument("--core-metric-max-per-task", type=int, default=500, help="examples per task for CORE metric")
parser.add_argument("--sample-every", type=int, default=2000, help="sample from model every N steps (-1 = disable)")
parser.add_argument("--save-every", type=int, default=-1, help="save checkpoints every N steps (-1 = only at end)")
parser.add_argument("--log-every", type=int, default=1, help="sync device and log step metrics every N steps (1 = every step; >1 enables async step pipelining on TPU)")
# Output
parser.add_argument("--model-tag", type=str, default=None, help="override model tag for checkpoint directory name")
args = parser.parse_args()
user_config = vars(args).copy()  # for logging
# -----------------------------------------------------------------------------
# Compute init and wandb logging

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
if device_type == "cuda":
    synchronize = torch.cuda.synchronize
    get_max_memory = torch.cuda.max_memory_allocated
    gpu_device_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
elif device_type == "tpu":
    synchronize = torch.accelerator.synchronize
    get_max_memory = lambda: 0
    tpu_device_name = get_tpu_device_name()
    gpu_peak_flops = get_peak_flops(tpu_device_name)
    print0(f"TPU: {tpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    synchronize = lambda: None
    get_max_memory = lambda: 0
    gpu_peak_flops = float('inf')  # MFU not meaningful for CPU/MPS
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat", name=args.run, config=user_config)

# Flash Attention status
using_fa3 = USE_FA3
if using_fa3:
    print0("✓ Using Flash Attention 3: efficient, new and awesome.")
elif USE_TPU_CAUSAL_ATTN and device_type == "tpu":
    suffix = " (with Splash Attention fallback for sliding-window/other shapes)" if USE_SPLASH else ""
    print0(f"✓ Using custom Pallas causal attention on TPU{suffix}.")
elif USE_SPLASH and device_type == "tpu":
    print0("✓ Using Pallas Splash Attention (torch.tpu.ops.splash_sdpa) on TPU.")
else:
    print0("!" * 80)
    if HAS_FA3 and COMPUTE_DTYPE != torch.bfloat16:
        print0(f"WARNING: Flash Attention 3 only supports bf16, but COMPUTE_DTYPE={COMPUTE_DTYPE}. Using PyTorch SDPA fallback")
    else:
        print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback")
    print0("WARNING: Training will be less efficient without FA3")
    if args.window_pattern != "L":
        print0(f"WARNING: SDPA has no support for sliding window attention (window_pattern='{args.window_pattern}'). Your GPU utilization will be terrible.")
        print0("WARNING: Recommend using --window-pattern L for full context attention without alternating sliding window patterns.")
    print0("!" * 80)

# -----------------------------------------------------------------------------
# Tokenizer will be useful for evaluation and also we need the vocab size to init the model
tokenizer = get_tokenizer()
token_bytes = get_token_bytes(device=device)
vocab_size = tokenizer.get_vocab_size()
print0(f"Vocab size: {vocab_size:,}")

# -----------------------------------------------------------------------------
# Initialize the Model

def build_model_meta(depth):
    """Build a model on meta device for a given depth (shapes/dtypes only, no data)."""
    # Model dim is nudged up to nearest multiple of head_dim for clean division
    # (FA3 requires head_dim divisible by 8, and this guarantees head_dim == args.head_dim exactly)
    base_dim = depth * args.aspect_ratio
    model_dim = ((base_dim + args.head_dim - 1) // args.head_dim) * args.head_dim
    num_heads = model_dim // args.head_dim
    config = GPTConfig(
        sequence_len=args.max_seq_len, vocab_size=vocab_size,
        n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=model_dim,
        window_pattern=args.window_pattern,
    )
    with torch.device("meta"):
        model_meta = GPT(config)
    return model_meta

# Build the model, move to device, init the weights
model = build_model_meta(args.depth) # 1) Build on meta device (only shapes/dtypes, no data)
model_config = model.config
model_config_kwargs = asdict(model_config)
print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
model.to_empty(device=device) # 2) All tensors get storage on target device but with uninitialized (garbage) data
model.init_weights() # 3) All tensors get initialized

# If we are resuming, overwrite the model parameters with those of the checkpoint
base_dir = get_base_dir()
output_dirname = args.model_tag if args.model_tag else f"d{args.depth}" # e.g. d12
checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
resuming = args.resume_from_step != -1
_legacy_fp32_muon_weights: dict[str, torch.Tensor] | None = None
if resuming:
    print0(f"Resuming optimization from step {args.resume_from_step}")
    model_data, optimizer_data, meta_data = load_checkpoint(checkpoint_dir, args.resume_from_step, device, load_optimizer=True, rank=ddp_rank)
    model.load_state_dict(model_data, strict=True, assign=True)
    del model_data # free up this memory after the copy
    if tpu_bf16_weights_enabled(device_type):
        if any(p.dtype != torch.bfloat16 for p in model.transformer.h.parameters()):
            _legacy_fp32_muon_weights = {
                name: p.detach().cpu() for name, p in model.transformer.h.named_parameters()
            }
            model.transformer.h.to(dtype=torch.bfloat16)
    elif device_type == "tpu":
        if any(p.dtype == torch.bfloat16 for p in model.transformer.h.parameters()):
            model.transformer.h.to(dtype=torch.float32)

# -----------------------------------------------------------------------------
# FP8 training initialization and management (this has to be done before torch.compile)

# Convert Linear layers to Float8Linear if --fp8 is set
if args.fp8:
    if device_type != "cuda":
        print0("Warning: FP8 training requires CUDA, ignoring --fp8 flag")
    else:
        # our custom fp8 is simpler than torchao, written for exact API compatibility
        from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training
        # from torchao.float8 import Float8LinearConfig, convert_to_float8_training
        import torch.nn as nn

        # Filter: dims must be divisible by 16 (FP8 hardware requirement) large enough
        def fp8_module_filter(mod: nn.Module, fqn: str) -> bool:
            if not isinstance(mod, nn.Linear):
                return False
            if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
                return False
            if min(mod.in_features, mod.out_features) < 128:
                return False
            return True

        fp8_config = Float8LinearConfig.from_recipe_name(args.fp8_recipe)
        num_linear = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
        convert_to_float8_training(model, config=fp8_config, module_filter_fn=fp8_module_filter)
        num_fp8 = sum(1 for m in model.modules() if 'Float8' in type(m).__name__)
        num_skipped = num_linear - num_fp8
        print0(f"✓ FP8 training enabled ({args.fp8_recipe} scaling) - converted {num_fp8}/{num_linear} linear layers, skipped {num_skipped} (too small)")

# Context manager to temporarily disable FP8 so that model evaluation remains in BF16
@contextmanager
def disable_fp8(model):
    """Temporarily swap Float8Linear modules with nn.Linear for BF16 evaluation.

    CastConfig is a frozen dataclass, so we can't mutate scaling_type. Instead,
    we swap out Float8Linear modules entirely and restore them after.
    """
    import torch.nn as nn

    # Find all Float8Linear modules and their locations
    fp8_locations = []  # list of (parent_module, attr_name, fp8_module)
    for name, module in model.named_modules():
        if 'Float8' in type(module).__name__:
            if '.' in name:
                parent_name, attr_name = name.rsplit('.', 1)
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                attr_name = name
            fp8_locations.append((parent, attr_name, module))

    if not fp8_locations:
        yield  # No FP8 modules, nothing to do
        return

    # Swap Float8Linear -> Linear (our custom class that casts weights to match input dtype)
    # Use device="meta" to avoid VRAM spike - the weight tensor will be swapped in afterwards
    for parent, attr_name, fp8_module in fp8_locations:
        linear = Linear(
            fp8_module.in_features,
            fp8_module.out_features,
            bias=fp8_module.bias is not None,
            device="meta",  # Use meta device to avoid unnecessary VRAM allocation
            dtype=fp8_module.weight.dtype,
        )
        linear.weight = fp8_module.weight  # share, don't copy
        if fp8_module.bias is not None:
            linear.bias = fp8_module.bias
        setattr(parent, attr_name, linear)

    try:
        yield
    finally:
        # Restore Float8Linear modules
        for parent, attr_name, fp8_module in fp8_locations:
            setattr(parent, attr_name, fp8_module)

# -----------------------------------------------------------------------------
# Compile the model

orig_model = model # original, uncompiled model, for saving raw model state_dict and for inference/evaluation (because the shapes may change shape)
compile_kwargs = {"backend": "tpu"} if device_type == "tpu" else {}
model = torch.compile(model, dynamic=False, **compile_kwargs) # the inputs to model will never change shape so dynamic=False is safe

# -----------------------------------------------------------------------------
# Scaling laws and muP extrapolations to determine the optimal training horizon, batch size, learning rates, weight decay.

# Get the parameter counts of our model
param_counts = model.num_scaling_params()
print0(f"Parameter counts:")
for key, value in param_counts.items():
    print0(f"{key:24s}: {value:,}")
num_params = param_counts['total']
num_flops_per_token = model.estimate_flops()
print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

# 1) Use scaling laws to determine the optimal training horizon in tokens
# The compute-optimal models satisfy the Tokens:Params ratio of --target-param-data-ratio (derived experimentally via scaling laws analysis).
# We've already initialized the model so we have Params. Optimal Tokens is now simply target-param-data-ratio * Params
def get_scaling_params(m):
    # As for which params to use exactly, transformer matrices + lm_head gives cleanest scaling laws (see dev/LOG.md Jan 27, 2026)
    params_counts = m.num_scaling_params()
    scaling_params = params_counts['transformer_matrices'] + params_counts['lm_head']
    return scaling_params
num_scaling_params = get_scaling_params(model)
target_tokens = int(args.target_param_data_ratio * num_scaling_params) # optimal tokens for the model we are about to train

# Our reference model is d12, this is where a lot of hyperparameters are tuned and then transfered to higher depths (muP style)
d12_ref = build_model_meta(12) # creates the model on meta device
D_REF = args.target_param_data_ratio * get_scaling_params(d12_ref) # compute-optimal d12 training horizon in tokens (measured empirically)
B_REF = 2**19 # optimal batch size at d12 ~= 524,288 tokens (measured empirically)

# 2) Now that we have the token horizon, we can calculate the optimal batch size
# We follow the Power Lines paper (Bopt ∝ D^0.383), ref: https://arxiv.org/abs/2505.13738
# The optimal batch size grows as approximately D^0.383, so e.g. if D doubles from d12 to d24, B should grow by 2^0.383 ≈ 1.3x.
total_batch_size = args.total_batch_size # user-provided override is possible
if total_batch_size == -1:
    batch_size_ratio = target_tokens / D_REF
    predicted_batch_size = B_REF * batch_size_ratio ** 0.383
    total_batch_size = 2 ** round(math.log2(predicted_batch_size)) # clamp to nearest power of 2 for efficiency
    print0(f"Auto-computed optimal batch size: {total_batch_size:,} tokens")

# 3) Knowing the batch size, we can now calculate a learning rate correction (bigger batch size allows higher learning rates)
batch_lr_scale = 1.0
batch_ratio = total_batch_size / B_REF # B/B_ref
if batch_ratio != 1.0:
    # SGD: linear scaling with batch size is standard (not used in nanochat)
    # AdamW: sqrt scaling is standard: η ∝ √(B/B_ref)
    # Muon: we will use the same scaling for Muon as for AdamW: η ∝ √(B/B_ref) (not studied carefully, assumption!)
    batch_lr_scale = batch_ratio ** 0.5 # η ∝ √(B/B_ref)
    print0(f"Scaling LRs by {batch_lr_scale:.4f} for batch size {total_batch_size:,} (reference: {B_REF:,})")

# 4) Knowing the batch size and the token horizon, we can now calculate the appropriate weight decay scaling
# We adopt the T_epoch framework from https://arxiv.org/abs/2405.13698
# Central idea of the paper is that T_epoch = B/(η·λ·D) should remain constant.
# Above, we used learning rate scaling η ∝ √(B/B_ref). So it's a matter of ~10 lines of math to derive that to keep T_epoch constant, we need:
# λ = λ_ref · √(B/B_ref) · (D_ref/D)
# Note that these papers study AdamW, *not* Muon. We are blindly following AdamW theory for scaling hoping it ~works for Muon too.
weight_decay_scaled = args.weight_decay * math.sqrt(total_batch_size / B_REF) * (D_REF / target_tokens)
if weight_decay_scaled != args.weight_decay:
    print0(f"Scaling weight decay from {args.weight_decay:.6f} to {weight_decay_scaled:.6f} for depth {args.depth}")

# -----------------------------------------------------------------------------
# Initialize the Optimizer (combined MuonAdamW: Muon for matrix params, AdamW for rest)
optimizer = model.setup_optimizer(
    # AdamW hyperparameters
    unembedding_lr=args.unembedding_lr * batch_lr_scale,
    embedding_lr=args.embedding_lr * batch_lr_scale,
    scalar_lr=args.scalar_lr * batch_lr_scale,
    # Muon hyperparameters
    matrix_lr=args.matrix_lr * batch_lr_scale,
    weight_decay=weight_decay_scaled,
)

if resuming:
    optimizer.load_state_dict(optimizer_data)
    del optimizer_data
    if _legacy_fp32_muon_weights is not None:
        fp32_by_id = {
            id(p): _legacy_fp32_muon_weights[name]
            for name, p in orig_model.transformer.h.named_parameters()
            if name in _legacy_fp32_muon_weights
        }
        optimizer.seed_muon_master_params(fp32_by_id, ddp_rank, ddp_world_size)
        _legacy_fp32_muon_weights = None

# -----------------------------------------------------------------------------
# GradScaler for fp16 training (bf16/fp32 don't need it — bf16 has the same exponent range as fp32)
scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# -----------------------------------------------------------------------------
# Initialize the DataLoaders for train/val
dataloader_resume_state_dict = None if not resuming else meta_data["dataloader_state_dict"]
train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len, split="train", device=device, resume_state_dict=dataloader_resume_state_dict)
build_val_loader = lambda: tokenizing_distributed_data_loader_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len, split="val", device=device)
x, y, dataloader_state_dict = next(train_loader) # kick off load of the very first batch of data

# -----------------------------------------------------------------------------
# Calculate the number of iterations we will train for and set up the various schedulers

# num_iterations: either it is given, or from target flops, or from target data:param ratio (in that order)
assert args.num_iterations > 0 or args.target_param_data_ratio > 0 or args.target_flops > 0
if args.num_iterations > 0:
    # Override num_iterations to a specific value if given
    num_iterations = args.num_iterations
    print0(f"Using user-provided number of iterations: {num_iterations:,}")
elif args.target_flops > 0:
    # Calculate the number of iterations from the target flops (used in scaling laws analysis, e.g. runs/scaling_laws.sh)
    num_iterations = round(args.target_flops / (num_flops_per_token * total_batch_size))
    print0(f"Calculated number of iterations from target FLOPs: {num_iterations:,}")
elif args.target_param_data_ratio > 0:
    # Calculate the number of iterations from the target param data ratio (the most common use case)
    num_iterations = target_tokens // total_batch_size
    print0(f"Calculated number of iterations from target data:param ratio: {num_iterations:,}")
else:
    raise ValueError("No training horizon specified")
total_tokens = total_batch_size * num_iterations # the actual number of tokens we will train for
print0(f"Total number of training tokens: {total_tokens:,}")
print0(f"Tokens : Scaling params ratio: {total_batch_size * num_iterations / num_scaling_params:.2f}") # e.g. Chinchilla was ~20
print0(f"Total training FLOPs estimate: {num_flops_per_token * total_tokens:e}")

# Learning rate schedule (linear warmup, constant, linear warmdown)
def get_lr_multiplier(it):
    warmup_iters = args.warmup_steps
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    if it < warmup_iters:
        return (it + 1) / warmup_iters
    elif it <= num_iterations - warmdown_iters:
        return 1.0
    else:
        progress = (num_iterations - it) / warmdown_iters
        return progress * 1.0 + (1 - progress) * args.final_lr_frac

# Momentum scheduler for Muon optimizer (warms up to 0.97, warms down to 0.90 during LR warmdown)
def get_muon_momentum(it):
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    warmdown_start = num_iterations - warmdown_iters
    if it < 400:
        frac = it / 400
        return (1 - frac) * 0.85 + frac * 0.97
    elif it >= warmdown_start:
        progress = (it - warmdown_start) / warmdown_iters
        return 0.97 * (1 - progress) + 0.90 * progress
    else:
        return 0.97

# Weight decay scheduler for Muon optimizer (cosine decay to zero over the course of training)
def get_weight_decay(it):
    return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * it / num_iterations))

# -----------------------------------------------------------------------------
# Training loop

# Loop state (variables updated by the training loop)
if not resuming:
    step = 0
    val_bpb = None # will be set if eval_every > 0
    min_val_bpb = float("inf")
    smooth_train_loss = 0 # EMA of training loss
    total_training_time = 0 # total wall-clock time of training
else:
    step = meta_data["step"]
    loop_state = meta_data["loop_state"]
    val_bpb = meta_data["val_bpb"]
    min_val_bpb = loop_state["min_val_bpb"]
    smooth_train_loss = loop_state["smooth_train_loss"]
    total_training_time = loop_state["total_training_time"]

# Figure out the needed gradient accumulation micro-steps to reach the desired total batch size per step
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len # tokens per iteration for a single rank
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size # total tokens per iteration for all ranks
assert total_batch_size % world_tokens_per_fwdbwd == 0, f"total_batch_size ({total_batch_size}) must be a multiple of {world_tokens_per_fwdbwd}."
grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")

# On TPU, fuse forward + loss scaling + backward (+ in-place grad accumulation when ga > 1)
# into compiled single-partition XLA graphs to eliminate eager loss/ga divisions, eager per-param
# AccumulateGrad add launches, and inter-module dispatch gaps.
use_tpu_compiled_grad_accum = (
    device_type == "tpu"
    and scaler is None
    and os.environ.get("NANOCHAT_TPU_COMPILED_GRAD_ACCUM", "1").strip().lower() not in ("0", "false", "no", "off")
)
# WS6: Further fuse the final micro-step's fwd + bwd + grad_accum with the compiled in-graph
# MuonAdamW.step() into a single spmd_safe XLA graph so XLA's async collective scheduler can
# overlap gradient reduce_scatter with earlier layers' backward matmuls.
use_tpu_fused_final_opt = (
    use_tpu_compiled_grad_accum
    and isinstance(optimizer, MuonAdamW)
    and optimizer._use_compiled_tpu_step()
    and os.environ.get("NANOCHAT_TPU_FUSED_FINAL_OPT", "1").strip().lower() not in ("0", "false", "no", "off")
)
# WS13e: Defer embedding backward scatters across ga micro-steps into ONE consolidated
# embedding_dense_backward per table inside the final fused micro-step, eliminating
# (ga - 1) * n_emb_tables TC scatter_custom_fusion kernels and [V, C] pre-scatter copies.
_tpu_defer_env = os.environ.get("NANOCHAT_TPU_DEFERRED_EMB_SCATTER", "").strip().lower()
use_tpu_deferred_emb_scatter = (
    use_tpu_fused_final_opt
    and grad_accum_steps > 1
    and (
        _tpu_defer_env in ("1", "true", "yes", "on")
        if _tpu_defer_env
        else (3 <= grad_accum_steps <= 8)
    )
)
if use_tpu_compiled_grad_accum:
    _tpu_inv_ga = 1.0 / grad_accum_steps
    if use_tpu_fused_final_opt:
        _tpu_opt_specs = optimizer._build_tpu_step_spec(ddp_world_size)
        _tpu_opt_pg = dist.group.WORLD if ddp_world_size > 1 else None
        _tpu_train_params = [p for group in optimizer.param_groups for p in group["params"]]
        assert all(p.requires_grad for p in _tpu_train_params), "All optimizer params must require grad"
    else:
        _tpu_train_params = [p for p in orig_model.parameters() if p.requires_grad]

    # WS11: Keep gradient accumulation buffers in float32 for BF16 Muon matrix weights
    # (lm_head & tiny scalars are already float32; wte & value_embeds stay native bfloat16).
    _muon_param_ids = {
        id(p) for group in optimizer.param_groups if group.get("kind") == "muon" for p in group["params"]
    }
    _tpu_fp32_acc_mask = tuple(
        (id(p) in _muon_param_ids and p.dtype != torch.float32) for p in _tpu_train_params
    )
    _tpu_has_fp32_acc_upcast = any(_tpu_fp32_acc_mask)

    if use_tpu_deferred_emb_scatter:
        _tpu_emb_param_order = [orig_model.transformer.wte.weight] + [
            orig_model.value_embeds[str(i)].weight
            for i in range(orig_model.config.n_layer)
            if str(i) in orig_model.value_embeds
        ]
        _tpu_emb_id_to_slot = {id(p): slot for slot, p in enumerate(_tpu_emb_param_order)}
        _tpu_n_emb = len(_tpu_emb_param_order)
        _tpu_emb_num_weights = tuple(p.size(0) for p in _tpu_emb_param_order)
        _tpu_emb_dims = tuple(p.size(1) for p in _tpu_emb_param_order)
        _tpu_non_emb_params = []
        _tpu_param_sources = []
        for p in _tpu_train_params:
            slot = _tpu_emb_id_to_slot.get(id(p))
            if slot is None:
                _tpu_param_sources.append((False, len(_tpu_non_emb_params)))
                _tpu_non_emb_params.append(p)
            else:
                _tpu_param_sources.append((True, slot))
        _tpu_non_emb_params = tuple(_tpu_non_emb_params)
        _tpu_n_non_emb = len(_tpu_non_emb_params)
        _tpu_non_emb_fp32_acc_mask = tuple(
            (id(p) in _muon_param_ids and p.dtype != torch.float32) for p in _tpu_non_emb_params
        )

        @torch.compile(backend="tpu", dynamic=False, fullgraph=True)
        def _tpu_micro_step_first(x_, y_):
            emb_acts_ = []
            loss_ = orig_model(x_, y_, emb_out_list=emb_acts_)
            scaled_ = loss_ * _tpu_inv_ga
            all_g_ = torch.autograd.grad(scaled_, (*_tpu_non_emb_params, *emb_acts_))
            non_emb_g_ = all_g_[:_tpu_n_non_emb]
            if _tpu_has_fp32_acc_upcast:
                non_emb_g_ = tuple(
                    g_.float() if up else g_ for g_, up in zip(non_emb_g_, _tpu_non_emb_fp32_acc_mask)
                )
            emb_act_g_ = all_g_[_tpu_n_non_emb:]
            return loss_.detach(), non_emb_g_, emb_act_g_

        if grad_accum_steps > 2:
            @torch.compile(backend="tpu", dynamic=False, fullgraph=True)
            def _tpu_micro_step_accum(x_, y_, acc_grads_):
                emb_acts_ = []
                loss_ = orig_model(x_, y_, emb_out_list=emb_acts_)
                scaled_ = loss_ * _tpu_inv_ga
                all_g_ = torch.autograd.grad(scaled_, (*_tpu_non_emb_params, *emb_acts_))
                for a_, g_, up in zip(acc_grads_, all_g_[:_tpu_n_non_emb], _tpu_non_emb_fp32_acc_mask):
                    a_.add_(g_.float() if up else g_)
                return loss_.detach(), all_g_[_tpu_n_non_emb:]
        else:
            _tpu_micro_step_accum = None

        def _tpu_micro_step_final_and_step_fn(
            x_, y_, acc_grads_, saved_idxs_, saved_emb_act_grads_, flat_params_, flat_states_, hparams_dev_, rank_t_
        ):
            emb_acts_ = []
            loss_ = orig_model(x_, y_, emb_out_list=emb_acts_)
            scaled_ = loss_ * _tpu_inv_ga
            all_g_ = torch.autograd.grad(scaled_, (*_tpu_non_emb_params, *emb_acts_))
            final_non_emb_ = tuple(
                a_.add_(g_.float() if up else g_)
                for a_, g_, up in zip(acc_grads_, all_g_[:_tpu_n_non_emb], _tpu_non_emb_fp32_acc_mask)
            )
            last_emb_act_g_ = all_g_[_tpu_n_non_emb:]
            all_idx_ = torch.cat((*saved_idxs_, x_), dim=0).reshape(-1)
            emb_w_grads_ = []
            for slot in range(_tpu_n_emb):
                d_emb_all_ = torch.cat(
                    [saved_emb_act_grads_[m * _tpu_n_emb + slot] for m in range(grad_accum_steps - 1)]
                    + [last_emb_act_g_[slot]],
                    dim=0,
                ).reshape(-1, _tpu_emb_dims[slot])
                emb_w_grads_.append(
                    torch.ops.aten.embedding_dense_backward(
                        d_emb_all_, all_idx_, _tpu_emb_num_weights[slot], -1, False
                    )
                )
            final_grads_ = tuple(
                emb_w_grads_[idx_] if is_emb_ else final_non_emb_[idx_]
                for is_emb_, idx_ in _tpu_param_sources
            )
            with torch.no_grad():
                MuonAdamW._run_tpu_step_in_graph(
                    flat_params_, final_grads_, flat_states_, hparams_dev_, rank_t_,
                    _tpu_opt_specs, ddp_world_size, _tpu_opt_pg,
                )
            return loss_.detach()

        if ddp_world_size > 1:
            _tpu_micro_step_final_and_step_fn = _spmd_safe_decorator(_tpu_micro_step_final_and_step_fn)
        _tpu_micro_step_final_and_step = torch.compile(
            _tpu_micro_step_final_and_step_fn, backend="tpu", dynamic=False, fullgraph=True
        )
    else:
        if not (use_tpu_fused_final_opt and grad_accum_steps == 1):
            @torch.compile(backend="tpu", dynamic=False, fullgraph=True)
            def _tpu_micro_step_first(x_, y_):
                loss_ = orig_model(x_, y_)
                scaled_ = loss_ * _tpu_inv_ga if grad_accum_steps > 1 else loss_
                grads_ = torch.autograd.grad(scaled_, _tpu_train_params)
                if grad_accum_steps > 1 and _tpu_has_fp32_acc_upcast:
                    grads_ = tuple(g_.float() if up else g_ for g_, up in zip(grads_, _tpu_fp32_acc_mask))
                return loss_.detach(), grads_
        else:
            _tpu_micro_step_first = None

        if grad_accum_steps > 1 and not (use_tpu_fused_final_opt and grad_accum_steps == 2):
            @torch.compile(backend="tpu", dynamic=False, fullgraph=True)
            def _tpu_micro_step_accum(x_, y_, acc_grads_):
                loss_ = orig_model(x_, y_)
                scaled_ = loss_ * _tpu_inv_ga
                grads_ = torch.autograd.grad(scaled_, _tpu_train_params)
                for a_, g_, up in zip(acc_grads_, grads_, _tpu_fp32_acc_mask):
                    a_.add_(g_.float() if up else g_)
                return loss_.detach()
        else:
            _tpu_micro_step_accum = None

        if use_tpu_fused_final_opt:
            if grad_accum_steps > 1:
                def _tpu_micro_step_final_and_step_fn(x_, y_, acc_grads_, flat_params_, flat_states_, hparams_dev_, rank_t_):
                    loss_ = orig_model(x_, y_)
                    scaled_ = loss_ * _tpu_inv_ga
                    grads_ = torch.autograd.grad(scaled_, _tpu_train_params)
                    # Mutate acc_grads_ in-place (discarded after this step) so XLA can alias/donate
                    # embedding accumulation buffers into scatter_custom_fusion without pre-scatter copies.
                    final_grads_ = tuple(
                        a_.add_(g_.float() if up else g_)
                        for a_, g_, up in zip(acc_grads_, grads_, _tpu_fp32_acc_mask)
                    )
                    with torch.no_grad():
                        MuonAdamW._run_tpu_step_in_graph(
                            flat_params_, final_grads_, flat_states_, hparams_dev_, rank_t_,
                            _tpu_opt_specs, ddp_world_size, _tpu_opt_pg,
                        )
                    return loss_.detach()
            else:
                def _tpu_micro_step_final_and_step_fn(x_, y_, flat_params_, flat_states_, hparams_dev_, rank_t_):
                    loss_ = orig_model(x_, y_)
                    grads_ = torch.autograd.grad(loss_, _tpu_train_params)
                    with torch.no_grad():
                        MuonAdamW._run_tpu_step_in_graph(
                            flat_params_, grads_, flat_states_, hparams_dev_, rank_t_,
                            _tpu_opt_specs, ddp_world_size, _tpu_opt_pg,
                        )
                    return loss_.detach()

            if ddp_world_size > 1:
                _tpu_micro_step_final_and_step_fn = _spmd_safe_decorator(_tpu_micro_step_final_and_step_fn)
            _tpu_micro_step_final_and_step = torch.compile(
                _tpu_micro_step_final_and_step_fn, backend="tpu", dynamic=False, fullgraph=True
            )
        else:
            _tpu_micro_step_final_and_step = None

# Go!
while True:
    last_step = step == num_iterations # loop runs num_iterations+1 times so that we can eval/save at the end
    flops_so_far = num_flops_per_token * total_batch_size * step

    # once in a while: evaluate the val bpb (all ranks participate)
    if args.eval_every > 0 and (last_step or step % args.eval_every == 0):
        model.eval()
        val_loader = build_val_loader()
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
        with disable_fp8(model):
            val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.6f}")
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "val/bpb": val_bpb,
        })
        model.train()

    # once in a while: estimate the CORE metric (all ranks participate)
    # use the original uncompiled model because the inputs keep changing shape
    # disable FP8 for evaluation to use BF16 for more consistent/accurate results
    results = {}
    if args.core_metric_every > 0 and (last_step or (step > 0 and step % args.core_metric_every == 0)):
        model.eval()
        with disable_fp8(orig_model):
            results = evaluate_core(orig_model, tokenizer, device, max_per_task=args.core_metric_max_per_task)
        print0(f"Step {step:05d} | CORE metric: {results['core_metric']:.4f}")
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "core_metric": results["core_metric"],
            "centered_results": results["centered_results"],
        })
        model.train()

    # once in a while: sample from the model (only on master process)
    # use the original uncompiled model because the inputs keep changing shape
    if args.sample_every > 0 and master_process and (last_step or (step > 0 and step % args.sample_every == 0)):
        model.eval()
        prompts = [
            "The capital of France is",
            "The chemical symbol of gold is",
            "If yesterday was Friday, then tomorrow will be",
            "The opposite of hot is",
            "The planets of the solar system are:",
            "My favorite color is",
            "If 5*x + 3 = 13, then x is",
        ]
        engine = Engine(orig_model, tokenizer) # use orig_model to avoid recompilation
        for prompt in prompts:
            tokens = tokenizer(prompt, prepend="<|bos|>")
            with disable_fp8(orig_model):
                sample, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=16, temperature=0)
            print0(tokenizer.decode(sample[0]))
        model.train()

    # save checkpoint: at the end of the run, or every save_every steps, except at the first step or the resume step
    if last_step or (step > 0 and step != args.resume_from_step and args.save_every > 0 and step % args.save_every == 0):
        synchronize()
        save_checkpoint(
            checkpoint_dir,
            step,
            orig_model.state_dict(), # model parameters
            optimizer.state_dict(), # optimizer state
            { # metadata saved as json
                "step": step,
                "val_bpb": val_bpb, # loss at last step
                "model_config": model_config_kwargs,
                "user_config": user_config, # inputs to the training script
                "device_batch_size": args.device_batch_size,
                "max_seq_len": args.max_seq_len,
                "total_batch_size": total_batch_size,
                "dataloader_state_dict": dataloader_state_dict,
                "loop_state": { # all loop state (other than step) so that we can resume training
                    "min_val_bpb": min_val_bpb,
                    "smooth_train_loss": smooth_train_loss,
                    "total_training_time": total_training_time,
                },
            },
            rank=ddp_rank,
        )
        if is_ddp_initialized():
            dist.barrier()

    # termination conditions (TODO: possibly also add loss explosions etc.)
    if last_step:
        break

    # -------------------------------------------------------------------------
    # single training step
    # Optional steady-state TPU XProf capture (enabled via NANOCHAT_PROFILE_DIR)
    _prof_dir = os.environ.get("NANOCHAT_PROFILE_DIR", "").strip()
    _prof_start = int(os.environ.get("NANOCHAT_PROFILE_START_STEP", "-1"))
    _prof_end = int(os.environ.get("NANOCHAT_PROFILE_END_STEP", "-1"))
    if device_type == "tpu" and _prof_dir and step == _prof_start:
        if is_ddp_initialized():
            dist.barrier()
        synchronize()
        _active_tpu_prof = create_tpu_profiler(_prof_dir, worker_rank=f"rank{ddp_rank}")
        _active_tpu_prof.__enter__()

    # evaluate the gradient
    do_log = (args.log_every <= 1) or (step % args.log_every == 0) or (step == num_iterations - 1) or (step == 0)
    if args.log_every <= 1:
        synchronize()
        t0 = time.time()
    elif "_t_window" not in locals():
        synchronize()
        _t_window = time.time()
        _steps_in_window = 0
    if use_tpu_fused_final_opt:
        # Prepare optimizer schedules & H2D hparams before micro-steps so the final micro-step
        # fuses fwd + bwd + grad_accum + MuonAdamW.step() in one spmd_safe XLA graph.
        lrm = get_lr_multiplier(step)
        muon_momentum = get_muon_momentum(step)
        muon_weight_decay = get_weight_decay(step)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group['kind'] == 'muon':
                group["momentum"] = muon_momentum
                group["weight_decay"] = muon_weight_decay
        flat_params, flat_states, rank_t = optimizer.get_tpu_step_flat_tensors(ddp_rank, ddp_world_size)
        hparams_dev = optimizer._pack_hparams(increment_adamw_steps=True)
        acc_grads = None
        saved_idxs = []
        saved_emb_act_grads = []
        for micro_step in range(grad_accum_steps):
            if micro_step == grad_accum_steps - 1:
                if grad_accum_steps == 1:
                    train_loss = _tpu_micro_step_final_and_step(
                        x, y, flat_params, flat_states, hparams_dev, rank_t
                    )
                elif use_tpu_deferred_emb_scatter:
                    train_loss = _tpu_micro_step_final_and_step(
                        x, y, acc_grads, tuple(saved_idxs), tuple(saved_emb_act_grads),
                        flat_params, flat_states, hparams_dev, rank_t
                    )
                else:
                    train_loss = _tpu_micro_step_final_and_step(
                        x, y, acc_grads, flat_params, flat_states, hparams_dev, rank_t
                    )
            elif micro_step == 0:
                if use_tpu_deferred_emb_scatter:
                    train_loss, acc_grads, emb_act_g = _tpu_micro_step_first(x, y)
                    saved_idxs.append(x)
                    saved_emb_act_grads.extend(emb_act_g)
                else:
                    train_loss, acc_grads = _tpu_micro_step_first(x, y)
            else:
                if use_tpu_deferred_emb_scatter:
                    train_loss, emb_act_g = _tpu_micro_step_accum(x, y, acc_grads)
                    saved_idxs.append(x)
                    saved_emb_act_grads.extend(emb_act_g)
                else:
                    train_loss = _tpu_micro_step_accum(x, y, acc_grads)
            x, y, dataloader_state_dict = next(train_loader)
        acc_grads = None
        saved_idxs.clear()
        saved_emb_act_grads.clear()
    elif use_tpu_compiled_grad_accum:
        acc_grads = None
        for micro_step in range(grad_accum_steps):
            if micro_step == 0:
                train_loss, acc_grads = _tpu_micro_step_first(x, y)
            else:
                train_loss = _tpu_micro_step_accum(x, y, acc_grads)
            x, y, dataloader_state_dict = next(train_loader)
        if _tpu_has_fp32_acc_upcast and grad_accum_steps > 1:
            _tpu_step_grads = dict(zip(_tpu_train_params, acc_grads))
        else:
            _tpu_step_grads = None
            for p, g in zip(_tpu_train_params, acc_grads):
                p.grad = g
        acc_grads = None
    else:
        for micro_step in range(grad_accum_steps):
            loss = model(x, y)
            train_loss = loss.detach() # for logging
            if grad_accum_steps > 1:
                loss = loss / grad_accum_steps # each .backward() is a grad sum => normalize loss here
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            x, y, dataloader_state_dict = next(train_loader) # prefetch the next batch while the GPU is busy with forward/backward
    # step the optimizer (already fused into final micro-step when use_tpu_fused_final_opt)
    if not use_tpu_fused_final_opt:
        lrm = get_lr_multiplier(step)
        muon_momentum = get_muon_momentum(step)
        muon_weight_decay = get_weight_decay(step)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group['kind'] == 'muon':
                group["momentum"] = muon_momentum
                group["weight_decay"] = muon_weight_decay
        if scaler is not None:
            scaler.unscale_(optimizer)
            # In distributed training, all ranks must agree on whether to skip the step.
            # Each rank may independently encounter inf/nan gradients, so we all-reduce
            # the found_inf flag (MAX = if any rank found inf, all ranks skip).
            if is_ddp_initialized():
                for v in scaler._found_inf_per_device(optimizer).values():
                    dist.all_reduce(v, op=dist.ReduceOp.MAX)
            scaler.step(optimizer)
            scaler.update()
        else:
            if use_tpu_compiled_grad_accum and _tpu_step_grads is not None:
                optimizer.step(grads=_tpu_step_grads)
                _tpu_step_grads = None
            else:
                optimizer.step()
        model.zero_grad(set_to_none=True)
    if args.log_every <= 1:
        train_loss_f = train_loss.item() # .item() is a CPU-GPU sync point
        synchronize()
        t1 = time.time()
        dt = t1 - t0
    else:
        _steps_in_window += 1
        if do_log:
            train_loss_f = train_loss.item()
            synchronize()
            t1 = time.time()
            dt = (t1 - _t_window) / _steps_in_window
            _t_window = t1
            _steps_in_window = 0
        else:
            dt = None
    if device_type == "tpu" and _prof_dir and step == _prof_end - 1 and "_active_tpu_prof" in locals() and _active_tpu_prof is not None:
        _active_tpu_prof.__exit__(None, None, None)
        _active_tpu_prof = None
        if is_ddp_initialized():
            dist.barrier()
        print0(f"Saved TPU XProf trace to {_prof_dir}")
    # -------------------------------------------------------------------------

    # logging (CPU action only)
    if do_log:
        ema_beta = 0.9 # EMA decay factor for some smoothing just for nicer logging
        _ema_count = locals().get("_ema_count", 0) + 1
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f # EMA the training loss
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**_ema_count) # debias the EMA
        pct_done = 100 * step / num_iterations
        tok_per_sec = int(total_batch_size / dt)
        flops_per_sec = num_flops_per_token * total_batch_size / dt
        mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
        if step > 10:
            total_training_time += dt * (1 if args.log_every <= 1 else args.log_every)
        # Calculate ETA based on average time per step (excluding first 10 steps)
        steps_done = step - 10
        if steps_done > 0:
            avg_time_per_step = total_training_time / steps_done
            remaining_steps = num_iterations - step
            eta_seconds = remaining_steps * avg_time_per_step
            eta_str = f" | eta: {eta_seconds/60:.1f}m"
        else:
            eta_str = ""
        epoch = f"{dataloader_state_dict['epoch']} pq: {dataloader_state_dict['pq_idx']} rg: {dataloader_state_dict['rg_idx']}"
        print0(f"step {step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f} | epoch: {epoch} | total time: {total_training_time/60:.2f}m{eta_str}")
        if step % 100 == 0:
            log_data = {
                "step": step,
                "total_training_flops": flops_so_far,
                "total_training_time": total_training_time,
                "train/loss": debiased_smooth_loss,
                "train/lrm": lrm,
                "train/dt": dt,
                "train/tok_per_sec": tok_per_sec,
                "train/mfu": mfu,
                "train/epoch": epoch,
            }
            wandb_run.log(log_data)

    # state update
    first_step_of_run = (step == 0) or (resuming and step == args.resume_from_step)
    step += 1

    # The garbage collector is sadly a little bit overactive and for some poorly understood reason,
    # it spends ~500ms scanning for cycles quite frequently, just to end up cleaning up very few tiny objects each time.
    # So we manually manage and help it out here
    if first_step_of_run:
        gc.collect() # manually collect a lot of garbage from setup
        gc.freeze() # immediately freeze all currently surviving objects and exclude them from GC
        gc.disable() # nuclear intervention here: disable GC entirely except:
    elif step % 5000 == 0: # every 5000 steps...
        gc.collect() # manually collect, just to be safe for very, very long runs

# print a few more stats
print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
if val_bpb is not None:
    print0(f"Minimum validation bpb: {min_val_bpb:.6f}")

# cleanup
wandb_run.finish() # wandb run finish
compute_cleanup()
