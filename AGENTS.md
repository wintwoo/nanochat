<!-- tpu-agent-suite:tpu-agent-suite:tpu-knowledge-base:begin -->
This applies only inside the `tpu-agent` or `tpu-agent-export-trajectory` skills or their agents, or on a task those skills cover, even before you load one. For anything else, ignore this and just do the task.

For a public fact about TPU hardware, runtimes or software -- a spec, a
default, a supported version, what a doc says -- do NOT answer from memory.
Route the question to the `tpu-knowledge-base` agent, general and multi-part
questions included, as the user asked it rather than broken into
sub-questions of your own. It splits the question itself, resolves each fact
against the source index installed at `~/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0.dev202611120702/data/tpu-knowledge-base/index`, and
returns the entry plus the public URL it came from. Send it a JSON object,
`{"query": "<the question>"}`; a plain-text request is rejected before the
agent starts. Add `entry_id` only with an id or keyword provenance returned
to you; a guessed one sends it to the nearest match, which may be a page it
has to build.
If it returns suggested keywords instead of sources, nothing was looked up:
those are not an answer.
Footnote every such claim with the URL it returns. If provenance reports that a
source does not state something, say so explicitly rather than filling the gap
yourself. Provenance reads only the sources its index names; it does not search
the web.
The playbooks and the Pallas kernel pages are pages at
`~/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0.dev202611120702/data/tpu-knowledge-base/pages/`; `kernel-optimization-index.md` there
routes the kernel pages. Cite the pages each claim relies on; if none covers a
topic, say so explicitly. The installed pages are read-only: never edit them.
<!-- tpu-agent-suite:tpu-agent-suite:tpu-knowledge-base:end -->

<!-- tpu-agent-suite:tpu-agent-suite:compute:begin -->
This applies only inside the `tpu-agent` or `tpu-agent-export-trajectory` skills or their agents, or on a task those skills cover, even before you load one. For anything else, ignore this and just do the task.

For compute, those tasks are onboarding, optimizing, profiling or benchmarking a
model on Cloud TPUs, not kubectl, manifests or other clusters the user names.
Don't run `python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0.dev202611120702/framework/runtime.py compute --package tpu-agent-suite@0.7.0.dev202611120702` to check whether this applies.

For that work, every job, server, log and port-forward goes through
`python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0.dev202611120702/framework/runtime.py compute --package tpu-agent-suite@0.7.0.dev202611120702`. Don't write Kubernetes manifests or run `kubectl`,
`xpk`, `gcloud compute` or `ssh` against that cluster yourself: it is shared,
and compute is what keeps this run to its own jobs. Its section in each agent's
instructions, and `compute --help`, say how. A job name or image a task asks
for still goes through compute: give the name as `--name` (on `gke_job` the
compute profile's `job_name_prefix` goes in front and a taken name gets a short
suffix, so the name stays whole inside the job's; a task that requires names to
start a certain way can pass `--job-name-prefix` for that call), and pass
`--image <ref>` to `run` or `submit` to use an image other than the profile's.
If a rule still can't be met through compute, say so in your report rather
than reaching the cluster another way.
<!-- tpu-agent-suite:tpu-agent-suite:compute:end -->

## `nanochat` TorchTPU Porting Targets & Conventions

- **Backend**: Always target `torch_tpu` (`torch.device("tpu")`, `torch.accelerator.*`, `torch.compile(..., backend="tpu")`). Never import or recommend deprecated `torch_xla` / `pytorch_xla`.
- **Primary TPU Target (Phases 1–3)**: Cloud TPU **v6e (Trillium)** using native `bfloat16` (`--fp8` disabled):
  - **Single-chip bring-up (Phase 1)**: `v6e-1` (`ct6e-standard-1t`).
  - **Multi-chip distributed testing (Phase 2)**: **4 chips** (`v6e-4` / `ct6e-standard-4t`, `2x2` topology, `NPROC_PER_NODE=4` / `torchrun --standalone --nproc_per_node=4`), not 8 chips.
- **Ironwood FP8 Target (Phase 4)**: Keep [nanochat/fp8.py](file:///usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/nanochat/fp8.py) for a later phase targeting native **FP8 (`E4M3` / `E5M2`) training on TPU7x (Ironwood)** (requires `float32` scale math instead of `amax.double()` and bypassing CUDA cuBLASLt `_to_col_major` copies on TPU).
- **Reports & Analysis Output**: Save porting and compatibility reports in the project's `reports/` directory (see [reports/torchtpu_v6e_porting_report.md](file:///usr/local/google/home/wwoo/scm/github/wintwoo/nanochat/reports/torchtpu_v6e_porting_report.md)).
