# TimeCatch

### What's the Catch? Evaluating Temporal Consistency in Vision-Language Models

**Marek Hradil**<sup>1</sup> &nbsp; **Danae Sánchez Villegas**<sup>1,2</sup>

<sup>1</sup>University of Copenhagen &nbsp;&nbsp; <sup>2</sup>The National Center for AI in Society (CAISA)

`rsc784@alumni.ku.dk` &nbsp;&nbsp; `davi@samf.ku.dk`

---

Vision-language models (VLMs) achieve strong performance on video and image-sequence
benchmarks, yet it remains unclear whether they capture temporal structure. **TimeCatch**
formulates temporal grounding as an *anomaly detection* problem, giving a simple and
controlled test of sensitivity to temporal consistency.

Two kinds of anomaly are injected into image sequences:

- **Temporal anomalies** — a randomly chosen consecutive frame pair `(I_i, I_i+1)` is
  swapped. Detecting one requires reasoning across frames.
- **Frame-level anomalies** — a uniformly sampled frame is replaced with Gaussian noise.
  This is a *control condition*: it is identifiable without any temporal context, so
  strong performance here shows the model does attend to the sequence.

Because only the *order* of frames changes, the underlying visual content is held fixed
and temporal consistency can be evaluated in isolation.

**Core finding.** In the main evaluation setting, VLMs reliably detect and localize
frame-level anomalies (up to 99.6% / 99.4%) but generally perform near chance on temporal
anomaly detection (best: 57.4%) with limited localization (best: 43.2%). Humans reach
75.0–94.4% and 83.3–88.9% respectively on the same subset. Analyses across model scale,
prompting, sequence length, and visual similarity show performance can improve under some
conditions — notably larger scale and removing scene descriptions — while substantial
gaps remain.

## Tasks

| Paper term | Repo script | Output space | Random chance |
|---|---|---|---|
| Temporal Anomaly Detection ("Temporal Detect") | `scripts/swap_detect.py` | `{yes, no}` | 50% |
| Temporal Anomaly Localization ("Temporal Localize") | `scripts/swap_localize.py` | index `1..n-1` | 1/(n−1) |
| Frame-Level Anomaly Detection ("Frame Detect") | `scripts/corrupt_detect.py` | `{yes, no}` | 50% |
| Frame-Level Anomaly Localization ("Frame Localize") | `scripts/corrupt_localize.py` | index `1..n` | 1/n |

The paper's *frame-level anomaly* is the *corruption* (Gaussian-noise) condition in the
code — same thing, different name. Keep this mapping in mind when reading `results/`
CSVs or `config/experiments/` filenames.

Random-chance localization differs between the two families because a swap cannot occur
at the last position: temporal-localize chance is 4.3 / 5.5 / 8.7 / 13.2% and
frame-localize chance is 13.5 / 14.9 / 18.1 / 22.4% for CLEVRER / CRAFT / DriveLM /
MTL-AQA.

## Datasets

Four dataset test splits spanning synthetic and real-world domains, selected so that
(i) events are interpretable without domain expertise, (ii) each sequence follows a single
temporal trajectory, (iii) consecutive frames show distinguishable change, and (iv) the
viewpoint is consistent.

| Dataset | Domain | Content | Sequences | Avg. length | Used for |
|---|---|---|---|---|---|
| CLEVRER | Synthetic | Abstract 3D objects, collisions | 4,997 | 7.5 | main results |
| CRAFT | Synthetic | Abstract 2D objects, collisions | 858 | 6.9 | main results |
| DriveLM | Real-world | Egocentric driving | 696 | 5.9 | main results |
| MTL-AQA | Real-world | Olympic competitive diving | 338 | 4.5 | main results |
| CRAFT-long | Synthetic | Abstract 2D objects, collisions | 1,101 | 10.6 | sequence-length analysis only |

**Sampling and filtering.** Videos are subsampled to image sequences: every 1.5 s for
CRAFT and CLEVRER, every 1 s for MTL-AQA. DriveLM is not sampled from video — it uses
nuScenes' native discrete image sequences. Consecutive pairs whose
[LPIPS](https://arxiv.org/abs/1801.03924) distance falls below **0.05** are dropped, since
near-identical pairs make a swap imperceptible. Sequences left with fewer than four frames
are discarded.

**CRAFT is split in two.** After filtering there are 1,959 CRAFT sequences (avg 9.0
frames). Only the 4–8-frame subset (858 sequences) enters the main results table; the
remaining 9–16-frame sequences become **CRAFT-long**, used *only* for the sequence-length
analysis. Don't conflate the two when reading `results/`.

Mean LPIPS after filtering: CRAFT 0.093, CLEVRER 0.131, DriveLM 0.428, MTL-AQA 0.584 —
the real-world datasets have much larger consecutive-frame differences than the synthetic
ones, which have largely static backgrounds.

**Scene descriptions** are appended as plain text after the image tokens. CLEVRER and
CRAFT use the datasets' own event annotations serialized chronologically; DriveLM uses
nuScenes scene-level metadata; MTL-AQA descriptions are generated from the structured dive
annotations (rotation type, body position, somersault and twist count, armstand flag).

### Licensing

CLEVRER is released under CC0. CRAFT is released under CC BY 4.0. DriveLM's annotations
are released under CC BY-NC-SA 4.0. MTL-AQA is used consistent with standard academic
reuse of an established public benchmark — the original release does not specify an
explicit license.

Datasets are **not** distributed with this repo. Obtain each from its original source,
then run the preparation scripts in `scripts/<dataset>/` (see below).

## Models

Five open-weight VLMs with native multi-image support, all evaluated zero-shot:

- Qwen2.5-VL-7B
- Qwen3-VL-8B — best overall performer, and the model used for the analyses
- Gemma-4-E4B
- InternVL3-8B
- InternVL3.5-8B

The scale analysis additionally evaluates Qwen3-VL at 2B / 4B / 32B.

All models are served with [vLLM](https://github.com/vllm-project/vllm) using **constrained
decoding** — detection outputs restricted to `{yes, no}`, localization outputs to valid
frame indices — on NVIDIA A100 GPUs.

## Setup

Requires Python ≥ 3.13. Dependencies are managed with [uv](https://github.com/astral-sh/uv):

```bash
uv sync
```

### Data preparation

Each dataset has a preparation pipeline under `scripts/<dataset>/`:

```bash
python3 scripts/clevrer/restructure_data.py    # raw download -> scenes/ layout
python3 scripts/clevrer/prepare_frames.py      # video -> subsampled frames
python3 scripts/clevrer/describe_dataset.py    # build scene descriptions
python3 scripts/add_lpips.py                   # per-pair LPIPS
python3 scripts/add_seq_lpips.py               # sequence-level LPIPS + filtering
```

DriveLM uses `scripts/prepare_drivelm.py` instead of a video-sampling step. CRAFT and
MTL-AQA additionally have `*_full.py` variants that keep long sequences, which is how
**CRAFT-long** is produced. The result is a `scenes_filtered.json` manifest per dataset,
which is what the dataset YAMLs point at.

## Running experiments

Experiments are fully YAML-driven. One file per (task × dataset × model) combination:

```yaml
# config/experiments/swap-detect-clevrer-qwen3-vl-8b.yaml
model: qwen3-vl-8b
dataset: clevrer
seed: 42
script: scripts/swap_detect   # always the repo-relative path, without .py
batch_size: 64

slurm:
  qos: acc_ehpc
  time: "01:00:00"
  gpus: 1
  cpus_per_gpu: 20

system_prompt: >
  You are given a sequence of images showing a scene unfolding over time. ...
```

referencing a model YAML (`config/models/`) and a dataset YAML (`config/datasets/`).

Locally:

```bash
python3 scripts/swap_detect.py config/experiments/swap-detect-clevrer-qwen3-vl-8b.yaml
```

On a SLURM cluster (the paper's runs used MareNostrum 5), copy `cluster/env.sh.example` to
`cluster/env.sh` and fill in your values, then:

```bash
./run.sh config/experiments/swap-detect-clevrer-qwen3-vl-8b.yaml
```

`run.sh` builds the offline bundle (Linux wheels + HF model cache), rsyncs it, and submits
the job. `cluster/run_matrix.sh` submits a whole model family, polls until done, and
consolidates the CSVs. See `cluster/` for the full set of entry points.

Both cluster job bodies (`cluster/run.sbatch`, `cluster/karolina/run.sbatch`) run
`scripts/<name>.py` for `script: scripts/<name>` (a bare `<name>` is accepted too).

### Subset and full-dataset ablation runs

Some analyses were run on subsets; the matching full-dataset config sets exist alongside them:

| Analysis | Subset configs (in the paper) | Full-dataset configs | Single-GPU runner |
|---|---|---|---|
| Prompts A–E, few-shot, thinking | `ablation-subset/` (Qwen3-VL-8B, first 500) | `ablation-full/` (all 5 models) | `run_ablation_subset.sh` |
| Video mode | `video-subset/` (5 models, first 500) | `video-full/` (5 models) | `run_video_subset.sh` |
| Foreign-frame corruption | `foreign-named-subset/` (Qwen3-VL-8B, first 100) | `foreign-named-full/` (all 5 models) | `run_foreign_subset.sh` |

Full sets drop `limit` (and `donor_limit`) and carry slurm times sized for whole datasets.
In `ablation-full/`:
- **Thinking** runs only where the model has a native thinking mode: Qwen3-VL-8B-Thinking
  (separate checkpoint), Gemma-4-E4B (`enable_thinking` in the chat template), InternVL3.5-8B
  (the model card's R1 system prompt; the task instruction moves into the user turn).
  Qwen2.5-VL-7B and InternVL3-8B have none. Delimiters per model: `Model.THINKING_STYLES`
  in `inference.py`; all use the same 1,024-token budget and constrained answer pass.
- **Few-shot on InternVL** uses `max_dynamic_patch: 3` (≤ 1,024 tokens per image) so that
  2 examples + query (24 images) fit the context; its Prompt A baseline uses the default tiling.

Runners take the set via `CFG_DIR` (default: the subset) and optional filter words, e.g.
`CFG_DIR=ablation-full bash run_ablation_subset.sh gemma-4-e4b few-shot`; outputs go to
`outputs-<set>/`, and `scripts/collect_outputs.py` copies the newest run of every config to
`results/<set>/` (flagging incomplete runs). `SMOKE=1` caps a run at a few MTL-AQA scenarios.
In the swap-task sets, rows match the main runs item by item; foreign-frame labels are drawn
by the current corruption code and do not match the main (noise) runs.

### Running on another cluster (SLURM or LSF)

`cluster/generic/` covers SLURM and LSF clusters with one GPU per job (`G_SCHEDULER`).
Settings live in `cluster/generic/env.sh` (copy of `env.sh.example`, or of
`env.dtu-p1.sh.example` for DTU's Pioneer Centre P1 cluster; gitignored).

**Once, on a machine that has `datasets/`:** build the data bundle and put it where the
cluster can fetch it.

```bash
cluster/generic/pack.sh       # manifests + referenced frames (~1.7 GB) + LoRA adapter -> bundle/timecatch-data.tar, prints sha256
hf repo create <user>/timecatch-data --repo-type dataset --private
hf upload <user>/timecatch-data bundle/timecatch-data.tar timecatch-data.tar --repo-type dataset
```

The current bundle is in the private dataset repo `marekhradil/timecatch-data`
(`timecatch-data.tar`, 1,820,201,984 bytes, sha256 `f8d0143a…d05a`).

**From anywhere, on the cluster login node:**

```bash
git clone <repo> timecatch && cd timecatch
cp cluster/generic/env.sh.example cluster/generic/env.sh   # set G_DATA_SOURCE=hf://<user>/timecatch-data/timecatch-data.tar,
                                                           # G_DATA_SHA256, G_HF_HOME, account/partition, modules
bash cluster/generic/setup.sh                              # .venv (vLLM 0.19.1), HF login, fetch + extract bundle, HF models, data check
SMOKE=1 bash cluster/generic/submit.sh ablation-full       # 30-min smoke jobs on MTL-AQA
bash cluster/generic/submit.sh ablation-full               # one job per config (also: video-full, foreign-named-full, knockout)
PENDING=1 bash cluster/generic/submit.sh ablation-full     # resubmit only configs without a complete run
bash cluster/generic/collect.sh                            # outputs-<set>/ -> results/<set>/
```

No job runs longer than `G_JOB_HOURS` (default 4 h): `scripts/plan_jobs.py` splits configs
with a larger time budget into parts (`--shard i/k`, `sharding.py`; e.g. InternVL3.5 thinking on
CLEVRER becomes 13 jobs). Every random draw happens over the whole run before slicing, so the
parts concatenated equal an unsplit run row for row; `collect.sh` merges them and flags missing
or short parts, and `PENDING=1` resubmits only those. On LSF, `submit.sh` writes one `#BSUB`
script per job to `logs/jobscripts/` and runs `bsub < script`; check with `bjobs`. `G_DATA_SOURCE` can also be an https link or a path on
the cluster's filesystem.

**DTU P1** (`env.dtu-p1.sh.example`): queue `p1` (H100 PCIe 80 GB, max 72 h, ~8 GPUs at
once per person), login `login9.hpc.dtu.dk`; the checkout, venv, caches and models live in
`/dtu/p1/<user>` because HOME has a 30 GB quota. Python comes from uv, because the P1 docs
name no Python/CUDA modules. The `-gpu "num=1:mode=exclusive_process"` request is DTU's
generic LSF syntax; P1's docs do not show one, so run the smoke jobs first and check the
GPU line each job prints at the top of its `.out` log. From a
machine with `datasets/` and ssh access, `cluster/generic/push.sh` does clone + bundle upload
in one go instead, and `cluster/generic/pull.sh` copies `results/` back.

Datasets are not in git (`/datasets/` is gitignored; DriveLM frames fall under nuScenes'
terms and MTL-AQA has no stated license), so the bundle is the only way the frames travel.
The dataset manifests define the exact benchmark scenes and live only in that bundle.

Each run writes a timestamped directory under `outputs/`; consolidated per-experiment CSVs
land in `results/<model>/`. **`results/` is the source of truth for every number in the
paper.**

## Reproducing figures and tables

All figures are regenerated from the CSVs in `results/`:

| Paper item (label) | Generator |
|---|---|
| `fig:visual-abstract` — overview | `figures/visual_abstract.html` (hand-authored) |
| `fig:dataset-examples` — dataset examples | `plotting/plot_dataset_examples.py` |
| `fig:dataset-histograms` — sequence length distributions | `plotting/plot_dataset_lengths.py` |
| `tab:dataset_stats_1` — dataset statistics | `scripts/print_dataset_stats_table.py` |
| `tab:detailed_results` — main results | `plotting/print_main_table_detailed.py` |
| `tab:detailed_results_ci` — main results with Wilson CIs (App. D) | `plotting/print_main_table_ci.py` |
| `fig:model-failure` — MTL-AQA localization failure | `scripts/render_scene_figure.py` |
| `fig:human_results` — human vs. model gap | `plotting/plot_human_model_gap.py`, `plotting/print_human_comparison.py` |
| `fig:visual-similarity` — LPIPS bins, Qwen3-VL-8B | `plotting/plot_lpips_bins.py` |
| `fig:localize-heatmap-qwen` — confusion matrix, Qwen3-VL-8B | `plotting/plot_localize_heatmap.py` |
| `fig:scaling` — model scale | `plotting/plot_qwen3_scaling.py` |
| `fig:textual-grounding-deltas` — prompting deltas | `plotting/plot_ablation_deltas.py` |
| `fig:by-length` — sequence length | `plotting/plot_craft_by_length.py` |
| `tab:dataset_stats` — stats before/after filtering (App. B) | `scripts/print_dataset_stats_table.py` |
| `fig:lpips-filtering` — LPIPS distributions (App. B) | *generator not currently in repo* |
| `fig:annotation-interface` / `-viewer` — UI screenshots (App. C) | manual screenshots of `annotation-tool/` |
| `tab:finetuning` — LoRA fine-tuning, per-third adapter ablation | `plotting/print_finetune_thirds_table.py` |
| `tab:knockout_patching` — attention knockout / patching | `plotting/summarize_knockout_patching.py` |
| `fig:finetune_loss` — LoRA training loss | `plotting/plot_finetune_loss.py` |
| `tab:no_scene_desc_delta` — no-scene-desc deltas (App. D) | `plotting/print_no_scene_desc_delta_table.py` |
| `fig:lpips-bins` — LPIPS bins, all models (App. D) | `plotting/plot_lpips_bins.py` |
| `fig:localize-heatmap` — confusion matrices, all models (App. D) | `plotting/plot_localize_heatmap.py` |
| `fig:quadrant-examples` — qualitative examples (App. D) | `scripts/render_quadrant_figures.py` |

Referenced by LaTeX label rather than number, since float placement shifts the numbering.

Figures are written to `figures/`; the copies used by the LaTeX build live in
`paper/img/`.

## Prompting

The four main task prompts are in Appendix A of the paper and are set per experiment via
the `system_prompt` field of the experiment YAML.

The prompting analysis (`fig:textual-grounding-deltas`) covers three axes, all on temporal detection:

- **Prompt phrasing** — base Prompt A plus four variants B–E, ranging from a minimal
  phrasing to a step-through chain-of-thought style. Configs in
  `config/experiments/` (prompt-ablation), results in `results/prompt-ablation/`.
- **No scene descriptions** — configs in `config/experiments/no-scene-desc/`, driven by
  `cluster/run_matrix_no_scene_desc.sh`, results in `results/no-scene-desc/`.
- **Reasoning ("thinking") mode** — `config/models/qwen3-vl-8b-thinking.yaml`, results in
  `results/thinking-ablation/`.

Alternative phrasings have little effect. Removing scene descriptions often yields modest
gains on temporal tasks, but the *largest* improvements are concentrated on frame-level
localization (e.g. InternVL3.5-8B: +39.6 pp on CLEVRER, +66.0 pp on MTL-AQA) — the text
acts more as a distractor on the control task than as a temporal shortcut. Enabling
reasoning gives mixed, dataset-dependent results with no consistent benefit.

## Human study

`annotation-tool/` is a custom Prolific-integrated annotation platform (FastAPI backend +
React frontend). It presents an image sequence with its scene description, walks
annotators through guidelines with visual examples and a video walkthrough, and offers an
interactive frame-by-frame viewer navigable with arrow keys — which annotators found
meaningfully helpful for spotting swaps.

- 24 participants (3 per dataset × task configuration), all with at least an undergraduate
  degree, 16 countries, mean age 35.2, 16M / 8F.
- Effective mean pay > £8.00/hour, above Prolific's £6.00/hour minimum. Mean completion
  time 9.8 minutes for 15 sequences.
- **Quality control:** 3 manually chosen maximally-easy attention-check sequences per
  participant, excluded from results; participants failing ≥ 2 of 3 are rejected.
- The human-vs-model comparison (`fig:human_results`) uses a fixed subset of **72 samples per dataset**,
  exported to `human_subset/` by `annotation-tool/backend/export_human_subset.py` and
  evaluated on models via `config/experiments/human-subset/` +
  `scripts/human_swap_detect.py` / `scripts/human_swap_localize.py`.

Human scores are **per-dataset ranges, not single numbers**: temporal detection
75.0–94.4% (best CRAFT, worst DriveLM), temporal localization 83.3–88.9%, and ~100% on
the frame-level control tasks. On the shared subset no evaluated VLM exceeds 70% temporal
detection or 50% temporal localization on any dataset — the gap holds dataset by dataset,
not just on average.

## Fine-tuning, layer ablation and attention interventions

Qwen3-VL-8B is LoRA fine-tuned on temporal anomaly detection using an 80% split of
CLEVRER (3,998 train / 999 held-out scenes, stratified by sequence length) and evaluated
on the held-out 20% plus the three unseen datasets.

Training uses [ms-swift](https://github.com/modelscope/ms-swift): 3 epochs, learning rate
1e-4, effective batch size 16 (2 × 8 gradient accumulation), max sequence length 4096,
LoRA rank 8 / alpha 32 on all linear LLM modules (vision tower and aligner frozen), seed
42. The reported checkpoint is step 714.

```bash
python3 scripts/split_finetune_clevrer.py          # stratified 80/20 scene split
python3 scripts/export_finetune_swap_detect.py     # -> ms-swift SFT JSONL
./finetune.sh datasets/CLEVRER cluster/finetune_swap_detect_qwen3_vl_8b.sbatch

# held-out + transfer eval, fine-tuned and zero-shot (tab:finetuning, full and none rows)
MODEL_ID=Qwen/Qwen3-VL-8B-Instruct python3 scripts/full_matrix_eval.py <checkpoint-714> clevrer results/finetune-eval-8b/qwen3-vl-8b-ft
MODEL_ID=Qwen/Qwen3-VL-8B-Instruct python3 scripts/full_matrix_eval.py none            clevrer results/finetune-eval-8b/qwen3-vl-8b-zs

# adapter kept/zeroed per third of the decoder (tab:finetuning, band rows)
python3 scripts/lora_ablation_thirds.py <checkpoint-714> results/lora-thirds-8b 36 clevrer
python3 scripts/lora_ablation_thirds.py <checkpoint-714> results/lora-thirds-8b 36 transfer --bands-only
python3 plotting/print_finetune_thirds_table.py

# attention knockout (fine-tuned) and patching (ft -> zero-shot); the paper uses N=200
CHECK_ONLY=1 bash run_knockout_patching.sh         # self-checks on the first input
bash run_knockout_patching.sh                      # all 999 held-out scenes -> results/knockout-patching-full/
python3 plotting/summarize_knockout_patching.py results/knockout-patching/unified_knockout_patching_clevrer.csv
# cluster: cluster/knockout_patching.sbatch (BSC), cluster/karolina/knockout_patching.sbatch
```

`scripts/lora_ablation_thirds.py` imports `write_variant` from `scripts/lora_ablation.py`;
`scripts/unified_knockout_patching.py` imports its encoding and attention hooks from
`scripts/attention_patching_swap_detect.py`. The knockout/patching script runs in plain
`transformers` (no vLLM). The zero-shot row of `tab:finetuning` is taken from the main
runs in `results/qwen3-vl-8b/` (full CLEVRER, not the held-out split). The adapter
(`adapter_config.json`, `adapter_model.safetensors`, 87 MB) is expected under
`checkpoints/qwen3-vl-8b-lora-swap-detect-clevrer/checkpoint-714/`, which is gitignored;
`run.sh` ships it to BSC, `cluster/karolina/sync.sh knockout` to Karolina.

The earlier Qwen3-VL-2B pilot (`cluster/finetune_swap_detect.sbatch`,
`config/models/qwen3-vl-2b-lora-swap-detect-clevrer.yaml`) is not reported in the paper.

## Repository structure

```
scripts/            One script per task: swap_detect.py, swap_localize.py,
                    corrupt_detect.py, corrupt_localize.py, plus dataset
                    preparation (clevrer/, craft/, drivelm/, mtl-aqa/),
                    LPIPS tooling, and figure rendering
config/
  experiments/      One YAML per (task x dataset x model); subdirs for the
                    no-scene-desc and human-subset conditions
  models/           One YAML per model (HF path, tensor parallelism)
  datasets/         One YAML per dataset (manifest, sequence length bounds)
inference.py        Shared vLLM wrapper (Model class, constrained decoding)
dataset.py          Dataset loading, swap/corruption injection
results.py          Results aggregation (Results class used by task scripts)
results/            Output CSVs, one per experiment - source of truth
plotting/           Reproduces the paper's figures and tables from results/
outputs/            Raw per-run output dirs, <task>_<dataset>_<timestamp>/
cluster/            SLURM infrastructure: sbatch jobs, matrix submitters,
                    offline wheel/HF-cache bundling
annotation-tool/    Prolific-compatible human annotation platform
human_subset/       The fixed 72-samples-per-dataset human comparison subset
paper/              LaTeX source and figures
```

## Citation

```bibtex
@inproceedings{hradil2026timecatch,
  title     = {What's the Catch? Evaluating Temporal Consistency in Vision-Language Models},
  author    = {Hradil, Marek and S\'{a}nchez Villegas, Danae},
  year      = {2026}
}
```

## Acknowledgments

This work was supported by a research grant (VIL53122) from VILLUM FONDEN. We acknowledge
the EuroHPC Joint Undertaking for awarding this project access to the EuroHPC
supercomputer MareNostrum 5, hosted by the Barcelona Supercomputing Center (BSC), Spain,
under project ID EHPC-DEV-2025D11-030.
