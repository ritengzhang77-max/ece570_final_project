# ECE 570 Project — Nonlinear Sparse Autoencoders

Code and evaluation scripts accompanying the project report *Exploring Nonlinear
Encoders for Sparse Autoencoders*. The project extends the standard linear-encoder
Sparse Autoencoder (SAE) formulation with a 2-layer ResNet-style encoder and
evaluates whether the resulting features are more monosemantic, better localized,
and competitive on common SAE-Bench tasks.

## Repository layout

```
ece570_project/
├── README.md                          <-- this file
├── systematic_training/               <-- trains SAEs (linear + nonlinear + resnet)
│   ├── gpt2_runs/                       runners for GPT-2 residual-stream SAEs
│   ├── clip_runs/                       runners for CLIP-ViT image-token SAEs
│   ├── llava_runs/                      runners for LLaVA SAEs
│   ├── helper_linear/                   config helpers (linear)
│   ├── helper_nonlinear/                config helpers (1-hidden-layer MLP encoder)
│   ├── helper_nonlinear_resnet/         config helpers (2-layer ResNet encoder)
│   ├── shared/                          training + aggregation utilities
│   └── scripts/                         orchestration entrypoints
├── evaluation/                        <-- all metrics & analyses in the paper
│   ├── m2_3_sparsity_dead_neuron_feature_distribution/
│   ├── m4_monosemanticity/              MS score (LLM-explanation + auto-interp)
│   ├── m5_redundancy/
│   ├── m6_fp_fn/                        false-positive / false-negative scores
│   ├── m7_analysis1_activation_geometry/
│   ├── m8_analysis2_angular_distance/
│   ├── m9_analysis5_mean_direction/
│   ├── m10_absorption_splitting/        (cache/ excluded; regenerate via runners)
│   ├── m11_composition/
│   ├── m_boundary_curvature/
│   ├── core/                            shared evaluation utilities
│   ├── metrics/                         result aggregation helpers
│   └── vis/                             per-metric plotting
├── sae_family_load_convert/           <-- load / convert helpers for released
│                                          SAE checkpoints (SAE-Bench, Canrager,
│                                          JBloom OpenAI v5, etc.)
├── help/                              <-- cache-cleanup / model-probe scripts
├── vis_results/                       <-- aggregated figures used in the report
└── third_party_additions/             <-- files ADDED to third-party libraries
    ├── SAELens/                         see "Third-party modifications" below
    └── sae-for-vlm/
```

## Authorship

**Author-written (primary contribution):**
- All files under `systematic_training/`, `evaluation/`, `sae_family_load_convert/`,
  `help/`, and `vis_results/`.

**Adapted / built on third-party libraries (used unmodified unless listed below):**
- **SAELens** (https://github.com/jbloomAus/SAELens) — pip-installable; the
  nonlinear and nonlinear-ResNet SAE classes I added to the fork are in
  `third_party_additions/SAELens/`.
- **sae-for-vlm** (https://github.com/rmoorman/sae-for-vlm) — used as the
  MS-score reference implementation; my custom nonlinear trainers are in
  `third_party_additions/sae-for-vlm/`.
- **TransformerLens** (https://github.com/TransformerLensOrg/TransformerLens) —
  used unmodified (hook sites + model loading).

## Third-party modifications

The files below were **added** to the respective upstream repositories. They are
copied here verbatim so the grader can inspect the full additions without
needing to clone or diff the forks.

### SAELens (`third_party_additions/SAELens/sae_lens/`)

New SAE class files added under `saes/`:

| File | LOC | Purpose |
|------|-----|---------|
| `saes/nonlinear_standard_sae.py`        | 343 | Standard SAE with 1-hidden-layer MLP encoder |
| `saes/nonlinear_topk_sae.py`            | 314 | TopK SAE, MLP encoder |
| `saes/nonlinear_gated_sae.py`           | 403 | Gated SAE, MLP encoder |
| `saes/nonlinear_jumprelu_sae.py`        | 299 | JumpReLU SAE, MLP encoder |
| `saes/nonlinear_resnet_standard_sae.py` | 317 | Standard SAE with 2-layer ResNet encoder |
| `saes/nonlinear_resnet_topk_sae.py`     | 229 | TopK SAE, ResNet encoder |
| `saes/nonlinear_resnet_gated_sae.py`    | 307 | Gated SAE, ResNet encoder |
| `saes/nonlinear_resnet_jumprelu_sae.py` | 229 | JumpReLU SAE, ResNet encoder |
| `saes/matryoshka_nonlinear_topk_sae.py` | 167 | Matryoshka TopK with nonlinear encoder |
| `saes/NONLINEAR_RESNET_SAE.md`          |  -  | design notes |

Modified registration files:
- `sae_lens/__init__.py` — added exports for the 9 classes above.
- `sae_lens/saes/__init__.py` — added imports so the new classes are picked up
  by the SAE registry.

All other SAELens files are used **unmodified**.

### sae-for-vlm (`third_party_additions/sae-for-vlm/dictionary_learning/trainers/`)

New trainer files added:

| File | LOC | Purpose |
|------|-----|---------|
| `trainers/nonlinear.py`            | 627 | Nonlinear-encoder trainer variants |
| `trainers/matroyshka_nonlinear.py` | 409 | Matryoshka nonlinear-encoder trainer |

All other sae-for-vlm files are used **unmodified**. The MS-score pipeline
itself (LLM-explanation-then-prediction scoring) is from the original paper and
is used as-is.

## Installation

```bash
# Python 3.10+
python -m venv .venv && source .venv/bin/activate
pip install torch transformers datasets einops tqdm wandb
pip install sae-lens transformer-lens
# For the nonlinear / ResNet SAE classes, install SAELens from the forked
# source after dropping in the files from third_party_additions/SAELens/:
#   pip install -e /path/to/SAELens-main
```

## How to run

### Training

```bash
# GPT-2 residual-stream, linear encoder
python systematic_training/gpt2_runs/run_linear.py   --device cuda:0

# GPT-2, 2-layer ResNet encoder
python systematic_training/gpt2_runs/run_resnet.py   --device cuda:0

# CLIP-ViT, nonlinear ResNet encoder
python systematic_training/clip_runs/run_resnet.py   --device cuda:0
```

Checkpoints are written under `/data/gavin/sae/...` (paths configurable in
`systematic_training/shared/training_config.py`).

### Evaluation

Each `evaluation/mX_*/` folder has a `runners/` subdirectory with
per-metric-per-family runners. Typical invocation:

```bash
python evaluation/m4_monosemanticity/runners/run_all_gpt2.py   --device cuda:0
python evaluation/m6_fp_fn/runners/run_all_clip.py             --device cuda:1
```

Results land under `/data/gavin/sae/benchmark/...` as JSON; aggregation scripts
in `evaluation/metrics/` and `sae_family_load_convert/` combine them into the
tables and figures shown in the report.

### Plotting

`vis_results/` contains the aggregated figures. Per-metric plotters live in
`evaluation/vis/` and `evaluation/mX_*/vis/`.

## Data / checkpoints

Trained checkpoints, wandb logs, and large cached activations are **not** in
this bundle (they total several hundred GB). Every experiment can be reproduced
from the runners — the commands above write checkpoints to disk and evaluation
scripts read from the same locations.

## Notes for the grader

- The author-written code lives in `systematic_training/`, `evaluation/`,
  `sae_family_load_convert/`, `help/`, and `vis_results/`.
- All third-party code that was modified is surfaced under
  `third_party_additions/` with exact file paths that mirror the upstream layout.
- Any third-party library imported but not listed under `third_party_additions/`
  is used **verbatim** from its public release.
