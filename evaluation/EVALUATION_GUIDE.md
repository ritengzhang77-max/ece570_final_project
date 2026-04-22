# Evaluation Guide

## Directory Structure

```
evaluation/
  EVALUATION_GUIDE.md
  metrics/                                  # Shared utilities only
    shared.py                               #   Checkpoint discovery, SAE loading, skip logic
    migrate_dame.py                         #   Copy DAME results into checkpoint folders
  aiu_bench/
    m2_3_sparsity_dead_neuron_feature_distribution/              # Core analysis: effective sparsity + dead features
    m4_monosemanticity/                     # DAME core + runners
      dominance_aware_auto_inter_score/
        core/                               #   DAME evaluation framework
        runners/                            #   DAME runner scripts per training group
    m5_redundancy/                          # Core analysis + runner
      quantile_redundancy_analysis.py       #   Core redundancy functions
      run_redundancy.py                     #   Runner
  m6_fp_fn/                                 # FP/FN analysis + runner
    run_fp_fn.py                            #   Runner
  m7_analysis1_activation_geometry/         # Geometry analysis + runner
    pairwise_torus_detection.py             #   Core geometry functions
    within_shell_uniformity.py              #   Core uniformity functions
    run_activation_geometry.py              #   Runner
  m8_analysis2_angular_distance/            # Angular distance analysis + runner
    angular_distance_analysis.py            #   Core angular distance functions
    run_angular_distance.py                 #   Runner
  m9_analysis5_mean_direction/              # Mean direction analysis + runner
    mean_direction_analysis.py              #   Core divergence functions
    run_mean_direction.py                   #   Runner
  vis/                                      # Comparison scripts (each takes 2 group dirs)
    compare_shared.py                       #   Shared plotting utilities
    compare_1_completeness.py               #   Compare EV + MSE
    compare_2_sparsity.py                   #   Compare L0
    compare_3_dead_features.py              #   Compare dead feature count
    compare_4_monosemanticity.py            #   Compare DAME scores
    compare_5_redundancy.py                 #   Compare redundancy
    compare_6_fp_fn.py                      #   Compare FP/FN rates
    compare_7_activation_geometry.py        #   Compare weight geometry
    compare_8_angular_distance.py           #   Compare angular distances
    compare_9_mean_direction.py             #   Compare mean direction divergence
```

---

## Metric Overview

### Group 1: Core metrics (from training, no runner needed)

Already in each checkpoint's `final_metrics.json`:

| # | Metric | Key | Description |
|---|--------|-----|-------------|
| 1 | Completeness (EV) | `explained_variance` | Fraction of activation variance explained by SAE reconstruction |
| 1b | MSE | `mse_loss` | Mean squared reconstruction error |
| 2 | Sparsity (L0) | `l0` | Average number of active features per token |
| 3 | Dead features | `dead_features` | Number of features that never fire |

### Group 2: Metrics requiring dedicated runners

All runners save results as JSON **inside each checkpoint folder** (Option A).

| # | Metric | Runner | Output file | Needs GPU model? |
|---|--------|--------|-------------|-----------------|
| 4 | Monosemanticity (DAME) | `aiu_bench/m4_monosemanticity/.../runners/run_dame_*.py` | `dame_results.json` | Yes (Mistral-7B) |
| 5 | Redundancy | `aiu_bench/m5_redundancy/run_redundancy.py` | `redundancy.json` | Yes (GPT-2) |
| 6 | FP/FN rates | `m6_fp_fn/run_fp_fn.py` | `fp_fn.json` | Yes (GPT-2) |
| 7 | Activation geometry | `m7_analysis1_activation_geometry/run_activation_geometry.py` | `activation_geometry.json` | No (weights only) |
| 8 | Angular distance | `m8_analysis2_angular_distance/run_angular_distance.py` | `angular_distance.json` | Yes (GPT-2) |
| 9 | Mean direction | `m9_analysis5_mean_direction/run_mean_direction.py` | `mean_direction.json` | Yes (GPT-2) |

### Group 3: Comparison / visualization (`vis/`)

Each `compare_N_*.py` takes `--dir-a` and `--dir-b` (two training group base dirs)
and produces scatter plots comparing that metric across all matching SAEs.

---

## What each metric measures

### 4. Monosemanticity (DAME)
Dominance-Aware Monosemantic Evaluation. Samples features by dominance quantiles,
generates natural language explanations via Mistral-7B, then evaluates with
token-based and sentence-based multiple-choice ranking tasks. Measures whether
individual features have interpretable, consistent meanings.

### 5. Redundancy
Computes pairwise cosine similarity of encoder and decoder weight vectors,
stratified by firing frequency quantiles (Q1=most active, Q4=least active)
and dominance quantiles. Counts redundant pairs above thresholds (0.7, 0.9).
High redundancy = wasted capacity on duplicate features.

### 6. FP/FN rates
**False Positive**: For each active feature, zero it out. If MSE decreases,
the feature was hurting reconstruction (false positive).
**False Negative**: For sampled inactive features, activate at 1.0. If MSE
decreases, the feature should have fired but didn't (false negative).

### 7. Activation geometry
Analyzes geometric distribution of learned weight vectors on the unit sphere:
- Pairwise angular distances (mean, std, min, max)
- Surface coverage at various thresholds
- Hole indicators (gaps in feature coverage)
- Classification: TORUS-LIKE / UNIFORM / CLUSTERED
- Within-shell uniformity across distance bins

### 8. Angular distance (encoder-decoder-activation)
For features that actually fire on each input, computes:
- Encoder vector <-> input activation angle
- Decoder vector <-> input activation angle
- Encoder vector <-> decoder vector angle
Stratified by activation magnitude percentiles (top 25%, 50%, 75%, 100%).
Reveals alignment between learned representations and data.

### 9. Mean direction divergence
Computes the mean direction of raw activations, then measures how far
encoder and decoder weight vectors diverge from this mean direction.
Large divergence = features capture diverse directions beyond the mean;
small divergence = features cluster near the dominant activation direction.

---

## Checkpoint folder structure (after all metrics)

```
training_results/gpt2/linear/4k/checkpoints/standard_L6_4k_l1_coefficient0.1/
  sae_weights.safetensors       # SAE weights
  cfg.json                      # SAE config
  runner_cfg.json               # Training runner config
  final_metrics.json            # Metrics 1-3: EV, MSE, L0, dead features
  meta.json                     # Training metadata
  dame_results.json             # Metric 4: monosemanticity (DAME)
  redundancy.json               # Metric 5: redundancy analysis
  fp_fn.json                    # Metric 6: false positive/negative rates
  activation_geometry.json      # Metric 7: weight vector geometry
  angular_distance.json         # Metric 8: enc/dec/activation angles
  mean_direction.json           # Metric 9: divergence from mean direction
```

---

## Running metrics

### Metrics 5-9 runners

All follow the same pattern:

```bash
# Example: metric 5
python evaluation/aiu_bench/m5_redundancy/run_redundancy.py \
    --base-dir /data/gavin/sae_aiu_post/training_results/gpt2/linear --device cuda:0

# Example: metric 7
python evaluation/m7_analysis1_activation_geometry/run_activation_geometry.py \
    --base-dir /data/gavin/sae_aiu_post/training_results/gpt2/linear --device cuda:0
```

### DAME runners (metric 4)

DAME uses separate runner scripts (async, loads Mistral-7B):

```
evaluation/aiu_bench/m4_monosemanticity/dominance_aware_auto_inter_score/runners/
  run_dame_linear_gpt2.py                   # 160 linear SAEs
  run_dame_nonlinear_resnet_2layer_gpt2.py  # 80 resnet 2-layer SAEs (DONE)
  run_dame_nonlinear_resnet_3layer_gpt2.py  # 80 resnet 3-layer SAEs
```

DAME results are saved to `/data/gavin/sae_aiu_post/dame/`.
Use `evaluation/metrics/migrate_dame.py` to copy into checkpoint folders:

```bash
python evaluation/metrics/migrate_dame.py            # dry-run
python evaluation/metrics/migrate_dame.py --execute   # copy
```

### Comparison scripts (vis/)

```bash
python evaluation/vis/compare_1_completeness.py \
    --dir-a /data/gavin/sae_aiu_post/training_results/gpt2/linear \
    --dir-b /data/gavin/sae_aiu_post/training_results/gpt2/resnet
```

### Systematic training groups

| Run name | Base dir | SAEs |
|----------|----------|------|
| gpt2/linear | `training_results/gpt2/linear` | 160 (4k/8k/16k/32k x 4 arch x 10 sparsity) |
| gpt2/nonlinear | `training_results/gpt2/nonlinear` | 160 (2layer/3layer x 4k/8k x 4 arch x 10 sparsity) |
| gpt2/resnet | `training_results/gpt2/resnet` | 160 (2layer/3layer x 4k/8k x 4 arch x 10 sparsity) |
| clip/resnet | `training_results/clip/resnet` | 30 (2layer x 4k/8k x 5 arch x 3 sparsity) |

### Skip logic

All runners check for `<metric>.json` in the checkpoint folder before running.
Re-running is safe — it will skip already-computed SAEs.

---

## Estimated runtime per SAE (single GPU)

| Metric | Time per SAE | Notes |
|--------|-------------|-------|
| 4 DAME | ~20-25 min | Loads Mistral-7B for explanation + eval |
| 5 Redundancy | ~30-60s | 3 batches for firing stats |
| 6 FP/FN | ~60-120s | 2000 tokens, per-feature ablation |
| 7 Geometry | ~5-15s | Weights only, no model needed |
| 8 Angular dist | ~30-60s | 15 batches of activations |
| 9 Mean direction | ~30-60s | 30 batches of activations |
