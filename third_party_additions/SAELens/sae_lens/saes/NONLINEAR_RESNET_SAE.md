# Nonlinear ResNet SAEs

Four SAE variants that use a **two-path ResNet encoder**: a nonlinear MLP path and a direct
linear skip connection from the input to the feature dimension. The sparsity mechanism differs
across variants; everything else is shared.

---

## Files

| File | Class (inference / training) | Sparsity |
|---|---|---|
| `nonlinear_resnet_standard_sae.py` | `NonlinearResNetStandardSAE` / `NonlinearResNetStandardTrainingSAE` | L1 |
| `nonlinear_resnet_gated_sae.py` | `NonlinearResNetGatedSAE` / `NonlinearResNetGatedTrainingSAE` | Gated L1 |
| `nonlinear_resnet_jumprelu_sae.py` | `NonlinearResNetJumpReLUSAE` / `NonlinearResNetJumpReLUTrainingSAE` | JumpReLU (L0) |
| `nonlinear_resnet_topk_sae.py` | `NonlinearResNetTopKSAE` / `NonlinearResNetTopKTrainingSAE` | TopK |

Shared helpers (`_compute_resnet_layer_dims`, `_init_weights_resnet`, `_resnet_forward`) live in
`nonlinear_resnet_standard_sae.py` and are imported by the other three files. The gated variant has
its own parallel helpers (`_init_weights_resnet_gated`, `_resnet_gate_forward`) for the gating path.

---

## Architecture

### Encoder: two parallel paths

```
Input x  (shape: [batch, d_in])
  │
  ├── MLP path ──────────────────────────────────────────────────┐
  │     Layer 1:  x         @ W_enc_1 + b_enc_1  → GELU         │
  │     Layer 2:  h1        @ W_enc_2 + b_enc_2  → GELU         │
  │     ...                                                       │
  │     Layer N-1: h_{N-2}  @ W_enc_{N-1} + b_enc_{N-1} → GELU  │
  │     Layer N:  h_{N-1}   @ W_enc_N   + b_enc_N   (linear)    │
  │                                                    mlp_out   │
  │                                                               ↓
  └── Linear skip ──────────────────────────────────────────────►(+)── pre_act ──► sparsity_fn ──► features
        x @ W_skip + b_skip
        (shape: d_in → d_sae)
```

`pre_act = mlp_out + W_skip @ x + b_skip`

The sparsity function applied to `pre_act` depends on the variant:
- **Standard / Gated**: `ReLU(pre_act)` with L1 penalty
- **JumpReLU**: `JumpReLU(pre_act, threshold)` with L0 penalty
- **TopK**: `TopK(pre_act, k)` hard selection

### Decoder

Linear: `x_hat = feature_acts @ W_dec + b_dec`

Identical across all four variants.

---

## Why two paths?

A pure nonlinear MLP encoder (like the nonlinear baseline) needs to be carefully initialised
so that features activate from the very first training step. When that fails the encoder gets
stuck at L0 = 0 and never recovers.

The linear skip `W_skip` solves this cleanly:

- At initialisation, `W_skip` uses standard Kaiming uniform (same as a linear SAE encoder),
  so the model starts with a functioning linear SAE and non-zero L0 on step 1.
- The MLP weights are scaled down by 0.1 at init, so the MLP output is near zero initially
  and does not interfere with the linear path.
- Over training, the MLP learns nonlinear corrections on top of the linear component. The
  network can also learn to suppress the linear path if a purely nonlinear solution is better.
- This is equivalent to the MLP path learning a *residual* correction over the linear baseline.

---

## Config fields

All four configs inherit from `TrainingSAEConfig` / `SAEConfig` and add:

| Field | Type | Default | Description |
|---|---|---|---|
| `encoder_num_layers` | `int` | `3` | Number of MLP layers (including the final linear-to-d_sae layer) |
| `encoder_layer_dims` | `list[int] \| None` | `None` | Explicit hidden dims. If set, `encoder_num_layers` is ignored and recomputed. |
| `encoder_hidden_dim` | `int \| None` | `None` | Legacy field; ignored when `encoder_layer_dims` is set. |
| `encoder_dropout` | `float` | `0.0` | Dropout applied after each hidden GELU layer. |

When `encoder_layer_dims = [h1, h2, ..., hK]` is given, the full MLP sequence is:

```
d_in → h1 → h2 → ... → hK → d_sae
```

with `encoder_num_layers = K + 1` (recomputed automatically at init).

---

## Benchmark configurations

### 5-layer run (`run_gpt2_5layer_resnet.py`)

```
encoder_layer_dims = [1000, 1500, 2000, 3000, 5000]
```

MLP path:    `768 → 1000 → 1500 → 2000 → 3000 → 5000 → 4096`  
Linear skip: `768 → 4096`

| Setting | Value |
|---|---|
| Model | GPT-2, layer 6 MLP output |
| d_sae | 4096 (4k) |
| Architectures | standard, gated, jumprelu, topk |
| Sparsity values per arch | 3 |
| Total runs | 12 |
| Training steps | 30 000 |
| Batch size | 4096 tokens |
| WandB project | `sae_gpt2_4k_nonlinear_resnet_5layer` |
| Output dir | `/data/gavin/sae_aiu_post/nonlinear_resnet_training_4k_5layer` |

### 2-layer run (`run_gpt2_2layer_resnet.py`)

The minimal/ablation variant — one hidden layer of size `d_in`, giving the simplest possible
nonlinear encoder while keeping the linear skip intact.

```
encoder_num_layers = 2   →   _compute_resnet_layer_dims gives [d_in, d_in, d_sae]
```

MLP path:    `768 → 768 → 4096`  (single hidden layer = input size)  
Linear skip: `768 → 4096`

| Setting | Value |
|---|---|
| Model | GPT-2, layer 6 MLP output |
| d_sae | 4096 (4k) |
| Architectures | standard, gated, jumprelu, topk |
| Sparsity values per arch | 3 |
| Total runs | 12 |
| Training steps | 30 000 |
| Batch size | 4096 tokens |
| WandB project | `sae_gpt2_4k_nonlinear_resnet_2layer` |
| Output dir | `/data/gavin/sae_aiu_post/nonlinear_resnet_training_4k_2layer` |

---

## Initialisation details

```python
# MLP layers (all N of them)
W_enc_i  ~ Kaiming_uniform × 0.1    # small init so linear skip dominates early
b_enc_i  = 0

# Linear skip
W_skip   ~ Kaiming_uniform           # normal init — acts like a linear SAE encoder at step 0
b_skip   = 0
```

---

## Weight-folding methods

Both `fold_activation_norm_scaling_factor` and `fold_W_dec_norm` compensate **both**
the final MLP layer weight (`W_enc_N`) and the skip weight (`W_skip`) because both map
directly to the `d_sae`-dimensional pre-activation space.

```python
# fold_activation_norm_scaling_factor (norm-scaling compensation)
W_enc_1  *= scaling_factor   # first layer that sees the input (MLP path)
W_skip   *= scaling_factor   # skip path also sees the input directly
W_dec    /= scaling_factor
b_dec    /= scaling_factor

# fold_W_dec_norm (decoder norm normalisation, JumpReLU / TopK only)
W_enc_N  *= W_dec_norms      # final MLP layer → d_sae
b_enc_N  *= W_dec_norms
W_skip   *= W_dec_norms      # skip layer → d_sae
b_skip   *= W_dec_norms
W_dec    /= W_dec_norms
```
