# Sparsity Hyperparameter Range Analysis

Based on 466 completed GPT-2 training runs (146 linear, 160 nonlinear, 160 resnet).

---

## Summary of Issues

| Issue | Affected Runs | Severity |
|-------|--------------|----------|
| Nonlinear/ResNet standard & gated: L1 too high (2.0-5.0) kills SAE | 65 runs with EV < 0.4 | Critical |
| Nonlinear/ResNet jumprelu: L0 coeff too high (0.6-1.0) | ~12 runs with EV < 0.4 | Moderate |
| Linear gated/standard at L1=0.1: too little sparsity | 16 runs with EV > 0.995, L0 > 500 | Minor |
| TopK: no degenerate runs across any architecture | 0 | None |

---

## 1. Nonlinear/ResNet standard & gated — L1 range too wide

The L1 grid `[0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]` works for linear SAEs but is
catastrophic for nonlinear/resnet at the high end. Nonlinear encoders are much more sensitive to L1
regularization — values >= 2.0 produce 100% dead features and EV ~ 0.

### Collapsed runs (EV ~ 0, L0 = 0, 100% dead features)

```
nonlinear_gated_L6_3layer_8k_l1_coefficient3.0     ev=-0.0006  l0=0.0  mse=749.2
nonlinear_gated_L6_3layer_4k_l1_coefficient3.0     ev=-0.0006  l0=0.0  mse=768.3
nonlinear_gated_L6_3layer_8k_l1_coefficient5.0     ev=-0.0006  l0=0.0  mse=763.6
nonlinear_standard_L6_3layer_4k_l1_coefficient3.0  ev=-0.0005  l0=0.0  mse=766.9
nonlinear_gated_L6_2layer_8k_l1_coefficient4.0     ev=-0.0005  l0=0.0  mse=752.2
nonlinear_standard_L6_2layer_8k_l1_coefficient4.0  ev=-0.0005  l0=0.0  mse=754.6
nonlinear_standard_L6_2layer_4k_l1_coefficient4.0  ev=-0.0004  l0=0.0  mse=754.1
nonlinear_standard_L6_2layer_4k_l1_coefficient3.0  ev=-0.0004  l0=0.0  mse=757.1
nonlinear_standard_L6_2layer_4k_l1_coefficient5.0  ev=-0.0004  l0=0.0  mse=753.0
nonlinear_gated_L6_2layer_4k_l1_coefficient4.0     ev=-0.0004  l0=0.0  mse=764.3
nonlinear_gated_L6_2layer_4k_l1_coefficient5.0     ev=-0.0004  l0=0.0  mse=765.6
(... and many more)
```

ResNet shows the same pattern at high L1:
```
nonlinear_resnet_standard_L6_3layer_4k_l1_coefficient5.0  ev=-0.0005  l0=0.0  mse=750.3
nonlinear_resnet_gated_L6_3layer_4k_l1_coefficient5.0     ev=-0.0004  l0=0.0  mse=755.0
nonlinear_resnet_gated_L6_3layer_8k_l1_coefficient5.0     ev=-0.0004  l0=0.0  mse=757.1
nonlinear_resnet_standard_L6_3layer_8k_l1_coefficient5.0  ev=-0.0003  l0=0.0  mse=759.7
```

### Dead features > 95% of d_sae (60 runs total)

Nearly all are nonlinear/resnet standard and gated with L1 >= 1.0:
```
nonlinear_standard_L6_2layer_4k_l1=1.0   dead=3897/4096 (95%)  l0=88   ev=0.44
nonlinear_standard_L6_2layer_4k_l1=3.0   dead=4096/4096 (100%) l0=0    ev=-0.00
nonlinear_gated_L6_2layer_8k_l1=2.0      dead=8058/8192 (98%)  l0=33   ev=0.34
nonlinear_gated_L6_3layer_8k_l1=1.0      dead=8028/8192 (98%)  l0=80   ev=0.46
```

### Recommendation

For nonlinear/resnet standard & gated, use a lower L1 range:
```
Current:      [0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
Recommended:  [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0]
```

---

## 2. Nonlinear/ResNet jumprelu — L0 coefficient range too wide

L0 coefficients 0.6-1.0 produce EV ~ 0.2-0.4 with L0 ~ 1-7 (over-sparse).

```
nonlinear_jumprelu_L6_3layer_4k_l0=1.0   ev=0.19  l0=1.5
nonlinear_jumprelu_L6_3layer_4k_l0=0.8   ev=0.21  l0=1.8
nonlinear_jumprelu_L6_3layer_8k_l0=1.0   ev=0.21  l0=1.6
nonlinear_jumprelu_L6_2layer_4k_l0=1.0   ev=0.33  l0=4.2
nonlinear_jumprelu_L6_2layer_8k_l0=1.0   ev=0.37  l0=4.5
resnet_jumprelu_L6_2layer_8k_l0=1.0      ev=0.37  l0=5.2
resnet_jumprelu_L6_2layer_4k_l0=1.0      ev=0.39  l0=5.5
resnet_jumprelu_L6_3layer_4k_l0=1.0      ev=0.39  l0=5.4
```

### Recommendation

Cap L0 coefficient at ~0.4:
```
Current:      [0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0]
Recommended:  [0.01, 0.02, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]
```

---

## 3. Linear gated/standard at low L1 — too little sparsity

16 runs have EV > 0.995 with L0 > 500 — essentially dense reconstructions, not useful as
sparse autoencoders.

```
gated_L6_4k_l1=0.1      ev=0.9998  l0=1565   mse=0.18
gated_L6_8k_l1=0.1      ev=0.9996  l0=2291   mse=0.33
gated_L6_16k_l1=0.1     ev=0.9994  l0=3475   mse=0.47
gated_L6_32k_l1=0.1     ev=0.9987  l0=5974   mse=1.01
standard_L6_4k_l1=0.1   ev=0.9966  l0=1714   mse=2.59
standard_L6_8k_l1=0.1   ev=0.9957  l0=2901   mse=3.28
```

### Recommendation

For linear standard & gated, start L1 at 0.2 or 0.3:
```
Current:      [0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
Recommended:  [0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0]
```

---

## 4. TopK — no issues

TopK is the most stable architecture across all encoder types. No degenerate runs.

| Type | EV range | L0 range |
|------|----------|----------|
| linear topk | 0.494 — 0.987 | 10 — 500 |
| nonlinear topk | 0.489 — 0.943 | 10 — 500 |
| resnet topk | 0.504 — 0.960 | 10 — 500 |

The k grid `[10, 20, 30, 50, 75, 100, 150, 200, 300, 500]` provides good coverage.

---

## EV Range Summary (all architectures)

| Type | Architecture | EV min | EV max | L0 min | L0 max | Flags |
|------|-------------|--------|--------|--------|--------|-------|
| linear | standard | 0.434 | 0.997 | 20 | 7314 | dense at low L1 |
| linear | gated | 0.558 | 1.000 | 18 | 5974 | dense at low L1 |
| linear | jumprelu | 0.443 | 0.973 | 6 | 467 | OK |
| linear | topk | 0.494 | 0.987 | 10 | 500 | OK |
| nonlinear | standard | -0.000 | 0.994 | 0 | 1855 | collapsed at high L1 |
| nonlinear | gated | -0.001 | 0.999 | 0 | 1288 | collapsed at high L1 |
| nonlinear | jumprelu | 0.189 | 0.947 | 1 | 556 | over-sparse at high L0 |
| nonlinear | topk | 0.489 | 0.943 | 10 | 500 | OK |
| resnet | standard | -0.000 | 0.997 | 0 | 2391 | collapsed at high L1 |
| resnet | gated | -0.000 | 0.991 | 0 | 1344 | collapsed at high L1 |
| resnet | jumprelu | 0.370 | 0.888 | 5 | 326 | over-sparse at high L0 |
| resnet | topk | 0.504 | 0.960 | 10 | 500 | OK |

---

*Analysis date: 2026-04-02*
*Data: 466 GPT-2 runs (146 linear + 160 nonlinear + 160 resnet), 30k steps each*
