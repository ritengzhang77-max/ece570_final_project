# SAE Bench Models - Complete List

## Overview

SAE Bench provides a comprehensive suite of baseline SAEs with:
- **7 SAE varieties**
- **3 widths** (4k, 16k, 65k features)
- **2 base models** (Pythia-160M, Gemma-2-2B)
- **Total: 42 SAE models** (6 repos × 7 SAE types)

## SAE Varieties

1. **ReLU (Standard)** - Anthropic April Update
2. **TopK** - Top-k activation
3. **BatchTopK** - Batched top-k
4. **JumpReLU** - Jump ReLU activation
5. **Gated** - Gated activation
6. **P-anneal** - P-annealing
7. **Matryoshka BatchTopK** - Matryoshka batched top-k

## HuggingFace Repositories

### Pythia-160M Models (Layer 8)

#### 4k Width
- **Repo**: `adamkarvonen/saebench_pythia-160m-deduped_width-2pow12_date-0108`
- **Layer**: `resid_post_layer_8`
- **SAE Types**:
  - `Standard_pythia-160m-deduped__0108` (ReLU)
  - `TopK_pythia-160m-deduped__0108`
  - `BatchTopK_pythia-160m-deduped__0108`
  - `JumpReLU_pythia-160m-deduped__0108`
  - `Gated_pythia-160m-deduped__0108`
  - `P-anneal_pythia-160m-deduped__0108`
  - `Matryoshka_BatchTopK_pythia-160m-deduped__0108`

#### 16k Width
- **Repo**: `adamkarvonen/saebench_pythia-160m-deduped_width-2pow14_date-0108`
- **Layer**: `resid_post_layer_8`
- **SAE Types**: Same as 4k width

#### 65k Width
- **Repo**: `adamkarvonen/saebench_pythia-160m-deduped_width-2pow16_date-0108`
- **Layer**: `resid_post_layer_8`
- **SAE Types**: Same as 4k width

### Gemma-2-2B Models (Layer 12)

#### 4k Width
- **Repo**: `adamkarvonen/saebench_gemma-2-2b_width-2pow12_date-0108`
- **Layer**: `resid_post_layer_12`
- **SAE Types**:
  - `Standard_gemma-2-2b__0108` (ReLU)
  - `TopK_gemma-2-2b__0108`
  - `BatchTopK_gemma-2-2b__0108`
  - `JumpReLU_gemma-2-2b__0108`
  - `Gated_gemma-2-2b__0108`
  - `P-anneal_gemma-2-2b__0108`
  - `Matryoshka_BatchTopK_gemma-2-2b__0108`

#### 16k Width
- **Repo**: `canrager/saebench_gemma-2-2b_width-2pow14_date-0107`
- **Layer**: `resid_post_layer_12`
- **SAE Types**: Same as 4k width (note: repo owner is different)

#### 65k Width
- **Repo**: `canrager/saebench_gemma-2-2b_width-2pow16_date-0107`
- **Layer**: `resid_post_layer_12`
- **SAE Types**: Same as 4k width (note: repo owner is different)

## Folder Structure in HuggingFace

Each SAE is organized as:
```
{SAE_TYPE}/{layer}/{trainer}/
  ├── ae.pt          # PyTorch checkpoint
  └── config.json    # Configuration
```

Example path:
- `TopK_pythia-160m-deduped__0108/resid_post_layer_8/trainer_0/`

## Training Details

- **Sparsities**: ~20 to ~640 (6 different sparsity levels)
- **Checkpoints**: Available throughout training for TopK and ReLU variants (Gemma-2-2B 16k and 65k)
- **Dataset**: Trained on tokenized Pile dataset (NeelNanda/pile-10k)

## Usage Example

```python
from sae_family_load_convert.saebench import load_saebench_sae

# Load Pythia-160M TopK 16k width
sae, metadata = load_saebench_sae(
    repo_id="adamkarvonen/saebench_pythia-160m-deduped_width-2pow14_date-0108",
    sae_type_folder="TopK_pythia-160m-deduped__0108",
    layer_folder="resid_post_layer_8",
    trainer_folder="trainer_0",
    device="cpu"
)
```

## Testing

Run comprehensive tests:
```bash
cd sae_family_load_convert/saebench
python test_load.py --mode sample    # Fast: test representative sample
python test_load.py --mode pythia    # Test all Pythia models
python test_load.py --mode gemma     # Test all Gemma models
python test_load.py --mode all       # Test everything (slow)
```

