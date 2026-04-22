# SAE Bench Loader

Functions for loading and converting SAE Bench models from HuggingFace.

## SAE Bench Overview

SAE Bench provides baseline SAEs trained on:
- **Models**: Pythia-160M, Gemma-2-2B
- **Widths**: 4k, 16k, 65k features
- **Architectures**: ReLU, TopK, BatchTopK, JumpReLU, Gated, P-anneal, Matryoshka BatchTopK
- **Layers**: Layer 8 (Pythia), Layer 12 (Gemma)
- **Sparsities**: ~20 to ~640

## HuggingFace Repositories

- Pythia-160M 4k: `adamkarvonen/saebench_pythia-160m-deduped_width-2pow12_date-0108`
- Pythia-160M 16k: `adamkarvonen/saebench_pythia-160m-deduped_width-2pow14_date-0108`
- Pythia-160M 65k: `adamkarvonen/saebench_pythia-160m-deduped_width-2pow16_date-0108`
- Gemma-2-2B 4k: `adamkarvonen/saebench_gemma-2-2b_width-2pow12_date-0108`
- Gemma-2-2B 16k: `canrager/saebench_gemma-2-2b_width-2pow14_date-0107`
- Gemma-2-2B 65k: `canrager/saebench_gemma-2-2b_width-2pow16_date-0107`

## Folder Structure in HuggingFace

```
{SAE_TYPE}/{layer}/{trainer}/
  ├── ae.pt          # PyTorch checkpoint
  └── config.json    # Configuration
```

Example: `TopK_pythia-160m-deduped__0108/resid_post_layer_8/trainer_0/`

## Format Conversion

SAE Bench format:
- `encoder.weight`: [d_sae, d_in]
- `decoder.weight`: [d_in, d_sae]
- `encoder.bias`: [d_sae]
- `b_dec`: [d_in]

SAELens format:
- `W_enc`: [d_in, d_sae] (transpose of encoder.weight)
- `W_dec`: [d_sae, d_in] (transpose of decoder.weight)
- `b_enc`: [d_sae]
- `b_dec`: [d_in]

## Usage

### Loading for SAELens

See `test_load.py` for examples of loading different SAE Bench models.

```python
from load_saebench_sae import load_saebench_sae

# Load SAE Bench SAE and convert to SAELens format
sae, metadata = load_saebench_sae(
    repo_id="adamkarvonen/saebench_pythia-160m-deduped_width-2pow16_date-0108",
    sae_type_folder="TopK_pythia-160m-deduped__0108",
    layer_folder="resid_post_layer_8",
    trainer_folder="trainer_0",
)
```

### Converting to Sparsify/Delphi Format

If you need to use SAE Bench models with Delphi (which expects Sparsify format), use `convert_saebench_to_sparsify_format()`:

```python
from pathlib import Path
from load_saebench_sae import download_saebench_sae, convert_saebench_to_sparsify_format

# Download SAE Bench SAE
sae_path = download_saebench_sae(
    repo_id="adamkarvonen/saebench_pythia-160m-deduped_width-2pow16_date-0108",
    sae_type_folder="TopK_pythia-160m-deduped__0108",
    layer_folder="resid_post_layer_8",
    trainer_folder="trainer_0",
)

# Convert to Sparsify/Delphi format
output_dir = Path("/path/to/output")
hookpoint = "layers.8"  # Delphi hookpoint format
cfg_path, weights_path = convert_saebench_to_sparsify_format(
    saebench_dir=sae_path,
    output_dir=output_dir,
    hookpoint=hookpoint,
    overwrite=False
)

# Now Delphi can load it from: {output_dir}/{hookpoint}/
# Delphi expects: {output_dir}/{hookpoint}/cfg.json and {output_dir}/{hookpoint}/sae.safetensors
```

**Sparsify/Delphi Format**:
- `cfg.json`: Contains `d_in`, `num_latents`, `expansion_factor`, `k` (for TopK), etc.
- `sae.safetensors`: SafeTensors file with `encoder.weight`, `encoder.bias`, `W_dec`, `b_dec`

## Cache Management

**Important**: SAEs must be downloaded and cached (HuggingFace Hub requirement). However, **after completing analysis on a particular SAE, the cached files should be deleted** to free disk space.

### Cleanup Function

After analysis is complete, use the `cleanup_sae_cache()` function to delete cached SAE files:

```python
from load_saebench_sae import load_saebench_sae, cleanup_sae_cache

# Load SAE
sae, metadata = load_saebench_sae(...)

# ... perform analysis ...

# Clean up cache after analysis
cleanup_sae_cache(metadata['_cache_path'])
```

**Note**: Only SAEs need cache cleanup. LLM models use transformers library caching (separate, automatic) and don't require manual cleanup.

