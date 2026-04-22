# jbloom OAI-v5 SAE Loader

Functions for loading jbloom OAI-v5 SAEs from HuggingFace. These are SAELens Standard Format SAEs trained on GPT-2 Small.

## Overview

jbloom OAI-v5 SAEs are a family of 8 repositories containing 96 SAEs total:
- **Model**: GPT-2 Small (~124M parameters, d_model=768)
- **Architecture**: Standard ReLU SAE (OpenAI v5 training method)
- **Dataset**: OpenWebText (Skylion007/openwebtext)
- **Widths**: 32k and 128k features
- **Hook Points**: 4 types (resid_post, resid_mid, mlp_out, attn_out)
- **Layers**: 0-11 (12 layers per repo)

## Repositories

1. `jbloom/GPT2-Small-OAI-v5-32k-resid-post-SAEs` (12 SAEs)
2. `jbloom/GPT2-Small-OAI-v5-128k-resid-post-SAEs` (12 SAEs)
3. `jbloom/GPT2-Small-OAI-v5-32k-resid-mid-SAEs` (12 SAEs)
4. `jbloom/GPT2-Small-OAI-v5-128k-resid-mid-SAEs` (12 SAEs)
5. `jbloom/GPT2-Small-OAI-v5-32k-mlp-out-SAEs` (12 SAEs)
6. `jbloom/GPT2-Small-OAI-v5-128k-mlp-out-SAEs` (12 SAEs)
7. `jbloom/GPT2-Small-OAI-v5-32k-attn-out-SAEs` (12 SAEs)
8. `jbloom/GPT2-Small-OAI-v5-128k-attn-out-SAEs` (12 SAEs)

**Note**: The `GPT2-Small-SAEs-Reformatted` repo is excluded as it has a different layer structure.

## Folder Structure in HuggingFace

```
{repo_id}/
  ├── v5_{width}_layer_0/     (or v5_{width}_layer_0.pt/ for 32k)
  │   ├── cfg.json
  │   └── sae_weights.safetensors
  ├── v5_{width}_layer_1/
  │   ├── cfg.json
  │   └── sae_weights.safetensors
  └── ... (layers 0-11)
```

**Note**: 32k repos use `.pt` extension in folder names (e.g., `v5_32k_layer_0.pt`), while 128k repos don't (e.g., `v5_128k_layer_0`).

## Format

- **Format**: SAELens Standard Format
- **Config**: `cfg.json` (JSON)
- **Weights**: `sae_weights.safetensors` (SafeTensors)
- **Converter**: `sae_lens` (uses `sae_lens_huggingface_loader`)

## Usage

```python
from sae_family_load_convert.jbloom_oai_v5 import (
    load_jbloom_oai_v5_sae,
    cleanup_sae_cache,
)

# Load SAE
sae, metadata = load_jbloom_oai_v5_sae(
    repo_id='jbloom/GPT2-Small-OAI-v5-32k-resid-post-SAEs',
    layer=0,  # Layer 0-11
    device='cuda:0'
)

# Use SAE for analysis
# ...

# Cleanup after analysis
cleanup_sae_cache(metadata)
```

## Hook Name Mapping

- `resid-post` → `blocks.X.hook_resid_post`
- `resid-mid` → `blocks.X.hook_resid_mid`
- `mlp-out` → `blocks.X.hook_mlp_out`
- `attn-out` → `blocks.X.hook_attn_out`

## Cache Management

**Important**: SAEs must be downloaded and cached (HuggingFace Hub requirement). However, **after completing analysis on a particular SAE, the cached files should be deleted** to free disk space.

### Cleanup Function

After analysis is complete, use the `cleanup_sae_cache()` function to delete cached SAE files:

```python
from sae_family_load_convert.jbloom_oai_v5 import load_jbloom_oai_v5_sae, cleanup_sae_cache

# Load SAE
sae, metadata = load_jbloom_oai_v5_sae(...)

# ... perform analysis ...

# Cleanup SAE cache (preferred: use _cache_path like saebench)
cleanup_sae_cache(cache_path=metadata['_cache_path'])

# Or use metadata as fallback
cleanup_sae_cache(metadata=metadata)
```

**Note**: The loader tracks the actual cache path in `metadata['_cache_path']` (similar to saebench loaders), making cleanup straightforward and reliable.

## Testing

See `help/test_jbloom_oai_v5_loading.py` for comprehensive tests that verify:
- SAE loading works correctly
- Activation collection works
- Cache cleanup works for both SAE and LLM

Run tests:
```bash
python help/test_jbloom_oai_v5_loading.py [--device cuda:1] [--layers 0,1,2]
```

