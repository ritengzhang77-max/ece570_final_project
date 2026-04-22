"""
GPT-2 model configuration for systematic SAE training.

This file contains model-specific info that all GPT-2 runners share.
For other models, create a similar file in their own run directory
(e.g., gemma_runs/gemma_config.py, clip_runs/clip_config.py).
"""

GPT2 = {
    "model_name": "gpt2",
    "model_class_name": "HookedTransformer",
    "d_in": 768,
    "layer": 6,
    "hook_name": "blocks.6.hook_mlp_out",
    "dataset_path": "apollo-research/Skylion007-openwebtext-tokenizer-gpt2",
    "is_dataset_tokenized": True,
    "streaming": True,
}
