#!/usr/bin/env python3
"""Extract list of supported models from transformer_lens"""

import sys
sys.path.append('/home/gavin/sae/SAELens-main')
from transformer_lens import HookedTransformer

try:
    # Try to load an invalid model to get the error message with supported models
    model = HookedTransformer.from_pretrained("invalid-model-name")
except Exception as e:
    error_msg = str(e)
    # Extract the list of supported models from the error message
    import re
    match = re.search(r"Valid official model names.*?:\s*\[(.*?)\]", error_msg, re.DOTALL)
    if match:
        models_str = match.group(1)
        # Parse the list
        models = [m.strip().strip("'\"") for m in models_str.split(',')]
        print("=" * 80)
        print("TRANSFORMER_LENS SUPPORTED MODELS")
        print("=" * 80)
        print(f"\nTotal: {len(models)} models\n")
        
        # Group by prefix
        grouped = {}
        for model in models:
            prefix = model.split('/')[0] if '/' in model else model.split('-')[0]
            if prefix not in grouped:
                grouped[prefix] = []
            grouped[prefix].append(model)
        
        # Print grouped
        for prefix in sorted(grouped.keys()):
            print(f"\n{prefix}:")
            for model in sorted(grouped[prefix]):
                print(f"  - {model}")
        
        # Save to file
        with open("transformer_lens_supported_models.txt", "w") as f:
            f.write("TRANSFORMER_LENS SUPPORTED MODELS\n")
            f.write("=" * 80 + "\n\n")
            for prefix in sorted(grouped.keys()):
                f.write(f"\n{prefix}:\n")
                for model in sorted(grouped[prefix]):
                    f.write(f"  {model}\n")
        
        print(f"\n\nSaved full list to: transformer_lens_supported_models.txt")
    else:
        print("Could not extract model list from error message")
        print("\nError message:")
        print(error_msg[:500])

