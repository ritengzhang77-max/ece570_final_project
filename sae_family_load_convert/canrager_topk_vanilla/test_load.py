#!/usr/bin/env python3
"""
Test script for canrager TopK+Vanilla SAE loading.

Tests loading SAEs from canrager repos to verify the loader works correctly.
"""

import sys
from pathlib import Path

# Add parent directories to path
parent_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(parent_dir))

from sae_family_load_convert.canrager_topk_vanilla import (
    load_canrager_sae,
    cleanup_sae_cache,
    cleanup_repo_cache,
)

from analysis2_encoder_decoder_activation_relationship.cleanup_utils import (
    cleanup_model_cache,
)


def test_load_single_sae(
    architecture: str = 'topk',
    width_name: str = '4k',
    layer: int = 12,
    trainer: str = 'trainer_0',
    device: str = None
):
    """Test loading a single SAE."""
    print("="*70)
    print(f"TEST: Loading {architecture} SAE")
    print(f"  Width: {width_name}, Layer: {layer}, Trainer: {trainer}")
    print("="*70)
    
    try:
        sae, metadata = load_canrager_sae(
            architecture=architecture,
            width_name=width_name,
            layer=layer,
            trainer_folder=trainer,
            device=device
        )
        
        print(f"\n✓ Successfully loaded SAE!")
        print(f"  Architecture: {metadata.get('architecture')}")
        print(f"  Width: {metadata.get('width_name')}")
        print(f"  Layer: {metadata.get('layer')}")
        print(f"  Trainer: {metadata.get('trainer')}")
        print(f"  d_in: {sae.cfg.d_in}, d_sae: {sae.cfg.d_sae}")
        print(f"  Hook: {metadata.get('hook_name')}")
        
        # Verify SAE structure
        assert hasattr(sae, 'W_enc'), "SAE missing W_enc"
        assert hasattr(sae, 'W_dec'), "SAE missing W_dec"
        assert hasattr(sae, 'b_enc'), "SAE missing b_enc"
        assert hasattr(sae, 'b_dec'), "SAE missing b_dec"
        
        print(f"  W_enc shape: {sae.W_enc.shape}")
        print(f"  W_dec shape: {sae.W_dec.shape}")
        print(f"  b_enc shape: {sae.b_enc.shape}")
        print(f"  b_dec shape: {sae.b_dec.shape}")
        
        # Clean up cache
        print(f"\n[Cleanup] Cleaning up SAE cache...")
        cleanup_sae_cache(metadata['_cache_path'])
        
        # Note: Test doesn't load the model, so no model cache to clean up
        # But we'll clean up GPU memory
        
        # Clean up GPU memory
        import torch
        import gc
        if torch.cuda.is_available():
            del sae
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print(f"[Cleanup] Cleared GPU cache")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Failed to load SAE: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_all_widths(architecture: str = 'topk', layer: int = 12, trainer: str = 'trainer_0', device: str = None):
    """Test loading SAEs from all widths."""
    print("\n" + "="*70)
    print(f"TEST: Loading {architecture} SAEs from all widths")
    print("="*70)
    
    widths = ['4k', '16k', '65k']
    results = {}
    
    for width in widths:
        print(f"\n--- Testing {width} width ---")
        success = test_load_single_sae(
            architecture=architecture,
            width_name=width,
            layer=layer,
            trainer=trainer,
            device=device
        )
        results[width] = success
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    for width, success in results.items():
        status = "✓ PASS" if success else "❌ FAIL"
        print(f"{width}: {status}")
    
    return all(results.values())


def test_both_architectures(width_name: str = '4k', layer: int = 12, trainer: str = 'trainer_0', device: str = None):
    """Test loading both TopK and Vanilla architectures."""
    print("\n" + "="*70)
    print(f"TEST: Loading both architectures (width: {width_name}, layer: {layer})")
    print("="*70)
    
    architectures = ['topk', 'vanilla']
    results = {}
    
    for arch in architectures:
        print(f"\n--- Testing {arch} architecture ---")
        success = test_load_single_sae(
            architecture=arch,
            width_name=width_name,
            layer=layer,
            trainer=trainer,
            device=device
        )
        results[arch] = success
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    for arch, success in results.items():
        status = "✓ PASS" if success else "❌ FAIL"
        print(f"{arch}: {status}")
    
    return all(results.values())


def test_all_layers(architecture: str = 'topk', width_name: str = '4k', trainer: str = 'trainer_0', device: str = None):
    """Test loading SAEs from all layers."""
    print("\n" + "="*70)
    print(f"TEST: Loading {architecture} SAEs from all layers (width: {width_name})")
    print("="*70)
    
    layers = [5, 12, 19]
    results = {}
    
    for layer in layers:
        print(f"\n--- Testing layer {layer} ---")
        success = test_load_single_sae(
            architecture=architecture,
            width_name=width_name,
            layer=layer,
            trainer=trainer,
            device=device
        )
        results[layer] = success
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    for layer, success in results.items():
        status = "✓ PASS" if success else "❌ FAIL"
        print(f"Layer {layer}: {status}")
    
    return all(results.values())


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test canrager SAE loading")
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (default: auto-detect cuda:0)')
    parser.add_argument('--test', type=str, default='single',
                       choices=['single', 'widths', 'architectures', 'layers', 'all'],
                       help='Test to run (default: single)')
    
    args = parser.parse_args()
    
    if args.test == 'single':
        # Test single SAE
        success = test_load_single_sae(
            architecture='topk',
            width_name='4k',
            layer=12,
            trainer='trainer_0',
            device=args.device
        )
        sys.exit(0 if success else 1)
        
    elif args.test == 'widths':
        # Test all widths
        success = test_all_widths(
            architecture='topk',
            layer=12,
            trainer='trainer_0',
            device=args.device
        )
        sys.exit(0 if success else 1)
        
    elif args.test == 'architectures':
        # Test both architectures
        success = test_both_architectures(
            width_name='4k',
            layer=12,
            trainer='trainer_0',
            device=args.device
        )
        sys.exit(0 if success else 1)
        
    elif args.test == 'layers':
        # Test all layers
        success = test_all_layers(
            architecture='topk',
            width_name='4k',
            trainer='trainer_0',
            device=args.device
        )
        sys.exit(0 if success else 1)
        
    elif args.test == 'all':
        # Run all tests
        print("Running all tests...")
        results = []
        
        results.append(("Single SAE", test_load_single_sae(
            architecture='topk', width_name='4k', layer=12, trainer='trainer_0', device=args.device
        )))
        
        results.append(("All widths", test_all_widths(
            architecture='topk', layer=12, trainer='trainer_0', device=args.device
        )))
        
        results.append(("Both architectures", test_both_architectures(
            width_name='4k', layer=12, trainer='trainer_0', device=args.device
        )))
        
        results.append(("All layers", test_all_layers(
            architecture='topk', width_name='4k', trainer='trainer_0', device=args.device
        )))
        
        # Final cleanup: clean up repo caches for all widths (if needed)
        # Note: We don't clean up model cache here because tests don't load models
        # If you want to clean up model cache after running analyses, do it separately
        print("\n[Final Cleanup] Test complete - no model cache to clean (tests don't load models)")
        
        print("\n" + "="*70)
        print("FINAL SUMMARY")
        print("="*70)
        all_passed = True
        for test_name, success in results:
            status = "✓ PASS" if success else "❌ FAIL"
            print(f"{test_name}: {status}")
            if not success:
                all_passed = False
        
        if all_passed:
            print("\n✅ ALL TESTS PASSED!")
        else:
            print("\n❌ SOME TESTS FAILED!")
        
        sys.exit(0 if all_passed else 1)

