#!/usr/bin/env python3
"""
Comprehensive Test Script for Loading SAE Bench Models

This script tests loading ALL available SAE Bench models from HuggingFace to ensure
the loading and conversion functions work correctly across all SAE types.

SAE Bench provides:
- 7 SAE varieties: ReLU (Standard), TopK, BatchTopK, JumpReLU, Gated, P-anneal, Matryoshka BatchTopK
- 3 widths: 4k, 16k, 65k
- 2 models: Pythia-160M (layer 8), Gemma-2-2B (layer 12)
- 6 HuggingFace repos total
"""

import sys
from pathlib import Path

# Add parent directories to path
parent_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(parent_dir))

# Import from local module
from load_saebench_sae import load_saebench_sae


# SAE Bench Configuration - Pythia Only
# Note: Gemma SAEs are handled in saebench_gemma folder (different structure)
SAE_BENCH_CONFIG = {
    'pythia_160m': {
        'repos': {
            '4k': 'adamkarvonen/saebench_pythia-160m-deduped_width-2pow12_date-0108',
            '16k': 'adamkarvonen/saebench_pythia-160m-deduped_width-2pow14_date-0108',
            '65k': 'adamkarvonen/saebench_pythia-160m-deduped_width-2pow16_date-0108',
        },
        'layer': 'resid_post_layer_8',
        'sae_types': [
            'Standard_pythia-160m-deduped__0108',  # ReLU
            'TopK_pythia-160m-deduped__0108',
            'BatchTopK_pythia-160m-deduped__0108',
            'JumpRelu_pythia-160m-deduped__0108',  # Note: JumpRelu (not JumpReLU)
            'GatedSAE_pythia-160m-deduped__0108',  # Note: GatedSAE (not Gated)
            'PAnneal_pythia-160m-deduped__0108',  # Note: PAnneal (not P-anneal)
            'MatryoshkaBatchTopK_pythia-160m-deduped__0108',  # Note: MatryoshkaBatchTopK (not Matryoshka_BatchTopK)
        ],
    },
}


def test_load_single_sae(repo_id: str, sae_type: str, layer: str, trainer: str = "trainer_0", device: str = None):
    """
    Test loading a single SAE.
    
    Args:
        repo_id: HuggingFace repo ID
        sae_type: SAE type folder name
        layer: Layer folder name
        trainer: Trainer folder name (default: trainer_0, but can be trainer_0 through trainer_5)
        device: Device to use
    """
    """Test loading a single SAE."""
    if device is None:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA/GPU is not available. GPU is required for SAE testing.")
        device = "cuda:0"
    
    try:
        print(f"\n  Testing: {sae_type} ({layer}, {trainer}) on {device}")
        sae, metadata = load_saebench_sae(
            repo_id=repo_id,
            sae_type_folder=sae_type,
            layer_folder=layer,
            trainer_folder=trainer,
            device=device
        )
        
        # Test encoding
        import torch
        test_input = torch.randn(1, sae.cfg.d_in).to(device)
        with torch.no_grad():
            output = sae.encode(test_input)
        
        print(f"    ✓ Loaded: d_in={sae.cfg.d_in}, d_sae={sae.cfg.d_sae}, encoding shape={output.shape}")
        return True, None
    except Exception as e:
        print(f"    ❌ Failed: {str(e)[:100]}")
        return False, str(e)


def test_all_pythia_models(device: str = None):
    """Test loading all Pythia-160M models."""
    print("\n" + "="*70)
    print("TESTING ALL PYTHIA-160M MODELS")
    print("="*70)
    
    config = SAE_BENCH_CONFIG['pythia_160m']
    results = []
    
    # Test all trainers for each SAE type
    trainers = ["trainer_0", "trainer_1", "trainer_2", "trainer_3", "trainer_4", "trainer_5"]
    
    for width_name, repo_id in config['repos'].items():
        print(f"\n--- Testing {width_name} width ---")
        for sae_type in config['sae_types']:
            for trainer in trainers:
                success, error = test_load_single_sae(
                    repo_id=repo_id,
                    sae_type=sae_type,
                    layer=config['layer'],
                    trainer=trainer,
                    device=device
                )
                results.append({
                    'model': 'pythia_160m',
                    'width': width_name,
                    'sae_type': sae_type,
                    'trainer': trainer,
                    'success': success,
                    'error': error
                })
    
    return results


# Note: Gemma models are tested in saebench_gemma folder


def test_representative_sample(device: str = None):
    """Test a representative sample of models (faster)."""
    print("\n" + "="*70)
    print("TESTING REPRESENTATIVE SAMPLE")
    print("="*70)
    
    results = []
    
    # Test Pythia-160M 16k with different SAE types
    print("\n--- Pythia-160M 16k width ---")
    repo_id = SAE_BENCH_CONFIG['pythia_160m']['repos']['16k']
    layer = SAE_BENCH_CONFIG['pythia_160m']['layer']
    
    test_sae_types = [
        'Standard_pythia-160m-deduped__0108',  # ReLU
        'TopK_pythia-160m-deduped__0108',
        'BatchTopK_pythia-160m-deduped__0108',
    ]
    
    for sae_type in test_sae_types:
        success, error = test_load_single_sae(
            repo_id=repo_id,
            sae_type=sae_type,
            layer=layer,
            trainer="trainer_0",
            device=device
        )
        results.append({
            'model': 'pythia_160m',
            'width': '16k',
            'sae_type': sae_type,
            'success': success,
            'error': error
        })
    
    # Test Pythia-160M 65k TopK (trainer_0 only for sample)
    print("\n--- Pythia-160M 65k width (TopK) ---")
    repo_id = SAE_BENCH_CONFIG['pythia_160m']['repos']['65k']
    success, error = test_load_single_sae(
        repo_id=repo_id,
        sae_type='TopK_pythia-160m-deduped__0108',
        layer=layer,
        trainer="trainer_0",
        device=device
    )
    results.append({
        'model': 'pythia_160m',
        'width': '65k',
        'sae_type': 'TopK_pythia-160m-deduped__0108',
        'success': success,
        'error': error
    })
    
    return results


def print_summary(results):
    """Print test summary."""
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    total = len(results)
    passed = sum(1 for r in results if r['success'])
    failed = total - passed
    
    print(f"\nTotal tests: {total}")
    print(f"✅ Passed: {passed}")
    print(f"❌ Failed: {failed}")
    
    if failed > 0:
        print("\nFailed tests:")
        for r in results:
            if not r['success']:
                trainer_str = f" {r.get('trainer', 'unknown')}" if 'trainer' in r else ""
                print(f"  - {r['model']} {r['width']} {r['sae_type']}{trainer_str}: {r['error']}")
    
    # Group by model and width
    print("\nResults by model/width:")
    from collections import defaultdict
    grouped = defaultdict(lambda: {'passed': 0, 'failed': 0})
    for r in results:
        key = f"{r['model']} {r['width']}"
        if r['success']:
            grouped[key]['passed'] += 1
        else:
            grouped[key]['failed'] += 1
    
    for key, counts in sorted(grouped.items()):
        total_group = counts['passed'] + counts['failed']
        print(f"  {key}: {counts['passed']}/{total_group} passed")
    
    return passed == total


def main():
    """Run tests."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test SAE Bench loading")
    parser.add_argument(
        '--mode',
        type=str,
        choices=['sample', 'pythia', 'gemma', 'all'],
        default='sample',
        help='Test mode: sample (fast), pythia, gemma, or all (slow)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (e.g., cuda:0, cuda:1). Default: auto-detect cuda:0 (requires GPU)'
    )
    
    args = parser.parse_args()
    
    # Auto-detect device if not specified - require GPU
    if args.device is None:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA/GPU is not available. GPU is required for SAE testing.")
        args.device = "cuda:0"
        print(f"\nUsing GPU: {args.device}")
    else:
        print(f"\nUsing specified device: {args.device}")
    
    print("="*70)
    print("SAE BENCH PYTHIA LOADING TESTS")
    print("="*70)
    print(f"\nMode: {args.mode}")
    print("\nSAE Bench Pythia provides:")
    print("  - 7 SAE varieties: ReLU, TopK, BatchTopK, JumpReLU, Gated, P-anneal, Matryoshka BatchTopK")
    print("  - 3 widths: 4k, 16k, 65k")
    print("  - Model: Pythia-160M (layer 8)")
    print("  - Total: 3 repos × 7 SAE types = 21 SAE models")
    print("\nNote: Gemma SAEs are tested separately in saebench_gemma folder")
    
    if args.mode == 'sample':
        results = test_representative_sample(device=args.device)
    elif args.mode == 'pythia':
        results = test_all_pythia_models(device=args.device)
    else:  # all
        results = test_all_pythia_models(device=args.device)
    
    all_passed = print_summary(results)
    
    if all_passed:
        print("\n🎉 All tests passed!")
    else:
        print("\n⚠️  Some tests failed. Check output above for details.")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
