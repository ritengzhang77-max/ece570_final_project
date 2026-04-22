#!/usr/bin/env python3
"""
Check and clean up HuggingFace cache for SAE-related repos.

This script:
1. Lists all SAE-related cache folders
2. Shows their sizes
3. Optionally cleans up old/unused cache
"""

import shutil
from pathlib import Path

def get_cache_size(path: Path) -> float:
    """Get size of directory in GB."""
    total = 0
    try:
        for item in path.rglob('*'):
            if item.is_file():
                total += item.stat().st_size
    except Exception as e:
        print(f"  Error calculating size: {e}")
    return total / (1024**3)

def main():
    cache_base = Path.home() / '.cache' / 'huggingface' / 'hub'
    
    print("="*70)
    print("HUGGINGFACE CACHE CHECK")
    print("="*70)
    
    # Find all SAE-related cache folders
    sae_repos = [
        'canrager',
        'adamkarvonen',
        'saebench',
        'gemma',
        'jbloom',
    ]
    
    print("\n=== SAE-Related Cache Folders ===\n")
    cache_folders = {}
    
    for item in cache_base.glob('models--*'):
        if item.is_dir():
            repo_name = item.name
            # Check if it's SAE-related
            if any(keyword in repo_name.lower() for keyword in sae_repos):
                size_gb = get_cache_size(item)
                cache_folders[repo_name] = {
                    'path': item,
                    'size_gb': size_gb
                }
                print(f"{repo_name}: {size_gb:.2f} GB")
    
    if not cache_folders:
        print("No SAE-related cache folders found.")
        return
    
    total_size = sum(f['size_gb'] for f in cache_folders.values())
    print(f"\nTotal SAE cache size: {total_size:.2f} GB")
    
    # Check for old canrager repos (date-0107 vs date-1109)
    print("\n=== Old Cache Detection ===\n")
    old_repos = []
    for name, info in cache_folders.items():
        if 'canrager' in name.lower() and '0107' in name:
            old_repos.append((name, info))
            print(f"⚠️  OLD REPO (date-0107): {name} - {info['size_gb']:.2f} GB")
            print(f"   This is from old SAE Bench runs, not the new canrager TopK+Vanilla repos")
    
    if old_repos:
        print(f"\n⚠️  Found {len(old_repos)} old repo(s) taking up {sum(f[1]['size_gb'] for f in old_repos):.2f} GB")
        print("\nTo clean up old cache, run:")
        for name, info in old_repos:
            print(f"  rm -rf ~/.cache/huggingface/hub/{name}")
        print("\nOr use the cleanup function in the loader modules.")
    else:
        print("✓ No old cache detected")

if __name__ == "__main__":
    main()

