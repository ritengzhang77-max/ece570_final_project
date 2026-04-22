#!/usr/bin/env python3
"""Aggregate metric 5 (Redundancy) for a single training group."""

import argparse

from agg_shared import bar_by_arch, collect_metric, dist_plot

METRIC = "m5_redundancy"
JSON_FILE = "redundancy.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    args = parser.parse_args()

    records = collect_metric(args.base_dir, JSON_FILE)
    print(f"Found {len(records)} SAEs with {JSON_FILE}")
    if not records:
        return

    bar_by_arch(
        records,
        "avg_decoder_cosine_similarity",
        args.base_dir,
        METRIC,
        "Avg Decoder Cosine Sim",
    )
    dist_plot(
        records,
        "avg_decoder_cosine_similarity",
        args.base_dir,
        METRIC,
        "Avg Decoder Cosine Sim",
    )


if __name__ == "__main__":
    main()
