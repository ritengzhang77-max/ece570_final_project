#!/usr/bin/env python3
"""Aggregate metric 9 (Mean Direction) for a single training group."""

import argparse

from agg_shared import bar_by_arch, collect_metric, dist_plot

METRIC = "m9_mean_direction"
JSON_FILE = "mean_direction.json"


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
        "encoder_mean_divergence",
        args.base_dir,
        METRIC,
        "Encoder Mean Divergence",
    )
    bar_by_arch(
        records,
        "decoder_mean_divergence",
        args.base_dir,
        METRIC,
        "Decoder Mean Divergence",
    )
    dist_plot(
        records,
        "encoder_mean_divergence",
        args.base_dir,
        METRIC,
        "Encoder Mean Divergence",
    )


if __name__ == "__main__":
    main()
