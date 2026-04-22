#!/usr/bin/env python3
"""Aggregate metric 7 (Activation Geometry) for a single training group."""

import argparse

from agg_shared import bar_by_arch, collect_metric, dist_plot

METRIC = "m7_activation_geometry"
JSON_FILE = "activation_geometry.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    args = parser.parse_args()

    records = collect_metric(args.base_dir, JSON_FILE)
    print(f"Found {len(records)} SAEs with {JSON_FILE}")
    if not records:
        return

    bar_by_arch(
        records, "mean_angle_degrees", args.base_dir, METRIC, "Mean Angle (degrees)"
    )
    bar_by_arch(records, "hole_indicator", args.base_dir, METRIC, "Hole Indicator")
    dist_plot(
        records, "mean_angle_degrees", args.base_dir, METRIC, "Mean Angle (degrees)"
    )


if __name__ == "__main__":
    main()
