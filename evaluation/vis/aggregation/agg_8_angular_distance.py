#!/usr/bin/env python3
"""Aggregate metric 8 (Angular Distance) for a single training group."""

import argparse

from agg_shared import bar_by_arch, collect_metric, dist_plot

METRIC = "m8_angular_distance"
JSON_FILE = "angular_distance.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    args = parser.parse_args()

    records = collect_metric(args.base_dir, JSON_FILE)
    print(f"Found {len(records)} SAEs with {JSON_FILE}")
    if not records:
        return

    bar_by_arch(
        records, "encoder_input_angle", args.base_dir, METRIC, "Encoder-Input Angle"
    )
    bar_by_arch(
        records, "decoder_input_angle", args.base_dir, METRIC, "Decoder-Input Angle"
    )
    bar_by_arch(
        records, "encoder_decoder_angle", args.base_dir, METRIC, "Encoder-Decoder Angle"
    )
    dist_plot(
        records, "encoder_decoder_angle", args.base_dir, METRIC, "Encoder-Decoder Angle"
    )


if __name__ == "__main__":
    main()
