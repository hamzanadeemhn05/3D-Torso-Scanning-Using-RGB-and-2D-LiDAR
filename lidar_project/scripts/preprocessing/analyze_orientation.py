#!/usr/bin/env python3

"""
RP-LiDAR Orientation Analyzer
=============================

Purpose
-------
Determine the angular sector corresponding to a known physical target
placed in front of the RP-LiDAR A1M8.

This script reads an immutable raw CSV and:

1. Keeps only valid distance measurements.
2. Groups measurements into angular bins.
3. Calculates:
       - number of valid returns
       - median distance
       - mean distance
       - distance standard deviation
4. Finds stable nearby angular sectors.
5. Estimates the angular direction of the known target.
6. Saves an angle-vs-distance plot.

The raw CSV is NEVER modified.

Important
---------
This determines the LiDAR's native angular reference experimentally.

It does NOT yet define:
    +X
    +Y
    +Z

for the final project coordinate system.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = (
    Path.home()
    / "3D_Torso_Project"
    / "lidar_project"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "orientation"
)


DEFAULT_BIN_WIDTH_DEG = 2.0

DEFAULT_MIN_DISTANCE_MM = 150.0

DEFAULT_MAX_TARGET_DISTANCE_MM = 2000.0

DEFAULT_MIN_RETURNS = 3


def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Estimate RP-LiDAR orientation from "
            "a known physical target."
        )
    )

    parser.add_argument(
        "csv_file",
        type=Path,
        help="Raw LiDAR acquisition CSV.",
    )

    parser.add_argument(
        "--bin-width",
        type=float,
        default=DEFAULT_BIN_WIDTH_DEG,
        help=(
            "Angular bin width in degrees. "
            f"Default: {DEFAULT_BIN_WIDTH_DEG}"
        ),
    )

    parser.add_argument(
        "--min-distance",
        type=float,
        default=DEFAULT_MIN_DISTANCE_MM,
        help=(
            "Ignore valid ranges below this distance in mm. "
            f"Default: {DEFAULT_MIN_DISTANCE_MM}"
        ),
    )

    parser.add_argument(
        "--max-target-distance",
        type=float,
        default=DEFAULT_MAX_TARGET_DISTANCE_MM,
        help=(
            "Only consider target candidates closer than this "
            "distance in mm. "
            f"Default: {DEFAULT_MAX_TARGET_DISTANCE_MM}"
        ),
    )

    parser.add_argument(
        "--min-returns",
        type=int,
        default=DEFAULT_MIN_RETURNS,
        help=(
            "Minimum number of repeated valid returns required "
            "for an angular bin. "
            f"Default: {DEFAULT_MIN_RETURNS}"
        ),
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot interactively.",
    )

    return parser.parse_args()


def load_measurements(csv_path):

    measurements = []

    with csv_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as handle:

        reader = csv.DictReader(handle)

        required = {
            "scan_index",
            "angle_deg",
            "distance_mm",
            "quality",
        }

        actual = set(reader.fieldnames or [])

        missing = required - actual

        if missing:

            raise ValueError(
                "Missing CSV columns: "
                + ", ".join(sorted(missing))
            )

        for row in reader:

            measurements.append(
                {
                    "scan_index":
                        int(row["scan_index"]),

                    "angle_deg":
                        float(row["angle_deg"]) % 360.0,

                    "distance_mm":
                        float(row["distance_mm"]),

                    "quality":
                        int(row["quality"]),
                }
            )

    return measurements


def angular_bin_center(
    angle_deg,
    bin_width,
):

    bin_index = int(
        math.floor(
            angle_deg / bin_width
        )
    )

    center = (
        bin_index * bin_width
        + bin_width / 2.0
    )

    return center % 360.0


def circular_mean_deg(angles):

    if not angles:
        return None

    sin_sum = sum(
        math.sin(math.radians(a))
        for a in angles
    )

    cos_sum = sum(
        math.cos(math.radians(a))
        for a in angles
    )

    angle = math.degrees(
        math.atan2(
            sin_sum,
            cos_sum
        )
    )

    return angle % 360.0


def main():

    args = parse_args()

    csv_path = (
        args.csv_file
        .expanduser()
        .resolve()
    )

    if not csv_path.exists():

        raise FileNotFoundError(
            f"CSV file not found:\n{csv_path}"
        )

    if args.bin_width <= 0:

        raise ValueError(
            "--bin-width must be greater than zero."
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print("RP-LIDAR ORIENTATION ANALYSIS")
    print("=" * 78)

    print(
        f"\nInput file:\n  {csv_path}"
    )

    measurements = load_measurements(
        csv_path
    )

    valid = [
        m
        for m in measurements
        if (
            m["distance_mm"]
            >= args.min_distance
        )
    ]

    print(
        f"\nTotal raw measurements : "
        f"{len(measurements)}"
    )

    print(
        f"Valid measurements     : "
        f"{len(valid)}"
    )

    if not valid:

        raise RuntimeError(
            "No valid measurements available."
        )

    # --------------------------------------------------------------
    # ANGULAR BINNING
    # --------------------------------------------------------------

    bins = defaultdict(list)

    for measurement in valid:

        center = angular_bin_center(
            measurement["angle_deg"],
            args.bin_width,
        )

        bins[center].append(
            measurement
        )

    statistics_by_bin = []

    for center in sorted(bins):

        data = bins[center]

        distances = [
            m["distance_mm"]
            for m in data
        ]

        scan_ids = {
            m["scan_index"]
            for m in data
        }

        statistics_by_bin.append(
            {
                "angle_center_deg":
                    center,

                "returns":
                    len(data),

                "scan_coverage":
                    len(scan_ids),

                "median_distance_mm":
                    statistics.median(
                        distances
                    ),

                "mean_distance_mm":
                    statistics.mean(
                        distances
                    ),

                "std_distance_mm":
                    statistics.stdev(
                        distances
                    )
                    if len(distances) >= 2
                    else 0.0,
            }
        )

    # --------------------------------------------------------------
    # TARGET CANDIDATES
    # --------------------------------------------------------------

    candidates = [
        row
        for row in statistics_by_bin
        if (
            row["returns"]
            >= args.min_returns

            and

            row["median_distance_mm"]
            <= args.max_target_distance
        )
    ]

    if not candidates:

        print()
        print(
            "No candidate angular bins matched "
            "the current distance threshold."
        )

        print(
            "Try increasing --max-target-distance."
        )

    else:

        # Ranking logic:
        #
        # 1. prefer measurements seen in many revolutions
        # 2. prefer smaller range variation
        # 3. prefer closer target

        candidates.sort(
            key=lambda row: (
                -row["scan_coverage"],
                row["std_distance_mm"],
                row["median_distance_mm"],
            )
        )

        print("\n" + "=" * 78)
        print("BEST TARGET CANDIDATE BINS")
        print("=" * 78)

        print(
            "\n"
            f"{'Angle':>8} "
            f"{'Returns':>8} "
            f"{'Scans':>7} "
            f"{'Median mm':>11} "
            f"{'Mean mm':>10} "
            f"{'Std mm':>9}"
        )

        print("-" * 60)

        top_candidates = candidates[:15]

        for row in top_candidates:

            print(
                f"{row['angle_center_deg']:8.2f} "
                f"{row['returns']:8d} "
                f"{row['scan_coverage']:7d} "
                f"{row['median_distance_mm']:11.1f} "
                f"{row['mean_distance_mm']:10.1f} "
                f"{row['std_distance_mm']:9.1f}"
            )

        # ----------------------------------------------------------
        # Estimate target angle using the best stable nearby bins
        # ----------------------------------------------------------

        max_coverage = max(
            row["scan_coverage"]
            for row in candidates
        )

        stable_candidates = [
            row
            for row in candidates
            if (
                row["scan_coverage"]
                >= max_coverage - 1
            )
        ]

        closest_median = min(
            row["median_distance_mm"]
            for row in stable_candidates
        )

        nearby_stable = [
            row
            for row in stable_candidates
            if (
                row["median_distance_mm"]
                <= closest_median + 250.0
            )
        ]

        estimated_angle = circular_mean_deg(
            [
                row["angle_center_deg"]
                for row in nearby_stable
            ]
        )

        estimated_distance = statistics.median(
            [
                row["median_distance_mm"]
                for row in nearby_stable
            ]
        )

        print("\n" + "=" * 78)
        print("ESTIMATED KNOWN-TARGET DIRECTION")
        print("=" * 78)

        print(
            f"\nEstimated target angle : "
            f"{estimated_angle:.2f}°"
        )

        print(
            f"Estimated target range : "
            f"{estimated_distance:.1f} mm"
        )

        print(
            f"Stable bins used       : "
            f"{len(nearby_stable)}"
        )

        print(
            f"Max scan coverage      : "
            f"{max_coverage}/10 revolutions"
        )

    # --------------------------------------------------------------
    # PLOT
    # --------------------------------------------------------------

    plot_angles = [
        row["angle_center_deg"]
        for row in statistics_by_bin
    ]

    plot_medians = [
        row["median_distance_mm"]
        for row in statistics_by_bin
    ]

    plot_coverage = [
        row["scan_coverage"]
        for row in statistics_by_bin
    ]

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    scatter = ax.scatter(
        plot_angles,
        plot_medians,
        c=plot_coverage,
        s=35,
    )

    ax.set_xlabel(
        "Native LiDAR angle (degrees)"
    )

    ax.set_ylabel(
        "Median valid range (mm)"
    )

    ax.set_title(
        "RP-LiDAR Orientation Experiment\n"
        "Median Range vs Native Sensor Angle"
    )

    ax.set_xlim(
        0,
        360
    )

    ax.set_ylim(
        0,
        max(
            args.max_target_distance * 1.5,
            3000
        )
    )

    ax.grid(True)

    colorbar = fig.colorbar(
        scatter,
        ax=ax,
    )

    colorbar.set_label(
        "Number of revolutions with returns"
    )

    fig.tight_layout()

    output_path = (
        RESULTS_DIR
        / f"{csv_path.stem}_orientation.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    print(
        f"\nOrientation plot saved:\n"
        f"  {output_path}"
    )

    if args.show:

        plt.show()

    else:

        plt.close(fig)

    print(
        "\nOrientation analysis completed."
    )

    print(
        "RAW FILE WAS NOT MODIFIED."
    )


if __name__ == "__main__":
    main()
