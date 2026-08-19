#!/usr/bin/env python3

"""
RP-LiDAR Target Repeatability Analysis
======================================

Purpose
-------
Analyze repeated measurements of a known static target.

This script:
    - reads an immutable raw acquisition CSV
    - isolates a known angular sector
    - isolates measurements around an expected target distance
    - calculates per-revolution target distance
    - calculates overall repeatability / precision statistics
    - calculates error relative to a supplied reference distance
    - saves diagnostic plots

The raw CSV is NEVER modified.

Current experiment:
    Physical target direction = 180 degrees
    Reference target distance = 1447.8 mm
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


# =====================================================================
# DEFAULTS
# =====================================================================

DEFAULT_TARGET_ANGLE_DEG = 180.0

DEFAULT_HALF_WINDOW_DEG = 5.0

DEFAULT_REFERENCE_DISTANCE_MM = 1447.8

DEFAULT_MIN_DISTANCE_MM = 1000.0

DEFAULT_MAX_DISTANCE_MM = 1900.0


PROJECT_ROOT = (
    Path.home()
    / "3D_Torso_Project"
    / "lidar_project"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "repeatability"
)


# =====================================================================
# ARGUMENTS
# =====================================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Analyze RP-LiDAR repeatability for "
            "a known static target."
        )
    )

    parser.add_argument(
        "csv_file",
        type=Path,
        help="Raw CSV from acquire_lidar.py.",
    )

    parser.add_argument(
        "--target-angle",
        type=float,
        default=DEFAULT_TARGET_ANGLE_DEG,
        help=(
            "Physical target direction in native LiDAR degrees. "
            f"Default: {DEFAULT_TARGET_ANGLE_DEG}"
        ),
    )

    parser.add_argument(
        "--half-window",
        type=float,
        default=DEFAULT_HALF_WINDOW_DEG,
        help=(
            "Half-width of angular target window in degrees. "
            f"Default: {DEFAULT_HALF_WINDOW_DEG}"
        ),
    )

    parser.add_argument(
        "--reference-distance",
        type=float,
        default=DEFAULT_REFERENCE_DISTANCE_MM,
        help=(
            "Reference target distance in mm. "
            f"Default: {DEFAULT_REFERENCE_DISTANCE_MM}"
        ),
    )

    parser.add_argument(
        "--min-distance",
        type=float,
        default=DEFAULT_MIN_DISTANCE_MM,
        help=(
            "Minimum accepted target distance in mm. "
            f"Default: {DEFAULT_MIN_DISTANCE_MM}"
        ),
    )

    parser.add_argument(
        "--max-distance",
        type=float,
        default=DEFAULT_MAX_DISTANCE_MM,
        help=(
            "Maximum accepted target distance in mm. "
            f"Default: {DEFAULT_MAX_DISTANCE_MM}"
        ),
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plots interactively.",
    )

    return parser.parse_args()


# =====================================================================
# HELPERS
# =====================================================================

def circular_angle_difference(
    angle_a: float,
    angle_b: float,
) -> float:
    """
    Smallest absolute difference between two angles.

    Result is in [0, 180].
    """

    difference = (
        angle_a
        - angle_b
        + 180.0
    ) % 360.0 - 180.0

    return abs(difference)


def percentile(values, p):

    if not values:
        return None

    values = sorted(values)

    if len(values) == 1:
        return values[0]

    index = (
        (len(values) - 1)
        * p
        / 100.0
    )

    lower = math.floor(index)
    upper = math.ceil(index)

    if lower == upper:
        return values[lower]

    fraction = index - lower

    return (
        values[lower] * (1.0 - fraction)
        + values[upper] * fraction
    )


def rmse(values, reference):

    if not values:
        return None

    squared_errors = [
        (value - reference) ** 2
        for value in values
    ]

    return math.sqrt(
        statistics.mean(
            squared_errors
        )
    )


# =====================================================================
# READ DATA
# =====================================================================

def load_csv(path):

    scans = defaultdict(list)

    with path.open(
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
                "Missing required fields: "
                + ", ".join(sorted(missing))
            )

        for row in reader:

            scan_index = int(
                row["scan_index"]
            )

            scans[scan_index].append(
                {
                    "angle_deg":
                        float(row["angle_deg"]) % 360.0,

                    "distance_mm":
                        float(row["distance_mm"]),

                    "quality":
                        int(row["quality"]),
                }
            )

    return scans


# =====================================================================
# MAIN
# =====================================================================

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

    if args.half_window <= 0:

        raise ValueError(
            "--half-window must be greater than zero."
        )

    if (
        args.min_distance
        >= args.max_distance
    ):

        raise ValueError(
            "--min-distance must be less than "
            "--max-distance."
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print("RP-LIDAR TARGET REPEATABILITY ANALYSIS")
    print("=" * 78)

    print(
        f"\nInput file:\n  {csv_path}"
    )

    print(
        f"\nTarget direction       : "
        f"{args.target_angle:.2f}°"
    )

    print(
        f"Angular window         : "
        f"±{args.half_window:.2f}°"
    )

    print(
        f"Reference distance     : "
        f"{args.reference_distance:.2f} mm"
    )

    print(
        f"Target distance window : "
        f"{args.min_distance:.1f} -> "
        f"{args.max_distance:.1f} mm"
    )

    # -----------------------------------------------------------------
    # LOAD
    # -----------------------------------------------------------------

    scans = load_csv(
        csv_path
    )

    if not scans:

        raise RuntimeError(
            "No scans found."
        )

    print(
        f"\nRevolutions loaded     : "
        f"{len(scans)}"
    )

    # -----------------------------------------------------------------
    # PER-REVOLUTION TARGET EXTRACTION
    # -----------------------------------------------------------------

    per_scan = []

    all_target_measurements = []

    print("\n" + "=" * 78)
    print("PER-REVOLUTION TARGET RESULTS")
    print("=" * 78)

    print(
        "\n"
        f"{'Scan':>4} "
        f"{'Returns':>8} "
        f"{'Median mm':>11} "
        f"{'Mean mm':>10} "
        f"{'Std mm':>9} "
        f"{'Bias mm':>9}"
    )

    print("-" * 60)

    for scan_index in sorted(scans):

        candidates = []

        for measurement in scans[scan_index]:

            distance = (
                measurement["distance_mm"]
            )

            angle = (
                measurement["angle_deg"]
            )

            if distance <= 0:
                continue

            angle_error = (
                circular_angle_difference(
                    angle,
                    args.target_angle,
                )
            )

            if (
                angle_error
                > args.half_window
            ):
                continue

            if (
                distance
                < args.min_distance
                or
                distance
                > args.max_distance
            ):
                continue

            candidates.append(
                measurement
            )

        if not candidates:

            per_scan.append(
                {
                    "scan_index":
                        scan_index,

                    "returns":
                        0,

                    "median_mm":
                        None,

                    "mean_mm":
                        None,

                    "std_mm":
                        None,

                    "bias_mm":
                        None,
                }
            )

            print(
                f"{scan_index:4d} "
                f"{0:8d} "
                f"{'n/a':>11} "
                f"{'n/a':>10} "
                f"{'n/a':>9} "
                f"{'n/a':>9}"
            )

            continue

        distances = [
            m["distance_mm"]
            for m in candidates
        ]

        all_target_measurements.extend(
            distances
        )

        median_distance = (
            statistics.median(
                distances
            )
        )

        mean_distance = (
            statistics.mean(
                distances
            )
        )

        std_distance = (
            statistics.stdev(
                distances
            )
            if len(distances) >= 2
            else 0.0
        )

        bias = (
            median_distance
            - args.reference_distance
        )

        per_scan.append(
            {
                "scan_index":
                    scan_index,

                "returns":
                    len(distances),

                "median_mm":
                    median_distance,

                "mean_mm":
                    mean_distance,

                "std_mm":
                    std_distance,

                "bias_mm":
                    bias,
            }
        )

        print(
            f"{scan_index:4d} "
            f"{len(distances):8d} "
            f"{median_distance:11.2f} "
            f"{mean_distance:10.2f} "
            f"{std_distance:9.2f} "
            f"{bias:9.2f}"
        )

    # -----------------------------------------------------------------
    # VALID SCANS
    # -----------------------------------------------------------------

    valid_scans = [
        row
        for row in per_scan
        if row["median_mm"] is not None
    ]

    median_per_scan = [
        row["median_mm"]
        for row in valid_scans
    ]

    # -----------------------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------------------

    print("\n" + "=" * 78)
    print("TARGET EXTRACTION SUMMARY")
    print("=" * 78)

    print(
        f"\nSuccessful target detections : "
        f"{len(valid_scans)}/{len(scans)}"
    )

    print(
        f"Total target measurements    : "
        f"{len(all_target_measurements)}"
    )

    detection_rate = (
        100.0
        * len(valid_scans)
        / len(scans)
    )

    print(
        f"Revolution detection rate    : "
        f"{detection_rate:.2f}%"
    )

    if not valid_scans:

        print(
            "\nNo target measurements were "
            "successfully extracted."
        )

        print(
            "Adjust the angular or distance window."
        )

        return

    # -----------------------------------------------------------------
    # REPEATABILITY USING PER-REVOLUTION MEDIANS
    # -----------------------------------------------------------------

    overall_mean = (
        statistics.mean(
            median_per_scan
        )
    )

    overall_median = (
        statistics.median(
            median_per_scan
        )
    )

    overall_std = (
        statistics.stdev(
            median_per_scan
        )
        if len(median_per_scan) >= 2
        else 0.0
    )

    min_measured = min(
        median_per_scan
    )

    max_measured = max(
        median_per_scan
    )

    p025 = percentile(
        median_per_scan,
        2.5
    )

    p975 = percentile(
        median_per_scan,
        97.5
    )

    bias_mean = (
        overall_mean
        - args.reference_distance
    )

    absolute_error = abs(
        bias_mean
    )

    percentage_error = (
        100.0
        * absolute_error
        / args.reference_distance
    )

    repeatability_rmse = rmse(
        median_per_scan,
        args.reference_distance
    )

    print("\n" + "=" * 78)
    print("REPEATABILITY / ACCURACY RESULTS")
    print("=" * 78)

    print(
        f"\nReference distance        : "
        f"{args.reference_distance:.2f} mm"
    )

    print(
        f"Mean measured distance    : "
        f"{overall_mean:.2f} mm"
    )

    print(
        f"Median measured distance  : "
        f"{overall_median:.2f} mm"
    )

    print(
        f"Std deviation             : "
        f"{overall_std:.3f} mm"
    )

    print(
        f"Minimum measured distance : "
        f"{min_measured:.2f} mm"
    )

    print(
        f"Maximum measured distance : "
        f"{max_measured:.2f} mm"
    )

    print(
        f"95% empirical interval    : "
        f"{p025:.2f} -> "
        f"{p975:.2f} mm"
    )

    print(
        f"Mean bias                 : "
        f"{bias_mean:+.2f} mm"
    )

    print(
        f"Absolute error            : "
        f"{absolute_error:.2f} mm"
    )

    print(
        f"Percentage error          : "
        f"{percentage_error:.3f}%"
    )

    print(
        f"RMSE vs reference         : "
        f"{repeatability_rmse:.2f} mm"
    )

    # -----------------------------------------------------------------
    # IMPORTANT INTERPRETATION
    # -----------------------------------------------------------------

    print("\n" + "=" * 78)
    print("INTERPRETATION NOTE")
    print("=" * 78)

    print(
        "\nPrecision / repeatability is represented primarily by "
        "the standard deviation of repeated measurements."
    )

    print(
    "Absolute accuracy depends on the quality of the "
    f"{args.reference_distance:.1f} mm reference measurement."
    )

    print(
    "Absolute-error interpretation assumes that the reference "
    "distance was measured to the same physical surface and from "
    "the LiDAR measurement origin / rotation-axis reference."
     )

    # -----------------------------------------------------------------
    # PLOT 1 — MEDIAN BY REVOLUTION
    # -----------------------------------------------------------------

    scan_numbers = [
        row["scan_index"]
        for row in valid_scans
    ]

    medians = [
        row["median_mm"]
        for row in valid_scans
    ]

    fig1, ax1 = plt.subplots(
        figsize=(11, 6)
    )

    ax1.plot(
        scan_numbers,
        medians,
        marker="o",
        label="Measured median",
    )

    ax1.axhline(
        args.reference_distance,
        linestyle="--",
        label="Reference distance",
    )

    ax1.set_xlabel(
        "Revolution"
    )

    ax1.set_ylabel(
        "Target distance (mm)"
    )

    ax1.set_title(
        "RP-LiDAR Target Repeatability"
    )

    ax1.grid(True)

    ax1.legend()

    fig1.tight_layout()

    repeatability_plot = (
        RESULTS_DIR
        / f"{csv_path.stem}_repeatability.png"
    )

    fig1.savefig(
        repeatability_plot,
        dpi=200,
        bbox_inches="tight",
    )

    # -----------------------------------------------------------------
    # PLOT 2 — ALL TARGET MEASUREMENTS
    # -----------------------------------------------------------------

    fig2, ax2 = plt.subplots(
        figsize=(10, 6)
    )

    ax2.hist(
        all_target_measurements,
        bins=20,
    )

    ax2.axvline(
        args.reference_distance,
        linestyle="--",
        label="Reference",
    )

    ax2.set_xlabel(
        "Target distance (mm)"
    )

    ax2.set_ylabel(
        "Number of measurements"
    )

    ax2.set_title(
        "RP-LiDAR Target Range Distribution"
    )

    ax2.grid(True)

    ax2.legend()

    fig2.tight_layout()

    distribution_plot = (
        RESULTS_DIR
        / f"{csv_path.stem}_distribution.png"
    )

    fig2.savefig(
        distribution_plot,
        dpi=200,
        bbox_inches="tight",
    )

    print(
        f"\nRepeatability plot:\n"
        f"  {repeatability_plot}"
    )

    print(
        f"\nDistribution plot:\n"
        f"  {distribution_plot}"
    )

    if args.show:

        plt.show()

    else:

        plt.close(fig1)
        plt.close(fig2)

    print(
        "\nAnalysis completed."
    )

    print(
        "RAW FILE WAS NOT MODIFIED."
    )


if __name__ == "__main__":
    main()
