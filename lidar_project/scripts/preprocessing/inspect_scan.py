#!/usr/bin/env python3

"""
RP-LiDAR Raw Scan Inspector
===========================

Statistically inspects an immutable raw acquisition CSV produced by
acquire_lidar.py.

This script DOES NOT modify the raw data.

Analysis includes:
    - number of revolutions
    - measurements per revolution
    - valid/zero return counts
    - valid-return percentage
    - revolution duration
    - scan frequency
    - angular coverage
    - maximum angular gap
    - distance statistics
    - quality statistics
    - consistency between revolutions
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path.home() / "3D_Torso_Project" / "lidar_project"


def parse_args():

    parser = argparse.ArgumentParser(
        description="Inspect an RP-LiDAR raw CSV acquisition."
    )

    parser.add_argument(
        "csv_file",
        type=Path,
        help="Path to raw acquisition CSV.",
    )

    return parser.parse_args()


def percentile(values, p):

    if not values:
        return None

    values = sorted(values)

    if len(values) == 1:
        return values[0]

    index = (len(values) - 1) * p / 100.0

    lower = math.floor(index)
    upper = math.ceil(index)

    if lower == upper:
        return values[lower]

    fraction = index - lower

    return (
        values[lower] * (1.0 - fraction)
        + values[upper] * fraction
    )


def circular_max_gap(angles):

    if len(angles) < 2:
        return None

    angles = sorted(
        float(angle) % 360.0
        for angle in angles
    )

    gaps = []

    for a, b in zip(angles[:-1], angles[1:]):
        gaps.append(b - a)

    wrap_gap = (
        (angles[0] + 360.0)
        - angles[-1]
    )

    gaps.append(wrap_gap)

    return max(gaps)


def mean_or_none(values):
    return statistics.mean(values) if values else None


def stdev_or_zero(values):
    return statistics.stdev(values) if len(values) >= 2 else 0.0


def main():

    args = parse_args()

    csv_path = args.csv_file.expanduser().resolve()

    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV file does not exist:\n{csv_path}"
        )

    scans = defaultdict(list)

    print("=" * 78)
    print("RP-LIDAR RAW SCAN INSPECTION")
    print("=" * 78)

    print(f"\nInput file:\n  {csv_path}")

    # -----------------------------------------------------------------
    # READ RAW FILE
    # -----------------------------------------------------------------

    with csv_path.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as handle:

        reader = csv.DictReader(handle)

        required = {
            "timestamp_unix_ns",
            "elapsed_s",
            "scan_index",
            "new_scan",
            "quality",
            "angle_deg",
            "distance_mm",
        }

        actual = set(reader.fieldnames or [])

        missing = required - actual

        if missing:
            raise ValueError(
                "CSV is missing required fields: "
                + ", ".join(sorted(missing))
            )

        for row in reader:

            scan_index = int(row["scan_index"])

            measurement = {
                "timestamp_ns":
                    int(row["timestamp_unix_ns"]),

                "elapsed_s":
                    float(row["elapsed_s"]),

                "new_scan":
                    bool(int(row["new_scan"])),

                "quality":
                    int(row["quality"]),

                "angle_deg":
                    float(row["angle_deg"]),

                "distance_mm":
                    float(row["distance_mm"]),
            }

            scans[scan_index].append(measurement)

    if not scans:
        raise RuntimeError(
            "No scan measurements found."
        )

    # -----------------------------------------------------------------
    # PER-SCAN ANALYSIS
    # -----------------------------------------------------------------

    results = []

    print("\n" + "=" * 78)
    print("PER-REVOLUTION RESULTS")
    print("=" * 78)

    header = (
        f"{'Scan':>4} "
        f"{'Raw':>5} "
        f"{'Valid':>6} "
        f"{'Valid%':>7} "
        f"{'Hz':>7} "
        f"{'MaxGap°':>9} "
        f"{'MeanDist':>10} "
        f"{'MeanQ':>7}"
    )

    print("\n" + header)
    print("-" * len(header))

    sorted_indices = sorted(scans)

    for scan_index in sorted_indices:

        measurements = scans[scan_index]

        raw_count = len(measurements)

        valid = [
            m for m in measurements
            if m["distance_mm"] > 0
        ]

        valid_count = len(valid)

        zero_count = raw_count - valid_count

        valid_percent = (
            100.0 * valid_count / raw_count
            if raw_count else 0.0
        )

        angles = [
            m["angle_deg"]
            for m in measurements
        ]

        valid_distances = [
            m["distance_mm"]
            for m in valid
        ]

        valid_qualities = [
            m["quality"]
            for m in valid
        ]

        # Use timestamps within each recorded revolution.
        first_time = measurements[0]["elapsed_s"]
        last_time = measurements[-1]["elapsed_s"]

        internal_duration = last_time - first_time

        # Better revolution duration:
        # start of this revolution -> start of next revolution.
        scan_frequency = None
        revolution_duration = None

        current_position = sorted_indices.index(scan_index)

        if current_position < len(sorted_indices) - 1:

            next_index = sorted_indices[
                current_position + 1
            ]

            next_start = scans[next_index][0]["elapsed_s"]

            revolution_duration = (
                next_start - first_time
            )

            if revolution_duration > 0:
                scan_frequency = (
                    1.0 / revolution_duration
                )

        max_gap = circular_max_gap(angles)

        result = {
            "scan_index": scan_index,
            "raw_count": raw_count,
            "valid_count": valid_count,
            "zero_count": zero_count,
            "valid_percent": valid_percent,
            "internal_duration_s": internal_duration,
            "revolution_duration_s": revolution_duration,
            "scan_frequency_hz": scan_frequency,
            "max_angular_gap_deg": max_gap,
            "min_angle_deg": min(angles),
            "max_angle_deg": max(angles),
            "mean_distance_mm":
                mean_or_none(valid_distances),
            "median_distance_mm":
                statistics.median(valid_distances)
                if valid_distances
                else None,
            "min_distance_mm":
                min(valid_distances)
                if valid_distances
                else None,
            "max_distance_mm":
                max(valid_distances)
                if valid_distances
                else None,
            "mean_quality":
                mean_or_none(valid_qualities),
        }

        results.append(result)

        freq_text = (
            f"{scan_frequency:7.2f}"
            if scan_frequency is not None
            else "    n/a"
        )

        gap_text = (
            f"{max_gap:9.2f}"
            if max_gap is not None
            else "      n/a"
        )

        distance_text = (
            f"{result['mean_distance_mm']:10.1f}"
            if result["mean_distance_mm"] is not None
            else "       n/a"
        )

        quality_text = (
            f"{result['mean_quality']:7.2f}"
            if result["mean_quality"] is not None
            else "    n/a"
        )

        print(
            f"{scan_index:4d} "
            f"{raw_count:5d} "
            f"{valid_count:6d} "
            f"{valid_percent:7.2f} "
            f"{freq_text} "
            f"{gap_text} "
            f"{distance_text} "
            f"{quality_text}"
        )

    # -----------------------------------------------------------------
    # GLOBAL STATISTICS
    # -----------------------------------------------------------------

    raw_counts = [
        r["raw_count"]
        for r in results
    ]

    valid_counts = [
        r["valid_count"]
        for r in results
    ]

    valid_percentages = [
        r["valid_percent"]
        for r in results
    ]

    frequencies = [
        r["scan_frequency_hz"]
        for r in results
        if r["scan_frequency_hz"] is not None
    ]

    angular_gaps = [
        r["max_angular_gap_deg"]
        for r in results
        if r["max_angular_gap_deg"] is not None
    ]

    all_measurements = [
        measurement
        for scan in scans.values()
        for measurement in scan
    ]

    all_valid = [
        m
        for m in all_measurements
        if m["distance_mm"] > 0
    ]

    all_distances = [
        m["distance_mm"]
        for m in all_valid
    ]

    all_qualities = [
        m["quality"]
        for m in all_valid
    ]

    total_raw = len(all_measurements)
    total_valid = len(all_valid)
    total_zero = total_raw - total_valid

    print("\n" + "=" * 78)
    print("GLOBAL SUMMARY")
    print("=" * 78)

    print(f"\nRevolutions              : {len(results)}")

    print(f"Total raw measurements   : {total_raw}")
    print(f"Total valid measurements : {total_valid}")
    print(f"Total zero measurements  : {total_zero}")

    print(
        f"Overall valid percentage : "
        f"{100.0 * total_valid / total_raw:.2f}%"
    )

    print("\nMeasurements / revolution")

    print(
        f"  Mean   : "
        f"{statistics.mean(raw_counts):.2f}"
    )

    print(
        f"  Std dev: "
        f"{stdev_or_zero(raw_counts):.2f}"
    )

    print(
        f"  Min    : "
        f"{min(raw_counts)}"
    )

    print(
        f"  Max    : "
        f"{max(raw_counts)}"
    )

    print("\nValid returns / revolution")

    print(
        f"  Mean   : "
        f"{statistics.mean(valid_counts):.2f}"
    )

    print(
        f"  Std dev: "
        f"{stdev_or_zero(valid_counts):.2f}"
    )

    print(
        f"  Min    : "
        f"{min(valid_counts)}"
    )

    print(
        f"  Max    : "
        f"{max(valid_counts)}"
    )

    print("\nValid-return percentage / revolution")

    print(
        f"  Mean   : "
        f"{statistics.mean(valid_percentages):.2f}%"
    )

    print(
        f"  Std dev: "
        f"{stdev_or_zero(valid_percentages):.2f}%"
    )

    if frequencies:

        print("\nRotation frequency")

        print(
            f"  Mean   : "
            f"{statistics.mean(frequencies):.3f} Hz"
        )

        print(
            f"  Std dev: "
            f"{stdev_or_zero(frequencies):.3f} Hz"
        )

        print(
            f"  Min    : "
            f"{min(frequencies):.3f} Hz"
        )

        print(
            f"  Max    : "
            f"{max(frequencies):.3f} Hz"
        )

    if angular_gaps:

        print("\nRaw angular sampling")

        print(
            f"  Mean maximum gap : "
            f"{statistics.mean(angular_gaps):.2f}°"
        )

        print(
            f"  Worst maximum gap: "
            f"{max(angular_gaps):.2f}°"
        )

    if all_distances:

        print("\nValid distance distribution")

        print(
            f"  Minimum : "
            f"{min(all_distances):.1f} mm"
        )

        print(
            f"  P05     : "
            f"{percentile(all_distances, 5):.1f} mm"
        )

        print(
            f"  Median  : "
            f"{statistics.median(all_distances):.1f} mm"
        )

        print(
            f"  Mean    : "
            f"{statistics.mean(all_distances):.1f} mm"
        )

        print(
            f"  P95     : "
            f"{percentile(all_distances, 95):.1f} mm"
        )

        print(
            f"  Maximum : "
            f"{max(all_distances):.1f} mm"
        )

    if all_qualities:

        print("\nValid-return quality")

        print(
            f"  Mean   : "
            f"{statistics.mean(all_qualities):.2f}"
        )

        print(
            f"  Median : "
            f"{statistics.median(all_qualities):.2f}"
        )

        print(
            f"  Min    : "
            f"{min(all_qualities)}"
        )

        print(
            f"  Max    : "
            f"{max(all_qualities)}"
        )

    # -----------------------------------------------------------------
    # SIMPLE CONSISTENCY FLAGS
    # -----------------------------------------------------------------

    print("\n" + "=" * 78)
    print("CONSISTENCY CHECK")
    print("=" * 78)

    raw_cv = (
        100.0
        * stdev_or_zero(raw_counts)
        / statistics.mean(raw_counts)
    )

    valid_cv = (
        100.0
        * stdev_or_zero(valid_counts)
        / statistics.mean(valid_counts)
        if statistics.mean(valid_counts) > 0
        else float("inf")
    )

    print(
        f"\nRaw-count coefficient of variation  : "
        f"{raw_cv:.2f}%"
    )

    print(
        f"Valid-count coefficient of variation: "
        f"{valid_cv:.2f}%"
    )

    if raw_cv < 2.0:
        print(
            "Raw measurement count stability     : GOOD"
        )
    else:
        print(
            "Raw measurement count stability     : CHECK"
        )

    if frequencies:

        frequency_cv = (
            100.0
            * stdev_or_zero(frequencies)
            / statistics.mean(frequencies)
        )

        print(
            f"Rotation-frequency variation        : "
            f"{frequency_cv:.2f}%"
        )

        if frequency_cv < 5.0:
            print(
                "Rotation frequency stability         : GOOD"
            )
        else:
            print(
                "Rotation frequency stability         : CHECK"
            )

    print("\nInspection completed.")
    print("RAW FILE WAS NOT MODIFIED.")


if __name__ == "__main__":
    main()
