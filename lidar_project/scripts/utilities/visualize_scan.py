#!/usr/bin/env python3

"""
RP-LiDAR 2D Scan Visualizer
===========================

Visualizes immutable raw acquisitions created by acquire_lidar.py.

The raw CSV is NEVER modified.

Outputs:
    1. One selected revolution in Cartesian coordinates
    2. Overlay of all valid revolutions
    3. Valid-return polar distribution

Coordinate conversion:

    x = r cos(theta)
    y = r sin(theta)

where r is distance in millimetres.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = (
    Path.home()
    / "3D_Torso_Project"
    / "lidar_project"
)

DEFAULT_RESULTS = (
    PROJECT_ROOT
    / "results"
    / "visualizations"
)


def parse_args():

    parser = argparse.ArgumentParser(
        description="Visualize RP-LiDAR raw acquisition."
    )

    parser.add_argument(
        "csv_file",
        type=Path,
        help="Raw CSV produced by acquire_lidar.py.",
    )

    parser.add_argument(
        "--scan",
        type=int,
        default=1,
        help="Single revolution to visualize (default: 1).",
    )

    parser.add_argument(
        "--max-range",
        type=float,
        default=8000.0,
        help="Maximum plotted range in mm (default: 8000).",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plots interactively.",
    )

    return parser.parse_args()


def load_csv(path: Path):

    scans = defaultdict(list)

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as handle:

        reader = csv.DictReader(handle)

        for row in reader:

            scans[int(row["scan_index"])].append(
                {
                    "angle_deg":
                        float(row["angle_deg"]),

                    "distance_mm":
                        float(row["distance_mm"]),

                    "quality":
                        int(row["quality"]),
                }
            )

    return scans


def polar_to_cartesian(
    angle_deg: float,
    distance_mm: float,
):

    theta = math.radians(angle_deg)

    x = distance_mm * math.cos(theta)
    y = distance_mm * math.sin(theta)

    return x, y


def get_valid_points(
    measurements,
    max_range,
):

    points = []

    for m in measurements:

        distance = m["distance_mm"]

        if distance <= 0:
            continue

        if distance > max_range:
            continue

        x, y = polar_to_cartesian(
            m["angle_deg"],
            distance,
        )

        points.append(
            (
                x,
                y,
                m["angle_deg"],
                distance,
                m["quality"],
            )
        )

    return points


def configure_xy_axes(ax, max_range):

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")

    ax.set_xlim(
        -max_range,
        max_range,
    )

    ax.set_ylim(
        -max_range,
        max_range,
    )

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    ax.grid(True)

    # Sensor location
    ax.scatter(
        [0],
        [0],
        marker="x",
        s=80,
        label="RP-LiDAR",
    )


def plot_single_scan(
    scans,
    scan_index,
    max_range,
    output,
):

    if scan_index not in scans:

        raise ValueError(
            f"Scan {scan_index} does not exist."
        )

    points = get_valid_points(
        scans[scan_index],
        max_range,
    )

    if not points:
        raise RuntimeError(
            f"Scan {scan_index} has no valid points."
        )

    x = [p[0] for p in points]
    y = [p[1] for p in points]

    fig, ax = plt.subplots(
        figsize=(9, 9)
    )

    ax.scatter(
        x,
        y,
        s=20,
    )

    configure_xy_axes(
        ax,
        max_range,
    )

    ax.set_title(
        f"RP-LiDAR A1M8 — Revolution {scan_index}\n"
        f"{len(points)} valid measurements"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    return fig


def plot_all_scans(
    scans,
    max_range,
    output,
):

    fig, ax = plt.subplots(
        figsize=(9, 9)
    )

    total_points = 0

    for scan_index in sorted(scans):

        points = get_valid_points(
            scans[scan_index],
            max_range,
        )

        if not points:
            continue

        x = [p[0] for p in points]
        y = [p[1] for p in points]

        total_points += len(points)

        ax.scatter(
            x,
            y,
            s=7,
            alpha=0.25,
        )

    configure_xy_axes(
        ax,
        max_range,
    )

    ax.set_title(
        "RP-LiDAR A1M8 — 30-Revolution Overlay\n"
        f"{total_points} valid measurements"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    return fig


def plot_polar(
    scans,
    max_range,
    output,
):

    angles = []
    distances = []

    for measurements in scans.values():

        for m in measurements:

            distance = m["distance_mm"]

            if (
                distance <= 0
                or distance > max_range
            ):
                continue

            angles.append(
                math.radians(
                    m["angle_deg"]
                )
            )

            distances.append(distance)

    fig = plt.figure(
        figsize=(9, 9)
    )

    ax = fig.add_subplot(
        111,
        projection="polar",
    )

    ax.scatter(
        angles,
        distances,
        s=7,
        alpha=0.3,
    )

    ax.set_ylim(
        0,
        max_range,
    )

    ax.set_title(
        "RP-LiDAR A1M8 — Valid Return Distribution"
    )

    fig.tight_layout()

    fig.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    return fig


def main():

    args = parse_args()

    csv_path = (
        args.csv_file
        .expanduser()
        .resolve()
    )

    if not csv_path.exists():

        raise FileNotFoundError(
            f"CSV does not exist:\n{csv_path}"
        )

    scans = load_csv(csv_path)

    if not scans:
        raise RuntimeError(
            "No scans found in CSV."
        )

    DEFAULT_RESULTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    stem = csv_path.stem

    single_path = (
        DEFAULT_RESULTS
        / f"{stem}_scan_{args.scan:02d}.png"
    )

    overlay_path = (
        DEFAULT_RESULTS
        / f"{stem}_overlay.png"
    )

    polar_path = (
        DEFAULT_RESULTS
        / f"{stem}_polar.png"
    )

    print("=" * 72)
    print("RP-LIDAR VISUALIZATION")
    print("=" * 72)

    print(
        f"\nInput:\n  {csv_path}"
    )

    print(
        f"\nRevolutions loaded: "
        f"{len(scans)}"
    )

    print(
        f"Selected revolution: "
        f"{args.scan}"
    )

    print(
        f"Maximum plotted range: "
        f"{args.max_range:.0f} mm"
    )

    fig1 = plot_single_scan(
        scans,
        args.scan,
        args.max_range,
        single_path,
    )

    print(
        f"\nSingle scan saved:\n"
        f"  {single_path}"
    )

    fig2 = plot_all_scans(
        scans,
        args.max_range,
        overlay_path,
    )

    print(
        f"\nOverlay saved:\n"
        f"  {overlay_path}"
    )

    fig3 = plot_polar(
        scans,
        args.max_range,
        polar_path,
    )

    print(
        f"\nPolar plot saved:\n"
        f"  {polar_path}"
    )

    if args.show:

        plt.show()

    else:

        plt.close(fig1)
        plt.close(fig2)
        plt.close(fig3)

    print(
        "\nVisualization completed."
    )

    print(
        "RAW FILE WAS NOT MODIFIED."
    )


if __name__ == "__main__":
    main()
