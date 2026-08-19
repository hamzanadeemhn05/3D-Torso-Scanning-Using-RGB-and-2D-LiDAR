#!/usr/bin/env python3

import csv
import argparse
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "csv_file",
        type=Path,
    )

    parser.add_argument(
        "--angle-min",
        type=float,
        default=150.0,
    )

    parser.add_argument(
        "--angle-max",
        type=float,
        default=210.0,
    )

    parser.add_argument(
        "--distance-min",
        type=float,
        default=1000.0,
    )

    parser.add_argument(
        "--distance-max",
        type=float,
        default=2300.0,
    )

    parser.add_argument(
        "--reference-distance",
        type=float,
        default=1848.4,
    )

    return parser.parse_args()


def main():

    args = parse_args()

    csv_path = args.csv_file.expanduser().resolve()

    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV file not found:\n{csv_path}"
        )

    angles = []
    distances = []
    scan_indices = []

    with csv_path.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as handle:

        reader = csv.DictReader(handle)

        required_columns = {
            "scan_index",
            "angle_deg",
            "distance_mm",
        }

        available_columns = set(
            reader.fieldnames or []
        )

        missing = (
            required_columns
            - available_columns
        )

        if missing:
            raise ValueError(
                "CSV is missing required columns: "
                + ", ".join(sorted(missing))
            )

        for row in reader:

            angle = float(
                row["angle_deg"]
            )

            distance = float(
                row["distance_mm"]
            )

            scan_index = int(
                row["scan_index"]
            )

            # Ignore invalid/no-return samples.
            if distance <= 0:
                continue

            # Keep only the broad front sector.
            if not (
                args.angle_min
                <= angle
                <= args.angle_max
            ):
                continue

            # Keep only useful target-range region.
            if not (
                args.distance_min
                <= distance
                <= args.distance_max
            ):
                continue

            angles.append(angle)
            distances.append(distance)
            scan_indices.append(
                scan_index
            )

    print("=" * 72)
    print("RP-LIDAR TARGET-SECTOR INSPECTION")
    print("=" * 72)

    print(
        f"\nInput file:\n  {csv_path}"
    )

    print(
        f"\nAngular sector     : "
        f"{args.angle_min:.1f}° -> "
        f"{args.angle_max:.1f}°"
    )

    print(
        f"Distance window    : "
        f"{args.distance_min:.1f} -> "
        f"{args.distance_max:.1f} mm"
    )

    print(
        f"Reference distance : "
        f"{args.reference_distance:.1f} mm"
    )

    print(
        f"Measurements found : "
        f"{len(distances)}"
    )

    if not distances:

        print(
            "\nNo valid measurements were found "
            "inside this sector."
        )

        return

    print("\nMeasurements:")
    print("-" * 58)

    rows = sorted(
        zip(
            angles,
            distances,
            scan_indices
        ),
        key=lambda x: (
            x[0],
            x[2]
        )
    )

    for angle, distance, scan_index in rows:

        print(
            f"Scan {scan_index:02d} | "
            f"Angle {angle:7.2f}° | "
            f"Distance {distance:8.2f} mm"
        )

    # --------------------------------------------------------------
    # PLOT
    # --------------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    scatter = ax.scatter(
        angles,
        distances,
        c=scan_indices,
        s=35,
    )

    ax.axvline(
        180.0,
        linestyle="--",
        label="Physical front = 180°",
    )

    ax.axhline(
        args.reference_distance,
        linestyle="--",
        label=(
            f"Reference = "
            f"{args.reference_distance:.1f} mm"
        ),
    )

    ax.set_xlabel(
        "Native LiDAR angle (degrees)"
    )

    ax.set_ylabel(
        "Measured distance (mm)"
    )

    ax.set_title(
        "RP-LiDAR Front Target Sector"
    )

    ax.set_xlim(
        args.angle_min,
        args.angle_max
    )

    ax.set_ylim(
        args.distance_min,
        args.distance_max
    )

    ax.grid(True)

    ax.legend()

    colorbar = fig.colorbar(
        scatter,
        ax=ax
    )

    colorbar.set_label(
        "Revolution number"
    )

    fig.tight_layout()

    results_dir = (
        Path.home()
        / "3D_Torso_Project"
        / "lidar_project"
        / "results"
        / "repeatability"
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        results_dir
        / (
            f"{csv_path.stem}"
            "_target_sector.png"
        )
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"\nTarget-sector plot saved:\n"
        f"  {output_path}"
    )

    print(
        "\nRAW FILE WAS NOT MODIFIED."
    )


if __name__ == "__main__":
    main()
