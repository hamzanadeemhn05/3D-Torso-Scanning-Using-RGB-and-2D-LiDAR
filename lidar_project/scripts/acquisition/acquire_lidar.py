#!/usr/bin/env python3

"""
RP-LiDAR A1M8 Raw Acquisition
==============================

Purpose
-------
Record immutable raw RP-LiDAR A1M8 measurements for the FYP:

    RGB-LiDAR Based 3D Human Torso Reconstruction

The script records raw polar LiDAR measurements using
rplidar-roboticia.

IMPORTANT
---------
This script performs acquisition ONLY.

It does NOT:
    - remove zero-distance measurements
    - filter ranges
    - reject low-quality measurements
    - convert measurements to XYZ
    - perform median filtering
    - reconstruct 3D geometry
    - modify previously recorded raw files

Raw data must remain immutable.

Output
------
Raw CSV:
    timestamp_unix_ns
    elapsed_s
    scan_index
    new_scan
    quality
    angle_deg
    distance_mm

Metadata JSON:
    session information
    experiment label
    acquisition settings
    LiDAR information
    health
    acquisition summary
    file locations

Example
-------
python acquire_lidar.py \
    --session session_002_orientation \
    --label front_target \
    --warmup-scans 3 \
    --record-scans 10
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from rplidar import RPLidar


# =====================================================================
# DEFAULT CONFIGURATION
# =====================================================================

DEFAULT_PORT = "/dev/ttyUSB0"

DEFAULT_BAUDRATE = 115200

DEFAULT_TIMEOUT = 3

DEFAULT_WARMUP_SCANS = 3

DEFAULT_RECORD_SCANS = 30

DEFAULT_SESSION = "session_001"

DEFAULT_LABEL = "static"

SCAN_MODE = "normal"

MAX_BUFFER_MEASUREMENTS = 3000


# =====================================================================
# PROJECT PATHS
# =====================================================================

PROJECT_ROOT = (
    Path.home()
    / "3D_Torso_Project"
    / "lidar_project"
)

RAW_DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
)


# =====================================================================
# TIME FUNCTIONS
# =====================================================================

def utc_now_iso() -> str:
    """
    Return current UTC time in ISO-8601 format.
    """

    return datetime.now(
        timezone.utc
    ).isoformat()


def local_timestamp() -> str:
    """
    Return local timestamp suitable for filenames.

    Example:
        20260810_110500
    """

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )


# =====================================================================
# INPUT VALIDATION
# =====================================================================

def validate_name(
    value: str,
    field_name: str,
) -> str:
    """
    Validate session and label names.

    Only:
        letters
        numbers
        underscores
        hyphens

    are allowed.

    This prevents accidental path creation.
    """

    value = value.strip()

    if not value:
        raise ValueError(
            f"{field_name} cannot be empty."
        )

    pattern = r"^[A-Za-z0-9_-]+$"

    if not re.match(pattern, value):

        raise ValueError(
            f"Invalid {field_name}: {value}\n"
            "Use only letters, numbers, "
            "underscores and hyphens."
        )

    return value


# =====================================================================
# RUN ID
# =====================================================================

def generate_run_id(
    session: str,
    label: str,
) -> str:
    """
    Generate unique run identifier.

    Example:

        session_002_orientation_front_target_20260810_110500
    """

    timestamp = local_timestamp()

    return (
        f"{session}_"
        f"{label}_"
        f"{timestamp}"
    )


# =====================================================================
# JSON CONVERSION
# =====================================================================

def safe_json_value(value):
    """
    Convert common Python structures to JSON-compatible values.
    """

    if isinstance(value, tuple):

        return [
            safe_json_value(v)
            for v in value
        ]

    if isinstance(value, list):

        return [
            safe_json_value(v)
            for v in value
        ]

    if isinstance(value, dict):

        return {
            str(key): safe_json_value(val)
            for key, val in value.items()
        }

    return value


# =====================================================================
# COMMAND-LINE ARGUMENTS
# =====================================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Acquire immutable raw measurements "
            "from RP-LiDAR A1M8."
        )
    )

    parser.add_argument(
        "--port",
        default=DEFAULT_PORT,
        help=(
            "Serial device. "
            f"Default: {DEFAULT_PORT}"
        ),
    )

    parser.add_argument(
        "--baudrate",
        type=int,
        default=DEFAULT_BAUDRATE,
        help=(
            "Serial baud rate. "
            f"Default: {DEFAULT_BAUDRATE}"
        ),
    )

    parser.add_argument(
        "--session",
        default=DEFAULT_SESSION,
        help=(
            "Session directory name. "
            f"Default: {DEFAULT_SESSION}"
        ),
    )

    parser.add_argument(
        "--label",
        default=DEFAULT_LABEL,
        help=(
            "Short experiment description. "
            f"Default: {DEFAULT_LABEL}"
        ),
    )

    parser.add_argument(
        "--warmup-scans",
        type=int,
        default=DEFAULT_WARMUP_SCANS,
        help=(
            "Number of complete revolutions "
            "discarded before recording. "
            f"Default: {DEFAULT_WARMUP_SCANS}"
        ),
    )

    parser.add_argument(
        "--record-scans",
        type=int,
        default=DEFAULT_RECORD_SCANS,
        help=(
            "Number of complete revolutions "
            "to save. "
            f"Default: {DEFAULT_RECORD_SCANS}"
        ),
    )

    return parser.parse_args()


# =====================================================================
# MAIN
# =====================================================================

def main():

    args = parse_arguments()

    # -----------------------------------------------------------------
    # VALIDATE ARGUMENTS
    # -----------------------------------------------------------------

    args.session = validate_name(
        args.session,
        "session"
    )

    args.label = validate_name(
        args.label,
        "label"
    )

    if args.warmup_scans < 0:

        raise ValueError(
            "--warmup-scans cannot be negative."
        )

    if args.record_scans <= 0:

        raise ValueError(
            "--record-scans must be greater than zero."
        )

    if args.baudrate <= 0:

        raise ValueError(
            "--baudrate must be greater than zero."
        )

    # -----------------------------------------------------------------
    # CREATE SESSION PATHS
    # -----------------------------------------------------------------

    session_dir = (
        RAW_DATA_ROOT
        / args.session
    )

    scan_dir = (
        session_dir
        / "scans"
    )

    metadata_dir = (
        session_dir
        / "metadata"
    )

    scan_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # -----------------------------------------------------------------
    # CREATE UNIQUE RUN NAME
    # -----------------------------------------------------------------

    run_id = generate_run_id(
        args.session,
        args.label
    )

    csv_path = (
        scan_dir
        / f"{run_id}_raw.csv"
    )

    metadata_path = (
        metadata_dir
        / f"{run_id}_metadata.json"
    )

    # Never overwrite raw data.

    if csv_path.exists():

        raise FileExistsError(
            "Raw acquisition file already exists:\n"
            f"{csv_path}"
        )

    if metadata_path.exists():

        raise FileExistsError(
            "Metadata file already exists:\n"
            f"{metadata_path}"
        )

    # -----------------------------------------------------------------
    # VARIABLES
    # -----------------------------------------------------------------

    lidar = None

    csv_file = None

    acquisition_start_utc = None

    acquisition_start_perf = None

    device_info = None

    health = None

    completed_successfully = False

    recorded_measurements = 0

    valid_measurements = 0

    zero_measurements = 0

    recorded_scan_indices = set()

    min_angle = None

    max_angle = None

    min_valid_distance = None

    max_valid_distance = None

    # -----------------------------------------------------------------
    # HEADER
    # -----------------------------------------------------------------

    print("=" * 76)

    print(
        "RP-LIDAR A1M8 RAW ACQUISITION"
    )

    print("=" * 76)

    print(
        f"Session          : {args.session}"
    )

    print(
        f"Experiment label : {args.label}"
    )

    print(
        f"Run ID           : {run_id}"
    )

    print(
        f"Serial port      : {args.port}"
    )

    print(
        f"Baud rate        : {args.baudrate}"
    )

    print(
        f"Scan mode        : {SCAN_MODE}"
    )

    print(
        f"Warm-up scans    : {args.warmup_scans}"
    )

    print(
        f"Recorded scans   : {args.record_scans}"
    )

    print(
        "\nRaw CSV:"
    )

    print(
        f"  {csv_path}"
    )

    print(
        "\nMetadata:"
    )

    print(
        f"  {metadata_path}"
    )

    try:

        # =============================================================
        # 1. CONNECT
        # =============================================================

        print(
            "\n[1/5] Connecting to LiDAR..."
        )

        lidar = RPLidar(
            args.port,
            baudrate=args.baudrate,
            timeout=DEFAULT_TIMEOUT,
        )

        print(
            "Connection established."
        )

        # =============================================================
        # 2. DEVICE INFORMATION
        # =============================================================

        print(
            "\n[2/5] Reading device information..."
        )

        device_info = lidar.get_info()

        for key, value in device_info.items():

            print(
                f"  {key}: {value}"
            )

        # =============================================================
        # 3. HEALTH CHECK
        # =============================================================

        print(
            "\n[3/5] Checking health..."
        )

        health = lidar.get_health()

        print(
            f"  Health: {health}"
        )

        if (
            isinstance(health, tuple)
            and len(health) > 0
            and str(health[0]).lower() == "error"
        ):

            raise RuntimeError(
                "LiDAR reported hardware error: "
                f"{health}"
            )

        # =============================================================
        # 4. OPEN RAW CSV
        # =============================================================

        print(
            "\n[4/5] Preparing raw acquisition..."
        )

        csv_file = csv_path.open(
            mode="x",
            newline="",
            encoding="utf-8",
        )

        writer = csv.writer(
            csv_file
        )

        writer.writerow(
            [
                "timestamp_unix_ns",
                "elapsed_s",
                "scan_index",
                "new_scan",
                "quality",
                "angle_deg",
                "distance_mm",
            ]
        )

        csv_file.flush()

        # =============================================================
        # 5. ACQUISITION
        # =============================================================

        print(
            "\n[5/5] Starting acquisition..."
        )

        print()

        print(
            "Keep the LiDAR and intended test "
            "environment stationary."
        )

        print()

        acquisition_start_utc = utc_now_iso()

        acquisition_start_perf = (
            time.perf_counter()
        )

        iterator = lidar.iter_measures(
            scan_type=SCAN_MODE,
            max_buf_meas=MAX_BUFFER_MEASUREMENTS,
        )

        revolution_index = 0

        first_scan_detected = False

        target_last_revolution = (
            args.warmup_scans
            + args.record_scans
        )

        for (
            new_scan,
            quality,
            angle,
            distance
        ) in iterator:

            # ---------------------------------------------------------
            # NEW REVOLUTION
            # ---------------------------------------------------------

            if new_scan:

                revolution_index += 1

                first_scan_detected = True

                # Warm-up stage

                if (
                    revolution_index
                    <= args.warmup_scans
                ):

                    print(
                        "Warm-up revolution "
                        f"{revolution_index}/"
                        f"{args.warmup_scans}"
                    )

                # Recording stage

                elif (
                    revolution_index
                    <= target_last_revolution
                ):

                    saved_scan_index = (
                        revolution_index
                        - args.warmup_scans
                    )

                    print(
                        "Recording revolution "
                        f"{saved_scan_index}/"
                        f"{args.record_scans}"
                    )

                # Requested acquisition complete

                else:

                    break

            # ---------------------------------------------------------
            # IGNORE DATA BEFORE FIRST BOUNDARY
            # ---------------------------------------------------------

            if not first_scan_detected:

                continue

            # ---------------------------------------------------------
            # IGNORE WARM-UP DATA
            # ---------------------------------------------------------

            if (
                revolution_index
                <= args.warmup_scans
            ):

                continue

            # ---------------------------------------------------------
            # STOP AFTER TARGET
            # ---------------------------------------------------------

            if (
                revolution_index
                > target_last_revolution
            ):

                break

            # ---------------------------------------------------------
            # RECORDED SCAN INDEX
            # ---------------------------------------------------------

            scan_index = (
                revolution_index
                - args.warmup_scans
            )

            # ---------------------------------------------------------
            # TIMING
            # ---------------------------------------------------------

            timestamp_ns = (
                time.time_ns()
            )

            elapsed_s = (
                time.perf_counter()
                - acquisition_start_perf
            )

            # ---------------------------------------------------------
            # RAW VALUES
            # ---------------------------------------------------------

            angle_value = float(angle)

            distance_value = float(distance)

            quality_value = int(quality)

            # ---------------------------------------------------------
            # WRITE RAW ROW
            # ---------------------------------------------------------

            writer.writerow(
                [
                    timestamp_ns,
                    f"{elapsed_s:.9f}",
                    scan_index,
                    int(bool(new_scan)),
                    quality_value,
                    f"{angle_value:.6f}",
                    f"{distance_value:.3f}",
                ]
            )

            recorded_measurements += 1

            recorded_scan_indices.add(
                scan_index
            )

            # ---------------------------------------------------------
            # ANGULAR STATISTICS
            # ---------------------------------------------------------

            if min_angle is None:

                min_angle = angle_value

                max_angle = angle_value

            else:

                min_angle = min(
                    min_angle,
                    angle_value
                )

                max_angle = max(
                    max_angle,
                    angle_value
                )

            # ---------------------------------------------------------
            # RANGE STATISTICS
            # ---------------------------------------------------------

            if distance_value > 0:

                valid_measurements += 1

                if min_valid_distance is None:

                    min_valid_distance = (
                        distance_value
                    )

                    max_valid_distance = (
                        distance_value
                    )

                else:

                    min_valid_distance = min(
                        min_valid_distance,
                        distance_value
                    )

                    max_valid_distance = max(
                        max_valid_distance,
                        distance_value
                    )

            else:

                zero_measurements += 1

        # =============================================================
        # FINISH CSV
        # =============================================================

        csv_file.flush()

        completed_successfully = (
            len(recorded_scan_indices)
            == args.record_scans
        )

        # =============================================================
        # SUMMARY
        # =============================================================

        print()

        print("=" * 76)

        print(
            "ACQUISITION SUMMARY"
        )

        print("=" * 76)

        print(
            f"Recorded revolutions   : "
            f"{len(recorded_scan_indices)}"
        )

        print(
            f"Total raw measurements : "
            f"{recorded_measurements}"
        )

        print(
            f"Valid measurements     : "
            f"{valid_measurements}"
        )

        print(
            f"Zero-distance measures : "
            f"{zero_measurements}"
        )

        if recorded_measurements > 0:

            valid_percentage = (
                100.0
                * valid_measurements
                / recorded_measurements
            )

            print(
                f"Valid return percentage: "
                f"{valid_percentage:.2f}%"
            )

        else:

            valid_percentage = 0.0

        if (
            min_angle is not None
            and max_angle is not None
        ):

            print(
                f"Observed angle range   : "
                f"{min_angle:.2f}° -> "
                f"{max_angle:.2f}°"
            )

        if (
            min_valid_distance is not None
            and max_valid_distance is not None
        ):

            print(
                f"Valid distance range   : "
                f"{min_valid_distance:.1f} -> "
                f"{max_valid_distance:.1f} mm"
            )

        if completed_successfully:

            print(
                "\nRESULT: RAW ACQUISITION PASSED"
            )

        else:

            print(
                "\nRESULT: ACQUISITION INCOMPLETE"
            )

    # =================================================================
    # USER INTERRUPT
    # =================================================================

    except KeyboardInterrupt:

        print(
            "\n\nAcquisition interrupted by user."
        )

    # =================================================================
    # FAILURE
    # =================================================================

    except Exception as exc:

        print()

        print("=" * 76)

        print(
            "ACQUISITION FAILED"
        )

        print("=" * 76)

        print(
            f"Exception type : "
            f"{type(exc).__name__}"
        )

        print(
            f"Exception      : {exc}"
        )

    # =================================================================
    # ALWAYS EXECUTE
    # =================================================================

    finally:

        # -------------------------------------------------------------
        # CLOSE CSV
        # -------------------------------------------------------------

        if csv_file is not None:

            try:

                csv_file.flush()

                csv_file.close()

            except Exception:

                pass

        # -------------------------------------------------------------
        # SAFE SENSOR SHUTDOWN
        # -------------------------------------------------------------

        if lidar is not None:

            print(
                "\nShutting down LiDAR safely..."
            )

            try:

                lidar.stop()

                print(
                    "  Scan stopped."
                )

            except Exception as exc:

                print(
                    f"  stop() warning: {exc}"
                )

            try:

                lidar.stop_motor()

                print(
                    "  Motor stopped."
                )

            except Exception as exc:

                print(
                    "  stop_motor() warning: "
                    f"{exc}"
                )

            try:

                lidar.disconnect()

                print(
                    "  Serial connection closed."
                )

            except Exception as exc:

                print(
                    "  disconnect() warning: "
                    f"{exc}"
                )

        # -------------------------------------------------------------
        # FINAL STATISTICS
        # -------------------------------------------------------------

        acquisition_end_utc = utc_now_iso()

        valid_percentage = (
            100.0
            * valid_measurements
            / recorded_measurements
            if recorded_measurements > 0
            else 0.0
        )

        # -------------------------------------------------------------
        # METADATA
        # -------------------------------------------------------------

        metadata = {

            "schema_version": "1.1",

            "run_id": run_id,

            "session": args.session,

            "experiment_label": args.label,

            "sensor": {

                "manufacturer": "SLAMTEC",

                "model": "RP-LiDAR A1M8",

                "serial_port": args.port,

                "baudrate": args.baudrate,

                "scan_mode": SCAN_MODE,

                "device_info": (
                    safe_json_value(
                        device_info
                    )
                    if device_info is not None
                    else None
                ),

                "health": (
                    safe_json_value(
                        health
                    )
                    if health is not None
                    else None
                ),
            },

            "acquisition": {

                "warmup_revolutions":
                    args.warmup_scans,

                "requested_revolutions":
                    args.record_scans,

                "recorded_revolutions":
                    len(
                        recorded_scan_indices
                    ),

                "start_utc":
                    acquisition_start_utc,

                "end_utc":
                    acquisition_end_utc,

                "completed_successfully":
                    completed_successfully,
            },

            "raw_data_policy": {

                "zero_distance_preserved":
                    True,

                "quality_preserved":
                    True,

                "angle_preserved":
                    True,

                "polar_measurements_preserved":
                    True,

                "filtering_applied":
                    False,

                "xyz_conversion_applied":
                    False,

                "raw_file_should_not_be_modified":
                    True,
            },

            "summary": {

                "total_raw_measurements":
                    recorded_measurements,

                "valid_measurements":
                    valid_measurements,

                "zero_distance_measurements":
                    zero_measurements,

                "valid_percentage":
                    valid_percentage,

                "min_angle_deg":
                    min_angle,

                "max_angle_deg":
                    max_angle,

                "min_valid_distance_mm":
                    min_valid_distance,

                "max_valid_distance_mm":
                    max_valid_distance,
            },

            "files": {

                "raw_csv":
                    str(csv_path),

                "metadata_json":
                    str(metadata_path),
            },

            "notes": (
                "Raw acquisition. "
                "No filtering, interpolation, "
                "Cartesian conversion or "
                "3D reconstruction applied."
            ),
        }

        # -------------------------------------------------------------
        # WRITE METADATA WITHOUT OVERWRITING
        # -------------------------------------------------------------

        try:

            with metadata_path.open(
                mode="x",
                encoding="utf-8"
            ) as handle:

                json.dump(
                    metadata,
                    handle,
                    indent=4,
                )

            print(
                "\nMetadata saved:"
            )

            print(
                f"  {metadata_path}"
            )

        except FileExistsError:

            print(
                "\nWARNING:"
            )

            print(
                "Metadata already exists."
            )

            print(
                "Existing metadata was NOT overwritten."
            )

        except Exception as exc:

            print(
                "\nWARNING:"
            )

            print(
                "Metadata could not be written:"
            )

            print(
                f"  {exc}"
            )

        print(
            "\nRaw data file:"
        )

        print(
            f"  {csv_path}"
        )

        print(
            "\nAcquisition finished."
        )

    # =================================================================
    # EXIT STATUS
    # =================================================================

    if not completed_successfully:

        sys.exit(1)


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    main()
