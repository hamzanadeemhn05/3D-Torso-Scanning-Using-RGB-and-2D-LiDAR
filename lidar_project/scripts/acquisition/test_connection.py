#!/usr/bin/env python3

"""
RP-LiDAR A1M8 Raw Communication Diagnostic
===========================================

Purpose:
    Validate the RP-LiDAR A1M8 at the raw measurement level before
    recording research data.

Checks:
    - serial communication
    - device information
    - health
    - revolution boundaries
    - total samples per revolution
    - valid/invalid range measurements
    - angular sampling
    - approximate scan frequency
    - safe shutdown

No data is saved by this script.
"""

from rplidar import RPLidar
import time
import statistics
import sys


PORT = "/dev/ttyUSB0"
BAUDRATE = 115200

NUM_SCANS = 10

# Ignore the first few revolutions while the motor settles.
WARMUP_SCANS = 3


def analyse_scan(scan_number, measurements, duration):

    total = len(measurements)

    if total == 0:
        print(f"Scan {scan_number}: EMPTY")
        return None

    valid = [m for m in measurements if m[2] > 0]
    invalid = [m for m in measurements if m[2] <= 0]

    angles_all = [m[1] for m in measurements]
    qualities = [m[0] for m in valid]
    distances = [m[2] for m in valid]

    valid_count = len(valid)
    invalid_count = len(invalid)

    valid_percent = (
        100.0 * valid_count / total
        if total > 0 else 0.0
    )

    frequency = (
        1.0 / duration
        if duration > 0 else 0.0
    )

    print(f"\nScan {scan_number}")
    print("-" * 60)

    print(f"Total raw measurements : {total}")
    print(f"Valid distances        : {valid_count}")
    print(f"Invalid/zero distances : {invalid_count}")
    print(f"Valid return percentage: {valid_percent:.1f}%")

    print(
        f"Raw angle range        : "
        f"{min(angles_all):.2f}° -> {max(angles_all):.2f}°"
    )

    if valid:

        print(
            f"Valid distance range   : "
            f"{min(distances):.1f} -> "
            f"{max(distances):.1f} mm"
        )

        print(
            f"Mean valid distance    : "
            f"{statistics.mean(distances):.1f} mm"
        )

        print(
            f"Mean quality           : "
            f"{statistics.mean(qualities):.1f}"
        )

    print(f"Revolution duration    : {duration:.4f} s")
    print(f"Approx. scan frequency : {frequency:.2f} Hz")

    return {
        "total": total,
        "valid": valid_count,
        "invalid": invalid_count,
        "valid_percent": valid_percent,
        "duration": duration,
        "frequency": frequency,
    }


def main():

    lidar = None

    print("=" * 70)
    print("RP-LIDAR A1M8 RAW SCAN DIAGNOSTIC")
    print("=" * 70)

    print(f"Port        : {PORT}")
    print(f"Baud rate   : {BAUDRATE}")
    print(f"Warmup scans: {WARMUP_SCANS}")
    print(f"Test scans  : {NUM_SCANS}")

    try:

        print("\n[1/4] Connecting...")

        lidar = RPLidar(
            PORT,
            baudrate=BAUDRATE,
            timeout=3
        )

        print("Connection established.")

        print("\n[2/4] Device information")

        info = lidar.get_info()

        for key, value in info.items():
            print(f"{key}: {value}")

        print("\n[3/4] Health")

        health = lidar.get_health()

        print(f"Health: {health}")

        if health[0] == "Error":
            raise RuntimeError(
                f"LiDAR reported hardware error: {health}"
            )

        print("\n[4/4] Raw revolution diagnostic")
        print("Motor starting...")

        iterator = lidar.iter_measures(
            scan_type="normal",
            max_buf_meas=3000
        )

        current_scan = []

        revolution_counter = 0
        stored_results = []

        revolution_start = time.perf_counter()

        for new_scan, quality, angle, distance in iterator:

            if new_scan:

                now = time.perf_counter()

                if current_scan:

                    duration = now - revolution_start
                    revolution_counter += 1

                    if revolution_counter <= WARMUP_SCANS:

                        print(
                            f"Warmup revolution "
                            f"{revolution_counter}/{WARMUP_SCANS}"
                        )

                    else:

                        test_number = (
                            revolution_counter
                            - WARMUP_SCANS
                        )

                        result = analyse_scan(
                            test_number,
                            current_scan,
                            duration
                        )

                        if result is not None:
                            stored_results.append(result)

                        if test_number >= NUM_SCANS:
                            break

                current_scan = []

                revolution_start = now

            current_scan.append(
                (
                    quality,
                    angle,
                    distance
                )
            )

        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)

        if stored_results:

            mean_total = statistics.mean(
                r["total"] for r in stored_results
            )

            mean_valid = statistics.mean(
                r["valid"] for r in stored_results
            )

            mean_invalid = statistics.mean(
                r["invalid"] for r in stored_results
            )

            mean_valid_percent = statistics.mean(
                r["valid_percent"]
                for r in stored_results
            )

            mean_frequency = statistics.mean(
                r["frequency"]
                for r in stored_results
            )

            print(
                f"Revolutions analysed   : "
                f"{len(stored_results)}"
            )

            print(
                f"Mean raw measurements  : "
                f"{mean_total:.1f}"
            )

            print(
                f"Mean valid measurements: "
                f"{mean_valid:.1f}"
            )

            print(
                f"Mean invalid measures  : "
                f"{mean_invalid:.1f}"
            )

            print(
                f"Mean valid percentage  : "
                f"{mean_valid_percent:.1f}%"
            )

            print(
                f"Mean scan frequency    : "
                f"{mean_frequency:.2f} Hz"
            )

            print("\nRAW SCAN DIAGNOSTIC COMPLETED.")

        else:

            print("No complete scans were analysed.")

    except KeyboardInterrupt:

        print("\nTest interrupted by user.")

    except Exception as exc:

        print("\n" + "=" * 70)
        print("TEST FAILED")
        print("=" * 70)

        print(f"Exception type: {type(exc).__name__}")
        print(f"Exception     : {exc}")

        sys.exit(1)

    finally:

        if lidar is not None:

            print("\nShutting down safely...")

            try:
                lidar.stop()
                print("Scan stopped.")
            except Exception as exc:
                print(f"stop() warning: {exc}")

            try:
                lidar.stop_motor()
                print("Motor stopped.")
            except Exception as exc:
                print(
                    f"stop_motor() warning: {exc}"
                )

            try:
                lidar.disconnect()
                print("Serial connection closed.")
            except Exception as exc:
                print(
                    f"disconnect() warning: {exc}"
                )

        print("\nDiagnostic finished.")


if __name__ == "__main__":
    main()
