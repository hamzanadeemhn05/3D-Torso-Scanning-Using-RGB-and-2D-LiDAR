# RP-LiDAR A1M8 Pipeline

This directory contains all RP-LiDAR acquisition, calibration,
preprocessing, reconstruction, and experimental results for the
3D torso reconstruction project.

## Directory Structure

- configs/        Acquisition and processing configuration
- calibration/    Sensor and turntable calibration
- data/raw/       Original LiDAR measurements; never modify
- data/filtered/  Filtered measurements
- data/pointclouds/ Generated point clouds
- scripts/acquisition/     RP-LiDAR acquisition
- scripts/preprocessing/   Filtering and cleaning
- scripts/reconstruction/  2D scans to 3D reconstruction
- scripts/utilities/       Inspection/conversion utilities
- experiments/             Temporary experiments
- results/                 Final validated results
- logs/                    Runtime/acquisition logs

## Environment

/home/hamza/3D_Torso_Project/lidar

RP-LiDAR A1M8 is treated as a 2D scanning-plane sensor.
3D reconstruction requires known external motion such as
an encoded turntable or calibrated sensor motion.
