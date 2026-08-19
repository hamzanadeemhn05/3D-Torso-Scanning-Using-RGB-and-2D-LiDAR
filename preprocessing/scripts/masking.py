#!/usr/bin/env python3
"""
SAM2 Human Body Masking Pipeline v9.2
======================================
Low-Cost RGB-LiDAR Based 3D Upper Body Reconstruction
for Virtual Try-On Applications

Project: /home/hamza/3D_Torso_Project
Input:   3dgs_dataset/raw_images   (189 iPhone 13 images, 3024×4032)
Output:  3dgs_dataset/             (masks, masked_images, metadata, …)
GPU:     NVIDIA RTX A4000, 16 GB
Target:  Complete visible person for COLMAP + 3DGS

Changes from v9.1  (issues 1-14):
  1   Strict prompt-coordinate bounds using image_hw (required, not optional)
  2   Strict 4-D SAM2 logit validation; no silent slot clamping
  3   normalize_object_ids() reusable helper used everywhere
  4   validate_propagated_mask() with project-specific thresholds
  5   Invalid propagated masks never enter temporal buffer or prev_mask
  6   Adjacent-frame AND init-mask area comparison
  7   --disable-component-selector in all test commands; YOLO box = soft prior
  8   Non-zero exit when output completeness fails; no COLMAP message on failure
  9   Per-frame save verification; failed_save_indices tracking
 10   forward_transitions / backward_transitions; max_frame_num_to_track logging
 11   Only recognized logit shapes accepted; strict 2D pre-resize check
 12   Comprehensive Config.validate() for all thresholds
 13   Project-specific defaults and messages
 14   Test sequence commands provided

Version: 9.2.0
"""

from __future__ import annotations

import os
import re
import sys
import gc
import json
import shutil
import inspect
import tempfile
import logging
import argparse
import time
import traceback
import warnings
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Any, Tuple, Callable
from dataclasses import dataclass, field, asdict
from collections import deque
from enum import Enum
import atexit

import numpy as np
import cv2
import torch

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

__version__ = "9.2.0"

# ---------------------------------------------------------------------------
# Project-specific defaults  (Issue 13)
# ---------------------------------------------------------------------------
DEFAULT_PROJECT_ROOT    = Path("/home/hamza/3D_Torso_Project")
DEFAULT_INPUT_DIR       = DEFAULT_PROJECT_ROOT / "3dgs_dataset/raw_images"
DEFAULT_OUTPUT_DIR      = DEFAULT_PROJECT_ROOT / "3dgs_dataset"
DEFAULT_SAM2_REPO       = DEFAULT_PROJECT_ROOT / "sam2"
DEFAULT_YOLO_CHECKPOINT = DEFAULT_PROJECT_ROOT / "models/yolo/yolov8m.pt"

# ---------------------------------------------------------------------------
# Image constants for this dataset
# ---------------------------------------------------------------------------
DATASET_IMAGE_W  = 3024
DATASET_IMAGE_H  = 4032
DATASET_N_IMAGES = 189

# ---------------------------------------------------------------------------
# Quality bands
# ---------------------------------------------------------------------------
QUALITY_EXCELLENT  = 0.85
QUALITY_GOOD       = 0.70
QUALITY_ACCEPTABLE = 0.55
QUALITY_POOR       = 0.40

DEFAULT_MIN_SIFT_FEATURES     = 50
DEFAULT_EMA_ALPHA             = 0.30
DEFAULT_FLICKER_IOU_THRESHOLD = 0.85

SUPPORTED_IMAGE_FORMATS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"
}

DEFAULT_DISPLAY_WIDTH  = 1280
DEFAULT_DISPLAY_HEIGHT = 900
MIN_CLICK_DISTANCE     = 15
CLICK_DEBOUNCE_MS      = 200

# ---------------------------------------------------------------------------
# YOLO
# ---------------------------------------------------------------------------
YOLO_PERSON_CLASS_ID              = 0
DEFAULT_INIT_SEARCH_FRAMES        = 20
DEFAULT_YOLO_CONFIDENCE_THRESHOLD = 0.50
DEFAULT_YOLO_MIN_CONFIDENCE       = 0.30
DEFAULT_BBOX_MIN_AREA_RATIO       = 0.02
DEFAULT_BBOX_MAX_AREA_RATIO       = 0.95
DEFAULT_MAX_CENTER_DISTANCE       = 0.60

SCORE_WEIGHT_CONFIDENCE  = 0.50
SCORE_WEIGHT_CENTER_DIST = 0.25
SCORE_WEIGHT_AREA        = 0.25

# ---------------------------------------------------------------------------
# Prompt layouts
# ---------------------------------------------------------------------------
LAYOUT_A: List[Tuple[float, float]] = [
    (0.50, 0.14), (0.50, 0.32), (0.34, 0.47), (0.66, 0.47), (0.50, 0.80),
]
LAYOUT_B: List[Tuple[float, float]] = [
    (0.50, 0.18), (0.50, 0.35), (0.38, 0.50), (0.62, 0.50), (0.50, 0.78),
]
LAYOUT_C: List[Tuple[float, float]] = [
    (0.50, 0.30), (0.35, 0.48), (0.65, 0.48), (0.50, 0.78),
]
ALL_LAYOUTS  = [LAYOUT_A, LAYOUT_B, LAYOUT_C]
LAYOUT_NAMES = ["A", "B", "C"]

# ---------------------------------------------------------------------------
# Initialization-mask validation defaults
# ---------------------------------------------------------------------------
DEFAULT_MIN_BOX_COVERAGE         = 0.18
DEFAULT_MAX_BOX_COVERAGE         = 0.90
DEFAULT_MIN_INSIDE_BOX_PRECISION = 0.90
DEFAULT_MAX_OUTSIDE_BOX_RATIO    = 0.10
DEFAULT_MIN_VERTICAL_COVERAGE    = 0.72
DEFAULT_MIN_HORIZONTAL_COVERAGE  = 0.55
DEFAULT_MAX_TOP_GAP              = 0.20
DEFAULT_MAX_BOTTOM_GAP           = 0.20
DEFAULT_MIN_MASK_IMAGE_RATIO     = 0.03
DEFAULT_MAX_MASK_IMAGE_RATIO     = 0.80
DEFAULT_MAX_HEAD_BAND_OCCUPANCY  = 0.10
DEFAULT_MIN_TORSO_BAND_OCCUPANCY = 0.22
DEFAULT_MAX_LOWER_BAND_OCCUPANCY = 0.12

# ---------------------------------------------------------------------------
# Propagated-mask validation thresholds  (Issue 4)
# ---------------------------------------------------------------------------
PROP_MIN_AREA_RATIO    = 0.03
PROP_MAX_AREA_RATIO    = 0.80
PROP_MIN_AREA_CHANGE   = 0.45
PROP_MAX_AREA_CHANGE   = 2.20
PROP_MIN_AREA_VS_INIT  = 0.35   # Issue 6
PROP_MAX_AREA_VS_INIT  = 2.75
PROP_IOU_WARN          = 0.55
PROP_IOU_REJECT        = 0.25
PROP_CENTROID_WARN     = 0.08
PROP_CENTROID_REJECT   = 0.18
PROP_MIN_VERT_COVERAGE = 0.45
PROP_MIN_HORIZ_COVERAGE= 0.20

# ---------------------------------------------------------------------------
# Component selector
# ---------------------------------------------------------------------------
DEFAULT_MAX_INIT_ATTEMPTS        = 3
DEFAULT_MIN_SECONDARY_COMP_RATIO = 0.01
DEFAULT_MAX_COMP_CENTROID_DIST   = 0.35


# =============================================================================
# OPTIONAL DEPENDENCY
# =============================================================================

class OptionalDependency:
    _psutil           = None
    _psutil_available: Optional[bool] = None

    @classmethod
    def get_psutil(cls):
        if cls._psutil_available is None:
            try:
                import psutil as _p
                cls._psutil           = _p
                cls._psutil_available = True
            except ImportError:
                cls._psutil_available = False
        return cls._psutil if cls._psutil_available else None

    @classmethod
    def is_psutil_available(cls) -> bool:
        cls.get_psutil()
        return bool(cls._psutil_available)


# =============================================================================
# ENUMS
# =============================================================================

class MorphologyLevel(Enum):
    NONE     = 0
    MINIMAL  = 1
    LIGHT    = 2
    MODERATE = 3

    @classmethod
    def from_quality(cls, quality: float) -> "MorphologyLevel":
        if quality >= QUALITY_EXCELLENT:
            return cls.NONE
        if quality >= QUALITY_GOOD:
            return cls.MINIMAL
        if quality >= QUALITY_ACCEPTABLE:
            return cls.LIGHT
        return cls.MODERATE


class PromptMode(Enum):
    AUTO   = "auto"
    MANUAL = "manual"


# =============================================================================
# NATURAL SORT
# =============================================================================

def _natural_sort_key(path: Path) -> List:
    parts = re.split(r"(\d+)", path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


# =============================================================================
# NORMALIZE OBJECT IDs  (Issue 3)
# =============================================================================

def normalize_object_ids(obj_ids_raw: Any) -> List[int]:
    """
    Normalize any SAM2 object-ID representation to a plain List[int].
    Handles: None, int, float, list, tuple, np.ndarray,
             np.scalar, torch.Tensor (0-D and 1-D).
    """
    if obj_ids_raw is None:
        return []

    if isinstance(obj_ids_raw, torch.Tensor):
        t = obj_ids_raw.detach().cpu()
        if t.ndim == 0:
            return [int(t.item())]
        return [int(v) for v in t.reshape(-1).tolist()]

    if isinstance(obj_ids_raw, np.ndarray):
        if obj_ids_raw.ndim == 0:
            return [int(obj_ids_raw.item())]
        return [int(v) for v in obj_ids_raw.reshape(-1).tolist()]

    if isinstance(obj_ids_raw, (list, tuple)):
        return [int(v) for v in obj_ids_raw]

    if isinstance(obj_ids_raw, (int, float, np.integer, np.floating)):
        return [int(obj_ids_raw)]

    return []


# =============================================================================
# CONFIGURATION  (Issue 12, 13)
# =============================================================================

@dataclass
class Config:
    # I/O
    input_image_dir: Path = field(default_factory=lambda: DEFAULT_INPUT_DIR)
    output_dir:      Path = field(default_factory=lambda: DEFAULT_OUTPUT_DIR)

    # SAM2
    sam2_repo_path:   Path           = field(default_factory=lambda: DEFAULT_SAM2_REPO)
    sam2_checkpoint:  Optional[Path] = None
    sam2_config_name: Optional[str]  = None

    # YOLO
    yolo_checkpoint:           Path  = field(default_factory=lambda: DEFAULT_YOLO_CHECKPOINT)
    yolo_confidence_threshold: float = DEFAULT_YOLO_CONFIDENCE_THRESHOLD
    yolo_min_confidence:       float = DEFAULT_YOLO_MIN_CONFIDENCE
    yolo_init_search_frames:   int   = DEFAULT_INIT_SEARCH_FRAMES
    yolo_bbox_min_area_ratio:  float = DEFAULT_BBOX_MIN_AREA_RATIO
    yolo_bbox_max_area_ratio:  float = DEFAULT_BBOX_MAX_AREA_RATIO
    yolo_max_center_distance:  float = DEFAULT_MAX_CENTER_DISTANCE

    # Device
    device:               str   = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    offload_to_cpu:       bool  = False
    gpu_memory_threshold: float = 0.85

    # Keyframe
    max_keyframe_interval: int = 40
    min_keyframe_interval: int = 10

    # Output
    save_rgba:            bool = False
    save_npz:             bool = False
    enable_visualization: bool = False

    # Temporal
    temporal_window_size: int   = 5
    ema_alpha:            float = DEFAULT_EMA_ALPHA
    min_sift_features:    int   = DEFAULT_MIN_SIFT_FEATURES

    # Processing
    enable_edge_refinement: bool = True

    # Prompt
    prompt_mode:        PromptMode = PromptMode.AUTO
    display_max_width:  int        = DEFAULT_DISPLAY_WIDTH
    display_max_height: int        = DEFAULT_DISPLAY_HEIGHT

    # Initialization validation
    max_init_attempts:          int   = DEFAULT_MAX_INIT_ATTEMPTS
    min_box_coverage:           float = DEFAULT_MIN_BOX_COVERAGE
    max_box_coverage:           float = DEFAULT_MAX_BOX_COVERAGE
    min_inside_box_precision:   float = DEFAULT_MIN_INSIDE_BOX_PRECISION
    max_outside_box_ratio:      float = DEFAULT_MAX_OUTSIDE_BOX_RATIO
    min_vertical_coverage:      float = DEFAULT_MIN_VERTICAL_COVERAGE
    min_horizontal_coverage:    float = DEFAULT_MIN_HORIZONTAL_COVERAGE
    max_top_gap:                float = DEFAULT_MAX_TOP_GAP
    max_bottom_gap:             float = DEFAULT_MAX_BOTTOM_GAP
    min_mask_image_ratio:       float = DEFAULT_MIN_MASK_IMAGE_RATIO
    max_mask_image_ratio:       float = DEFAULT_MAX_MASK_IMAGE_RATIO
    max_head_band_occupancy:    float = DEFAULT_MAX_HEAD_BAND_OCCUPANCY
    min_torso_band_occupancy:   float = DEFAULT_MIN_TORSO_BAND_OCCUPANCY
    max_lower_band_occupancy:   float = DEFAULT_MAX_LOWER_BAND_OCCUPANCY

    # Component selector
    disable_component_selector:      bool  = False
    min_secondary_component_ratio:   float = DEFAULT_MIN_SECONDARY_COMP_RATIO
    max_component_centroid_distance: float = DEFAULT_MAX_COMP_CENTROID_DIST

    # Test / debug
    initialization_only: bool          = False
    max_output_frames:   Optional[int] = None

    def validate(self) -> List[str]:  # Issue 12
        errors: List[str] = []

        # Paths
        if not self.input_image_dir.exists():
            errors.append(
                f"input_image_dir not found: {self.input_image_dir}\n"
                f"  Expected: {DEFAULT_INPUT_DIR}"
            )
        elif not self.input_image_dir.is_dir():
            errors.append(f"input_image_dir is not a directory: {self.input_image_dir}")
        if not self.sam2_repo_path.exists():
            errors.append(
                f"SAM2 repo not found: {self.sam2_repo_path}\n"
                f"  Expected: {DEFAULT_SAM2_REPO}"
            )
        if self.sam2_checkpoint and not self.sam2_checkpoint.exists():
            errors.append(f"SAM2 checkpoint not found: {self.sam2_checkpoint}")
        if not self.yolo_checkpoint.exists():
            errors.append(
                f"YOLO checkpoint not found: {self.yolo_checkpoint}\n"
                f"  Expected: {DEFAULT_YOLO_CHECKPOINT}"
            )

        # Device
        if self.device == "cuda" and not torch.cuda.is_available():
            errors.append(
                "--device cuda requested but CUDA is unavailable. "
                "Install pytorch+cu121 in sam2_env."
            )

        # YOLO confidence
        if not 0.0 < self.yolo_min_confidence <= 1.0:
            errors.append("yolo_min_confidence must be in (0, 1]")
        if not 0.0 < self.yolo_confidence_threshold <= 1.0:
            errors.append("yolo_confidence_threshold must be in (0, 1]")
        if self.yolo_min_confidence > self.yolo_confidence_threshold:
            errors.append("yolo_min_confidence must be <= yolo_confidence_threshold")
        if not 0.0 < self.yolo_bbox_min_area_ratio < 1.0:
            errors.append("yolo_bbox_min_area_ratio must be in (0, 1)")
        if not 0.0 < self.yolo_bbox_max_area_ratio <= 1.0:
            errors.append("yolo_bbox_max_area_ratio must be in (0, 1]")
        if self.yolo_bbox_min_area_ratio >= self.yolo_bbox_max_area_ratio:
            errors.append("yolo_bbox_min_area_ratio must be < yolo_bbox_max_area_ratio")
        if not 0.0 < self.yolo_max_center_distance <= 1.0:
            errors.append("yolo_max_center_distance must be in (0, 1]")
        if self.yolo_init_search_frames < 1:
            errors.append("yolo_init_search_frames must be >= 1")

        # Ratio thresholds in [0,1]
        for name in (
            "min_box_coverage", "max_box_coverage",
            "min_inside_box_precision", "max_outside_box_ratio",
            "min_vertical_coverage", "min_horizontal_coverage",
            "max_top_gap", "max_bottom_gap",
            "min_mask_image_ratio", "max_mask_image_ratio",
            "max_head_band_occupancy", "min_torso_band_occupancy",
            "max_lower_band_occupancy",
            "min_secondary_component_ratio",
        ):
            val = getattr(self, name)
            if not 0.0 <= val <= 1.0:
                errors.append(f"{name} must be in [0, 1], got {val}")

        if self.min_box_coverage >= self.max_box_coverage:
            errors.append("min_box_coverage must be < max_box_coverage")
        if self.min_mask_image_ratio >= self.max_mask_image_ratio:
            errors.append("min_mask_image_ratio must be < max_mask_image_ratio")

        # max_component_centroid_distance allowed > 1
        if not 0.0 < self.max_component_centroid_distance <= 2.0:
            errors.append("max_component_centroid_distance must be in (0, 2]")

        # Temporal
        if self.temporal_window_size < 1:
            errors.append("temporal_window_size must be >= 1")
        if not 0.0 < self.ema_alpha <= 1.0:
            errors.append("ema_alpha must be in (0, 1]")
        if self.min_sift_features < 0:
            errors.append("min_sift_features must be >= 0")

        # Keyframe
        if self.min_keyframe_interval < 1:
            errors.append("min_keyframe_interval must be >= 1")
        if self.max_keyframe_interval < self.min_keyframe_interval:
            errors.append("max_keyframe_interval must be >= min_keyframe_interval")

        # Init attempts
        if self.max_init_attempts < 1:
            errors.append("max_init_attempts must be >= 1")

        # max_output_frames
        if self.max_output_frames is not None and self.max_output_frames < 1:
            errors.append("max_output_frames must be >= 1")

        # GPU threshold
        if not 0.0 < self.gpu_memory_threshold <= 1.0:
            errors.append("gpu_memory_threshold must be in (0, 1]")

        # Output-directory safety
        try:
            in_r  = self.input_image_dir.resolve()
            out_r = self.output_dir.resolve()
            sam_r = self.sam2_repo_path.resolve()
            if out_r == in_r:
                errors.append("output_dir must not equal input_image_dir")
            try:
                out_r.relative_to(in_r)
                errors.append("output_dir must not be inside input_image_dir")
            except ValueError:
                pass
            if out_r == sam_r:
                errors.append("output_dir must not equal sam2_repo_path")
        except Exception:
            pass

        return errors

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in asdict(self).items():
            if isinstance(value, Path):
                result[key] = str(value)
            elif isinstance(value, Enum):
                result[key] = value.value
            else:
                result[key] = value
        return result


# =============================================================================
# LOGGING
# =============================================================================

class PipelineLogger:
    def __init__(self, output_dir: Path, name: str = "sam2_masking"):
        self.output_dir = output_dir
        self.name       = name
        self.logger: Optional[logging.Logger] = None

    def setup(self) -> logging.Logger:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        log_file    = self.output_dir / "masking.log"
        self.logger = logging.getLogger(self.name)
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers = []

        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        self.logger.addHandler(fh)

        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter("%(message)s"))
        self.logger.addHandler(ch)
        return self.logger

    def log_config(self, cfg: Config) -> None:
        if not self.logger:
            return
        self.logger.info("=" * 70)
        self.logger.info(f"SAM2 Human Body Masking Pipeline v{__version__}")
        self.logger.info("Project: Low-Cost RGB-LiDAR 3D Upper Body Reconstruction")
        self.logger.info("=" * 70)
        for k, v in cfg.to_dict().items():
            self.logger.info(f"  {k}: {v}")
        self.logger.info("-" * 40)

    def log_system_info(self) -> None:
        if not self.logger:
            return
        self.logger.info("SYSTEM:")
        self.logger.info(f"  Python:  {sys.version.split()[0]}")
        self.logger.info(f"  NumPy:   {np.__version__}")
        self.logger.info(f"  OpenCV:  {cv2.__version__}")
        self.logger.info(f"  PyTorch: {torch.__version__}")
        self.logger.info(f"  CUDA:    {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            self.logger.info(f"  GPU:     {torch.cuda.get_device_name(0)}")
        self.logger.info("-" * 40)


# =============================================================================
# MEMORY
# =============================================================================

class MemoryManager:
    def __init__(self, gpu_threshold: float = 0.85,
                 logger: Optional[logging.Logger] = None):
        self.gpu_threshold = gpu_threshold
        self.logger        = logger

    def get_gpu_memory_mb(self) -> float:
        if not torch.cuda.is_available():
            return 0.0
        return torch.cuda.memory_allocated() / (1024 * 1024)

    def get_gpu_memory_ratio(self) -> float:
        if not torch.cuda.is_available():
            return 0.0
        allocated = torch.cuda.memory_allocated()
        total     = torch.cuda.get_device_properties(0).total_memory
        return allocated / total if total > 0 else 0.0

    def maybe_clear_cache(self) -> bool:
        if not torch.cuda.is_available():
            return False
        if self.get_gpu_memory_ratio() > self.gpu_threshold:
            torch.cuda.empty_cache()
            gc.collect()
            return True
        return False

    def force_clear(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================================
# IMAGE LOADER
# =============================================================================

class ImageLoader:
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger

    def get_sorted_images(self, image_dir: Path) -> List[Path]:
        if not image_dir.exists():
            return []
        files = [
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_FORMATS
        ]
        return sorted(files, key=_natural_sort_key)

    def validate_images(self, images: List[Path]) -> Tuple[List[Path], List[Tuple[Path, str]]]:
        valid, invalid = [], []
        for path in images:
            try:
                img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if img is None or img.size == 0:
                    invalid.append((path, "unreadable or empty"))
                else:
                    valid.append(path)
            except Exception as exc:
                invalid.append((path, str(exc)))
        return valid, invalid

    def load_bgr(self, path: Path) -> Optional[np.ndarray]:
        try:
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            return img if img is not None and img.size > 0 else None
        except Exception:
            return None

    def load_rgb(self, path: Path) -> Optional[np.ndarray]:
        bgr = self.load_bgr(path)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else None


# =============================================================================
# OUTPUT MANAGER  (Issue 9)
# =============================================================================

class OutputManager:
    def __init__(self, output_dir: Path, logger: Optional[logging.Logger] = None):
        self.output_dir  = output_dir
        self.logger      = logger
        self.mask_dir:   Optional[Path] = None
        self.masked_dir: Optional[Path] = None
        self.rgba_dir:   Optional[Path] = None
        self.npz_dir:    Optional[Path] = None
        self.meta_dir:   Optional[Path] = None
        self.debug_dir:  Optional[Path] = None
        self.init_dir:   Optional[Path] = None
        self._write_errors:  List[Tuple[Path, str]] = []
        self._masks_saved    = 0
        self._images_saved   = 0
        # Issue 9: per-frame save tracking
        self.failed_save_indices: Dict[int, List[str]] = {}

    def setup_directories(self, cfg: Config) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.mask_dir   = self.output_dir / "masks"
        self.masked_dir = self.output_dir / "masked_images"
        self.meta_dir   = self.output_dir / "metadata"
        self.init_dir   = self.output_dir / "debug_initialization"
        for d in (self.mask_dir, self.masked_dir, self.meta_dir, self.init_dir):
            d.mkdir(exist_ok=True)
        if cfg.save_rgba:
            self.rgba_dir = self.output_dir / "masks_rgba"
            self.rgba_dir.mkdir(exist_ok=True)
        if cfg.save_npz:
            self.npz_dir = self.output_dir / "masks_npz"
            self.npz_dir.mkdir(exist_ok=True)
        if cfg.enable_visualization:
            self.debug_dir = self.output_dir / "debug_visualizations"
            self.debug_dir.mkdir(exist_ok=True)

    def _record_fail(self, frame_idx: int, output_type: str) -> None:
        self.failed_save_indices.setdefault(frame_idx, []).append(output_type)

    def save_mask(self, mask: np.ndarray, stem: str, frame_idx: int = -1) -> bool:
        if self.mask_dir is None:
            return False
        path = self.mask_dir / f"{stem}.png"
        try:
            ok = cv2.imwrite(str(path), mask)
            if ok:
                self._masks_saved += 1
            else:
                self._record_fail(frame_idx, "mask")
            return ok
        except Exception as exc:
            self._write_errors.append((path, str(exc)))
            self._record_fail(frame_idx, "mask")
            return False

    def save_masked_image(self, bgr: np.ndarray, mask: np.ndarray,
                          original_name: str, frame_idx: int = -1) -> bool:
        if self.masked_dir is None:
            return False
        path = self.masked_dir / original_name
        try:
            out = bgr.copy()
            out[mask < 128] = 0
            ok = cv2.imwrite(str(path), out)
            if ok:
                self._images_saved += 1
            else:
                self._record_fail(frame_idx, "masked_image")
            return ok
        except Exception as exc:
            self._write_errors.append((path, str(exc)))
            self._record_fail(frame_idx, "masked_image")
            return False

    def save_rgba(self, bgr: np.ndarray, mask: np.ndarray,
                  stem: str, frame_idx: int = -1) -> bool:
        if self.rgba_dir is None:
            return False
        path = self.rgba_dir / f"{stem}.png"
        try:
            bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
            bgra[:, :, 3] = mask
            ok = cv2.imwrite(str(path), bgra)
            if not ok:
                self._record_fail(frame_idx, "rgba")
            return ok
        except Exception as exc:
            self._write_errors.append((path, str(exc)))
            self._record_fail(frame_idx, "rgba")
            return False

    def save_npz(self, mask: np.ndarray, stem: str, frame_idx: int = -1) -> bool:
        if self.npz_dir is None:
            return False
        path = self.npz_dir / f"{stem}.npz"
        try:
            np.savez_compressed(str(path), mask=(mask > 127).astype(bool))
            return True
        except Exception as exc:
            self._write_errors.append((path, str(exc)))
            self._record_fail(frame_idx, "npz")
            return False

    def save_metadata(self, data: Dict[str, Any], stem: str,
                      frame_idx: int = -1) -> bool:
        if self.meta_dir is None:
            return False
        path = self.meta_dir / f"{stem}.json"
        try:
            with open(path, "w") as fh:
                json.dump(self._to_json(data), fh, indent=2)
            return True
        except Exception as exc:
            self._write_errors.append((path, str(exc)))
            self._record_fail(frame_idx, "metadata")
            return False

    def save_debug_viz(self, image: np.ndarray, stem: str) -> bool:
        if self.debug_dir is None:
            return False
        path = self.debug_dir / f"{stem}_debug.jpg"
        try:
            return cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        except Exception:
            return False

    def save_init_image(self, image: np.ndarray, name: str, ext: str = "png") -> bool:
        if self.init_dir is None:
            return False
        path = self.init_dir / f"{name}.{ext}"
        try:
            if ext in ("jpg", "jpeg"):
                return cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            return cv2.imwrite(str(path), image)
        except Exception as exc:
            self._write_errors.append((path, str(exc)))
            return False

    def save_init_json(self, data: Dict[str, Any], name: str) -> bool:
        if self.init_dir is None:
            return False
        path = self.init_dir / f"{name}.json"
        try:
            with open(path, "w") as fh:
                json.dump(self._to_json(data), fh, indent=2)
            return True
        except Exception as exc:
            self._write_errors.append((path, str(exc)))
            return False

    def save_manifest(self, data: Dict[str, Any]) -> bool:
        path = self.output_dir / "quality_manifest.json"
        try:
            with open(path, "w") as fh:
                json.dump(self._to_json(data), fh, indent=2)
            return True
        except Exception as exc:
            self._write_errors.append((path, str(exc)))
            return False

    @property
    def masks_saved(self) -> int:
        return self._masks_saved

    @property
    def images_saved(self) -> int:
        return self._images_saved

    def get_write_errors(self) -> List[Tuple[Path, str]]:
        return list(self._write_errors)

    def _to_json(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, dict):
            return {k: self._to_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._to_json(v) for v in obj]
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, Enum):
            return obj.name
        return obj


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class TemporalState:
    mask:            Optional[np.ndarray]          = None
    centroid:        Optional[Tuple[float, float]] = None
    area:            Optional[float]               = None
    confidence_mean: Optional[float]               = None
    feature_count:   Optional[int]                 = None


@dataclass
class FrameDiagnostics:
    frame_index:              int   = 0
    filename:                 str   = ""
    processing_time_ms:       float = 0.0
    gpu_memory_mb:            float = 0.0
    area_ratio:               float = 0.0
    centroid:                 Optional[Tuple[float, float]] = None
    temporal_stability:       float = 1.0
    sift_before:              int   = 0
    sift_after:               int   = 0
    sift_retention:           float = 1.0
    combined_retention:       float = 1.0
    fg_confidence:            float = 0.5
    morphology_level:         str   = "NONE"
    edge_refinement_applied:  bool  = False
    quality_score:            float = 0.5
    reconstruction_score:     float = 0.5
    is_valid:                 bool  = True
    validation_errors:        List[str] = field(default_factory=list)
    flags:                    List[str] = field(default_factory=list)
    iou_with_previous:        Optional[float] = None
    direction:                str   = "forward"
    # Propagated-mask validation fields (Issue 4)
    prop_passed:              bool  = True
    prop_rejection_reason:    Optional[str]   = None
    prop_area_change_ratio:   Optional[float] = None
    prop_iou_with_prev:       Optional[float] = None
    prop_centroid_shift:      Optional[float] = None
    prop_vertical_coverage:   float = 0.0
    prop_horizontal_coverage: float = 0.0
    prop_top_gap:             float = 0.0
    prop_bottom_gap:          float = 0.0
    prop_area_vs_init:        Optional[float] = None


@dataclass
class YOLODetectionResult:
    frame_index:      int
    success:          bool
    bbox:             Optional[Tuple[int, int, int, int]] = None
    confidence:       float = 0.0
    image_size:       Tuple[int, int] = (0, 0)
    center_distance:  float = 1.0
    area_ratio:       float = 0.0
    rejection_reason: Optional[str] = None
    composite_score:  float = 0.0


@dataclass
class InitializationResult:
    success:              bool
    best_frame_index:     int   = 0
    bbox:                 Optional[Tuple[int, int, int, int]] = None
    confidence:           float = 0.0
    composite_score:      float = 0.0
    points:               Optional[np.ndarray] = None
    labels:               Optional[np.ndarray] = None
    image_size:           Tuple[int, int] = (0, 0)
    candidates_evaluated: int   = 0
    all_candidates:       List[YOLODetectionResult] = field(default_factory=list)
    sampled_indices:      List[int] = field(default_factory=list)
    message:              str   = ""


@dataclass
class ValidationResult:
    passed:               bool
    box_coverage:         float = 0.0
    inside_box_precision: float = 0.0
    outside_box_ratio:    float = 0.0
    vertical_coverage:    float = 0.0
    horizontal_coverage:  float = 0.0
    top_gap:              float = 0.0
    bottom_gap:           float = 0.0
    mask_image_ratio:     float = 0.0
    mask_rectangularity:  float = 0.0
    border_contact:       Dict[str, bool]  = field(default_factory=dict)
    band_occupancies:     Dict[str, float] = field(default_factory=dict)
    rejection_reason:     Optional[str]    = None
    warnings:             List[str]        = field(default_factory=list)
    semantic_score:       float = 0.0


@dataclass
class PropagatedValidationResult:   # Issue 4
    passed:               bool
    area_ratio:           float = 0.0
    previous_area_ratio:  Optional[float] = None
    area_change_ratio:    Optional[float] = None
    iou_with_previous:    Optional[float] = None
    centroid_shift:       Optional[float] = None
    vertical_coverage:    float = 0.0
    horizontal_coverage:  float = 0.0
    top_gap:              float = 0.0
    bottom_gap:           float = 0.0
    area_vs_init:         Optional[float] = None
    rejection_reason:     Optional[str]  = None
    warnings:             List[str]      = field(default_factory=list)


# =============================================================================
# PROPAGATED MASK VALIDATION  (Issues 4, 5, 6)
# =============================================================================

def validate_propagated_mask(
    mask:                np.ndarray,
    previous_mask:       Optional[np.ndarray],
    initialization_mask: np.ndarray,
    image_h:             int,
    image_w:             int,
) -> PropagatedValidationResult:
    """
    Validate a propagated SAM2 mask for the 3024×4032 360-degree dataset.
    """
    warnings_list: List[str] = []
    image_area = float(image_h * image_w)
    image_diag = float(np.sqrt(image_w ** 2 + image_h ** 2))

    M  = mask > 127
    fg = int(M.sum())

    if fg == 0:
        return PropagatedValidationResult(
            passed=False, rejection_reason="empty_mask"
        )

    area_ratio = fg / image_area
    if not (PROP_MIN_AREA_RATIO <= area_ratio <= PROP_MAX_AREA_RATIO):
        return PropagatedValidationResult(
            passed=False,
            area_ratio=round(area_ratio, 4),
            rejection_reason=(
                f"area_ratio {area_ratio:.4f} outside "
                f"[{PROP_MIN_AREA_RATIO},{PROP_MAX_AREA_RATIO}]"
            ),
        )

    ys, xs = np.where(M)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())

    vertical_coverage   = (y_max - y_min + 1) / image_h
    horizontal_coverage = (x_max - x_min + 1) / image_w
    top_gap             = y_min / image_h
    bottom_gap          = (image_h - 1 - y_max) / image_h

    if vertical_coverage < PROP_MIN_VERT_COVERAGE:
        return PropagatedValidationResult(
            passed=False,
            area_ratio=round(area_ratio, 4),
            vertical_coverage=round(vertical_coverage, 4),
            rejection_reason=(
                f"vertical_coverage {vertical_coverage:.4f} < {PROP_MIN_VERT_COVERAGE}"
            ),
        )
    if horizontal_coverage < PROP_MIN_HORIZ_COVERAGE:
        return PropagatedValidationResult(
            passed=False,
            area_ratio=round(area_ratio, 4),
            horizontal_coverage=round(horizontal_coverage, 4),
            rejection_reason=(
                f"horizontal_coverage {horizontal_coverage:.4f} < {PROP_MIN_HORIZ_COVERAGE}"
            ),
        )

    cx = float(xs.mean()) / image_w
    cy = float(ys.mean()) / image_h

    # Issue 6: compare against init mask
    init_M          = initialization_mask > 127
    init_fg         = int(init_M.sum())
    init_area_ratio = init_fg / image_area
    area_vs_init    = area_ratio / max(init_area_ratio, 1e-6)
    if not (PROP_MIN_AREA_VS_INIT <= area_vs_init <= PROP_MAX_AREA_VS_INIT):
        return PropagatedValidationResult(
            passed=False,
            area_ratio=round(area_ratio, 4),
            area_vs_init=round(area_vs_init, 4),
            rejection_reason=(
                f"area_vs_init {area_vs_init:.4f} outside "
                f"[{PROP_MIN_AREA_VS_INIT},{PROP_MAX_AREA_VS_INIT}]"
            ),
        )

    area_change_ratio: Optional[float] = None
    iou_with_previous: Optional[float] = None
    centroid_shift:    Optional[float] = None
    prev_area_ratio:   Optional[float] = None

    if previous_mask is not None:
        P            = previous_mask > 127
        p_fg         = int(P.sum())
        prev_area_ratio   = p_fg / image_area
        area_change_ratio = area_ratio / max(prev_area_ratio, 1e-6)

        if not (PROP_MIN_AREA_CHANGE <= area_change_ratio <= PROP_MAX_AREA_CHANGE):
            return PropagatedValidationResult(
                passed=False,
                area_ratio=round(area_ratio, 4),
                previous_area_ratio=round(prev_area_ratio, 4),
                area_change_ratio=round(area_change_ratio, 4),
                area_vs_init=round(area_vs_init, 4),
                rejection_reason=(
                    f"area_change_ratio {area_change_ratio:.4f} outside "
                    f"[{PROP_MIN_AREA_CHANGE},{PROP_MAX_AREA_CHANGE}]"
                ),
            )

        inter = int(np.logical_and(M, P).sum())
        union = int(np.logical_or(M, P).sum())
        iou_with_previous = inter / union if union > 0 else 1.0

        if iou_with_previous < PROP_IOU_REJECT:
            return PropagatedValidationResult(
                passed=False,
                area_ratio=round(area_ratio, 4),
                previous_area_ratio=round(prev_area_ratio, 4),
                iou_with_previous=round(iou_with_previous, 4),
                area_vs_init=round(area_vs_init, 4),
                rejection_reason=f"IoU {iou_with_previous:.4f} < {PROP_IOU_REJECT}",
            )
        if iou_with_previous < PROP_IOU_WARN:
            warnings_list.append(f"IoU {iou_with_previous:.4f} below warning {PROP_IOU_WARN}")

        p_ys, p_xs = np.where(P)
        if len(p_xs) > 0:
            p_cx = float(p_xs.mean()) / image_w
            p_cy = float(p_ys.mean()) / image_h
            centroid_shift = float(
                np.sqrt(((cx - p_cx) * image_w) ** 2 + ((cy - p_cy) * image_h) ** 2)
            ) / image_diag

            if centroid_shift > PROP_CENTROID_REJECT:
                return PropagatedValidationResult(
                    passed=False,
                    area_ratio=round(area_ratio, 4),
                    previous_area_ratio=round(prev_area_ratio, 4),
                    centroid_shift=round(centroid_shift, 4),
                    area_vs_init=round(area_vs_init, 4),
                    rejection_reason=(
                        f"centroid_shift {centroid_shift:.4f} > {PROP_CENTROID_REJECT}"
                    ),
                )
            if centroid_shift > PROP_CENTROID_WARN:
                warnings_list.append(
                    f"centroid_shift {centroid_shift:.4f} above warning {PROP_CENTROID_WARN}"
                )

    return PropagatedValidationResult(
        passed=True,
        area_ratio=round(area_ratio, 4),
        previous_area_ratio=(
            round(prev_area_ratio, 4) if prev_area_ratio is not None else None
        ),
        area_change_ratio=(
            round(area_change_ratio, 4) if area_change_ratio is not None else None
        ),
        iou_with_previous=(
            round(iou_with_previous, 4) if iou_with_previous is not None else None
        ),
        centroid_shift=(
            round(centroid_shift, 4) if centroid_shift is not None else None
        ),
        vertical_coverage=round(vertical_coverage, 4),
        horizontal_coverage=round(horizontal_coverage, 4),
        top_gap=round(top_gap, 4),
        bottom_gap=round(bottom_gap, 4),
        area_vs_init=round(area_vs_init, 4),
        rejection_reason=None,
        warnings=warnings_list,
    )


# =============================================================================
# SAM2 API WRAPPER  (Issues 1, 2, 3, 10, 11)
# =============================================================================

class SAM2APIWrapper:
    ADD_POINTS_METHODS = [
        "add_new_points_or_box",
        "add_new_points_or_boxes",
        "add_new_points",
        "add_points",
    ]
    PROPAGATE_METHODS = [
        "propagate_in_video",
        "propagate",
        "track",
    ]

    def __init__(self, predictor: Any, logger: logging.Logger):
        self.predictor      = predictor
        self.logger         = logger
        self._add_fn:       Optional[Callable] = None
        self._prop_fn:      Optional[Callable] = None
        self._add_fn_name:  str = ""
        self._add_params:   Dict[str, Any] = {}
        self._prop_params:  Dict[str, Any] = {}
        self._supports_box:     bool = False
        self._supports_reverse: bool = False
        self._reverse_key:      Optional[str] = None
        self._api_version:      str = "unknown"
        self._detect_api()

    def _detect_api(self) -> None:
        for mn in self.ADD_POINTS_METHODS:
            if hasattr(self.predictor, mn):
                self._add_fn      = getattr(self.predictor, mn)
                self._add_fn_name = mn
                self._add_params  = dict(inspect.signature(self._add_fn).parameters)
                self.logger.info(f"SAM2 add-prompts method: '{mn}'")
                break

        if self._add_fn is None:
            avail = [m for m in dir(self.predictor) if not m.startswith("_")]
            raise RuntimeError(
                f"No compatible add-prompts method found. "
                f"Expected one of {self.ADD_POINTS_METHODS}. "
                f"Available: {avail}"
            )

        for mn in self.PROPAGATE_METHODS:
            if hasattr(self.predictor, mn):
                self._prop_fn     = getattr(self.predictor, mn)
                self._prop_params = dict(inspect.signature(self._prop_fn).parameters)
                self.logger.info(f"SAM2 propagate method: '{mn}'")
                break

        if self._prop_fn is None:
            raise RuntimeError("No compatible propagate method found.")

        self._supports_box = any(
            k in self._add_params for k in ("box", "bbox", "boxes")
        )
        self.logger.info(f"SAM2 box parameter supported: {self._supports_box}")

        self._reverse_key = next(
            (k for k in ("reverse", "propagate_reverse") if k in self._prop_params),
            None,
        )
        self._supports_reverse = (
            self._reverse_key is not None or "direction" in self._prop_params
        )
        self.logger.info(
            f"SAM2 reverse propagation: "
            f"supported={self._supports_reverse}  key={self._reverse_key}"
        )

        if hasattr(self.predictor, "__version__"):
            self._api_version = str(self.predictor.__version__)
        elif "sam2.1" in str(type(self.predictor).__module__):
            self._api_version = "2.1"
        else:
            self._api_version = "2.0"
        self.logger.info(f"SAM2 API version: {self._api_version}")

    # ------------------------------------------------------------------
    # Issue 1: strict coordinate bounds; normalize_coords=True
    # ------------------------------------------------------------------
    def add_prompts(
        self,
        inference_state:  Any,
        frame_idx:        int,
        obj_id:           int,
        points:           np.ndarray,
        labels:           np.ndarray,
        box:              Optional[np.ndarray],
        clear_old_points: bool = True,
        image_hw:         Optional[Tuple[int, int]] = None,
    ) -> Any:
        # Issue 1: image_hw is required
        if image_hw is None:
            raise ValueError(
                "image_hw is required for project-specific SAM2 prompt "
                "validation. Pass the source image (H, W)."
            )
        image_h, image_w = image_hw

        assert points.ndim == 2 and points.shape[1] == 2, \
            f"points must be (N,2), got {points.shape}"
        assert labels.ndim == 1, \
            f"labels must be (N,), got {labels.shape}"
        assert len(points) == len(labels), \
            f"points/labels mismatch: {len(points)} vs {len(labels)}"
        assert box is None or box.shape == (4,), \
            f"box must be shape (4,), got {box.shape}"
        assert np.all(np.isfinite(points)), "points contain non-finite values"
        assert box is None or np.all(np.isfinite(box)), "box contains non-finite values"

        # Issue 1: strict coordinate bounds
        if np.any(points[:, 0] < 0) or np.any(points[:, 0] >= image_w):
            raise ValueError(
                f"Prompt x coordinates outside image width {image_w}: "
                f"{points[:, 0].tolist()}"
            )
        if np.any(points[:, 1] < 0) or np.any(points[:, 1] >= image_h):
            raise ValueError(
                f"Prompt y coordinates outside image height {image_h}: "
                f"{points[:, 1].tolist()}"
            )
        if box is not None:
            bx1, by1, bx2, by2 = [float(v) for v in box]
            if not (0 <= bx1 < bx2 <= image_w):
                raise ValueError(
                    f"Invalid SAM2 box x coordinates: {box.tolist()} "
                    f"for image width {image_w}"
                )
            if not (0 <= by1 < by2 <= image_h):
                raise ValueError(
                    f"Invalid SAM2 box y coordinates: {box.tolist()} "
                    f"for image height {image_h}"
                )

        params = self._add_params
        kwargs: Dict[str, Any] = {}

        if "inference_state" in params:
            kwargs["inference_state"] = inference_state
        if "frame_idx" in params:
            kwargs["frame_idx"] = frame_idx
        if "obj_id" in params:
            kwargs["obj_id"] = obj_id
        if "points" in params:
            kwargs["points"] = points
        elif "point_coords" in params:
            kwargs["point_coords"] = points
        if "labels" in params:
            kwargs["labels"] = labels
        elif "point_labels" in params:
            kwargs["point_labels"] = labels

        box_key_used: Optional[str] = None
        if box is not None:
            for bk in ("box", "bbox", "boxes"):
                if bk in params:
                    kwargs[bk] = box
                    box_key_used = bk
                    break
            if box_key_used is None:
                raise RuntimeError(
                    f"SAM2 method '{self._add_fn_name}' does not accept "
                    f"box/bbox/boxes. Cannot continue automatic mode without a box prompt."
                )

        if "clear_old_points" in params:
            kwargs["clear_old_points"] = clear_old_points

        # Issue 1: normalize_coords=True
        if "normalize_coords" in params:
            kwargs["normalize_coords"] = True

        fg = int(np.sum(labels == 1))
        bg = int(np.sum(labels == 0))
        self.logger.info(
            f"  SAM2 prompt: method='{self._add_fn_name}'  "
            f"image={image_w}×{image_h}  "
            f"normalize_coords=True  box_key='{box_key_used}'"
        )
        if box is not None:
            self.logger.info(
                f"  Box: [{box[0]:.0f},{box[1]:.0f},{box[2]:.0f},{box[3]:.0f}]"
            )
        self.logger.info(
            f"  Points: shape={points.shape}  "
            f"x∈[{points[:,0].min():.0f},{points[:,0].max():.0f}]  "
            f"y∈[{points[:,1].min():.0f},{points[:,1].max():.0f}]  "
            f"FG={fg}  BG={bg}"
        )
        for i, (pt, lbl) in enumerate(zip(points, labels)):
            tag = "FG" if lbl == 1 else "BG"
            self.logger.info(f"    pt[{i:02d}]: ({pt[0]:.0f},{pt[1]:.0f}) [{tag}]")

        result = self._add_fn(**kwargs)
        self.logger.info(f"  SAM2 returned: {type(result).__name__}")
        return result

    # ------------------------------------------------------------------
    # Issue 10: forward_transitions / backward_transitions; explicit logging
    # ------------------------------------------------------------------
    def propagate(
        self,
        inference_state:  Any,
        start_frame:      int  = 0,
        max_frames:       Optional[int] = None,
        reverse:          bool = False,
    ) -> Iterator[Tuple[Optional[int], Any, Any]]:
        params = self._prop_params
        kwargs: Dict[str, Any] = {}

        if "inference_state" in params:
            kwargs["inference_state"] = inference_state
        if "start_frame_idx" in params:
            kwargs["start_frame_idx"] = start_frame
        elif "start_frame" in params:
            kwargs["start_frame"] = start_frame
        if max_frames is not None:
            if "max_frame_num_to_track" in params:
                kwargs["max_frame_num_to_track"] = max_frames
                self.logger.info(
                    f"  SAM2 propagate: start={start_frame}  "
                    f"max_frame_num_to_track={max_frames}  reverse={reverse}"
                )
            elif "num_frames" in params:
                kwargs["num_frames"] = max_frames

        if reverse:
            reverse_key = next(
                (k for k in ("reverse", "propagate_reverse") if k in params),
                None,
            )
            if reverse_key is not None:
                kwargs[reverse_key] = True
            elif "direction" in params:
                kwargs["direction"] = "backward"

        try:
            for item in self._prop_fn(**kwargs):
                yield self._unpack(item)
        except TypeError as exc:
            raise RuntimeError(
                f"SAM2 propagation method '{self._prop_fn.__name__}' "
                f"rejected supplied arguments.\n"
                f"  Signature: {inspect.signature(self._prop_fn)}\n"
                f"  Supplied kwargs: {list(kwargs.keys())}\n"
                f"  Reverse: {reverse}\n"
                f"  Original TypeError: {exc}"
            ) from exc

    @staticmethod
    def _unpack(item: Any) -> Tuple[Optional[int], Any, Any]:
        if isinstance(item, (list, tuple)):
            if len(item) == 3:
                return item[0], item[1], item[2]
            if len(item) == 2:
                return None, item[0], item[1]
        return None, None, item


# =============================================================================
# SAM2 VIDEO PREDICTOR
# =============================================================================

class SAM2VideoPredictor:
    def __init__(self, cfg: Config, logger: logging.Logger):
        self.cfg             = cfg
        self.logger          = logger
        self.predictor       = None
        self.api_wrapper:    Optional[SAM2APIWrapper] = None
        self.inference_state = None
        self.obj_id          = 1
        self.frame_dir:      Optional[Path] = None
        self._load()

    def _load(self) -> None:
        sam2_path = str(self.cfg.sam2_repo_path)
        if sam2_path not in sys.path:
            sys.path.insert(0, sam2_path)

        build_func = None
        for mod_name in ("sam2.build_sam", "segment_anything_2.build_sam"):
            try:
                from importlib import import_module
                mod        = import_module(mod_name)
                build_func = mod.build_sam2_video_predictor
                break
            except Exception:
                pass

        if build_func is None:
            raise RuntimeError(
                f"Cannot import SAM2 from {self.cfg.sam2_repo_path}.\n"
                f"Activate sam2_env and verify the repo is at {DEFAULT_SAM2_REPO}."
            )

        candidates: List[Tuple[Optional[Path], Optional[str]]] = []
        if self.cfg.sam2_checkpoint and self.cfg.sam2_config_name:
            candidates.append((self.cfg.sam2_checkpoint, self.cfg.sam2_config_name))
        ckpt_dir = self.cfg.sam2_repo_path / "checkpoints"
        candidates += [
            (ckpt_dir / "sam2.1_hiera_large.pt",    "configs/sam2.1/sam2.1_hiera_l.yaml"),
            (ckpt_dir / "sam2_hiera_large.pt",       "sam2_hiera_l.yaml"),
            (ckpt_dir / "sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
            (ckpt_dir / "sam2_hiera_base_plus.pt",   "sam2_hiera_b+.yaml"),
            (ckpt_dir / "sam2.1_hiera_small.pt",     "configs/sam2.1/sam2.1_hiera_s.yaml"),
            (ckpt_dir / "sam2_hiera_small.pt",       "sam2_hiera_s.yaml"),
        ]

        last_err: Optional[Exception] = None
        for ckpt, conf in candidates:
            if ckpt is None or conf is None:
                continue
            ckpt = Path(ckpt)
            if not ckpt.exists():
                continue
            try:
                self.logger.info(f"Loading SAM2: {ckpt.name}")
                self.predictor   = build_func(str(conf), str(ckpt), device=self.cfg.device)
                self.api_wrapper = SAM2APIWrapper(self.predictor, self.logger)
                self.logger.info("SAM2 loaded successfully")
                return
            except Exception as exc:
                last_err = exc
                self.logger.warning(f"  Failed {ckpt.name}: {exc}")

        raise RuntimeError(f"No SAM2 checkpoint loaded. Last error: {last_err}")

    def init_video(self, frame_dir: Path) -> None:
        self.frame_dir = frame_dir
        sig    = inspect.signature(self.predictor.init_state)
        params = sig.parameters
        kwargs: Dict[str, Any] = {"video_path": str(frame_dir)}
        if "offload_video_to_cpu" in params:
            kwargs["offload_video_to_cpu"] = self.cfg.offload_to_cpu
        self.inference_state = self.predictor.init_state(**kwargs)
        self.logger.info(f"SAM2 video state initialized: {frame_dir}")

    def reset_state(self) -> None:
        if self.predictor is None or self.inference_state is None:
            return
        if hasattr(self.predictor, "reset_state"):
            try:
                self.predictor.reset_state(self.inference_state)
                self.logger.debug("SAM2 state reset via reset_state()")
                return
            except Exception as exc:
                self.logger.warning(f"reset_state() raised: {exc}. Re-initializing.")
        if self.frame_dir is None:
            raise RuntimeError(
                "SAM2 reset_state() unavailable and frame_dir is not set. "
                "Cannot guarantee clean state."
            )
        self.logger.info("Re-initializing SAM2 video state from stored frame_dir.")
        self.init_video(self.frame_dir)

    def add_prompts(
        self,
        frame_idx:        int,
        points:           np.ndarray,
        labels:           np.ndarray,
        box:              Optional[np.ndarray],
        clear_old_points: bool = True,
        image_hw:         Optional[Tuple[int, int]] = None,
    ) -> Any:
        return self.api_wrapper.add_prompts(
            self.inference_state, frame_idx, self.obj_id,
            points, labels, box,
            clear_old_points=clear_old_points,
            image_hw=image_hw,
        )

    def propagate(
        self,
        start:      int  = 0,
        max_frames: Optional[int] = None,
        reverse:    bool = False,
    ) -> Iterator[Tuple[Optional[int], Any, Any]]:
        return self.api_wrapper.propagate(
            self.inference_state, start, max_frames, reverse=reverse
        )

    def reset(self) -> None:
        self.reset_state()


# =============================================================================
# YOLO DETECTOR
# =============================================================================

class YOLOPersonDetector:
    def __init__(
        self,
        checkpoint_path:      Path,
        device:               str   = "cuda",
        confidence_threshold: float = DEFAULT_YOLO_CONFIDENCE_THRESHOLD,
        min_confidence:       float = DEFAULT_YOLO_MIN_CONFIDENCE,
        min_area_ratio:       float = DEFAULT_BBOX_MIN_AREA_RATIO,
        max_area_ratio:       float = DEFAULT_BBOX_MAX_AREA_RATIO,
        max_center_distance:  float = DEFAULT_MAX_CENTER_DISTANCE,
        logger: Optional[logging.Logger] = None,
    ):
        self.checkpoint_path      = checkpoint_path
        self.device               = device
        self.confidence_threshold = confidence_threshold
        self.min_confidence       = min_confidence
        self.min_area_ratio       = min_area_ratio
        self.max_area_ratio       = max_area_ratio
        self.max_center_distance  = max_center_distance
        self.logger               = logger
        self.model                = None
        self._load()

    def _load(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError:
            raise RuntimeError(
                "ultralytics not installed in sam2_env. "
                "Run: pip install ultralytics"
            )
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"YOLO checkpoint not found: {self.checkpoint_path}\n"
                f"Expected: {DEFAULT_YOLO_CHECKPOINT}"
            )
        if self.logger:
            self.logger.info(f"Loading YOLO: {self.checkpoint_path}")
        self.model = YOLO(str(self.checkpoint_path))
        if self.device == "cuda" and torch.cuda.is_available():
            self.model.to("cuda")
        if self.logger:
            self.logger.info("YOLOv8m loaded")

    def detect_person(self, image: np.ndarray, frame_index: int = 0) -> YOLODetectionResult:
        h, w       = image.shape[:2]
        image_size = (w, h)
        image_area = float(w * h)
        cx_img     = w / 2.0
        cy_img     = h / 2.0
        max_dist   = float(np.sqrt(cx_img ** 2 + cy_img ** 2))

        try:
            results = self.model(image, verbose=False, classes=[YOLO_PERSON_CLASS_ID])
        except Exception as exc:
            return YOLODetectionResult(
                frame_index=frame_index, success=False,
                image_size=image_size,
                rejection_reason=f"inference_error: {exc}",
            )

        if (
            not results
            or results[0].boxes is None
            or len(results[0].boxes) == 0
        ):
            return YOLODetectionResult(
                frame_index=frame_index, success=False,
                image_size=image_size,
                rejection_reason="no_person_detected",
            )

        boxes     = results[0].boxes
        best: Optional[Dict[str, Any]] = None
        best_conf = 0.0

        for i in range(len(boxes)):
            if int(boxes.cls[i].item()) != YOLO_PERSON_CLASS_ID:
                continue
            conf = float(boxes.conf[i].item())
            if conf < self.min_confidence:
                continue
            raw = boxes.xyxy[i].cpu().numpy()
            x1  = max(0, min(int(raw[0]), w - 1))
            y1  = max(0, min(int(raw[1]), h - 1))
            x2  = max(x1 + 1, min(int(raw[2]), w))
            y2  = max(y1 + 1, min(int(raw[3]), h))
            ar  = (x2 - x1) * (y2 - y1) / image_area
            bcx = (x1 + x2) / 2.0
            bcy = (y1 + y2) / 2.0
            dist = (
                float(np.sqrt((bcx - cx_img) ** 2 + (bcy - cy_img) ** 2))
                / max(max_dist, 1.0)
            )
            if conf > best_conf:
                best_conf = conf
                best = dict(
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    area_ratio=ar,
                    center_distance=dist,
                )

        if best is None:
            return YOLODetectionResult(
                frame_index=frame_index, success=False,
                image_size=image_size,
                rejection_reason="no_valid_person",
            )

        rej = self._validate(best["confidence"], best["area_ratio"], best["center_distance"])
        if rej:
            return YOLODetectionResult(
                frame_index=frame_index, success=False,
                bbox=best["bbox"],
                confidence=best["confidence"],
                image_size=image_size,
                center_distance=best["center_distance"],
                area_ratio=best["area_ratio"],
                rejection_reason=rej,
            )

        return YOLODetectionResult(
            frame_index=frame_index, success=True,
            bbox=best["bbox"],
            confidence=best["confidence"],
            image_size=image_size,
            center_distance=best["center_distance"],
            area_ratio=best["area_ratio"],
        )

    def _validate(
        self, confidence: float, area_ratio: float, center_distance: float,
    ) -> Optional[str]:
        if confidence < self.confidence_threshold:
            return f"low_confidence ({confidence:.3f})"
        if area_ratio < self.min_area_ratio:
            return f"area_too_small ({area_ratio:.3f})"
        if area_ratio > self.max_area_ratio:
            return f"area_too_large ({area_ratio:.3f})"
        if center_distance > self.max_center_distance:
            return f"too_far_from_center ({center_distance:.3f})"
        return None

    def find_best_initialization_frame(
        self,
        images:       List[Path],
        image_loader: "ImageLoader",
        n_search:     int = DEFAULT_INIT_SEARCH_FRAMES,
    ) -> InitializationResult:
        total   = len(images)
        raw_idx = np.linspace(0, total - 1, num=min(n_search, total), dtype=int)
        sampled = list(dict.fromkeys(raw_idx.tolist()))

        if self.logger:
            self.logger.info(
                f"Sampling {len(sampled)} frames across {total}: {sampled}"
            )

        candidates: List[YOLODetectionResult] = []
        for idx in sampled:
            bgr = image_loader.load_bgr(images[idx])
            if bgr is None:
                if self.logger:
                    self.logger.warning(f"  Frame {idx}: load failed")
                continue
            r = self.detect_person(bgr, frame_index=idx)
            if r.success:
                candidates.append(r)
                if self.logger:
                    self.logger.info(
                        f"  Frame {idx}: ✓ conf={r.confidence:.3f} area={r.area_ratio:.3f}"
                    )
            else:
                if self.logger:
                    self.logger.debug(f"  Frame {idx}: ✗ {r.rejection_reason}")

        if not candidates:
            return InitializationResult(
                success=False,
                candidates_evaluated=len(sampled),
                sampled_indices=sampled,
                message="No valid YOLO detections",
            )

        conf_arr  = np.array([r.confidence      for r in candidates])
        dist_arr  = np.array([r.center_distance for r in candidates])
        area_arr  = np.array([r.area_ratio      for r in candidates])
        med_area  = float(np.median(area_arr))
        area_score = np.clip(
            1.0 - np.abs(area_arr - med_area) / max(med_area, 1e-6), 0.0, 1.0
        )

        def _minmax(arr: np.ndarray, high_good: bool) -> np.ndarray:
            lo, hi = arr.min(), arr.max()
            if hi - lo < 1e-9:
                return np.full_like(arr, 0.5)
            n = (arr - lo) / (hi - lo)
            return n if high_good else 1.0 - n

        C      = _minmax(conf_arr, high_good=True)
        D      = _minmax(dist_arr, high_good=False)
        A      = area_score
        scores = (
            SCORE_WEIGHT_CONFIDENCE  * C
            + SCORE_WEIGHT_CENTER_DIST * D
            + SCORE_WEIGHT_AREA        * A
        )
        for r, s in zip(candidates, scores):
            r.composite_score = float(s)

        ranked = sorted(candidates, key=lambda r: r.composite_score, reverse=True)

        if self.logger:
            self.logger.info("\n  Ranked YOLO candidates:")
            for rank, r in enumerate(ranked, 1):
                self.logger.info(
                    f"  [{rank}] frame={r.frame_index:>3}  conf={r.confidence:.3f}  "
                    f"dist={r.center_distance:.3f}  area={r.area_ratio:.3f}  "
                    f"score={r.composite_score:.3f}"
                )
            self.logger.info(f"  Median area: {med_area:.3f}")

        best       = ranked[0]
        w, h       = best.image_size
        pts, lbls  = generate_prompts_from_bbox(
            best.bbox, w, h, layout=LAYOUT_A, logger=self.logger
        )

        return InitializationResult(
            success=True,
            best_frame_index=best.frame_index,
            bbox=best.bbox,
            confidence=best.confidence,
            composite_score=best.composite_score,
            points=pts,
            labels=lbls,
            image_size=best.image_size,
            candidates_evaluated=len(sampled),
            all_candidates=ranked,
            sampled_indices=sampled,
            message=f"Frame {best.frame_index} score={best.composite_score:.4f}",
        )


# =============================================================================
# PROMPT GENERATION
# =============================================================================

def generate_prompts_from_bbox(
    bbox:         Tuple[int, int, int, int],
    image_width:  int,
    image_height: int,
    layout:       List[Tuple[float, float]] = LAYOUT_A,
    logger:       Optional[logging.Logger]  = None,
) -> Tuple[np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = bbox
    bw = float(x2 - x1)
    bh = float(y2 - y1)
    mx = max(5, round(0.04 * bw))
    my = max(5, round(0.04 * bh))

    fg_points: List[List[float]] = []
    for alpha, beta in layout:
        px = x1 + alpha * bw
        py = y1 + beta  * bh
        px = max(x1 + mx, min(x2 - mx, px))
        py = max(y1 + my, min(y2 - my, py))
        px = max(0.0, min(float(image_width  - 1), px))
        py = max(0.0, min(float(image_height - 1), py))
        fg_points.append([px, py])

    m_bg = max(20, round(0.02 * min(image_width, image_height)))
    pad  = max(m_bg, 20)

    corner_candidates: List[Tuple[str, float, float]] = [
        ("top-left",     float(m_bg),                   float(m_bg)),
        ("top-right",    float(image_width - 1 - m_bg), float(m_bg)),
        ("bottom-left",  float(m_bg),                   float(image_height - 1 - m_bg)),
        ("bottom-right", float(image_width - 1 - m_bg), float(image_height - 1 - m_bg)),
    ]
    border_extras: List[Tuple[str, float, float]] = [
        ("top-mid",    float(image_width // 2),          float(m_bg)),
        ("bottom-mid", float(image_width // 2),          float(image_height - 1 - m_bg)),
        ("left-mid",   float(m_bg),                      float(image_height // 2)),
        ("right-mid",  float(image_width - 1 - m_bg),   float(image_height // 2)),
    ]

    bg_points: List[List[float]] = []
    for name, bx, by in corner_candidates + border_extras:
        inside = (
            (x1 - pad) <= bx <= (x2 + pad)
            and (y1 - pad) <= by <= (y2 + pad)
        )
        already = any(
            abs(bx - p[0]) < 5 and abs(by - p[1]) < 5 for p in bg_points
        )
        if not inside and not already:
            bg_points.append([bx, by])
            if logger:
                logger.info(f"  BG '{name}': ({bx:.0f},{by:.0f}) ACCEPTED")
        else:
            if logger:
                reason = "inside padded box" if inside else "duplicate"
                logger.debug(f"  BG '{name}': ({bx:.0f},{by:.0f}) REJECTED ({reason})")
        if len(bg_points) >= 4:
            break

    if len(bg_points) < 2:
        raise RuntimeError(
            f"Unable to generate at least two safe background prompts "
            f"outside the padded YOLO box "
            f"(bbox={bbox}, pad={pad}, image={image_width}×{image_height})."
        )

    if logger:
        logger.info(f"  Final BG count: {len(bg_points)}")

    all_pts = fg_points + bg_points
    points  = np.array(all_pts,  dtype=np.float32)
    labels  = np.array(
        [1] * len(fg_points) + [0] * len(bg_points), dtype=np.int32
    )
    return points, labels


# =============================================================================
# INITIAL MASK EXTRACTION  (Issues 2, 3, 11)
# =============================================================================

def extract_initial_mask(
    prompt_output:    Any,
    expected_h:       int,
    expected_w:       int,
    expected_obj_id:  int,
    logger:           logging.Logger,
) -> Optional[np.ndarray]:
    """
    Issue 3: exact obj_id matching via normalize_object_ids().
    Issue 2: strict 4-D slot validation.
    Issue 11: only recognized shapes; pre-resize sanity check.
    """
    if prompt_output is None:
        logger.warning("SAM2 prompt call returned None")
        return None

    frame_idx_out: Optional[int] = None
    obj_ids_raw:   Any           = None
    logits_raw:    Any           = None

    if isinstance(prompt_output, (list, tuple)) and len(prompt_output) == 3:
        frame_idx_out, obj_ids_raw, logits_raw = prompt_output
    elif isinstance(prompt_output, (list, tuple)) and len(prompt_output) == 2:
        obj_ids_raw, logits_raw = prompt_output
    elif isinstance(prompt_output, (list, tuple)) and len(prompt_output) == 1:
        logits_raw = prompt_output[0]
    else:
        logits_raw = prompt_output

    obj_ids_list = normalize_object_ids(obj_ids_raw)
    logger.info(
        f"  SAM2 output: frame_idx={frame_idx_out}  "
        f"obj_ids={obj_ids_list}  "
        f"logits type={type(logits_raw).__name__}"
    )

    # Issue 3: exact match
    obj_slot: Optional[int] = None
    if obj_ids_list:
        if expected_obj_id in obj_ids_list:
            obj_slot = obj_ids_list.index(expected_obj_id)
        else:
            logger.error(
                f"  Expected obj_id={expected_obj_id}, "
                f"but SAM2 returned {obj_ids_list}"
            )
            return None
    else:
        obj_slot = 0

    if logits_raw is None:
        logger.warning("  No logits in SAM2 output")
        return None

    if isinstance(logits_raw, torch.Tensor):
        logits_np = logits_raw.detach().float().cpu().numpy()
    elif isinstance(logits_raw, np.ndarray):
        logits_np = logits_raw.astype(np.float32)
    else:
        try:
            logits_np = np.array(logits_raw, dtype=np.float32)
        except Exception as exc:
            logger.warning(f"  Cannot convert logits: {exc}")
            return None

    logger.info(f"  Logits shape: {logits_np.shape}")

    # Issue 11: only recognized forms
    logit_2d: Optional[np.ndarray] = None

    if logits_np.ndim == 2:
        logit_2d = logits_np

    elif logits_np.ndim == 3:
        if logits_np.shape[0] == 1:
            logit_2d = logits_np[0]
        elif logits_np.shape[2] == 1:
            logit_2d = logits_np[:, :, 0]
        elif obj_ids_list:
            if obj_slot is None:
                logger.error("  obj_slot is None for N×H×W logits.")
                return None
            if obj_slot < 0 or obj_slot >= logits_np.shape[0]:
                logger.error(
                    f"  obj_slot {obj_slot} outside N={logits_np.shape[0]}"
                )
                return None
            logit_2d = logits_np[obj_slot]
        else:
            if logits_np.shape[0] == 1:
                logit_2d = logits_np[0]
            else:
                logger.error(
                    f"  Ambiguous N×H×W logits {logits_np.shape} with no obj_id list."
                )
                return None

    elif logits_np.ndim == 4:
        # Issue 2: strict N×1×H×W validation
        if logits_np.shape[1] != 1:
            logger.error(
                f"  Unsupported 4-D SAM2 logits shape: {logits_np.shape}. "
                f"Expected N×1×H×W."
            )
            return None
        if obj_slot is None:
            logger.error("  No valid SAM2 object slot resolved.")
            return None
        if obj_slot < 0 or obj_slot >= logits_np.shape[0]:
            logger.error(
                f"  Object slot {obj_slot} outside dimension {logits_np.shape[0]}"
            )
            return None
        logit_2d = logits_np[obj_slot, 0]

    else:
        logger.error(
            f"  Unrecognized logits ndim={logits_np.ndim} shape={logits_np.shape}"
        )
        return None

    # Issue 11: pre-resize checks
    if logit_2d.ndim != 2:
        logger.error(f"  logit_2d is not 2-D after selection: {logit_2d.shape}")
        return None
    if logit_2d.shape[0] <= 1 or logit_2d.shape[1] <= 1:
        logger.error(f"  logit_2d spatial dims are degenerate: {logit_2d.shape}")
        return None
    if not np.all(np.isfinite(logit_2d)):
        logger.error("  logit_2d contains non-finite values.")
        return None

    logger.info(
        f"  logit_2d: {logit_2d.shape}  "
        f"range=[{logit_2d.min():.3f},{logit_2d.max():.3f}]"
    )

    binary = (logit_2d > 0.0).astype(np.uint8) * 255

    if binary.shape != (expected_h, expected_w):
        logger.warning(
            f"  Resizing mask {binary.shape} → ({expected_h},{expected_w}) [nearest]"
        )
        binary = cv2.resize(
            binary, (expected_w, expected_h), interpolation=cv2.INTER_NEAREST
        )

    fg = int(np.sum(binary > 127))
    logger.info(f"  Initial mask: fg_pixels={fg}")
    return binary


# =============================================================================
# INITIAL MASK VALIDATION
# =============================================================================

def validate_initial_mask(
    mask:   np.ndarray,
    bbox:   Tuple[int, int, int, int],
    cfg:    Config,
    logger: logging.Logger,
) -> ValidationResult:
    warnings_list: List[str] = []

    if mask is None or mask.ndim != 2:
        return ValidationResult(passed=False, rejection_reason="invalid_mask_dimensions")
    if not np.all(np.isfinite(mask)):
        return ValidationResult(passed=False, rejection_reason="non_finite_values")

    h, w    = mask.shape
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return ValidationResult(passed=False, rejection_reason="bbox_zero_area")

    bx1      = max(0, min(x1, w - 1))
    by1      = max(0, min(y1, h - 1))
    bx2      = max(bx1 + 1, min(x2, w))
    by2      = max(by1 + 1, min(y2, h))
    box_w    = bx2 - bx1
    box_h    = by2 - by1
    box_area = float(box_w * box_h)
    image_area = float(h * w)

    M         = mask > 127
    mask_area = int(M.sum())

    if mask_area == 0:
        return ValidationResult(passed=False, rejection_reason="mask_is_empty")

    mask_image_ratio = mask_area / image_area
    if mask_image_ratio < cfg.min_mask_image_ratio:
        return ValidationResult(
            passed=False,
            mask_image_ratio=round(mask_image_ratio, 4),
            rejection_reason=f"mask_image_ratio_too_low ({mask_image_ratio:.4f})",
        )
    if mask_image_ratio > cfg.max_mask_image_ratio:
        return ValidationResult(
            passed=False,
            mask_image_ratio=round(mask_image_ratio, 4),
            rejection_reason=f"mask_image_ratio_too_high ({mask_image_ratio:.4f})",
        )

    B         = np.zeros((h, w), dtype=bool)
    B[by1:by2, bx1:bx2] = True
    M_inside  = M & B
    M_outside = M & (~B)

    intersection         = int(M_inside.sum())
    outside_cnt          = int(M_outside.sum())
    box_coverage         = intersection / box_area
    inside_box_precision = intersection / mask_area
    outside_box_ratio    = outside_cnt  / mask_area

    if inside_box_precision < cfg.min_inside_box_precision:
        return ValidationResult(
            passed=False,
            box_coverage=round(box_coverage, 4),
            inside_box_precision=round(inside_box_precision, 4),
            outside_box_ratio=round(outside_box_ratio, 4),
            mask_image_ratio=round(mask_image_ratio, 4),
            rejection_reason=f"inside_box_precision_too_low ({inside_box_precision:.4f})",
        )
    if outside_box_ratio > cfg.max_outside_box_ratio:
        return ValidationResult(
            passed=False,
            box_coverage=round(box_coverage, 4),
            inside_box_precision=round(inside_box_precision, 4),
            outside_box_ratio=round(outside_box_ratio, 4),
            mask_image_ratio=round(mask_image_ratio, 4),
            rejection_reason=f"outside_box_ratio_too_high ({outside_box_ratio:.4f})",
        )

    inside_ys, inside_xs = np.where(M_inside)
    if len(inside_ys) == 0:
        return ValidationResult(passed=False, rejection_reason="no_foreground_inside_box")

    y_min_m = int(inside_ys.min())
    y_max_m = int(inside_ys.max())
    x_min_m = int(inside_xs.min())
    x_max_m = int(inside_xs.max())

    vertical_coverage   = (y_max_m - y_min_m + 1) / float(box_h)
    horizontal_coverage = (x_max_m - x_min_m + 1) / float(box_w)
    top_gap             = max(0.0, float(y_min_m - by1)) / float(box_h)
    bottom_gap          = max(0.0, float((by2 - 1) - y_max_m)) / float(box_h)

    inside_rect_area    = float((y_max_m - y_min_m + 1) * (x_max_m - x_min_m + 1))
    mask_rectangularity = (
        float(intersection) / inside_rect_area if inside_rect_area > 0 else 0.0
    )

    border_contact = {
        "top":    bool(y_min_m == 0),
        "bottom": bool(y_max_m >= h - 1),
        "left":   bool(x_min_m == 0),
        "right":  bool(x_max_m >= w - 1),
    }

    central_x1 = bx1 + round(0.20 * box_w)
    central_x2 = bx1 + round(0.80 * box_w)

    def _central_band(beta_lo: float, beta_hi: float) -> float:
        rl = max(0, min(h, int(by1 + beta_lo * box_h)))
        rh = max(0, min(h, int(by1 + beta_hi * box_h)))
        cl = max(0, central_x1)
        ch = min(w, central_x2)
        if rh <= rl or ch <= cl:
            return 0.0
        return float(M[rl:rh, cl:ch].sum()) / float((rh - rl) * (ch - cl))

    def _full_band(beta_lo: float, beta_hi: float) -> float:
        rl = max(0, min(h, int(by1 + beta_lo * box_h)))
        rh = max(0, min(h, int(by1 + beta_hi * box_h)))
        cl, ch = max(0, bx1), min(w, bx2)
        if rh <= rl or ch <= cl:
            return 0.0
        return float(M[rl:rh, cl:ch].sum()) / float((rh - rl) * (ch - cl))

    head_c  = _central_band(0.05, 0.25)
    torso_c = _central_band(0.25, 0.50)
    lower_c = _central_band(0.65, 0.90)

    band_occupancies = {
        "central_head":  round(head_c,  4),
        "central_torso": round(torso_c, 4),
        "central_lower": round(lower_c, 4),
        "full_head":     round(_full_band(0.05, 0.25), 4),
        "full_torso":    round(_full_band(0.25, 0.50), 4),
        "full_lower":    round(_full_band(0.65, 0.90), 4),
    }

    clothing_only = (
        torso_c >= cfg.min_torso_band_occupancy
        and head_c  <= cfg.max_head_band_occupancy
        and lower_c <= cfg.max_lower_band_occupancy
    )

    f_vert  = vertical_coverage   < cfg.min_vertical_coverage
    f_horiz = horizontal_coverage < cfg.min_horizontal_coverage
    f_top   = top_gap             > cfg.max_top_gap
    f_bot   = bottom_gap          > cfg.max_bottom_gap
    f_box_l = box_coverage        < cfg.min_box_coverage

    for flag, msg in [
        (f_vert,  f"low vert coverage ({vertical_coverage:.4f})"),
        (f_horiz, f"low horiz coverage ({horizontal_coverage:.4f})"),
        (f_top,   f"large top gap ({top_gap:.4f})"),
        (f_bot,   f"large bottom gap ({bottom_gap:.4f})"),
        (f_box_l, f"low box coverage ({box_coverage:.4f})"),
    ]:
        if flag:
            warnings_list.append(msg)

    any_border   = any(border_contact.values())
    near_outside = outside_box_ratio > cfg.max_outside_box_ratio * 0.8
    overfill = (
        box_coverage > cfg.max_box_coverage
        and (any_border or near_outside or mask_rectangularity > 0.92)
    )
    if overfill:
        warnings_list.append(
            f"overfill: box_cov={box_coverage:.3f} "
            f"border={any_border} rect={mask_rectangularity:.3f}"
        )

    rejection_reason: Optional[str] = None
    if clothing_only:
        rejection_reason = (
            f"clothing_only: torso={torso_c:.3f} "
            f"head={head_c:.3f} lower={lower_c:.3f} (central)"
        )
    elif overfill:
        rejection_reason = (
            f"overfill: box_cov={box_coverage:.3f} "
            f"rect={mask_rectangularity:.3f}"
        )
    else:
        soft = sum([f_vert, f_horiz, f_top, f_bot, f_box_l])
        if soft >= 2:
            failing = [
                n for n, f in zip(
                    ["vert", "horiz", "top", "bot", "box_low"],
                    [f_vert, f_horiz, f_top, f_bot, f_box_l],
                ) if f
            ]
            rejection_reason = f"partial_person ({', '.join(failing)})"

    semantic_score = (
        0.30 * vertical_coverage
        + 0.20 * horizontal_coverage
        + 0.20 * (1.0 - top_gap)
        + 0.20 * (1.0 - bottom_gap)
        + 0.10 * box_coverage
    )

    logger.info("\nINITIAL MASK VALIDATION")
    logger.info(f"  clipped box: ({bx1},{by1},{bx2},{by2})  {box_w}×{box_h}")
    logger.info(f"  box_coverage         : {box_coverage:.4f}")
    logger.info(f"  inside_box_precision : {inside_box_precision:.4f}")
    logger.info(f"  outside_box_ratio    : {outside_box_ratio:.4f}")
    logger.info(f"  vertical_coverage    : {vertical_coverage:.4f}")
    logger.info(f"  horizontal_coverage  : {horizontal_coverage:.4f}")
    logger.info(f"  top_gap              : {top_gap:.4f}")
    logger.info(f"  bottom_gap           : {bottom_gap:.4f}")
    logger.info(f"  mask_image_ratio     : {mask_image_ratio:.4f}")
    logger.info(f"  mask_rectangularity  : {mask_rectangularity:.4f}")
    logger.info(f"  border_contact       : {border_contact}")
    logger.info(f"  band_occupancies     : {band_occupancies}")
    logger.info(f"  clothing_only        : {clothing_only}")
    logger.info(f"  semantic_score       : {semantic_score:.4f}")
    for w_msg in warnings_list:
        logger.warning(f"  WARNING: {w_msg}")
    if rejection_reason:
        logger.warning(f"  decision: REJECT — {rejection_reason}")
    else:
        logger.info("  decision: ACCEPT")

    return ValidationResult(
        passed=(rejection_reason is None),
        box_coverage=round(box_coverage, 4),
        inside_box_precision=round(inside_box_precision, 4),
        outside_box_ratio=round(outside_box_ratio, 4),
        vertical_coverage=round(vertical_coverage, 4),
        horizontal_coverage=round(horizontal_coverage, 4),
        top_gap=round(top_gap, 4),
        bottom_gap=round(bottom_gap, 4),
        mask_image_ratio=round(mask_image_ratio, 4),
        mask_rectangularity=round(mask_rectangularity, 4),
        border_contact=border_contact,
        band_occupancies=band_occupancies,
        rejection_reason=rejection_reason,
        warnings=warnings_list,
        semantic_score=round(semantic_score, 4),
    )


# =============================================================================
# INIT ARTIFACTS
# =============================================================================

def save_init_artifacts(
    output_mgr:           OutputManager,
    image_bgr:            np.ndarray,
    initial_mask:         Optional[np.ndarray],
    bbox:                 Tuple[int, int, int, int],
    points:               np.ndarray,
    labels:               np.ndarray,
    candidate:            YOLODetectionResult,
    attempt:              int,
    layout_name:          str,
    rank:                 int,
    validation:           Optional[ValidationResult],
    api_method:           str,
    arg_shapes:           Dict[str, str],
    returned_obj_ids:     List[int],
    returned_logit_shape: Optional[Tuple],
    logger:               logging.Logger,
) -> None:
    prefix = (
        f"attempt_{attempt:02d}_layout_{layout_name}_"
        f"frame_{candidate.frame_index:03d}"
    )
    x1, y1, x2, y2 = bbox

    if initial_mask is not None:
        output_mgr.save_init_image(initial_mask, f"{prefix}_raw_mask", "png")
        masked = image_bgr.copy()
        masked[initial_mask < 128] = 0
        output_mgr.save_init_image(masked, f"{prefix}_masked_image", "jpg")
    else:
        output_mgr.save_init_image(
            np.zeros_like(image_bgr), f"{prefix}_masked_image", "jpg"
        )

    vis = image_bgr.copy()
    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 100, 0), 4)
    cv2.putText(
        vis, f"YOLO conf={candidate.confidence:.2f}",
        (x1, max(y1 - 14, 20)),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 100, 0), 2,
    )

    if initial_mask is not None:
        ctrs, _ = cv2.findContours(
            (initial_mask > 127).astype(np.uint8),
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(vis, ctrs, -1, (255, 255, 255), 3)
        fg_ys, fg_xs = np.where(initial_mask > 127)
        if len(fg_xs) > 0:
            cv2.rectangle(
                vis,
                (int(fg_xs.min()), int(fg_ys.min())),
                (int(fg_xs.max()), int(fg_ys.max())),
                (0, 255, 255), 2,
            )

    for pt, lbl in zip(points, labels):
        c = (0, 255, 0) if lbl == 1 else (0, 0, 255)
        cv2.circle(vis, (int(pt[0]), int(pt[1])), 18, c, -1)
        cv2.circle(vis, (int(pt[0]), int(pt[1])), 22, (255, 255, 255), 3)

    if validation is not None:
        dec  = "ACCEPTED" if validation.passed else "REJECTED"
        dcol = (0, 200, 0) if validation.passed else (0, 0, 220)
        lines = [
            f"Att={attempt} Layout={layout_name} F={candidate.frame_index} {dec}",
            f"vert={validation.vertical_coverage:.3f}  "
            f"top={validation.top_gap:.3f}  bot={validation.bottom_gap:.3f}",
            f"sem={validation.semantic_score:.3f}",
        ]
        y_t = 70
        for line in lines:
            cv2.putText(vis, line, (20, y_t), cv2.FONT_HERSHEY_SIMPLEX, 1.0, dcol, 3)
            y_t += 52

    output_mgr.save_init_image(vis, f"{prefix}_prompt_overlay", "jpg")

    val_dict: Dict[str, Any] = {
        "attempt":             attempt,
        "layout":              layout_name,
        "rank":                rank,
        "frame_index":         candidate.frame_index,
        "yolo_confidence":     candidate.confidence,
        "yolo_area_ratio":     candidate.area_ratio,
        "yolo_center_distance": candidate.center_distance,
        "composite_score":     candidate.composite_score,
        "image_dimensions":    list(image_bgr.shape[:2]),
        "box_coordinates":     list(bbox),
        "box_dimensions":      [x2 - x1, y2 - y1],
        "positive_points":     [pt.tolist() for pt, lbl in zip(points, labels) if lbl == 1],
        "negative_points":     [pt.tolist() for pt, lbl in zip(points, labels) if lbl == 0],
        "sam2_api_method":     api_method,
        "sam2_argument_shapes": arg_shapes,
        "returned_obj_ids":    returned_obj_ids,
        "returned_logit_shape": (list(returned_logit_shape) if returned_logit_shape else None),
    }
    if validation is not None:
        val_dict.update({
            "box_coverage":         validation.box_coverage,
            "inside_box_precision": validation.inside_box_precision,
            "outside_box_ratio":    validation.outside_box_ratio,
            "vertical_coverage":    validation.vertical_coverage,
            "horizontal_coverage":  validation.horizontal_coverage,
            "top_gap":              validation.top_gap,
            "bottom_gap":           validation.bottom_gap,
            "mask_image_ratio":     validation.mask_image_ratio,
            "mask_rectangularity":  validation.mask_rectangularity,
            "border_contact":       validation.border_contact,
            "band_occupancies":     validation.band_occupancies,
            "semantic_score":       validation.semantic_score,
            "warnings":             validation.warnings,
            "passed":               validation.passed,
            "rejection_reason":     validation.rejection_reason,
        })
    else:
        val_dict["passed"]           = False
        val_dict["rejection_reason"] = "initial_mask_unavailable"

    output_mgr.save_init_json(val_dict, f"{prefix}_validation")
    logger.info(f"  Saved init artifacts: {prefix}_*")


# =============================================================================
# MULTI-ATTEMPT INITIALIZATION
# =============================================================================

def run_initialization(
    sam2:         SAM2VideoPredictor,
    init_result:  InitializationResult,
    valid_images: List[Path],
    image_loader: ImageLoader,
    output_mgr:   OutputManager,
    cfg:          Config,
    logger:       logging.Logger,
) -> Tuple[
    bool,
    Optional[np.ndarray],
    int,
    Optional[Tuple[int, int, int, int]],
    Optional[np.ndarray],
    Optional[np.ndarray],
]:
    ranked  = init_result.all_candidates
    max_att = min(cfg.max_init_attempts, len(ranked))
    if max_att == 0:
        logger.error("No ranked candidates")
        return False, None, 0, None, None, None

    best_valid_mask:   Optional[np.ndarray]              = None
    best_valid_score:  float                             = -1.0
    best_valid_frame:  int                               = 0
    best_valid_bbox:   Optional[Tuple[int, int, int, int]] = None
    best_valid_points: Optional[np.ndarray]              = None
    best_valid_labels: Optional[np.ndarray]              = None

    attempt_num = 0
    for cand_rank, candidate in enumerate(ranked[:max_att], 1):
        fidx = candidate.frame_index
        bgr  = image_loader.load_bgr(valid_images[fidx])
        if bgr is None:
            logger.warning(f"  Cannot load frame {fidx}")
            continue
        img_h, img_w = bgr.shape[:2]

        for layout, layout_name in zip(ALL_LAYOUTS, LAYOUT_NAMES):
            attempt_num += 1
            logger.info(
                f"\n--- Attempt {attempt_num}  "
                f"[rank={cand_rank} frame={fidx} layout={layout_name}] ---"
            )

            try:
                pts, lbls = generate_prompts_from_bbox(
                    candidate.bbox, img_w, img_h,
                    layout=layout, logger=logger,
                )
            except RuntimeError as exc:
                logger.error(f"  Prompt generation failed: {exc}")
                continue

            sam2.reset_state()
            box_arr = np.asarray(candidate.bbox, dtype=np.float32)

            try:
                prompt_out = sam2.add_prompts(
                    frame_idx=fidx,
                    points=pts,
                    labels=lbls,
                    box=box_arr,
                    clear_old_points=True,
                    image_hw=(img_h, img_w),
                )
                logger.info("  SAM2 prompt call completed")
            except (RuntimeError, ValueError) as exc:
                logger.error(f"  SAM2 prompt failed: {exc}")
                _save_fail_art(
                    output_mgr, bgr, candidate, pts, lbls,
                    attempt_num, layout_name, str(exc),
                    sam2.api_wrapper._add_fn_name, logger,
                )
                sam2.reset_state()
                continue

            initial_mask = extract_initial_mask(
                prompt_out,
                expected_h=img_h,
                expected_w=img_w,
                expected_obj_id=sam2.obj_id,
                logger=logger,
            )

            returned_obj_ids:     List[int]      = []
            returned_logit_shape: Optional[Tuple] = None
            if isinstance(prompt_out, (list, tuple)) and len(prompt_out) == 3:
                _, oid_raw, log_raw = prompt_out
                returned_obj_ids = normalize_object_ids(oid_raw)
                if isinstance(log_raw, torch.Tensor):
                    returned_logit_shape = tuple(log_raw.shape)
                elif isinstance(log_raw, np.ndarray):
                    returned_logit_shape = tuple(log_raw.shape)

            arg_shapes = {
                "points": f"{pts.shape} {pts.dtype}",
                "labels": f"{lbls.shape} {lbls.dtype}",
                "box":    f"{box_arr.shape} {box_arr.dtype}",
            }

            if initial_mask is None:
                logger.warning("  Mask extraction returned None; rejecting")
                validation = ValidationResult(
                    passed=False, rejection_reason="initial_mask_unavailable"
                )
            else:
                validation = validate_initial_mask(
                    initial_mask, candidate.bbox, cfg, logger
                )

            save_init_artifacts(
                output_mgr=output_mgr,
                image_bgr=bgr,
                initial_mask=initial_mask,
                bbox=candidate.bbox,
                points=pts,
                labels=lbls,
                candidate=candidate,
                attempt=attempt_num,
                layout_name=layout_name,
                rank=cand_rank,
                validation=validation,
                api_method=sam2.api_wrapper._add_fn_name,
                arg_shapes=arg_shapes,
                returned_obj_ids=returned_obj_ids,
                returned_logit_shape=returned_logit_shape,
                logger=logger,
            )

            if (
                validation.passed
                and initial_mask is not None
                and validation.semantic_score > best_valid_score
            ):
                best_valid_score  = validation.semantic_score
                best_valid_mask   = initial_mask.copy()
                best_valid_frame  = fidx
                best_valid_bbox   = candidate.bbox
                best_valid_points = pts.copy()
                best_valid_labels = lbls.copy()
                logger.info(f"  New best: semantic_score={best_valid_score:.4f}")

            if not validation.passed:
                sam2.reset_state()

    if best_valid_mask is not None:
        logger.info(
            f"\nBest init: frame={best_valid_frame}  sem={best_valid_score:.4f}"
        )
        sam2.reset_state()
        bgr_b    = image_loader.load_bgr(valid_images[best_valid_frame])
        ih_b, iw_b = (
            bgr_b.shape[:2] if bgr_b is not None else (DATASET_IMAGE_H, DATASET_IMAGE_W)
        )
        try:
            sam2.add_prompts(
                frame_idx=best_valid_frame,
                points=best_valid_points,
                labels=best_valid_labels,
                box=np.asarray(best_valid_bbox, dtype=np.float32),
                clear_old_points=True,
                image_hw=(ih_b, iw_b),
            )
        except (RuntimeError, ValueError) as exc:
            logger.error(f"  Re-apply best prompts failed: {exc}")
            return False, None, 0, None, None, None

        logger.info("  Tracking accepted and propagation will start")
        return (
            True, best_valid_mask, best_valid_frame,
            best_valid_bbox, best_valid_points, best_valid_labels,
        )

    logger.error("All initialization attempts failed.")
    return False, None, 0, None, None, None


def _save_fail_art(
    output_mgr:  OutputManager,
    image_bgr:   np.ndarray,
    candidate:   YOLODetectionResult,
    pts:         np.ndarray,
    lbls:        np.ndarray,
    attempt:     int,
    layout_name: str,
    reason:      str,
    api_method:  str,
    logger:      logging.Logger,
) -> None:
    prefix = (
        f"attempt_{attempt:02d}_layout_{layout_name}_"
        f"frame_{candidate.frame_index:03d}"
    )
    output_mgr.save_init_json(
        {"passed": False, "rejection_reason": reason, "api_method": api_method},
        f"{prefix}_validation",
    )
    output_mgr.save_init_image(
        np.zeros_like(image_bgr), f"{prefix}_masked_image", "jpg"
    )
    logger.info(f"  Fail artifact: {prefix}")


# =============================================================================
# COMPONENT SELECTOR  (Issue 7: YOLO box = soft prior)
# =============================================================================

class ComponentSelector:
    """
    Issue 7: When enabled, use the initialization YOLO box only as a
    soft spatial prior — not as a hard constraint.
    """

    def __init__(
        self,
        disabled:              bool  = False,
        yolo_bbox:             Optional[Tuple[int, int, int, int]] = None,
        min_secondary_ratio:   float = DEFAULT_MIN_SECONDARY_COMP_RATIO,
        max_centroid_distance: float = DEFAULT_MAX_COMP_CENTROID_DIST,
        logger: Optional[logging.Logger] = None,
    ):
        self.disabled              = disabled
        self.yolo_bbox             = yolo_bbox
        self.min_secondary_ratio   = min_secondary_ratio
        self.max_centroid_distance = max_centroid_distance
        self.logger                = logger

    def set_yolo_bbox(self, bbox: Optional[Tuple[int, int, int, int]]) -> None:
        self.yolo_bbox = bbox

    def select_best(
        self,
        mask:          np.ndarray,
        prev_mask:     Optional[np.ndarray] = None,
        prev_centroid: Optional[Tuple[float, float]] = None,
    ) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
        if self.disabled:
            return mask, {"mode": "disabled"}

        h, w = mask.shape
        nl, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        if nl <= 1:
            return mask, None

        image_diag = float(np.sqrt(w ** 2 + h ** 2))
        areas      = [stats[l, cv2.CC_STAT_AREA] for l in range(1, nl)]
        main_lbl   = int(np.argmax(areas)) + 1
        main_area  = int(stats[main_lbl, cv2.CC_STAT_AREA])
        main_cx    = float(centroids[main_lbl][0])
        main_cy    = float(centroids[main_lbl][1])

        r_dil    = max(3, round(0.005 * min(w, h)))
        main_m   = (labels == main_lbl).astype(np.uint8) * 255
        k_dil    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1))
        dil_main = cv2.dilate(main_m, k_dil)
        result   = main_m.copy()

        for lbl in range(1, nl):
            if lbl == main_lbl:
                continue
            comp_area = int(stats[lbl, cv2.CC_STAT_AREA])
            ratio     = comp_area / max(1, main_area)
            cx        = float(centroids[lbl][0])
            cy        = float(centroids[lbl][1])
            dist_norm = float(np.sqrt((cx - main_cx) ** 2 + (cy - main_cy) ** 2)) / image_diag
            comp_m    = (labels == lbl).astype(np.uint8) * 255
            touches   = bool(np.any(cv2.bitwise_and(comp_m, dil_main) > 0))
            near      = dist_norm <= self.max_centroid_distance
            keep      = ratio >= self.min_secondary_ratio and (touches or near)
            if keep:
                result = cv2.bitwise_or(result, comp_m)
            if self.logger:
                self.logger.debug(
                    f"  Comp {lbl}: area={comp_area} ratio={ratio:.4f} "
                    f"dist={dist_norm:.3f} → {'KEEP' if keep else 'REMOVE'}"
                )

        return result, {"mode": "multi-component"}


# =============================================================================
# TEMPORAL HISTORY
# =============================================================================

class TemporalHistoryBuffer:
    def __init__(self, window_size: int = 5, ema_alpha: float = 0.3):
        self.window_size  = max(1, window_size)
        self.ema_alpha    = max(0.01, min(1.0, ema_alpha))
        self.states: deque = deque(maxlen=self.window_size)
        self.ema_centroid: Optional[Tuple[float, float]] = None
        self.ema_area:     Optional[float]               = None

    def add_frame(self, state: TemporalState) -> None:
        self.states.append(state)
        if state.centroid:
            if self.ema_centroid is None:
                self.ema_centroid = state.centroid
            else:
                self.ema_centroid = (
                    self.ema_alpha * state.centroid[0]
                    + (1 - self.ema_alpha) * self.ema_centroid[0],
                    self.ema_alpha * state.centroid[1]
                    + (1 - self.ema_alpha) * self.ema_centroid[1],
                )
        if state.area is not None:
            self.ema_area = (
                state.area if self.ema_area is None
                else self.ema_alpha * state.area + (1 - self.ema_alpha) * self.ema_area
            )

    def get_previous_centroid(self) -> Optional[Tuple[float, float]]:
        return self.states[-1].centroid if self.states else None

    def compute_stability(self, state: TemporalState) -> float:
        if len(self.states) < 2:
            return 1.0
        if state.centroid and self.ema_centroid:
            dev = float(np.sqrt(
                (state.centroid[0] - self.ema_centroid[0]) ** 2
                + (state.centroid[1] - self.ema_centroid[1]) ** 2
            ))
            return max(0.0, 1.0 - dev / 0.1)
        return 1.0

    def clear(self) -> None:
        self.states.clear()
        self.ema_centroid = None
        self.ema_area     = None


# =============================================================================
# FEATURE ANALYZER
# =============================================================================

class FeatureAnalyzer:
    def __init__(self):
        self._sift = None

    @property
    def sift(self):
        if self._sift is None:
            self._sift = cv2.SIFT_create(nfeatures=2000)
        return self._sift

    def analyze_mask(self, gray: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
        m_bin = (mask > 127).astype(np.uint8) * 255
        try:
            kp, _ = self.sift.detectAndCompute(gray, m_bin)
            count = len(kp) if kp else 0
        except cv2.error:
            count = 0
        return {"sift_count": count}

    def analyze_preservation(
        self, gray: np.ndarray, before: np.ndarray, after: np.ndarray,
    ) -> Dict[str, Any]:
        b   = self.analyze_mask(gray, before)
        a   = self.analyze_mask(gray, after)
        ret = a["sift_count"] / b["sift_count"] if b["sift_count"] > 0 else 1.0
        return {
            "sift_before":        b["sift_count"],
            "sift_after":         a["sift_count"],
            "sift_retention":     ret,
            "combined_retention": ret,
        }


# =============================================================================
# MORPHOLOGY
# =============================================================================

class MorphologyPipeline:
    def __init__(self, feature_analyzer: FeatureAnalyzer):
        self.fa = feature_analyzer

    def process(
        self,
        mask:       np.ndarray,
        confidence: np.ndarray,
        gray:       np.ndarray,
        resolution: Tuple[int, int],
        quality:    float,
    ) -> Tuple[np.ndarray, str]:
        level = MorphologyLevel.from_quality(quality)
        if level == MorphologyLevel.NONE:
            return mask, "NONE"

        result = self._fill_holes(mask)
        h, w   = resolution
        base   = max(3, round(0.003 * min(w, h)))
        if base % 2 == 0:
            base += 1

        kernel_sizes = {
            MorphologyLevel.MINIMAL:  (base,     0),
            MorphologyLevel.LIGHT:    (base + 2, base),
            MorphologyLevel.MODERATE: (base + 4, base + 2),
        }
        close_k, open_k = kernel_sizes.get(level, (base, 0))
        if close_k > 0:
            k      = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
            result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, k)
        if open_k > 0:
            k      = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
            result = cv2.morphologyEx(result, cv2.MORPH_OPEN, k)
        return self._remove_tiny(result, resolution), level.name

    def _fill_holes(self, mask: np.ndarray) -> np.ndarray:
        binary = (mask > 127).astype(np.uint8)
        h, w   = binary.shape
        padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
        padded[1:h + 1, 1:w + 1] = binary
        cv2.floodFill(padded, None, (0, 0), 1)
        holes  = (padded[1:h + 1, 1:w + 1] == 0).astype(np.uint8)
        return np.clip(binary + holes, 0, 1).astype(np.uint8) * 255

    def _remove_tiny(self, mask: np.ndarray, resolution: Tuple[int, int]) -> np.ndarray:
        h, w      = resolution
        min_area  = max(1, int(0.0005 * h * w))
        nl, lbls, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        result    = np.zeros_like(mask)
        for lbl in range(1, nl):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
                result[lbls == lbl] = 255
        return result


# =============================================================================
# EDGE REFINER
# =============================================================================

class EdgeRefiner:
    def refine(
        self, mask: np.ndarray, gray: np.ndarray,
        confidence: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    def compute_edge_alignment(self, mask: np.ndarray, gray: np.ndarray) -> float:
        try:
            edges    = cv2.Canny(gray, 50, 150)
            k        = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            boundary = (cv2.dilate(mask, k) - cv2.erode(mask, k)) > 0
            if boundary.sum() == 0:
                return 1.0
            return float(edges[boundary].mean() / 255)
        except Exception:
            return 0.5


# =============================================================================
# QUALITY SCORER
# =============================================================================

class QualityScorer:
    def compute(
        self,
        temporal_stability: float,
        feature_retention:  float,
        edge_alignment:     float,
        fg_confidence:      float,
        iou_with_previous:  Optional[float] = None,
    ) -> float:
        score = (
            0.30 * temporal_stability
            + 0.30 * min(1.0, feature_retention)
            + 0.20 * edge_alignment
            + 0.20 * fg_confidence
        )
        if iou_with_previous is not None and iou_with_previous < 0.7:
            score *= 0.9
        return float(max(0.0, min(1.0, score)))


# =============================================================================
# UTILITY
# =============================================================================

def normalize_mask_to_2d(
    mask:      np.ndarray,
    logger:    Optional[logging.Logger] = None,
    frame_idx: int = 0,
) -> np.ndarray:
    if mask.ndim == 2:
        return mask
    sq = np.squeeze(mask)
    if sq.ndim == 2:
        return sq
    if sq.ndim == 3:
        if sq.shape[0] == 1:
            return sq[0]
        if sq.shape[2] == 1:
            return sq[:, :, 0]
        best = int(np.argmax([np.count_nonzero(sq[i]) for i in range(sq.shape[0])]))
        return sq[best]
    if sq.ndim > 3:
        while sq.ndim > 3:
            sq = sq[0]
        return sq[0] if sq.ndim == 3 else sq
    raise ValueError(f"Cannot normalize mask shape {mask.shape} to 2D")


def compute_mask_metrics(mask: np.ndarray) -> Dict[str, Any]:
    h, w       = mask.shape
    fg         = int(np.count_nonzero(mask > 127))
    area_ratio = fg / (h * w)
    ys, xs     = np.where(mask > 127)
    centroid   = (
        (float(xs.mean()) / w, float(ys.mean()) / h) if len(xs) > 0 else None
    )
    return {"area_ratio": area_ratio, "centroid": centroid}


def compute_iou(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 0.0
    ma    = a > 127
    mb    = b > 127
    inter = int(np.logical_and(ma, mb).sum())
    union = int(np.logical_or(ma, mb).sum())
    return inter / union if union > 0 else 1.0


def create_frame_symlinks(images: List[Path]) -> Tuple[Path, Dict[int, Path]]:
    tmp_dir  = Path(tempfile.mkdtemp(prefix="sam2_frames_"))
    idx_map: Dict[int, Path] = {}
    for i, img in enumerate(images):
        name = f"{i:05d}{img.suffix.lower()}"
        link = tmp_dir / name
        try:
            os.symlink(img.resolve(), link)
        except OSError:
            shutil.copy2(img, link)
        idx_map[i] = img
    return tmp_dir, idx_map


def cleanup_frame_symlinks(frame_dir: Path) -> None:
    try:
        shutil.rmtree(frame_dir, ignore_errors=True)
    except Exception:
        pass


def build_manifest(
    diagnostics: List[FrameDiagnostics],
    filenames:   List[str],
    total_time:  float,
    cfg:         Config,
) -> Dict[str, Any]:
    if not diagnostics:
        return {"error": "No frames processed"}
    qualities = [d.quality_score for d in diagnostics]
    sifts     = [d.sift_after    for d in diagnostics]
    flagged   = [
        {"filename": f, "index": d.frame_index, "flags": d.flags}
        for d, f in zip(diagnostics, filenames) if d.flags
    ]
    return {
        "version":        __version__,
        "total_frames":   len(diagnostics),
        "total_time":     total_time,
        "quality": {
            "mean": float(np.mean(qualities)),
            "min":  float(np.min(qualities)),
            "max":  float(np.max(qualities)),
        },
        "features":       {"mean_sift": float(np.mean(sifts))},
        "flagged_count":  len(flagged),
        "flagged_frames": flagged[:20],
    }


# =============================================================================
# PER-FRAME PROCESSING  (Issues 4, 5, 6, 9)
# =============================================================================

def process_single_frame(
    out_idx:             int,
    valid_images:        List[Path],
    image_loader:        ImageLoader,
    obj_ids_raw:         Any,
    logits_raw:          Any,
    obj_id:              int,
    img_h:               int,
    img_w:               int,
    prev_mask:           Optional[np.ndarray],
    accepted_mask:       np.ndarray,              # Issue 6
    temporal_buffer:     TemporalHistoryBuffer,
    component_selector:  ComponentSelector,
    feature_analyzer:    FeatureAnalyzer,
    morphology:          MorphologyPipeline,
    edge_refiner:        EdgeRefiner,
    quality_scorer:      QualityScorer,
    cfg:                 Config,
    memory_mgr:          MemoryManager,
    direction:           str,
    logger:              logging.Logger,
) -> Tuple[Optional[np.ndarray], Optional[FrameDiagnostics], Optional[np.ndarray]]:
    """
    Issue 5: only valid propagated masks enter temporal buffer / update prev_mask.
    Issue 6: compare against accepted_mask area.
    Returns (processed_mask_or_None, diagnostics, raw_mask_2d).
    When propagated mask is invalid, returns (None, diag, raw).
    """
    t0  = time.perf_counter()
    bgr = image_loader.load_bgr(valid_images[out_idx])
    if bgr is None:
        logger.warning(f"  Frame {out_idx}: load failed")
        return None, None, None

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    try:
        obj_ids_list = normalize_object_ids(obj_ids_raw)
        if obj_id not in obj_ids_list and obj_ids_list:
            logger.warning(f"  Frame {out_idx}: obj_id {obj_id} not in {obj_ids_list}")
            return None, None, None

        oi          = obj_ids_list.index(obj_id) if obj_ids_list else 0
        mask_logits = logits_raw[oi]

        if isinstance(mask_logits, torch.Tensor):
            logit_np = mask_logits.detach().float().cpu().numpy()
        else:
            logit_np = np.array(mask_logits, dtype=np.float32)

        raw_mask_2d = normalize_mask_to_2d(
            (logit_np > 0.0).astype(np.uint8) * 255, logger, out_idx
        )
        conf_2d = normalize_mask_to_2d(
            (1.0 / (1.0 + np.exp(-logit_np.astype(np.float64)))).astype(np.float32),
            logger, out_idx,
        )
    except Exception as exc:
        logger.warning(f"  Frame {out_idx}: extraction failed: {exc}")
        return None, None, None

    if raw_mask_2d.shape != (img_h, img_w):
        raw_mask_2d = cv2.resize(
            raw_mask_2d, (img_w, img_h), interpolation=cv2.INTER_NEAREST
        )
    if conf_2d.shape != (img_h, img_w):
        conf_2d = cv2.resize(conf_2d.astype(np.float32), (img_w, img_h))

    fg_pixels = raw_mask_2d > 127
    fg_conf   = float(conf_2d[fg_pixels].mean()) if fg_pixels.any() else 0.0

    mask, _ = component_selector.select_best(
        raw_mask_2d, prev_mask, temporal_buffer.get_previous_centroid()
    )

    mask_metrics = compute_mask_metrics(mask)
    curr_state   = TemporalState(
        mask=mask, centroid=mask_metrics["centroid"],
        area=mask_metrics["area_ratio"], confidence_mean=fg_conf,
    )
    stability = temporal_buffer.compute_stability(curr_state)

    feat_before  = feature_analyzer.analyze_mask(gray, mask)
    prelim_q     = QualityScorer().compute(stability, 1.0, 0.5, fg_conf, None)
    processed, morph_name = morphology.process(mask, conf_2d, gray, (img_h, img_w), prelim_q)
    if cfg.enable_edge_refinement:
        processed = edge_refiner.refine(processed, gray, conf_2d)

    feat_after = feature_analyzer.analyze_preservation(gray, mask, processed)
    edge_align = edge_refiner.compute_edge_alignment(processed, gray)

    iou_prev = compute_iou(processed, prev_mask) if prev_mask is not None else None
    quality  = quality_scorer.compute(
        stability, feat_after["combined_retention"], edge_align, fg_conf, iou_prev
    )

    # Issue 4 + 6: propagated mask validation
    prop_val = validate_propagated_mask(
        mask=processed,
        previous_mask=prev_mask,
        initialization_mask=accepted_mask,
        image_h=img_h,
        image_w=img_w,
    )

    flags: List[str] = []
    if not prop_val.passed:
        flags.append(f"prop_invalid:{prop_val.rejection_reason}")
    if quality < QUALITY_ACCEPTABLE:
        flags.append("low_quality")
    if feat_after["sift_after"] < cfg.min_sift_features:
        flags.append("low_features")
    for w_msg in prop_val.warnings:
        flags.append(f"warn:{w_msg}")

    proc_time = (time.perf_counter() - t0) * 1000

    diag = FrameDiagnostics(
        frame_index=out_idx,
        filename=valid_images[out_idx].name,
        processing_time_ms=proc_time,
        gpu_memory_mb=memory_mgr.get_gpu_memory_mb(),
        area_ratio=mask_metrics["area_ratio"],
        centroid=mask_metrics["centroid"],
        temporal_stability=stability,
        sift_before=feat_before["sift_count"],
        sift_after=feat_after["sift_after"],
        sift_retention=feat_after["sift_retention"],
        combined_retention=feat_after["combined_retention"],
        fg_confidence=fg_conf,
        morphology_level=morph_name,
        edge_refinement_applied=cfg.enable_edge_refinement,
        quality_score=quality,
        reconstruction_score=(
            0.4 * feat_after["combined_retention"] + 0.3 * edge_align + 0.3 * stability
        ),
        is_valid=prop_val.passed,
        flags=flags,
        iou_with_previous=iou_prev,
        direction=direction,
        prop_passed=prop_val.passed,
        prop_rejection_reason=prop_val.rejection_reason,
        prop_area_change_ratio=prop_val.area_change_ratio,
        prop_iou_with_prev=prop_val.iou_with_previous,
        prop_centroid_shift=prop_val.centroid_shift,
        prop_vertical_coverage=prop_val.vertical_coverage,
        prop_horizontal_coverage=prop_val.horizontal_coverage,
        prop_top_gap=prop_val.top_gap,
        prop_bottom_gap=prop_val.bottom_gap,
        prop_area_vs_init=prop_val.area_vs_init,
    )

    # Issue 5: only valid masks enter temporal history
    if prop_val.passed:
        proc_m = compute_mask_metrics(processed)
        temporal_buffer.add_frame(TemporalState(
            mask=processed.copy(),
            centroid=proc_m["centroid"],
            area=proc_m["area_ratio"],
            feature_count=feat_after["sift_after"],
        ))
        return processed, diag, raw_mask_2d
    else:
        logger.warning(
            f"  Frame {out_idx}: propagated mask rejected — {prop_val.rejection_reason}"
        )
        return None, diag, raw_mask_2d


# =============================================================================
# PROPAGATION DEBUG OVERLAY
# =============================================================================

def make_propagation_overlay(
    bgr:       np.ndarray,
    raw_mask:  np.ndarray,
    proc_mask: np.ndarray,
    diag:      FrameDiagnostics,
) -> np.ndarray:
    vis   = bgr.copy()
    h, w  = proc_mask.shape
    green = np.zeros_like(vis)
    green[:, :, 1] = proc_mask
    vis   = cv2.addWeighted(vis, 0.7, green, 0.3, 0)

    rc, _ = cv2.findContours(
        (raw_mask  > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    pc, _ = cv2.findContours(
        (proc_mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(vis, rc, -1, (255, 255, 0), 2)
    cv2.drawContours(vis, pc, -1, (255, 255, 255), 2)

    if diag.centroid:
        cx = int(diag.centroid[0] * w)
        cy = int(diag.centroid[1] * h)
        cv2.circle(vis, (cx, cy), 10, (0, 0, 255), -1)

    color = (
        (0, 220, 0) if diag.quality_score >= QUALITY_GOOD
        else (0, 165, 255) if diag.quality_score >= QUALITY_ACCEPTABLE
        else (0, 0, 220)
    )
    prop_str = (
        f"  IoU={diag.prop_iou_with_prev:.3f}" if diag.prop_iou_with_prev is not None else ""
    )
    status = "" if diag.prop_passed else " [PROP_REJECTED]"
    cv2.putText(
        vis,
        f"F{diag.frame_index} [{diag.direction}] Q={diag.quality_score:.2f}{prop_str}{status}",
        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2,
    )
    if diag.flags:
        cv2.putText(
            vis, ",".join(diag.flags[:3]),
            (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2,
        )
    return vis


# =============================================================================
# INTERACTIVE GUI  (manual fallback)
# =============================================================================

class InteractivePromptGUI:
    def __init__(
        self,
        max_w:  int = DEFAULT_DISPLAY_WIDTH,
        max_h:  int = DEFAULT_DISPLAY_HEIGHT,
        logger: Optional[logging.Logger] = None,
    ):
        self.max_w  = max_w
        self.max_h  = max_h
        self.logger = logger
        self.points: List[Tuple[int, int]] = []
        self.labels: List[int]             = []
        self.scale:  float                 = 1.0
        self.orig_wh: Tuple[int, int]      = (0, 0)
        self.disp_wh: Tuple[int, int]      = (0, 0)
        self._last_t:  float               = 0.0
        self._last_pt: Optional[Tuple[int, int]] = None

    def _scale(self, oh: int, ow: int) -> None:
        self.orig_wh = (ow, oh)
        s            = min(self.max_w / ow, self.max_h / oh, 1.0)
        self.scale   = s
        self.disp_wh = (int(ow * s), int(oh * s))

    def _d2o(self, x: int, y: int) -> Tuple[int, int]:
        ow, oh = self.orig_wh
        return (
            max(0, min(int(x / self.scale), ow - 1)),
            max(0, min(int(y / self.scale), oh - 1)),
        )

    def _o2d(self, x: int, y: int) -> Tuple[int, int]:
        return int(x * self.scale), int(y * self.scale)

    def _dup(self, x: int, y: int) -> bool:
        now = time.time() * 1000
        if now - self._last_t < CLICK_DEBOUNCE_MS:
            return True
        ox, oy = self._d2o(x, y)
        if self._last_pt:
            lx, ly = self._last_pt
            if float(np.sqrt((ox - lx) ** 2 + (oy - ly) ** 2)) < MIN_CLICK_DISTANCE:
                return True
        self._last_t  = now
        self._last_pt = (ox, oy)
        return False

    def collect_prompts(
        self,
        image_rgb:  np.ndarray,
        filename:   str,
        frame_idx:  int = 0,
        hint_mask:  Optional[np.ndarray] = None,
        hint_bbox:  Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        self.points = []
        self.labels = []
        oh, ow      = image_rgb.shape[:2]
        self._scale(oh, ow)

        base_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        if hint_mask is not None:
            hm       = cv2.resize(hint_mask, (ow, oh), interpolation=cv2.INTER_NEAREST)
            g        = np.zeros_like(base_bgr)
            g[:, :, 1] = hm
            base_bgr = cv2.addWeighted(base_bgr, 0.7, g, 0.3, 0)
        if hint_bbox is not None:
            bx1, by1, bx2, by2 = hint_bbox
            cv2.rectangle(base_bgr, (bx1, by1), (bx2, by2), (255, 100, 0), 3)

        disp_base = (
            cv2.resize(base_bgr, self.disp_wh, interpolation=cv2.INTER_AREA)
            if self.scale < 1.0 else base_bgr.copy()
        )

        wn = "SAM2 Manual Annotation"
        cv2.namedWindow(wn, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(wn, self.disp_wh[0], self.disp_wh[1])

        accepted = False
        upd      = True

        def cb(event, x, y, flags, param):
            nonlocal upd
            if event == cv2.EVENT_LBUTTONDOWN and not self._dup(x, y):
                ox, oy = self._d2o(x, y)
                self.points.append((ox, oy))
                self.labels.append(1)
                upd = True
            elif event == cv2.EVENT_RBUTTONDOWN and not self._dup(x, y):
                ox, oy = self._d2o(x, y)
                self.points.append((ox, oy))
                self.labels.append(0)
                upd = True
            elif event == cv2.EVENT_MBUTTONDOWN and self.points:
                self.points.pop()
                self.labels.pop()
                upd = True

        cv2.setMouseCallback(wn, cb)
        print("\n  Left=FG  Right=BG  Middle=Undo  ENTER=Accept  ESC=Cancel\n")

        try:
            while True:
                if upd:
                    disp = disp_base.copy()
                    for (px, py), lbl in zip(self.points, self.labels):
                        dx, dy = self._o2d(px, py)
                        c      = (0, 255, 0) if lbl == 1 else (0, 0, 255)
                        cv2.circle(disp, (dx, dy), 10, c, -1)
                        cv2.circle(disp, (dx, dy), 12, (255, 255, 255), 2)
                    cv2.imshow(wn, disp)
                    upd = False
                key = cv2.waitKey(30) & 0xFF
                if key == 27:
                    accepted = False
                    break
                if key in (13, 10):
                    if sum(1 for l in self.labels if l == 1) < 1:
                        print("  Need ≥ 1 foreground point")
                        continue
                    accepted = True
                    break
                if key == 26 and self.points:
                    self.points.pop()
                    self.labels.pop()
                    upd = True
                try:
                    if cv2.getWindowProperty(wn, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
        finally:
            cv2.destroyAllWindows()
            for _ in range(5):
                cv2.waitKey(1)

        if not self.points:
            return (
                np.zeros((0, 2), dtype=np.float32),
                np.zeros(0, dtype=np.int32),
                False,
            )
        return (
            np.array(self.points, dtype=np.float32),
            np.array(self.labels, dtype=np.int32),
            accepted,
        )

    def show_mask_and_ask(
        self,
        bgr:      np.ndarray,
        mask:     np.ndarray,
        points:   np.ndarray,
        labels:   np.ndarray,
        bbox:     Optional[Tuple[int, int, int, int]],
        filename: str,
    ) -> bool:
        oh, ow = bgr.shape[:2]
        self._scale(oh, ow)
        masked = bgr.copy()
        masked[mask < 128] = 0
        vis = masked.copy()
        if bbox:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 100, 0), 3)
        for pt, lbl in zip(points, labels):
            c = (0, 255, 0) if lbl == 1 else (0, 0, 255)
            cv2.circle(vis, (int(pt[0]), int(pt[1])), 14, c, -1)
            cv2.circle(vis, (int(pt[0]), int(pt[1])), 18, (255, 255, 255), 2)
        cv2.putText(
            vis, "Accept? ENTER=Yes  ESC=Re-annotate",
            (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 0), 2,
        )
        show = (
            cv2.resize(vis, self.disp_wh, interpolation=cv2.INTER_AREA)
            if self.scale < 1.0 else vis
        )
        wn = "Manual Mask Review"
        cv2.namedWindow(wn, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(wn, self.disp_wh[0], self.disp_wh[1])
        cv2.imshow(wn, show)
        accepted = False
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key in (13, 10):
                accepted = True
                break
            if key == 27:
                break
            try:
                if cv2.getWindowProperty(wn, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)
        return accepted


# =============================================================================
# ARGUMENT PARSER  (Issue 13: project-specific defaults)
# =============================================================================

def create_argument_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            f"SAM2 Human Body Masking Pipeline v{__version__}\n"
            f"Project: Low-Cost RGB-LiDAR 3D Upper Body Reconstruction\n"
            f"GPU: NVIDIA RTX A4000 | Dataset: 189 × 3024×4032 iPhone 13"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Project defaults:
  input-images : {DEFAULT_INPUT_DIR}
  output-dir   : {DEFAULT_OUTPUT_DIR}
  sam2-repo    : {DEFAULT_SAM2_REPO}
  yolo-ckpt    : {DEFAULT_YOLO_CHECKPOINT}

Test commands (Issue 14):
  # A. Initialization only:
  python masking.py \\
      --input-images {DEFAULT_INPUT_DIR} \\
      --output-dir {DEFAULT_OUTPUT_DIR} \\
      --initialization-only --disable-component-selector \\
      --enable-visualization --device cuda

  # B. 10-frame test:
  python masking.py \\
      --input-images {DEFAULT_INPUT_DIR} \\
      --output-dir {DEFAULT_OUTPUT_DIR} \\
      --max-output-frames 10 --disable-component-selector \\
      --enable-visualization --device cuda

  # C. Full 189-frame run:
  python masking.py \\
      --input-images {DEFAULT_INPUT_DIR} \\
      --output-dir {DEFAULT_OUTPUT_DIR} \\
      --disable-component-selector \\
      --enable-visualization --device cuda
        """,
    )

    io = p.add_argument_group("I/O")
    io.add_argument("--input-images", type=Path, default=DEFAULT_INPUT_DIR)
    io.add_argument("--output-dir",   type=Path, default=DEFAULT_OUTPUT_DIR)

    s2 = p.add_argument_group("SAM2")
    s2.add_argument("--sam2-repo",       type=Path, default=DEFAULT_SAM2_REPO)
    s2.add_argument("--sam2-checkpoint", type=Path)
    s2.add_argument("--sam2-config",     type=str)

    yl = p.add_argument_group("YOLO")
    yl.add_argument("--yolo-checkpoint",       type=Path,  default=DEFAULT_YOLO_CHECKPOINT)
    yl.add_argument("--yolo-confidence",       type=float, default=DEFAULT_YOLO_CONFIDENCE_THRESHOLD)
    yl.add_argument("--yolo-min-confidence",   type=float, default=DEFAULT_YOLO_MIN_CONFIDENCE)
    yl.add_argument("--yolo-init-frames",      type=int,   default=DEFAULT_INIT_SEARCH_FRAMES)
    yl.add_argument("--yolo-min-area",         type=float, default=DEFAULT_BBOX_MIN_AREA_RATIO)
    yl.add_argument("--yolo-max-area",         type=float, default=DEFAULT_BBOX_MAX_AREA_RATIO)
    yl.add_argument("--yolo-max-center-dist",  type=float, default=DEFAULT_MAX_CENTER_DISTANCE)

    dv = p.add_argument_group("Device")
    dv.add_argument("--device", type=str, choices=["cuda", "cpu"],
                    default="cuda" if torch.cuda.is_available() else "cpu")
    dv.add_argument("--cpu-offload",          action="store_true")
    dv.add_argument("--gpu-memory-threshold", type=float, default=0.85)

    ou = p.add_argument_group("Output")
    ou.add_argument("--save-rgba",            action="store_true")
    ou.add_argument("--save-npz",             action="store_true")
    ou.add_argument("--enable-visualization", action="store_true")

    pm = p.add_argument_group("Prompt mode")
    pm.add_argument("--prompt-mode",    type=str, choices=["auto", "manual"], default="auto")
    pm.add_argument("--display-width",  type=int, default=DEFAULT_DISPLAY_WIDTH)
    pm.add_argument("--display-height", type=int, default=DEFAULT_DISPLAY_HEIGHT)

    pr = p.add_argument_group("Processing")
    pr.add_argument("--disable-edge-refinement",         action="store_true")
    pr.add_argument("--min-keyframe-interval",           type=int,   default=10)
    pr.add_argument("--max-keyframe-interval",           type=int,   default=40)
    pr.add_argument("--temporal-window",                 type=int,   default=5)
    pr.add_argument("--disable-component-selector",      action="store_true",
                    help="Pass raw SAM2 mask through unchanged (recommended for testing)")
    pr.add_argument("--min-secondary-component-ratio",   type=float, default=DEFAULT_MIN_SECONDARY_COMP_RATIO)
    pr.add_argument("--max-component-centroid-distance", type=float, default=DEFAULT_MAX_COMP_CENTROID_DIST)

    vl = p.add_argument_group("Initialization validation")
    vl.add_argument("--max-init-attempts",         type=int,   default=DEFAULT_MAX_INIT_ATTEMPTS)
    vl.add_argument("--min-box-coverage",          type=float, default=DEFAULT_MIN_BOX_COVERAGE)
    vl.add_argument("--max-box-coverage",          type=float, default=DEFAULT_MAX_BOX_COVERAGE)
    vl.add_argument("--min-inside-box-precision",  type=float, default=DEFAULT_MIN_INSIDE_BOX_PRECISION)
    vl.add_argument("--max-outside-box-ratio",     type=float, default=DEFAULT_MAX_OUTSIDE_BOX_RATIO)
    vl.add_argument("--min-vertical-coverage",     type=float, default=DEFAULT_MIN_VERTICAL_COVERAGE)
    vl.add_argument("--min-horizontal-coverage",   type=float, default=DEFAULT_MIN_HORIZONTAL_COVERAGE)
    vl.add_argument("--max-top-gap",               type=float, default=DEFAULT_MAX_TOP_GAP)
    vl.add_argument("--max-bottom-gap",            type=float, default=DEFAULT_MAX_BOTTOM_GAP)
    vl.add_argument("--min-mask-image-ratio",      type=float, default=DEFAULT_MIN_MASK_IMAGE_RATIO)
    vl.add_argument("--max-mask-image-ratio",      type=float, default=DEFAULT_MAX_MASK_IMAGE_RATIO)
    vl.add_argument("--max-head-band-occupancy",   type=float, default=DEFAULT_MAX_HEAD_BAND_OCCUPANCY)
    vl.add_argument("--min-torso-band-occupancy",  type=float, default=DEFAULT_MIN_TORSO_BAND_OCCUPANCY)
    vl.add_argument("--max-lower-band-occupancy",  type=float, default=DEFAULT_MAX_LOWER_BAND_OCCUPANCY)

    td = p.add_argument_group("Test / debug")
    td.add_argument("--initialization-only", action="store_true",
                    help="Run initialization only; skip propagation")
    td.add_argument(
        "--max-output-frames", type=int, default=None,
        help=(
            "Propagate and save a balanced window of N frames centred "
            "on the accepted init frame. Initialization still searches "
            "across all 189 images."
        ),
    )

    return p


def args_to_config(args: argparse.Namespace) -> Config:
    cfg                                  = Config()
    cfg.input_image_dir                  = args.input_images
    cfg.output_dir                       = args.output_dir
    cfg.sam2_repo_path                   = args.sam2_repo
    if getattr(args, "sam2_checkpoint", None):
        cfg.sam2_checkpoint              = args.sam2_checkpoint
    if getattr(args, "sam2_config", None):
        cfg.sam2_config_name             = args.sam2_config
    cfg.device                           = args.device
    cfg.gpu_memory_threshold             = args.gpu_memory_threshold
    cfg.offload_to_cpu                   = args.cpu_offload
    cfg.yolo_checkpoint                  = args.yolo_checkpoint
    cfg.yolo_confidence_threshold        = args.yolo_confidence
    cfg.yolo_min_confidence              = args.yolo_min_confidence
    cfg.yolo_init_search_frames          = args.yolo_init_frames
    cfg.yolo_bbox_min_area_ratio         = args.yolo_min_area
    cfg.yolo_bbox_max_area_ratio         = args.yolo_max_area
    cfg.yolo_max_center_distance         = args.yolo_max_center_dist
    cfg.save_rgba                        = args.save_rgba
    cfg.save_npz                         = args.save_npz
    cfg.enable_visualization             = args.enable_visualization
    cfg.prompt_mode = (
        PromptMode.AUTO if args.prompt_mode == "auto" else PromptMode.MANUAL
    )
    cfg.display_max_width                = args.display_width
    cfg.display_max_height               = args.display_height
    cfg.enable_edge_refinement           = not args.disable_edge_refinement
    cfg.min_keyframe_interval            = args.min_keyframe_interval
    cfg.max_keyframe_interval            = args.max_keyframe_interval
    cfg.temporal_window_size             = args.temporal_window
    cfg.disable_component_selector       = args.disable_component_selector
    cfg.min_secondary_component_ratio    = args.min_secondary_component_ratio
    cfg.max_component_centroid_distance  = args.max_component_centroid_distance
    cfg.max_init_attempts                = args.max_init_attempts
    cfg.min_box_coverage                 = args.min_box_coverage
    cfg.max_box_coverage                 = args.max_box_coverage
    cfg.min_inside_box_precision         = args.min_inside_box_precision
    cfg.max_outside_box_ratio            = args.max_outside_box_ratio
    cfg.min_vertical_coverage            = args.min_vertical_coverage
    cfg.min_horizontal_coverage          = args.min_horizontal_coverage
    cfg.max_top_gap                      = args.max_top_gap
    cfg.max_bottom_gap                   = args.max_bottom_gap
    cfg.min_mask_image_ratio             = args.min_mask_image_ratio
    cfg.max_mask_image_ratio             = args.max_mask_image_ratio
    cfg.max_head_band_occupancy          = args.max_head_band_occupancy
    cfg.min_torso_band_occupancy         = args.min_torso_band_occupancy
    cfg.max_lower_band_occupancy         = args.max_lower_band_occupancy
    cfg.initialization_only              = args.initialization_only
    cfg.max_output_frames                = args.max_output_frames
    return cfg


# =============================================================================
# SAVE ONE OUTPUT FRAME  (Issue 9)
# =============================================================================

def save_frame_outputs(
    out_idx:      int,
    valid_images: List[Path],
    image_loader: ImageLoader,
    processed:    np.ndarray,
    diag:         FrameDiagnostics,
    output_mgr:   OutputManager,
    cfg:          Config,
    logger:       logging.Logger,
    raw_mask:     Optional[np.ndarray] = None,
) -> bool:
    """
    Save mask, masked_image, metadata (required) and optional rgba/npz/viz.
    Returns True only when all required outputs succeed.
    Issue 9: per-frame failure is recorded in output_mgr.failed_save_indices.
    """
    stem     = valid_images[out_idx].stem
    img_name = valid_images[out_idx].name
    bgr      = image_loader.load_bgr(valid_images[out_idx])
    if bgr is None:
        logger.error(f"  Frame {out_idx}: cannot reload for saving")
        output_mgr._record_fail(out_idx, "mask")
        output_mgr._record_fail(out_idx, "masked_image")
        output_mgr._record_fail(out_idx, "metadata")
        return False

    ok_mask  = output_mgr.save_mask(processed, stem, frame_idx=out_idx)
    ok_img   = output_mgr.save_masked_image(bgr, processed, img_name, frame_idx=out_idx)

    meta: Dict[str, Any] = {
        "frame_index":            diag.frame_index,
        "filename":               diag.filename,
        "direction":              diag.direction,
        "area_ratio":             diag.area_ratio,
        "centroid":               diag.centroid,
        "quality_score":          diag.quality_score,
        "reconstruction_score":   diag.reconstruction_score,
        "temporal_stability":     diag.temporal_stability,
        "sift_before":            diag.sift_before,
        "sift_after":             diag.sift_after,
        "sift_retention":         diag.sift_retention,
        "combined_retention":     diag.combined_retention,
        "fg_confidence":          diag.fg_confidence,
        "morphology_level":       diag.morphology_level,
        "edge_refinement_applied": diag.edge_refinement_applied,
        "iou_with_previous":      diag.iou_with_previous,
        "flags":                  diag.flags,
        "is_valid":               diag.is_valid,
        "prop_passed":            diag.prop_passed,
        "prop_rejection_reason":  diag.prop_rejection_reason,
        "prop_area_change_ratio": diag.prop_area_change_ratio,
        "prop_iou_with_prev":     diag.prop_iou_with_prev,
        "prop_centroid_shift":    diag.prop_centroid_shift,
        "prop_vertical_coverage": diag.prop_vertical_coverage,
        "prop_horizontal_coverage": diag.prop_horizontal_coverage,
        "prop_top_gap":           diag.prop_top_gap,
        "prop_bottom_gap":        diag.prop_bottom_gap,
        "prop_area_vs_init":      diag.prop_area_vs_init,
        "gpu_memory_mb":          diag.gpu_memory_mb,
        "processing_time_ms":     diag.processing_time_ms,
    }
    ok_meta = output_mgr.save_metadata(meta, stem, frame_idx=out_idx)

    # Optional outputs
    if cfg.save_rgba:
        output_mgr.save_rgba(bgr, processed, stem, frame_idx=out_idx)
    if cfg.save_npz:
        output_mgr.save_npz(processed, stem, frame_idx=out_idx)
    if cfg.enable_visualization and raw_mask is not None:
        viz = make_propagation_overlay(bgr, raw_mask, processed, diag)
        output_mgr.save_debug_viz(viz, stem)

    required_ok = ok_mask and ok_img and ok_meta
    if not required_ok:
        logger.error(
            f"  Frame {out_idx}: required save failed "
            f"(mask={ok_mask}, img={ok_img}, meta={ok_meta})"
        )
    return required_ok


# =============================================================================
# PROPAGATION  (Issue 10: forward_transitions / backward_transitions)
# =============================================================================

def run_propagation(
    sam2:               SAM2VideoPredictor,
    valid_images:       List[Path],
    image_loader:       ImageLoader,
    output_mgr:         OutputManager,
    component_selector: ComponentSelector,
    feature_analyzer:   FeatureAnalyzer,
    morphology:         MorphologyPipeline,
    edge_refiner:       EdgeRefiner,
    quality_scorer:     QualityScorer,
    temporal_buffer:    TemporalHistoryBuffer,
    memory_mgr:         MemoryManager,
    accepted_mask:      np.ndarray,
    init_frame_idx:     int,
    save_range:         List[int],
    img_h:              int,
    img_w:              int,
    cfg:                Config,
    logger:             logging.Logger,
) -> Tuple[List[int], List[FrameDiagnostics]]:
    """
    Issue 10: uses explicit forward_transitions and backward_transitions.
    Propagates forward then backward from init_frame_idx.
    Only saves frames whose index is in save_range.
    Returns (saved_indices, all_diagnostics).
    """
    total_images   = len(valid_images)
    saved_indices: List[int]           = []
    all_diags:    List[FrameDiagnostics] = []

    # Determine actual forward/backward stop indices
    fwd_stop = max(save_range) if save_range else init_frame_idx
    bwd_stop = min(save_range) if save_range else init_frame_idx

    # Issue 10: explicit transition counts
    forward_transitions  = fwd_stop - init_frame_idx
    backward_transitions = init_frame_idx - bwd_stop

    logger.info("\n" + "=" * 60)
    logger.info("PROPAGATION")
    logger.info("=" * 60)
    logger.info(f"  init_frame_idx      : {init_frame_idx}")
    logger.info(f"  save_range          : [{bwd_stop}, {fwd_stop}]  ({len(save_range)} frames)")
    logger.info(f"  forward_transitions : {forward_transitions}")
    logger.info(f"  backward_transitions: {backward_transitions}")

    # --- FORWARD PASS ---
    prev_mask_fwd: Optional[np.ndarray] = accepted_mask.copy()
    temporal_buffer.clear()

    if forward_transitions >= 0:
        # max_frame_num_to_track = number of frames SAM2 moves FROM start frame
        fwd_max = forward_transitions
        logger.info(
            f"\n  [FORWARD] start={init_frame_idx}  "
            f"max_frame_num_to_track={fwd_max}  stop≤{fwd_stop}"
        )
        returned_fwd: List[int] = []

        try:
            for frame_idx_sam2, obj_ids_raw, logits_raw in sam2.propagate(
                start=init_frame_idx,
                max_frames=fwd_max if fwd_max > 0 else None,
                reverse=False,
            ):
                if frame_idx_sam2 is None:
                    continue
                out_idx = int(frame_idx_sam2)
                returned_fwd.append(out_idx)

                if out_idx not in save_range:
                    continue

                processed, diag, raw_mask = process_single_frame(
                    out_idx=out_idx,
                    valid_images=valid_images,
                    image_loader=image_loader,
                    obj_ids_raw=obj_ids_raw,
                    logits_raw=logits_raw,
                    obj_id=sam2.obj_id,
                    img_h=img_h,
                    img_w=img_w,
                    prev_mask=prev_mask_fwd,
                    accepted_mask=accepted_mask,
                    temporal_buffer=temporal_buffer,
                    component_selector=component_selector,
                    feature_analyzer=feature_analyzer,
                    morphology=morphology,
                    edge_refiner=edge_refiner,
                    quality_scorer=quality_scorer,
                    cfg=cfg,
                    memory_mgr=memory_mgr,
                    direction="forward",
                    logger=logger,
                )

                if diag is not None:
                    all_diags.append(diag)

                # Issue 5: only update prev_mask when validation passed
                if processed is not None:
                    ok = save_frame_outputs(
                        out_idx, valid_images, image_loader,
                        processed, diag, output_mgr, cfg, logger, raw_mask,
                    )
                    if ok:
                        saved_indices.append(out_idx)
                    prev_mask_fwd = processed.copy()
                    logger.info(
                        f"  [FWD] frame={out_idx}  "
                        f"Q={diag.quality_score:.3f}  "
                        f"saved={ok}"
                    )
                else:
                    logger.warning(
                        f"  [FWD] frame={out_idx}: mask rejected, "
                        f"prev_mask unchanged"
                    )

                memory_mgr.maybe_clear_cache()

        except Exception as exc:
            logger.error(f"  Forward propagation error: {exc}")
            logger.debug(traceback.format_exc())

        logger.info(
            f"  [FORWARD] returned frames: {returned_fwd}"
        )

    # --- BACKWARD PASS ---
    prev_mask_bwd: Optional[np.ndarray] = accepted_mask.copy()
    temporal_buffer.clear()

    if backward_transitions > 0:
        bwd_max = backward_transitions
        logger.info(
            f"\n  [BACKWARD] start={init_frame_idx}  "
            f"max_frame_num_to_track={bwd_max}  stop≥{bwd_stop}"
        )
        returned_bwd: List[int] = []

        try:
            for frame_idx_sam2, obj_ids_raw, logits_raw in sam2.propagate(
                start=init_frame_idx,
                max_frames=bwd_max,
                reverse=True,
            ):
                if frame_idx_sam2 is None:
                    continue
                out_idx = int(frame_idx_sam2)
                returned_bwd.append(out_idx)

                if out_idx not in save_range:
                    continue
                if out_idx in saved_indices:
                    # Already saved in forward pass (init frame)
                    continue

                processed, diag, raw_mask = process_single_frame(
                    out_idx=out_idx,
                    valid_images=valid_images,
                    image_loader=image_loader,
                    obj_ids_raw=obj_ids_raw,
                    logits_raw=logits_raw,
                    obj_id=sam2.obj_id,
                    img_h=img_h,
                    img_w=img_w,
                    prev_mask=prev_mask_bwd,
                    accepted_mask=accepted_mask,
                    temporal_buffer=temporal_buffer,
                    component_selector=component_selector,
                    feature_analyzer=feature_analyzer,
                    morphology=morphology,
                    edge_refiner=edge_refiner,
                    quality_scorer=quality_scorer,
                    cfg=cfg,
                    memory_mgr=memory_mgr,
                    direction="backward",
                    logger=logger,
                )

                if diag is not None:
                    all_diags.append(diag)

                if processed is not None:
                    ok = save_frame_outputs(
                        out_idx, valid_images, image_loader,
                        processed, diag, output_mgr, cfg, logger, raw_mask,
                    )
                    if ok:
                        saved_indices.append(out_idx)
                    prev_mask_bwd = processed.copy()
                    logger.info(
                        f"  [BWD] frame={out_idx}  "
                        f"Q={diag.quality_score:.3f}  "
                        f"saved={ok}"
                    )
                else:
                    logger.warning(
                        f"  [BWD] frame={out_idx}: mask rejected, "
                        f"prev_mask unchanged"
                    )

                memory_mgr.maybe_clear_cache()

        except Exception as exc:
            logger.error(f"  Backward propagation error: {exc}")
            logger.debug(traceback.format_exc())

        logger.info(f"  [BACKWARD] returned frames: {returned_bwd}")

    # Save init frame itself (using accepted_mask)
    if init_frame_idx in save_range and init_frame_idx not in saved_indices:
        logger.info(f"\n  Saving init frame {init_frame_idx} with accepted_mask")
        bgr_init = image_loader.load_bgr(valid_images[init_frame_idx])
        if bgr_init is not None:
            init_diag = FrameDiagnostics(
                frame_index=init_frame_idx,
                filename=valid_images[init_frame_idx].name,
                direction="init",
                prop_passed=True,
                quality_score=1.0,
                reconstruction_score=1.0,
                is_valid=True,
            )
            ok = save_frame_outputs(
                init_frame_idx, valid_images, image_loader,
                accepted_mask, init_diag, output_mgr, cfg, logger, accepted_mask,
            )
            if ok:
                saved_indices.append(init_frame_idx)
            all_diags.append(init_diag)

    return saved_indices, all_diags


# =============================================================================
# MAIN
# =============================================================================

def main() -> int:
    parser = create_argument_parser()
    args   = parser.parse_args()
    cfg    = args_to_config(args)

    errors = cfg.validate()
    if errors:
        print("Configuration errors:")
        for e in errors:
            print(f"  - {e}")
        return 1

    pl     = PipelineLogger(cfg.output_dir)
    logger = pl.setup()
    pl.log_config(cfg)
    pl.log_system_info()

    output_mgr   = OutputManager(cfg.output_dir, logger)
    output_mgr.setup_directories(cfg)
    memory_mgr   = MemoryManager(cfg.gpu_memory_threshold, logger)
    image_loader = ImageLoader(logger)

    # ---- Images ----
    logger.info("\nLoading images ...")
    all_images = image_loader.get_sorted_images(cfg.input_image_dir)
    if not all_images:
        logger.error(
            f"No images found in {cfg.input_image_dir}\n"
            f"Expected ~{DATASET_N_IMAGES} iPhone 13 images"
        )
        return 1

    valid_images, invalid = image_loader.validate_images(all_images)
    if invalid:
        logger.warning(f"Skipping {len(invalid)} invalid images")
    if not valid_images:
        logger.error("No valid images")
        return 1

    total_images = len(valid_images)
    logger.info(
        f"Valid images: {total_images} "
        f"(expected {DATASET_N_IMAGES} for full dataset)"
    )

    # ---- First image dimensions ----
    first_bgr = image_loader.load_bgr(valid_images[0])
    if first_bgr is None:
        logger.error("Cannot load first image to determine resolution")
        return 1
    img_h, img_w = first_bgr.shape[:2]
    logger.info(f"Image resolution: {img_w}×{img_h}")

    # ---- Components ----
    feature_analyzer   = FeatureAnalyzer()
    temporal_buffer    = TemporalHistoryBuffer(cfg.temporal_window_size, cfg.ema_alpha)
    component_selector = ComponentSelector(
        disabled=cfg.disable_component_selector,
        min_secondary_ratio=cfg.min_secondary_component_ratio,
        max_centroid_distance=cfg.max_component_centroid_distance,
        logger=logger,
    )
    morphology     = MorphologyPipeline(feature_analyzer)
    edge_refiner   = EdgeRefiner()
    quality_scorer = QualityScorer()

    t0 = time.perf_counter()

    # ---- YOLO ----
    yolo_detector: Optional[YOLOPersonDetector] = None
    try:
        yolo_detector = YOLOPersonDetector(
            checkpoint_path      = cfg.yolo_checkpoint,
            device               = cfg.device,
            confidence_threshold = cfg.yolo_confidence_threshold,
            min_confidence       = cfg.yolo_min_confidence,
            min_area_ratio       = cfg.yolo_bbox_min_area_ratio,
            max_area_ratio       = cfg.yolo_bbox_max_area_ratio,
            max_center_distance  = cfg.yolo_max_center_distance,
            logger               = logger,
        )
    except Exception as exc:
        logger.error(f"YOLO load failed: {exc}")
        if cfg.prompt_mode == PromptMode.AUTO:
            cfg.prompt_mode = PromptMode.MANUAL

    # ---- SAM2 ----
    logger.info("\nLoading SAM2 ...")
    try:
        sam2 = SAM2VideoPredictor(cfg, logger)
    except Exception as exc:
        logger.error(f"SAM2 load failed: {exc}")
        return 1

    # ---- Symlinks ----
    frame_dir, idx_map = create_frame_symlinks(valid_images)

    def cleanup() -> None:
        cleanup_frame_symlinks(frame_dir)
        memory_mgr.force_clear()

    atexit.register(cleanup)

    try:
        sam2.init_video(frame_dir)

        # ==================================================================
        # INITIALIZATION
        # ==================================================================
        logger.info("\n" + "=" * 60)
        logger.info("INITIALIZATION")
        logger.info("=" * 60)

        accepted_mask:   Optional[np.ndarray]              = None
        init_frame_idx:  int                               = 0
        yolo_bbox:       Optional[Tuple[int, int, int, int]] = None
        accepted_points: Optional[np.ndarray]              = None
        accepted_labels: Optional[np.ndarray]              = None
        init_success     = False
        last_auto_mask:  Optional[np.ndarray]              = None

        if cfg.prompt_mode == PromptMode.AUTO and yolo_detector is not None:
            init_result = yolo_detector.find_best_initialization_frame(
                valid_images, image_loader,
                n_search=cfg.yolo_init_search_frames,
            )
            if init_result.success:
                component_selector.set_yolo_bbox(init_result.bbox)
                (
                    init_success, accepted_mask, init_frame_idx,
                    yolo_bbox, accepted_points, accepted_labels,
                ) = run_initialization(
                    sam2, init_result, valid_images,
                    image_loader, output_mgr, cfg, logger,
                )
                if init_success:
                    component_selector.set_yolo_bbox(yolo_bbox)
                else:
                    logger.warning("All automatic attempts failed → manual mode")
                    cfg.prompt_mode = PromptMode.MANUAL
            else:
                logger.warning(f"YOLO search: {init_result.message}")
                cfg.prompt_mode = PromptMode.MANUAL

        # ---- Manual fallback ----
        if cfg.prompt_mode == PromptMode.MANUAL and not init_success:
            logger.info("\nMANUAL ANNOTATION MODE")
            man_bgr = image_loader.load_bgr(valid_images[0])
            if man_bgr is None:
                logger.error("Cannot load first image for manual mode")
                return 1
            man_rgb = cv2.cvtColor(man_bgr, cv2.COLOR_BGR2RGB)
            gui = InteractivePromptGUI(
                cfg.display_max_width, cfg.display_max_height, logger
            )

            for _attempt in range(5):
                pts, lbls, accepted_click = gui.collect_prompts(
                    man_rgb, valid_images[0].name, 0,
                    hint_mask=last_auto_mask, hint_bbox=yolo_bbox,
                )
                if not accepted_click or len(pts) == 0:
                    logger.error("No points collected; exiting.")
                    return 1

                sam2.reset_state()
                try:
                    prompt_out = sam2.add_prompts(
                        frame_idx=0,
                        points=pts,
                        labels=lbls,
                        box=None,
                        image_hw=(img_h, img_w),
                    )
                except (RuntimeError, ValueError) as exc:
                    logger.error(f"  Manual SAM2 prompt failed: {exc}")
                    continue

                man_mask = extract_initial_mask(
                    prompt_out, img_h, img_w, sam2.obj_id, logger
                )
                last_auto_mask = man_mask

                if man_mask is None:
                    logger.warning("  Mask extraction returned None; retrying")
                    continue

                review_ok = gui.show_mask_and_ask(
                    man_bgr, man_mask, pts, lbls, yolo_bbox,
                    valid_images[0].name,
                )
                if review_ok:
                    accepted_mask    = man_mask
                    init_frame_idx   = 0
                    accepted_points  = pts
                    accepted_labels  = lbls
                    init_success     = True
                    logger.info("  Manual annotation accepted.")
                    break
                else:
                    logger.info("  Re-annotating ...")
                    sam2.reset_state()

        if not init_success or accepted_mask is None:
            logger.error("Initialization failed. Cannot proceed.")
            return 1

        logger.info(
            f"\nInitialization complete: frame={init_frame_idx}  "
            f"mask_fg={int(np.sum(accepted_mask > 127))}"
        )

        # Save init frame mask as debug artifact
        output_mgr.save_init_image(accepted_mask, "accepted_init_mask", "png")

        # ==================================================================
        # INITIALIZATION ONLY MODE
        # ==================================================================
        if cfg.initialization_only:
            elapsed = time.perf_counter() - t0
            logger.info(
                f"\nInitialization-only mode: done in {elapsed:.1f}s. "
                f"Inspect debug_initialization/ for artifacts."
            )
            return 0

        # ==================================================================
        # BUILD SAVE RANGE
        # ==================================================================
        if cfg.max_output_frames is not None:
            half     = cfg.max_output_frames // 2
            raw_fwd  = min(init_frame_idx + half,       total_images - 1)
            raw_bwd  = max(init_frame_idx - half,       0)
            # Adjust if we hit a boundary
            fwd_avail = raw_fwd - init_frame_idx
            bwd_avail = init_frame_idx - raw_bwd
            extra     = cfg.max_output_frames - (fwd_avail + bwd_avail + 1)
            if extra > 0:
                # extend whichever direction has room
                add_fwd = min(extra, total_images - 1 - raw_fwd)
                raw_fwd += add_fwd
                extra   -= add_fwd
                add_bwd = min(extra, raw_bwd)
                raw_bwd -= add_bwd
            save_range = list(range(raw_bwd, raw_fwd + 1))
            # Trim to exactly max_output_frames
            if len(save_range) > cfg.max_output_frames:
                save_range = save_range[:cfg.max_output_frames]
        else:
            save_range = list(range(total_images))

        logger.info(
            f"\nSave range: {len(save_range)} frames  "
            f"[{min(save_range)}, {max(save_range)}]"
        )

        # ==================================================================
        # PROPAGATION
        # ==================================================================
        saved_indices, all_diags = run_propagation(
            sam2               = sam2,
            valid_images       = valid_images,
            image_loader       = image_loader,
            output_mgr         = output_mgr,
            component_selector = component_selector,
            feature_analyzer   = feature_analyzer,
            morphology         = morphology,
            edge_refiner       = edge_refiner,
            quality_scorer     = quality_scorer,
            temporal_buffer    = temporal_buffer,
            memory_mgr         = memory_mgr,
            accepted_mask      = accepted_mask,
            init_frame_idx     = init_frame_idx,
            save_range         = save_range,
            img_h              = img_h,
            img_w              = img_w,
            cfg                = cfg,
            logger             = logger,
        )

        # ==================================================================
        # OUTPUT COMPLETENESS CHECK  (Issue 8)
        # ==================================================================
        elapsed        = time.perf_counter() - t0
        expected_count = len(save_range)
        actual_count   = len(saved_indices)
        missing        = sorted(set(save_range) - set(saved_indices))
        write_errors   = output_mgr.get_write_errors()

        logger.info("\n" + "=" * 60)
        logger.info("SUMMARY")
        logger.info("=" * 60)
        logger.info(f"  Total time        : {elapsed:.1f}s")
        logger.info(f"  Expected frames   : {expected_count}")
        logger.info(f"  Saved frames      : {actual_count}")
        logger.info(f"  Masks saved       : {output_mgr.masks_saved}")
        logger.info(f"  Images saved      : {output_mgr.images_saved}")
        logger.info(f"  Missing frames    : {len(missing)}")
        logger.info(f"  Write errors      : {len(write_errors)}")

        if output_mgr.failed_save_indices:
            logger.error(
                f"  Per-frame failures: {dict(list(output_mgr.failed_save_indices.items())[:10])}"
            )

        # Manifest
        filenames = [valid_images[i].name for i in sorted(saved_indices)]
        manifest  = build_manifest(
            [d for d in all_diags if d.frame_index in set(saved_indices)],
            filenames,
            elapsed,
            cfg,
        )
        output_mgr.save_manifest(manifest)

        # Issue 8: non-zero exit on completeness failure
        if actual_count != expected_count or write_errors or output_mgr.failed_save_indices:
            if actual_count != expected_count:
                logger.error(
                    f"OUTPUT COMPLETENESS FAILURE: "
                    f"saved {actual_count} of {expected_count} required frames"
                )
                if missing:
                    logger.error(f"Missing frame indices: {missing[:30]}")
            if write_errors:
                logger.error(f"Write errors ({len(write_errors)}):")
                for path, err in write_errors[:10]:
                    logger.error(f"  {path}: {err}")
            return 1

        # Issue 8: only log COLMAP message on full success
        logger.info("\n" + "=" * 60)
        logger.info("SUCCESS")
        logger.info("=" * 60)
        logger.info(f"  {actual_count} masks and masked images saved.")
        logger.info(f"  Output: {cfg.output_dir}")
        logger.info(
            "  Ready for COLMAP reconstruction and 3D Gaussian Splatting."
        )
        return 0

    except KeyboardInterrupt:
        logger.info("\nInterrupted by user.")
        return 130
    except Exception as exc:
        logger.error(f"Fatal error: {exc}")
        logger.debug(traceback.format_exc())
        return 1
    finally:
        cleanup()


if __name__ == "__main__":
    sys.exit(main())
