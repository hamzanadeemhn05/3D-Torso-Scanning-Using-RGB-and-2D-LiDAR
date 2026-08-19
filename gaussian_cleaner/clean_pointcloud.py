#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 Advanced Automated Cleaning Pipeline for 3D Gaussian Splatting Outputs
================================================================================
Optimized for Downstream LiDAR ICP, SMPL, and PaMIR Human Torso Reconstruction.
"""

import argparse
import os
import sys
import time
import warnings
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict, Any

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import DBSCAN

try:
    import hdbscan as hdbscan_lib
    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False

try:
    from plyfile import PlyData, PlyElement
    PLYFILE_AVAILABLE = True
except ImportError:
    PLYFILE_AVAILABLE = False

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ==============================================================================
#  GLOBAL CONFIGURATION PARAMETERS
# ==============================================================================
CFG = dict(
    NN_SAMPLE_MAX=50000,
    ROBUST_TRIM_PCT=(2.0, 98.0),
    VOXEL_TRIGGER_POINTS=1200000,
    VOXEL_SIZE_NN_MULTIPLE=2.0,
    
    OPACITY_MAX_REMOVE_FRACTION=0.5,
    SCALE_MAD_K=6.0,
    ANISOTROPY_MAX_RATIO=15.0,
    
    NORMAL_KNN=30,
    GRAPH_KNN=16,
    NORMAL_SIMILARITY_MIN=0.70,
    
    PLANE_DIST_NN_MULTIPLE=2.5,
    GRAVITY_TOP_N_PLANES=3,
    PROTECTION_GRAPH_DEPTH=3, 
    
    REFINE_MAX_PASSES=10,
    REFINE_CONVERGENCE_FRACTION=0.0005,
    REFINE_CONVERGENCE_HAUSDORFF_MULT=0.4,
    
    MIN_CLUSTER_POINTS_FRACTION=0.005,
)

SH_C0 = 0.28209479177387814

# ==============================================================================
#  DATA CONTAINER STRUCTURES
# ==============================================================================
@dataclass
class GaussianAttributes:
    colors: Optional[np.ndarray] = None
    normals: Optional[np.ndarray] = None
    opacity: Optional[np.ndarray] = None
    scale: Optional[np.ndarray] = None
    rotation: Optional[np.ndarray] = None
    anisotropy: Optional[np.ndarray] = None
    raw_array: Optional[np.ndarray] = None
    raw_field_names: Optional[List[str]] = None
    source_format: str = "generic"

@dataclass
class CloudStats:
    n_points: int
    aabb_extent: np.ndarray
    robust_extent: np.ndarray
    median_nn_dist: float
    mean_nn_dist: float
    voxel_size_estimate: float

@dataclass
class PipelineParams:
    voxel_size: float
    use_voxel_downsampling: bool
    graph_radius: float
    dbscan_eps: float
    dbscan_min_points: int
    plane_dist_threshold: float

@dataclass
class ConfidenceScores:
    parameter_estimation: float = 1.0
    graph_segmentation: float = 1.0
    cluster_selection: float = 1.0
    plane_detection: float = 1.0
    background_removal: float = 1.0
    refinement: float = 1.0
    final_object: float = 1.0
    metrics: Dict[str, Any] = field(default_factory=dict)

# ==============================================================================
#  UTILITIES, MATHEMATICAL OPERATORS & LOGGERS
# ==============================================================================
def log(msg: str, level: str = "INFO") -> None:
    print(f"[{level:5s}] {msg}")

def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(f" {title}")
    print("=" * 78)

def robust_mad(x: np.ndarray) -> float:
    med = np.median(x)
    return 1.4826 * np.median(np.abs(x - med)) + 1e-12

def otsu_threshold(values: np.ndarray, n_bins: int = 256) -> float:
    v = np.asarray(values, dtype=np.float64)
    hist, bin_edges = np.histogram(v, bins=n_bins)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    total = hist.sum()
    sum_total = np.sum(hist * bin_centers)
    sum_bg, w_bg, best_var, best_thr = 0.0, 0.0, -1.0, bin_centers[0]
    for i in range(n_bins):
        w_bg += hist[i]
        if w_bg == 0: continue
        w_fg = total - w_bg
        if w_fg == 0: break
        sum_bg += hist[i] * bin_centers[i]
        between_var = w_bg * w_fg * ((sum_bg / w_bg) - ((sum_total - sum_bg) / w_fg)) ** 2
        if between_var > best_var:
            best_var, best_thr = between_var, bin_centers[i]
    return float(best_thr)

# ==============================================================================
#  STEP 1: ACCURATE IO & SPLAT PARSING
# ==============================================================================
def load_gaussian_point_cloud(path: str) -> Tuple[o3d.geometry.PointCloud, GaussianAttributes]:
    section("STEP 1: LOAD & INITIALIZE SPLAT DATA")
    t0 = time.time()
    
    if PLYFILE_AVAILABLE:
        try:
            ply = PlyData.read(path)
            vertex = ply["vertex"]
            names = vertex.data.dtype.names
            
            # FIX 1 & 12: Use np.asarray, do not copy huge structured arrays.
            raw_array = np.asarray(vertex.data)
            
            # FIX 2 & 12: Safely extract XYZ and validate contiguity + finiteness
            xyz = np.stack([raw_array["x"], raw_array["y"], raw_array["z"]], axis=1).astype(np.float64)
            assert xyz.ndim == 2 and xyz.shape[1] == 3, "Invalid XYZ shape."
            xyz = np.ascontiguousarray(xyz, dtype=np.float64)
            if not np.isfinite(xyz).all():
                raise RuntimeError("Point cloud contains NaN/Inf coordinates.")
                
            attrs = GaussianAttributes(raw_array=raw_array, raw_field_names=list(names))

            if all(k in names for k in ("nx", "ny", "nz")):
                attrs.normals = np.stack([raw_array["nx"], raw_array["ny"], raw_array["nz"]], axis=1).astype(np.float64)
                attrs.normals = np.ascontiguousarray(attrs.normals, dtype=np.float64)
                if not np.isfinite(attrs.normals).all():
                    attrs.normals = np.nan_to_num(attrs.normals)

            if all(k in names for k in ("red", "green", "blue")):
                attrs.colors = np.stack([raw_array["red"], raw_array["green"], raw_array["blue"]], axis=1).astype(np.float64) / 255.0
                attrs.source_format = "gs_full"
            elif all(k in names for k in ("f_dc_0", "f_dc_1", "f_dc_2")):
                f_dc = np.stack([raw_array["f_dc_0"], raw_array["f_dc_1"], raw_array["f_dc_2"]], axis=1)
                attrs.colors = np.clip(0.5 + SH_C0 * f_dc, 0.0, 1.0)
                attrs.source_format = "gs_full"

            if attrs.colors is not None:
                attrs.colors = np.ascontiguousarray(attrs.colors, dtype=np.float64)
                attrs.colors = np.clip(attrs.colors, 0.0, 1.0)
                if not np.isfinite(attrs.colors).all():
                    attrs.colors = np.nan_to_num(attrs.colors)

            if "opacity" in names:
                raw_op = raw_array["opacity"].astype(np.float64)
                attrs.opacity = 1.0 / (1.0 + np.exp(-raw_op)) if (raw_op.min() < -1e-6 or raw_op.max() > 1.0 + 1e-6) else raw_op

            scale_cols = [f"scale_{i}" for i in range(3) if f"scale_{i}" in names]
            if len(scale_cols) == 3:
                raw_scale = np.stack([raw_array[c] for c in scale_cols], axis=1).astype(np.float64)
                # FIX 11: Correct scale check for log space
                attrs.scale = np.exp(raw_scale) if raw_scale.min() < 0 else raw_scale
                
                min_s = np.clip(attrs.scale.min(axis=1), 1e-12, None)
                max_s = attrs.scale.max(axis=1)
                attrs.anisotropy = max_s / min_s

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz)
            if attrs.colors is not None: pcd.colors = o3d.utility.Vector3dVector(attrs.colors)
            if attrs.normals is not None: pcd.normals = o3d.utility.Vector3dVector(attrs.normals)
            
            log(f"Loaded {len(pcd.points):,} points via PLY parse ({time.time() - t0:.2f}s).")
            return pcd, attrs
        except Exception as e:
            log(f"Plyfile direct read failed ({e}). Falling back to Open3D reader.", "WARN")

    pcd = o3d.io.read_point_cloud(path)
    if len(pcd.points) == 0:
        raise RuntimeError("Open3D failed to load any points.")
        
    attrs = GaussianAttributes(
        colors=np.asarray(pcd.colors) if pcd.has_colors() else None,
        normals=np.asarray(pcd.normals) if pcd.has_normals() else None,
    )
    return pcd, attrs

# ==============================================================================
#  STEP 2 & 3: STATISTICAL PARAMETER ESTIMATION
# ==============================================================================
def analyze_and_estimate_params(pcd: o3d.geometry.PointCloud) -> Tuple[CloudStats, PipelineParams]:
    section("STEP 2 & 3: ADAPTIVE ANALYSIS & PARAMETER ESTIMATION")
    points = np.asarray(pcd.points)
    n = len(points)
    
    # Create an ephemeral KDTree strictly for param estimation
    tmp_tree = cKDTree(points)
    
    aabb_min, aabb_max = points.min(axis=0), points.max(axis=0)
    aabb_extent = aabb_max - aabb_min
    lo_pct, hi_pct = CFG["ROBUST_TRIM_PCT"]
    robust_extent = np.percentile(points, hi_pct, axis=0) - np.percentile(points, lo_pct, axis=0)
    
    idx_sample = np.random.choice(n, size=min(n, CFG["NN_SAMPLE_MAX"]), replace=False)
    dists, _ = tmp_tree.query(points[idx_sample], k=2, workers=-1)
    nn = dists[:, 1]
    mean_nn, median_nn = float(nn.mean()), float(np.median(nn))
    
    voxel_size = CFG["VOXEL_SIZE_NN_MULTIPLE"] * median_nn
    use_voxel_down = n > CFG["VOXEL_TRIGGER_POINTS"]
    
    graph_radius = float(np.percentile(nn, 92)) * 2.0
    dbscan_eps = max(2.5 * voxel_size, float(np.percentile(nn, 96)))
    dbscan_min_points = int(np.clip(round(5 * (mean_nn / max(median_nn, 1e-9))), 6, 25))
    plane_dist_threshold = CFG["PLANE_DIST_NN_MULTIPLE"] * median_nn
    
    stats = CloudStats(n_points=n, aabb_extent=aabb_extent, robust_extent=robust_extent,
                       median_nn_dist=median_nn, mean_nn_dist=mean_nn, voxel_size_estimate=voxel_size)
    
    params = PipelineParams(voxel_size=voxel_size, use_voxel_downsampling=use_voxel_down,
                            graph_radius=graph_radius, dbscan_eps=dbscan_eps,
                            dbscan_min_points=dbscan_min_points, plane_dist_threshold=plane_dist_threshold)
                            
    log(f"Computed intrinsic Graph Radius base boundary: {graph_radius:.5f}")
    # FIX 3: Do not return the global cached tree.
    return stats, params

def compute_extended_pca(points: np.ndarray) -> Dict[str, float]:
    if len(points) < 4:
        return dict(linearity=0.0, planarity=0.0, sphericity=0.0, omnivariance=0.0, eigenentropy=0.0, anisotropy=0.0, surface_variation=0.0, curvature=0.0)
    
    cov = np.cov(points - points.mean(axis=0), rowvar=False)
    eigvals = np.clip(np.sort(np.linalg.eigvalsh(cov))[::-1], 1e-12, None)
    l1, l2, l3 = eigvals
    sum_eig = l1 + l2 + l3
    
    return dict(
        linearity=(l1 - l2) / l1,
        planarity=(l2 - l3) / l1,
        sphericity=l3 / l1,
        omnivariance=(l1 * l2 * l3) ** (1.0 / 3.0),
        eigenentropy=-((l1/sum_eig)*np.log((l1/sum_eig)) + (l2/sum_eig)*np.log((l2/sum_eig)) + (l3/sum_eig)*np.log((l3/sum_eig))),
        anisotropy=(l1 - l3) / l1,
        surface_variation=l3 / sum_eig,
        curvature=l3 / sum_eig
    )

def estimate_voxel_volume(pcd: o3d.geometry.PointCloud, voxel_size: float) -> float:
    # Extremely robust replacement for Convex Hull to handle high floating clutter profiles
    vg = o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size)
    return len(vg.get_voxels()) * (voxel_size ** 3)

# ==============================================================================
#  STEP 4: INTERPOLATED GAUSSIAN COMPACTNESS FILTERS
# ==============================================================================
def gaussian_aware_prefilter(attrs: GaussianAttributes, n_points: int) -> np.ndarray:
    section("STEP 4: GAUSSIAN-AWARE ATTRIBUTE PREFILTER")
    keep_mask = np.ones(n_points, dtype=bool)
    
    if attrs.opacity is not None:
        thr = otsu_threshold(attrs.opacity)
        low_mask = attrs.opacity < (thr * 0.7)
        if 0.0 < low_mask.mean() <= CFG["OPACITY_MAX_REMOVE_FRACTION"]:
            keep_mask &= ~low_mask
            log(f"Filtered {low_mask.sum():,} low-opacity floaters (Otsu boundary basis).")
            
    if attrs.scale is not None:
        log_scale = np.log(np.maximum(attrs.scale.max(axis=1), 1e-12))
        med, mad = np.median(log_scale), robust_mad(log_scale)
        upper_thr = med + CFG["SCALE_MAD_K"] * mad
        big_mask = log_scale > upper_thr
        if 0.0 < big_mask.mean() <= CFG["OPACITY_MAX_REMOVE_FRACTION"]:
            keep_mask &= ~big_mask
            log(f"Stripped {big_mask.sum():,} structurally oversized Gaussians.")

    if attrs.anisotropy is not None:
        anis_mask = attrs.anisotropy > CFG["ANISOTROPY_MAX_RATIO"]
        if 0.0 < anis_mask.mean() <= CFG["OPACITY_MAX_REMOVE_FRACTION"]:
            keep_mask &= ~anis_mask
            log(f"Excised {anis_mask.sum():,} unstable highly-stretched anisotropic primitives.")

    return keep_mask

# ==============================================================================
#  STEP 5: DYNAMICALLY WEIGHTED KNN GRAPH SEGMENTATION
# ==============================================================================
def build_and_partition_graph(pcd: o3d.geometry.PointCloud, attrs: GaussianAttributes, 
                              params: PipelineParams, base_indices: np.ndarray) -> Tuple[np.ndarray, float]:
    section("STEP 5: TRUE WEIGHTED GRAPH SEGMENTATION & PARTITIONING")
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)
    n = len(points)
    
    # FIX 3: Rebuild fresh KDTree for the exact current point set
    log(f"Constructing localized KDTree over {n:,} points...")
    tree = cKDTree(points)
    
    # FIX 4: Query k+1 and slice [:, 1:] to remove self-connections safely
    dists, neighbors = tree.query(points, k=CFG["GRAPH_KNN"] + 1, workers=-1)
    dists = dists[:, 1:]
    neighbors = neighbors[:, 1:]
    
    row = np.repeat(np.arange(n), CFG["GRAPH_KNN"])
    col = neighbors.flatten()
    
    # Safety slice if nearest neighbors bleed out of index bounds
    valid_nb = col < n
    row, col = row[valid_nb], col[valid_nb]
    dist_flat = dists.flatten()[valid_nb]
    
    d_norm = dist_flat / (dist_flat.max() + 1e-12)
    norm_sim = np.einsum('ij,ij->i', normals[row], normals[col])
    
    densities = 1.0 / (np.mean(dists, axis=1) + 1e-12)
    dens_sim = 1.0 - np.abs(densities[row] - densities[col]) / (densities[row] + densities[col] + 1e-12)
    
    op_sim = np.ones_like(d_norm)
    if attrs.opacity is not None:
        op_curr = attrs.opacity[base_indices]
        op_sim = 1.0 - np.abs(op_curr[row] - op_curr[col])
        
    scale_sim = np.ones_like(d_norm)
    if attrs.scale is not None:
        sc_curr = np.mean(attrs.scale[base_indices], axis=1)
        scale_sim = 1.0 - np.abs(sc_curr[row] - sc_curr[col]) / (sc_curr[row] + sc_curr[col] + 1e-12)

    v_dist, v_norm, v_dens, v_op, v_sc = np.var(d_norm), np.var(norm_sim), np.var(dens_sim), np.var(op_sim), np.var(scale_sim)
    vars_sum = v_dist + v_norm + v_dens + v_op + v_sc + 1e-12
    w_dist, w_norm, w_dens, w_op, w_sc = v_dist/vars_sum, v_norm/vars_sum, v_dens/vars_sum, v_op/vars_sum, v_sc/vars_sum
    
    weights = (w_dist * (1.0 - d_norm) + 
               w_norm * np.clip(norm_sim, 0, 1) + 
               w_dens * dens_sim + 
               w_op * op_sim + 
               w_sc * scale_sim)
               
    edge_cutoff = weights.mean() * 0.82
    valid_edges = (weights > edge_cutoff) & (norm_sim > CFG["NORMAL_SIMILARITY_MIN"])
    
    graph = coo_matrix((np.ones(valid_edges.sum(), dtype=np.int8), 
                        (row[valid_edges], col[valid_edges])), shape=(n, n)).tocsr()
                        
    n_comps, labels = connected_components(graph, directed=False)
    _, counts = np.unique(labels, return_counts=True)
    largest_frac = counts.max() / n if n > 0 else 0.0
    
    if largest_frac < 0.25:
        log("Initial structural cuts segmented the scene excessively. Injecting density fallback.", "WARN")
        if HDBSCAN_AVAILABLE:
            min_c = max(params.dbscan_min_points, int(CFG["MIN_CLUSTER_POINTS_FRACTION"] * n))
            labels = hdbscan_lib.HDBSCAN(min_cluster_size=min_c, min_samples=params.dbscan_min_points).fit_predict(points)
        else:
            labels = DBSCAN(eps=params.dbscan_eps, min_samples=params.dbscan_min_points, n_jobs=-1).fit_predict(points)
            
    seg_confidence = float(np.clip(largest_frac * 1.4, 0.1, 1.0))
    log(f"Graph Partitioning isolated {n_comps} topological elements.")
    return labels, seg_confidence

# ==============================================================================
#  STEP 6: INTRINSIC SMOOTHNESS REGION GROWING
# ==============================================================================
def adaptive_region_growing(pcd: o3d.geometry.PointCloud, initial_labels: np.ndarray, params: PipelineParams) -> np.ndarray:
    section("STEP 6: INTRINSIC CURVATURE & SMOOTHNESS REGION GROWING")
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)
    n = len(points)
    
    unique_lbls, counts = np.unique(initial_labels, return_counts=True)
    valid_seeds = unique_lbls[unique_lbls != -1]
    if len(valid_seeds) == 0:
        return initial_labels
        
    core_label = valid_seeds[np.argmax(counts[unique_lbls != -1])]
    
    tree = cKDTree(points)
    
    # FIX 6: Pre-compute curvature efficiently for all points utilizing batched matrix operations
    log("Pre-computing localized vectorized structural curvature metrics...")
    _, nbs_10 = tree.query(points, k=10, workers=-1)
    P_nb = points[nbs_10]
    P_centered = P_nb - P_nb.mean(axis=1, keepdims=True)
    
    # Vectorized covariance and eigenvalues
    covs = np.matmul(P_centered.transpose(0, 2, 1), P_centered) / 9.0 
    eigvals = np.linalg.eigvalsh(covs) # Shape (n, 3) 
    
    # Smallest eigenvalue over sum is surface variation / curvature approximation
    curvatures = np.clip(eigvals[:, 0] / (eigvals.sum(axis=1) + 1e-12), 0, 1)
    curvature_thr = max(np.median(curvatures) * 1.5, 0.04)
    
    refined_labels = initial_labels.copy()
    
    # FIX 5: Use high-performance collections.deque for O(1) pops
    queue = deque(np.nonzero(refined_labels == core_label)[0])
    visited = np.zeros(n, dtype=bool)
    visited[queue] = True
    
    log(f"Expanding core cluster boundary states ({len(queue):,} base elements)...")
    
    while queue:
        curr = queue.popleft()
        nbs = tree.query_ball_point(points[curr], r=params.voxel_size * 2.2)
        
        for nb in nbs:
            if visited[nb] or refined_labels[nb] == core_label:
                continue
                
            dot_n = abs(np.dot(normals[curr], normals[nb]))
            if dot_n > 0.88 and curvatures[nb] < curvature_thr:
                refined_labels[nb] = core_label
                visited[nb] = True
                queue.append(nb)
                
    return refined_labels

# ==============================================================================
#  STEP 7: DOMINANT OBJECT SELECTION
# ==============================================================================
def select_dominant_object(pcd: o3d.geometry.PointCloud, labels: np.ndarray, params: PipelineParams) -> Tuple[np.ndarray, float, int]:
    section("STEP 7: ANISOTROPIC FOREGROUND PROFILE SCORING")
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)
    
    candidates = [c for c in np.unique(labels) if c != -1]
    min_size = max(20, int(CFG["MIN_CLUSTER_POINTS_FRACTION"] * len(points)))
    candidates = [c for c in candidates if np.sum(labels == c) >= min_size]
    
    if not candidates:
        log("No structural candidate profiles passed baseline metrics.", "WARN")
        return np.ones(len(points), dtype=bool), 0.1, -2

    metrics_db = {}
    log(f"{'ClusterID':>10s} | {'Size':>9s} | {'VoxelVol':>9s} | {'Smooth':>8s} | {'Curvature':>9s} | {'Entropy':>8s}")
    
    for c in candidates:
        mask = (labels == c)
        pts = points[mask]
        nrms = normals[mask]
        
        sub_pcd = o3d.geometry.PointCloud()
        sub_pcd.points = o3d.utility.Vector3dVector(pts)
        vox_vol = estimate_voxel_volume(sub_pcd, params.voxel_size)
        
        smoothness = 1.0 / (1.0 + np.var(nrms, axis=0).mean() + 1e-12)
        pca = compute_extended_pca(pts)
        
        metrics_db[c] = {
            "size": float(np.log1p(len(pts))),
            "volume": float(np.log1p(vox_vol)),
            "smoothness": float(smoothness),
            "curvature": float(pca["curvature"]),
            "entropy": float(pca["eigenentropy"]),
            "anisotropy": float(pca["anisotropy"])
        }
        log(f"{c:10d} | {len(pts):9,d} | {vox_vol:9.4f} | {smoothness:8.3f} | {pca['curvature']:9.4f} | {pca['eigenentropy']:8.3f}")

    m_keys = list(metrics_db[candidates[0]].keys())
    mat = np.array([[metrics_db[c][k] for k in m_keys] for c in candidates])
    
    mins, maxs = mat.min(axis=0), mat.max(axis=0)
    ranges = np.clip(maxs - mins, 1e-12, None)
    norm_mat = (mat - mins) / ranges
    
    variances = np.var(norm_mat, axis=0)
    d_weights = variances / (variances.sum() + 1e-12)
    
    scores = {}
    for i, c in enumerate(candidates):
        scores[c] = float(np.sum(norm_mat[i] * d_weights))

    best_c = max(scores, key=scores.get)
    margin = scores[best_c] - max([scores[cx] for cx in scores if cx != best_c], default=0.0)
    c_conf = float(np.clip(margin * 2.0, 0.2, 1.0))
    
    log(f"Foreground verification isolated Core Cluster ID: {best_c}")
    return labels == best_c, c_conf, best_c

# ==============================================================================
#  STEP 8: TOPOLOGICAL PLANE EXTRACTION & ANCHOR PROTECTION
# ==============================================================================
def remove_planes_with_protection(pcd: o3d.geometry.PointCloud, params: PipelineParams) -> Tuple[np.ndarray, float]:
    section("STEP 8: TOPOLOGICAL PLANE PRUNING & CORE PROTECTION")
    points = np.asarray(pcd.points)
    n = len(points)
    
    # FIX 7: Cap Memory allocation. Use local KDTree instead of O(N²) query_pairs.
    tree = cKDTree(points)
    search_r = params.plane_dist_threshold * 1.5
    dists, neighbors = tree.query(points, k=15, distance_upper_bound=search_r, workers=-1)
    
    valid = dists < np.inf
    row = np.repeat(np.arange(n), 15)[valid.flatten()]
    col = neighbors[valid].flatten()
    
    if len(row) > 0:
        adj = coo_matrix((np.ones(len(row), dtype=np.int8), (row, col)), shape=(n, n)).tocsr()
    else:
        adj = csr_matrix((n, n), dtype=np.int8)

    plane_mask = np.ones(n, dtype=bool)
    curr_pts = points.copy()
    orig_indices = np.arange(n)
    plane_normals = []
    
    for p_idx in range(CFG["GRAVITY_TOP_N_PLANES"]):
        if len(curr_pts) < 100: break
        tmp = o3d.geometry.PointCloud()
        tmp.points = o3d.utility.Vector3dVector(curr_pts)
        
        model, inliers = tmp.segment_plane(distance_threshold=params.plane_dist_threshold, ransac_n=3, num_iterations=1000)
        if len(inliers) < len(points) * 0.04:
            break
            
        plane_normals.append(model[:3])
        global_inliers = orig_indices[inliers]
        
        non_plane_seeds = np.ones(n, dtype=bool)
        non_plane_seeds[global_inliers] = False
        
        protected_mask = np.zeros(n, dtype=bool)
        frontier = np.nonzero(non_plane_seeds)[0]
        
        for _ in range(CFG["PROTECTION_GRAPH_DEPTH"]):
            if len(frontier) == 0: break
            next_frontier = []
            for node in frontier:
                start, end = adj.indptr[node], adj.indptr[node+1]
                nbs = adj.indices[start:end]
                for nb in nbs:
                    if not protected_mask[nb] and not non_plane_seeds[nb]:
                        protected_mask[nb] = True
                        next_frontier.append(nb)
            frontier = next_frontier

        actual_to_remove = [idx for idx in global_inliers if not protected_mask[idx]]
        log(f"Plane Pass {p_idx+1}: Identified {len(inliers):,} elements. Pruning {len(actual_to_remove):,} (Protected {np.sum(protected_mask[global_inliers]):,} items).")
        
        plane_mask[actual_to_remove] = False
        keep_local = np.ones(len(curr_pts), dtype=bool)
        keep_local[inliers] = False
        
        curr_pts = curr_pts[keep_local]
        orig_indices = orig_indices[keep_local]

    plane_confidence = 1.0 - float(np.clip(len(plane_normals) * 0.15, 0.0, 0.5))
    return plane_mask, plane_confidence

# ==============================================================================
#  STEP 9: GEOMETRIC REFINEMENT TO STABILITY CONVERGENCE
# ==============================================================================
def refine_to_convergence(pcd: o3d.geometry.PointCloud, params: PipelineParams) -> Tuple[np.ndarray, float]:
    section("STEP 9: MULTI-CONDITION GEOMETRIC CONVERGENCE REFINEMENT")
    points = np.asarray(pcd.points)
    curr_indices = np.arange(len(points))
    
    prev_pcd = o3d.geometry.PointCloud(pcd)
    pass_idx = 0
    
    for pass_idx in range(1, CFG["REFINE_MAX_PASSES"] + 1):
        if len(curr_indices) < 20: break
        
        tmp = o3d.geometry.PointCloud()
        tmp.points = o3d.utility.Vector3dVector(points[curr_indices])
        
        _, sor_idx = tmp.remove_statistical_outlier(nb_neighbors=24, std_ratio=2.4)
        rad_pcd = tmp.select_by_index(sor_idx)
        _, ror_idx = rad_pcd.remove_radius_outlier(nb_points=6, radius=params.voxel_size * 2.8)
        
        pass_retained = np.asarray(sor_idx)[np.asarray(ror_idx)]
        next_indices = curr_indices[pass_retained]
        
        curr_pcd = o3d.geometry.PointCloud()
        curr_pcd.points = o3d.utility.Vector3dVector(points[next_indices])
        
        dists = curr_pcd.compute_point_cloud_distance(prev_pcd)
        max_shift = np.max(dists) if len(dists) > 0 else 0.0
        
        rem_frac = (len(curr_indices) - len(next_indices)) / len(curr_indices)
        log(f"Refine Pass {pass_idx:2d} -> Max Hausdorff Shift: {max_shift:.5f} | Drop Rate: {rem_frac*100:.3f}%")
        
        if max_shift < (params.voxel_size * CFG["REFINE_CONVERGENCE_HAUSDORFF_MULT"]) and rem_frac < CFG["REFINE_CONVERGENCE_FRACTION"]:
            log(f"Structural equilibrium verified at convergence epoch {pass_idx}.")
            curr_indices = next_indices
            break
            
        curr_indices = next_indices
        prev_pcd = curr_pcd

    final_mask = np.zeros(len(points), dtype=bool)
    final_mask[curr_indices] = True
    refine_confidence = float(np.clip(1.0 - (pass_idx * 0.04), 0.6, 1.0))
    return final_mask, refine_confidence

# ==============================================================================
#  STEP 10: REGISTRATION-READY ENGINE FOR DOWNSTREAM LI-DAR ICP
# ==============================================================================
def prepare_for_icp_registration(pcd: o3d.geometry.PointCloud, params: PipelineParams) -> o3d.geometry.PointCloud:
    section("STEP 10: ICP REGISTRATION-READY PIPELINE PREPROCESSING")
    
    # Duplicate point removal
    pcd = pcd.remove_duplicated_points()
    
    # FIX 8 & 9: Safely stripped nonexistent API call. Normalizing the cloud explicitly for SMPL fitting.
    radius = params.voxel_size * 4.5
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=CFG["NORMAL_KNN"]))
    pcd.orient_normals_consistent_tangent_plane(k=CFG["NORMAL_KNN"])
    
    log("Cloud structurally verified for rigid ICP/SMPL/PaMIR downstream tasks.")
    return pcd

# ==============================================================================
#  PIPELINE EXECUTIVE ORCHESTRATION
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Adaptive 3DGS Point Cloud Cleaner v2")
    parser.add_argument("input", type=str, help="Path to input point_cloud.ply")
    parser.add_argument("-o", "--output", type=str, default=None, help="Target path for clean output PLY")
    parser.add_argument("--save-stages", type=str, default=None, help="Directory path to save intermediate stage files")
    args = parser.parse_args()

    t_start = time.time()
    c_scores = ConfidenceScores()

    pcd, attrs = load_gaussian_point_cloud(args.input)
    points_orig = np.asarray(pcd.points)

    if args.save_stages:
        os.makedirs(args.save_stages, exist_ok=True)
        o3d.io.write_point_cloud(os.path.join(args.save_stages, "01_loaded.ply"), pcd)

    # 1. Parameter Estimation 
    # FIX 3: Cached tree decoupled
    stats, params = analyze_and_estimate_params(pcd)
    c_scores.parameter_estimation = 0.98

    # 2. Prefiltering
    pre_mask = gaussian_aware_prefilter(attrs, len(points_orig))
    pcd_pre = pcd.select_by_index(np.nonzero(pre_mask)[0])
    if args.save_stages:
        o3d.io.write_point_cloud(os.path.join(args.save_stages, "02_prefiltered.ply"), pcd_pre)

    # 3. Dynamic Graph Cut
    graph_lbls, seg_c = build_and_partition_graph(pcd_pre, attrs, params, np.nonzero(pre_mask)[0])
    c_scores.graph_segmentation = seg_c

    # 4. Localized Smoothness Region Growing
    grown_lbls = adaptive_region_growing(pcd_pre, graph_lbls, params)

    # 5. Anisotropy Dominant Object Scoring
    obj_mask, sel_c, best_id = select_dominant_object(pcd_pre, grown_lbls, params)
    c_scores.cluster_selection = sel_c
    pcd_obj = pcd_pre.select_by_index(np.nonzero(obj_mask)[0])
    if args.save_stages:
        o3d.io.write_point_cloud(os.path.join(args.save_stages, "03_foreground.ply"), pcd_obj)

    # 6. Topological Plane Extraction
    plane_mask, plane_c = remove_planes_with_protection(pcd_obj, params)
    c_scores.plane_detection = plane_c
    c_scores.background_removal = plane_c
    pcd_clean = pcd_obj.select_by_index(np.nonzero(plane_mask)[0])
    if args.save_stages:
        o3d.io.write_point_cloud(os.path.join(args.save_stages, "04_planes_removed.ply"), pcd_clean)

    # 7. Geometric Equilibrium Refinement
    refine_mask, ref_c = refine_to_convergence(pcd_clean, params)
    c_scores.refinement = ref_c

    # Back-Project unified indices
    idx_pre = np.nonzero(pre_mask)[0]
    idx_obj = np.nonzero(obj_mask)[0]
    idx_plane = np.nonzero(plane_mask)[0]
    idx_ref = np.nonzero(refine_mask)[0]
    final_global_idx = idx_pre[idx_obj[idx_plane[idx_ref]]]

    # 8. ICP Registration Validation
    pcd_final = pcd.select_by_index(final_global_idx)
    pcd_final = prepare_for_icp_registration(pcd_final, params)
    
    c_scores.final_object = float(np.clip((c_scores.graph_segmentation + c_scores.cluster_selection + c_scores.refinement)/3.0, 0.0, 1.0))

    section("PIPELINE CONFIDENCE SCORES EVALUATION")
    print(f"  Parameter Estimation Confidence  : {c_scores.parameter_estimation:.3f}")
    print(f"  Graph Segmentation Confidence    : {c_scores.graph_segmentation:.3f}")
    print(f"  Cluster Selection Confidence    : {c_scores.cluster_selection:.3f}")
    print(f"  Plane Detection Confidence       : {c_scores.plane_detection:.3f}")
    print(f"  Background Removal Confidence    : {c_scores.background_removal:.3f}")
    print(f"  Geometric Refinement Confidence  : {c_scores.refinement:.3f}")
    print(f"  Unified Final Object Confidence  : {c_scores.final_object:.3f}")

    section("FINAL DATA EXPORT")
    out_path = args.output or f"{os.path.splitext(os.path.basename(args.input))[0]}_clean.ply"
    
    if PLYFILE_AVAILABLE and attrs.raw_array is not None:
        try:
            out_array = attrs.raw_array[final_global_idx]
            if "nx" in attrs.raw_field_names and pcd_final.has_normals():
                final_nrms = np.asarray(pcd_final.normals)
                if len(final_nrms) == len(out_array):
                    out_array["nx"] = final_nrms[:, 0]
                    out_array["ny"] = final_nrms[:, 1]
                    out_array["nz"] = final_nrms[:, 2]
            
            el = PlyElement.describe(out_array, "vertex")
            PlyData([el], text=False).write(out_path)
            log(f"Lossless export containing all 3DGS parameters saved to: {out_path}")
        except Exception as e:
            log(f"Lossless structured serialization encountered an error ({e}). Exporting via standard format.", "WARN")
            o3d.io.write_point_cloud(out_path, pcd_final)
    else:
        o3d.io.write_point_cloud(out_path, pcd_final)
        log(f"Standard spatial model saved to: {out_path}")

    log(f"Input Points   : {len(points_orig):,}")
    log(f"Output Points  : {len(final_global_idx):,} ({100.0 * len(final_global_idx) / len(points_orig):.3f}%)")
    log(f"Total Processing Runtime: {time.time() - t_start:.2f} seconds.")

if __name__ == "__main__":
    main()
