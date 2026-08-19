import open3d as o3d

pcd = o3d.io.read_point_cloud("chair_clean1.ply")

plane_model, inliers = pcd.segment_plane(
distance_threshold=0.01,
ransac_n=3,
num_iterations=1000
)

chair = pcd.select_by_index(inliers, invert=True)

o3d.io.write_point_cloud(
"chair_clean2.ply",
chair
)

o3d.visualization.draw_geometries([chair])
