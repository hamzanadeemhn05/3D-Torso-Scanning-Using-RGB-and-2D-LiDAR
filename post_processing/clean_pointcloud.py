import open3d as o3d

pcd = o3d.io.read_point_cloud(
"/home/hamza/3D_Torso_Project/gaussian-splatting/output/3ecce983-0/point_cloud/iteration_30000/point_cloud.ply"
)

cl, ind = pcd.remove_statistical_outlier(
nb_neighbors=20,
std_ratio=2.0
)

clean = pcd.select_by_index(ind)

o3d.io.write_point_cloud(
"chair_clean1.ply",
clean
)

o3d.visualization.draw_geometries([clean])
