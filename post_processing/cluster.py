import numpy as np
import open3d as o3d

pcd = o3d.io.read_point_cloud("chair_clean2.ply")

labels = np.array(
pcd.cluster_dbscan(
eps=0.005,
min_points=50
)
)

max_label = labels.max()

print("Clusters:", max_label + 1)

largest_cluster = 0
largest_size = 0

for i in range(max_label + 1):

    idx = np.where(labels == i)[0]

    if len(idx) > largest_size:

        largest_size = len(idx)

        largest_cluster = i

indices = np.where(labels == largest_cluster)[0]

chair = pcd.select_by_index(indices)

o3d.io.write_point_cloud(
"chair_only.ply",
chair
)

o3d.visualization.draw_geometries([chair])
