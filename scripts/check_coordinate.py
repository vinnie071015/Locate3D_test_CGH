import open3d as o3d
import torch
import numpy as np

# 加载数据
data = torch.load("cache/Custom/scene_001.pt")
points = data["points"].numpy()
colors = data["rgb"].numpy()

# 创建点云对象
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
pcd.colors = o3d.utility.Vector3dVector(colors)

# 创建刚才那个“假枕头”的框
# Center: [-0.63, -0.48, 1.25], Size: [0.26, 0.05, 1.56]
# 注意：Open3D 的框通常定义为中心和范围，这里简单画一个红色的球在中心代表它
center = [-0.60, -0.44, 1.25]
mesh_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.1)
mesh_sphere.translate(center)
mesh_sphere.paint_uniform_color([1, 0, 0]) # 红色

# 创建坐标轴 (原点)
axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])

print("正在打开窗口... 红色球体就是模型认为的'枕头'位置")
o3d.visualization.draw_geometries([pcd, mesh_sphere, axes])