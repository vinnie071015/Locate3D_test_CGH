import numpy as np
import open3d as o3d
import torch
from PIL import Image
import os

def main():
    # --- 配置 ---
    base_dir = "locate3d_sample"
    frame_idx = 0  # 只看第1帧
    
    # 1. 加载内参
    intrinsics_file = os.path.join(base_dir, "intrinsics.txt")
    K_dict = {}
    with open(intrinsics_file, "r") as f:
        for line in f:
            if ":" in line: k, v = line.strip().split(":")
            elif "=" in line: k, v = line.strip().split("=")
            else: continue
            K_dict[k.strip()] = float(v.strip())
            
    width = int(K_dict.get("width", 640))
    height = int(K_dict.get("height", 480))
    fx, fy = K_dict["fx"], K_dict["fy"]
    cx, cy = K_dict["cx"], K_dict["cy"]
    
    print(f"🔍 内参: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")

    # 2. 加载图片和深度
    color_files = sorted([f for f in os.listdir(os.path.join(base_dir, "color")) if f.endswith(".png")])
    depth_files = sorted([f for f in os.listdir(os.path.join(base_dir, "depth")) if f.endswith(".png")])
    
    c_path = os.path.join(base_dir, "color", color_files[frame_idx])
    d_path = os.path.join(base_dir, "depth", depth_files[frame_idx])
    
    print(f"🖼️ 加载帧: {c_path}")
    
    # 读取 RGB
    color_img = Image.open(c_path).resize((width, height))
    color_np = np.array(color_img) / 255.0
    
    # 读取 Depth (应用你的缩放因子)
    depth_img = Image.open(d_path).resize((width, height), Image.NEAREST)
    depth_np = np.array(depth_img).astype(np.float32)
    if depth_np.ndim == 3: depth_np = depth_np[:,:,0] # Fix dimensions
    
    # 关键：在这里调整缩放因子看看效果
    # 你之前试过 100.0，如果看起来还是很平，试试 1000.0 或 50.0
    depth_scale = 100.0 
    depth_in_meters = depth_np / depth_scale
    
    print(f"📏 深度范围: Min={depth_in_meters.min():.3f}m, Max={depth_in_meters.max():.3f}m")

    # 3. 反投影 (2D -> 3D)
    # 生成像素网格
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    u = u.flatten()
    v = v.flatten()
    z = depth_in_meters.flatten()
    
    # 简单的针孔相机模型公式
    # x = (u - cx) * z / fx
    # y = (v - cy) * z / fy
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    
    # 过滤掉无效点 (z=0 或 z太远)
    valid = (z > 0.1) & (z < 5.0)
    points = np.stack([x[valid], y[valid], z[valid]], axis=1)
    colors = color_np.reshape(-1, 3)[valid]
    
    # 4. 可视化
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # 翻转一下方便查看 (通常相机看出去是反的)
    # pcd.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])

    o3d.io.write_point_cloud("debug_single_frame.ply", pcd)
    print("✅ 保存为 debug_single_frame.ply")
    print("👉 请查看此文件。如果这看起来像一张 3D 照片，说明位姿(Pose)有问题。")
    print("👉 如果这看起来还是一团乱麻，说明是内参或深度图本身的问题。")

if __name__ == "__main__":
    main()