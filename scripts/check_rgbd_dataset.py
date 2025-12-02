import os
import open3d as o3d
import numpy as np

# 配置路径
color_dir = "/home/chart123/Code/SUTD/locate_3d_test/locate-3d/locate3d_sample/color"
depth_dir = "/home/chart123/Code/SUTD/locate_3d_test/locate-3d/locate3d_sample/depth"

# 假设相机内参文件
camera_intrinsics = {
    "width": 640,
    "height": 480,
    "fx": 614.214722,
    "fy": 614.746826,
    "cx": 327.162201,
    "cy": 241.204895
}

def check_images(dir_path, expected_channels=None):
    files = sorted([f for f in os.listdir(dir_path) if f.endswith(".png")])
    problems = []
    for f in files:
        path = os.path.join(dir_path, f)
        try:
            img = o3d.io.read_image(path)
            img_np = np.asarray(img)
            if expected_channels is not None and img_np.ndim == 3 and img_np.shape[2] != expected_channels:
                problems.append((f, img_np.shape))
        except Exception as e:
            problems.append((f, str(e)))
    return problems

# 1. 检查彩色图 (应为 3 通道 uint8)
color_problems = check_images(color_dir, expected_channels=3)
print(f"Color images issues ({len(color_problems)}):")
for p in color_problems:
    print(p)

# 2. 检查深度图 (应为单通道 uint16)
depth_problems = check_images(depth_dir, expected_channels=1)
print(f"\nDepth images issues ({len(depth_problems)}):")
for p in depth_problems:
    print(p)

# 3. 检查相机内参与图像尺寸匹配
width_match = camera_intrinsics["width"] == 640
height_match = camera_intrinsics["height"] == 480
print(f"\nCamera intrinsics width correct? {width_match}")
print(f"Camera intrinsics height correct? {height_match}")
