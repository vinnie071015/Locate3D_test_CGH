import torch
import open3d as o3d
import numpy as np
import os

def main():
    # 1. 配置路径
    cache_file = "cache/Custom/scene_001.pt"
    output_ply = "debug_scene.ply"

    if not os.path.exists(cache_file):
        print(f"❌ 错误: 找不到文件 {cache_file}")
        return

    # 2. 加载数据
    print(f"正在加载: {cache_file} ...")
    data = torch.load(cache_file)
    
    # 提取坐标和颜色 (转为 CPU Numpy)
    points = data["points"].cpu().numpy()
    colors = data["rgb"].cpu().numpy()

    # 3. 打印统计信息 (这是诊断的关键！)
    print("\n" + "="*40)
    print("📊 点云数据统计")
    print("="*40)
    print(f"点数量: {len(points)}")
    
    # 检查坐标范围
    min_xyz = points.min(axis=0)
    max_xyz = points.max(axis=0)
    print(f"X 范围: {min_xyz[0]:.2f} ~ {max_xyz[0]:.2f} (跨度: {max_xyz[0]-min_xyz[0]:.2f}m)")
    print(f"Y 范围: {min_xyz[1]:.2f} ~ {max_xyz[1]:.2f} (跨度: {max_xyz[1]-min_xyz[1]:.2f}m)")
    print(f"Z 范围: {min_xyz[2]:.2f} ~ {max_xyz[2]:.2f} (跨度: {max_xyz[2]-min_xyz[2]:.2f}m)")
    
    print("-" * 40)
    print("💡 诊断提示:")
    print("1. Locate 3D (ScanNet) 通常假设 **Z轴向上 (Z-up)**。")
    print("2. 许多相机 (OpenCV/OpenGL) 是 **Y轴向下** 或 **Z轴向前**。")
    print("3. 如果你在可视化中看到地板是垂直竖起来的，这就是问题所在！")
    print("="*40 + "\n")

    # 4. 创建 Open3D 点云对象
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # 添加坐标轴辅助 (红=X, 绿=Y, 蓝=Z)
    # 原点处生成一个 1米长的坐标轴
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])

    # 5. 保存为文件 (推荐)
    # 这样你可以把文件下载到本地，用 MeshLab 或 电脑自带的 3D 查看器 仔细检查
    o3d.io.write_point_cloud(output_ply, pcd)
    print(f"✅ 点云已保存为: {output_ply}")
    print("👉 请下载此文件并在本地查看。重点检查：椅子是正放的吗？地板是水平的吗？")

    # 6. 尝试直接弹窗显示 (仅限有显示器的环境)
    try:
        print("\n正在尝试打开可视化窗口 (如果是远程服务器可能会失败)...")
        print("  [操作] 鼠标左键旋转，滚轮缩放，右键平移，按 'q' 退出")
        o3d.visualization.draw_geometries([pcd, axes], window_name="Debug Point Cloud")
    except Exception as e:
        print(f"无法打开图形窗口 (正常，如果是远程终端): {e}")

if __name__ == "__main__":
    main()