import sys
import os
import torch
import numpy as np
import traceback

# 1. 设置路径
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
sys.path.append(root_dir)

from models.locate_3d import Locate3D
from torch_geometric.data import Batch, Data

def main():
    print("\n" + "="*60)
    print("🕵️‍♂️ Locate 3D 全局扫描模式 (Raw Signal Scanner)")
    print("="*60)

    # ================= 配置 =================
    cache_path = os.path.join(root_dir, "cache", "Custom", "scene_001.pt")
    
    # 🎯 定义我们要扫描的物体列表 (常见室内物体)
    scan_list = [
        # 基础结构 (最容易识别，用来检查坐标系是否正确)
        "floor", "wall", "ceiling", 
        # 家具
        "chair", "table", "desk", "sofa", "bed", "cabinet", "shelf", "bookshelf",
        # 门窗
        "door", "window", "curtain", 
        # 小物体
        "monitor", "keyboard", "lamp", "pillow", "box", "trash can", "backpack",
        # 抽象概念
        "object", "furniture", "item" 
    ]
    # =======================================

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[System] Using device: {device}")

    # --- Step 1: 加载数据 ---
    if not os.path.exists(cache_path):
        print(f"❌ 错误: 找不到缓存文件 {cache_path}")
        return

    print(f"   ✅ 加载缓存: {cache_path}")
    cached_data = torch.load(cache_path)
    
    # 构造 PyG Data
    data_obj = Data(
        pos = cached_data["points"].to(device),
        points = cached_data["points"].to(device),
        rgb = cached_data["rgb"].to(device),
        features_clip = cached_data["features_clip"].to(device),
        features_dino = cached_data["features_dino"].to(device),
        batch = torch.zeros(cached_data["points"].shape[0], dtype=torch.long).to(device)
    )
    batch_data = Batch.from_data_list([data_obj])
    print(f"   -> 点云数量: {len(data_obj.pos)}")

    # --- Step 2: 加载模型 ---
    print("\n[Step 2] 加载模型...")
    try:
        model = Locate3D.from_pretrained("facebook/locate-3d")
        model = model.to(device)
        model.eval()
        print("   ✅ 模型就绪.")
    except Exception as e:
        print(f"   ❌ 模型加载失败: {e}")
        return

    # --- Step 3: 暴力扫描 (Scanning) ---
    print(f"\n[Step 3] 开始扫描 {len(scan_list)} 个目标类别...")
    print("-" * 70)
    print(f"{'Object Query':<15} | {'Max Conf':<10} | {'Result'}")
    print("-" * 70)

    found_any = False

    with torch.no_grad():
        for query in scan_list:
            try:
                # 构造输入 (确保是字符串)
                # 加 "the" 有助于模型理解这是在指代特定物体
                text_input = f"the {query}" 
                
                # 1. 获取原始预测 (Raw Prediction) 
                # 这里调用 model(...) 而不是 model.inference(...)
                # 这样我们可以看到未被过滤的原始分数
                prediction = model(batch_data, text_input)
                
                # 获取最高置信度
                # pred_logits: (Batch, Num_Queries, 1)
                logits = prediction['pred_logits'][0] 
                probs = logits.sigmoid() # 转为 0-1 概率
                max_conf = probs.max().item()
                
                # 2. 判断结果
                status = ""
                if max_conf > 0.5:
                    status = "✅ FOUND!"
                    found_any = True
                elif max_conf > 0.1:
                    status = "⚠️ Weak signal (可见但未确认)"
                else:
                    status = "❌ No"
                
                print(f"{query:<15} | {max_conf:.4f}     | {status}")

                # 如果置信度较高，打印具体的框信息
                if max_conf > 0.1: # 我们把查看阈值降到 0.1
                    # 找出置信度最高的那个框
                    best_idx = probs.argmax().item()
                    bbox = prediction['pred_boxes'][0][best_idx].cpu().numpy()
                    center = (bbox[:, 0] + bbox[:, 1]) / 2
                    size = bbox[:, 1] - bbox[:, 0]
                    
                    # 打印位置信息，帮助判断是否合理
                    print(f"   L-> Center: {np.round(center, 2)}, Size: {np.round(size, 2)}")

            except Exception as e:
                print(f"{query:<15} | ERROR      | {e}")

    print("-" * 70)
    
    # --- 诊断建议 ---
    if not found_any:
        print("\n😩 结论: 模型什么都没找到 (所有置信度都 < 0.5)。")
        print("可能的排查方向:")
        print("1. 坐标系错误 (最可能): 地板是垂直的? 尝试在 Processor 里旋转 Pose。")
        print("2. 尺度错误: 物体太大或太小? 检查 CustomRGBDProcessor.py 的 DEPTH_SCALE_FACTOR。")
    else:
        print("\n🎉 结论: 模型识别出了一些物体！数据流是通的！")
        print("请检查识别出的物体位置是否合理。")

if __name__ == "__main__":
    main()