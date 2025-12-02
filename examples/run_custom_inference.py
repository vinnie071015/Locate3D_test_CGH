import sys
import os
import torch
import numpy as np
from pathlib import Path
from models.locate_3d import Locate3D
from torch_geometric.data import Batch, Data

# Dynamically find the project root (assuming this file is in examples/)
try:
    SCRIPT_DIR = Path(__file__).resolve().parent
    ROOT_DIR = SCRIPT_DIR.parent
    sys.path.append(str(ROOT_DIR))
except NameError:
    ROOT_DIR = Path(os.getcwd())
    sys.path.append(str(ROOT_DIR))


def run_inference(cache_path: Path, target_object: str):
    """
    Loads preprocessed 3D point cloud and runs Locate3D inference 
    to predict bounding box coordinates for a specified target object.

    Args:
        cache_path (Path): Path to the scene_001.pt file containing 
                           point cloud data and features.
        target_object (str): The name of the object to search for (e.g., 'chair').
    """
    
    print("\n" + "="*60)
    print(f"🎯 Locate 3D: Final Box Coordinate Extractor for '{target_object}'")
    print("="*60)

    text_input = f"the {target_object}" 

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[System] Using device: {device}")

    # --- Step 1: Load Data ---
    if not cache_path.exists():
        print(f"❌ Cache not found at: {cache_path}")
        return
    
    cached_data = torch.load(cache_path)
    
    raw_points = cached_data["points"].to(device)
    batch_data = Batch.from_data_list([Data(
        pos=raw_points,
        points=raw_points,
        rgb=cached_data["rgb"].to(device),
        features_clip=cached_data["features_clip"].to(device),
        features_dino=cached_data["features_dino"].to(device),
        batch=torch.zeros(raw_points.shape[0], dtype=torch.long, device=device)
    )])

    # --- Step 2: Load Model ---
    print("[Step 2] Loading Model...")
    # NOTE: The model path below requires a working internet connection 
    # to download the weights on the first run.
    try:
        model = Locate3D.from_pretrained("facebook/locate-3d")
        model.to(device)
        model.eval()
    except Exception as e:
        print(f"[ERROR] Failed to load Locate3D model: {e}")
        return

    # --- Step 3: Run Inference ---
    print(f"\n[Step 3] Locating '{target_object}'...")
    
    with torch.no_grad():
        outputs = model(batch_data, text_input)
        
        # Core scoring logic: Select the max logit across the 77 text dimensions
        raw_logits = outputs['pred_logits'][0] # Shape: (256, 77)
        scores, _ = raw_logits.max(dim=-1)     # Shape: (256,) -> Score per box
        probs = scores.sigmoid()               # Normalize to 0~1 confidence

        boxes = outputs['pred_boxes'][0]       # Shape: (256, 6) -> (cx, cy, cz, w, h, d)

        # Find top K predictions
        top_k = 3
        top_scores, top_indices = torch.topk(probs, k=top_k)

        print("-" * 70)
        print(f"{'Rank':<5} | {'Score':<8} | {'Center (X, Y, Z)':<25} | {'Size (W, H, D)':<25}")
        print("-" * 70)

        found_valid = False
        for i in range(top_k):
            score = top_scores[i].item()
            if score < 0.1: continue # Filter low confidence

            idx = top_indices[i].item()
            box = boxes[idx].cpu().numpy()
            
            # Parse coordinates
            cx, cy, cz = box[0], box[1], box[2]
            w, h, d    = box[3], box[4], box[5] 

            print(f"#{i+1:<4} | {score:.4f}   | [{cx:.2f}, {cy:.2f}, {cz:.2f}]       | [{w:.2f}, {h:.2f}, {d:.2f}]")
            found_valid = True
            
            # --- 🕵️‍♂️ Diagnostic Logic ---
            print(f"      👉 Diagnosis: ", end="")
            
            # 1. Check Height (Z-axis is up)
            if cz < 0.2:
                print("On the floor (Floor)", end="")
            elif 0.35 < cz < 0.6:
                print("At chair height (Chair Seat)", end="")
            elif 0.65 < cz < 0.85:
                print("At table height (Table Top)", end="")
            elif cz > 1.2:
                print("Up high (Shelf/High)", end="")
            else:
                print(f"Uncertain height (Z={cz:.2f})", end="")

            # 2. Check Depth/Thickness (Z-Size / D)
            if d < 0.15:
                print(" | Very thin (e.g., mat/cushion)")
            elif d > 0.5:
                print(" | Large/Thick object (e.g., cabinet/large table)")
            else:
                print(" | Normal thickness")
            
            print("-" * 70)

        if not found_valid:
            print("❌ No valid object found with confidence > 0.1.")


if __name__ == "__main__":
    # --- Command Line Argument Parsing for testing this module directly ---
    parser = argparse.ArgumentParser(description="Locate3D Inference Script")
    parser.add_argument("--cache_path", type=str, 
                        default=str(ROOT_DIR / "cache" / "Custom" / "scene_001.pt"),
                        help="Path to the preprocessed .pt file.")
    parser.add_argument("--target_object", type=str, 
                        default="chair",
                        help="The object name to search for (e.g., 'chair').")
    
    args = parser.parse_args()
    
    run_inference(Path(args.cache_path), args.target_object)