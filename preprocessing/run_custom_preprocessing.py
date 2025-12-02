import os
import sys
import torch
import argparse
import numpy as np
from pathlib import Path
from omegaconf import OmegaConf
from tqdm import tqdm

# --- Dynamic Pathing ---
try:
    # Ensure project modules are importable
    SCRIPT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SCRIPT_DIR.parent
    sys.path.append(str(PROJECT_ROOT))
except NameError:
    PROJECT_ROOT = Path(os.getcwd())
    sys.path.append(str(PROJECT_ROOT))
    
# --- STABILITY FIXES ---
try:
    torch.backends.cuda.preferred_linalg_library("magma")
except:
    pass

# Import necessary project classes
try:
    from locate3d_data.CustomRGBDProcessor import CustomRGBDDataset
    from preprocessing.pointcloud_featurizer import FeatureLifter3D
except ImportError as e:
    print(f"[CRITICAL ERROR] Failed to import project modules for preprocessing: {e}")
    sys.exit(1)


def preprocess_custom_scene(dataset_path: str, output_path: str, frame_skip: int, resize: int) -> bool:
    """
    Sequentially lifts 2D features (CLIP/DINO) into a merged 3D point cloud 
    and saves the result to a single output file, overwriting any previous version.
    
    Args:
        dataset_path (str): Root directory of extracted RGBD data (e.g., locate3d_RGBD_data).
        output_path (str): Full path to the output .pt file (e.g., cache/Custom/scene_001.pt).
        frame_skip (int): Process every Nth frame.
        resize (int): Target width for image resizing.
    
    Returns:
        bool: True if merging and saving were successful.
    """
    print("\n" + "="*60)
    print(f"🚀 SEQUENTIAL PREPROCESSING (VRAM Safe) - Skip={frame_skip}, Resize={resize}")
    print("="*60)
    
    # ---------------------------------------------------------
    # 1. Initialize Dataset
    # ---------------------------------------------------------
    target_size = (resize, int(resize * 0.75))
    try:
        dataset = CustomRGBDDataset(dataset_path, frame_skip=frame_skip, target_size=target_size)
        full_camera_views = dataset.get_camera_views()
    except FileNotFoundError as e:
        print(f"[ERROR] Dataset initialization failed. Has extraction run successfully? Details: {e}")
        return False
    except RuntimeError as e:
        print(f"[ERROR] No frames found in dataset: {e}")
        return False
    
    # Fix Channel Order Once (N, H, W, 3) -> (N, 3, H, W)
    if full_camera_views['rgb'].shape[-1] == 3:
        full_camera_views['rgb'] = full_camera_views['rgb'].permute(0, 3, 1, 2)

    total_frames = len(full_camera_views['rgb'])
    print(f"[Step 1] Loaded {total_frames} frames to process.")

    # ---------------------------------------------------------
    # 2. Initialize Models 
    # ---------------------------------------------------------
    print("\n[Step 2] Loading Models...")
    
    # Load configs relative to the project root structure
    clip_cfg = OmegaConf.load(PROJECT_ROOT / "preprocessing" / "config" / "clip.yaml")
    dino_cfg = OmegaConf.load(PROJECT_ROOT / "preprocessing" / "config" / "dino.yaml")
    
    VOXEL_SIZE = 0.01 
    clip_cfg.voxelized_pointcloud.voxel_size = VOXEL_SIZE
    dino_cfg.voxelized_pointcloud.voxel_size = VOXEL_SIZE
    
    try:
        lifter_clip = FeatureLifter3D(clip_cfg)
        lifter_dino = FeatureLifter3D(dino_cfg)
    except Exception as e:
        print(f"[ERROR] Failed to initialize FeatureLifters (check model weights/configs): {e}")
        return False

    # ---------------------------------------------------------
    # 3. SEQUENTIAL PROCESSING LOOP
    # ---------------------------------------------------------
    print(f"\n[Step 3] Processing Frame-by-Frame (Voxel Size={VOXEL_SIZE})...")
    
    all_points = []
    all_rgb = []
    all_clip = []
    all_dino = []
    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for i in tqdm(range(total_frames)):
        mini_view = {}
        for k, v in full_camera_views.items():
            if isinstance(v, torch.Tensor):
                mini_view[k] = v[i:i+1].to(device)
        
        with torch.no_grad():
            try:
                # CLIP extraction
                out_clip = lifter_clip.lift_frames(mini_view)
                feats_clip = out_clip["features_reduced"].cpu()
                
                # DINO extraction (Master geometry)
                out_dino = lifter_dino.lift_frames(mini_view)
                points = out_dino["points_reduced"].cpu()
                rgb = out_dino["rgb_reduced"].cpu()
                feats_dino = out_dino["features_reduced"].cpu()
                
                all_points.append(points)
                all_rgb.append(rgb)
                all_clip.append(feats_clip)
                all_dino.append(feats_dino)
                
            except RuntimeError as e:
                print(f"\n❌ Error processing frame {i}: {e}")
                continue
            finally:
                # Aggressive Cleanup for VRAM
                del mini_view
                del out_clip
                del out_dino
                torch.cuda.empty_cache()

    # ---------------------------------------------------------
    # 4. Merge Results
    # ---------------------------------------------------------
    print("\n[Step 4] Merging Point Clouds...")
    
    if len(all_points) == 0:
        print("❌ Critical Failure: No frames processed successfully.")
        return False

    final_points = torch.cat(all_points, dim=0)
    final_rgb = torch.cat(all_rgb, dim=0)
    final_clip = torch.cat(all_clip, dim=0)
    final_dino = torch.cat(all_dino, dim=0)

    output_dict = {
        "points": final_points,      
        "rgb": final_rgb,            
        "features_clip": final_clip, 
        "features_dino": final_dino, 
    }
    
    # ---------------------------------------------------------
    # 5. Save (Overwrites existing file)
    # ---------------------------------------------------------
    output_path_obj = Path(output_path)
    os.makedirs(output_path_obj.parent, exist_ok=True)
    torch.save(output_dict, output_path_obj)
    
    print(f"✅ Saved (Overwritten) to: {output_path}")
    print(f"   Total Points: {final_points.shape[0]}")
    return True


if __name__ == "__main__":
    # --- Command Line Argument Parsing for testing this module directly ---
    parser = argparse.ArgumentParser()
    
    # NOTE: The defaults here are only for standalone testing, 
    # the orchestrator passes absolute paths.
    parser.add_argument("--data_dir", type=str, default="locate3d_RGBD_data")
    parser.add_argument("--output_file", type=str, default="cache/Custom/scene_001.pt")
    parser.add_argument("--frame_skip", type=int, default=30) 
    parser.add_argument("--resize", type=int, default=320)
    
    args = parser.parse_args()
    
    preprocess_custom_scene(args.data_dir, args.output_file, args.frame_skip, args.resize)