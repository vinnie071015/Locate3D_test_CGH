import sys
import os
import argparse
from pathlib import Path

# =========================================================================
# --- 1. CONFIGURE PROJECT PATHS ---
try:
    # Dynamically find the project root
    ROOT_DIR = Path(os.getcwd())
    if not (ROOT_DIR / 'locate3d_RGBD_data').is_dir():
         ROOT_DIR = Path(__file__).resolve().parent.parent

    sys.path.append(str(ROOT_DIR)) 
    
except Exception as e:
    print(f"[CRITICAL ERROR] Could not configure ROOT_DIR: {e}")
    sys.exit(1)


# =========================================================================
# --- 2. CONFIGURATION VARIABLES (Fixed by project structure) ---

# Fixed Input Location for Bag Files
BAG_INPUT_DIR = ROOT_DIR / "locate3d_RGBD_data" / "bag_files"

# Fixed Output Root for Extracted Data
DATASET_ROOT = str(ROOT_DIR / "locate3d_RGBD_data") 

# Fixed Output Location for Preprocessed Point Cloud
CACHE_PATH = str(ROOT_DIR / "cache" / "Custom" / "scene_001.pt")

# Step 2 (Preprocessing) Settings (Defaults)
FRAME_SKIP = 10
RESIZE_WIDTH = 320 

# =========================================================================
# --- 3. IMPORT EXISTING MODULES ---

try:
    import locate3d_RGBD_data.extract_data as extractor
    import preprocessing.run_custom_preprocessing as preprocessor
    import examples.run_custom_inference as inferencer
    
    print("[INFO] Project modules loaded successfully.")
    
except ImportError as e:
    print(f"[CRITICAL ERROR] Failed to import project modules. Check PYTHONPATH or ROOT_DIR. Error: {e}")
    sys.exit(1)


# =========================================================================
# --- 4. ORCHESTRATION FUNCTION ---

def run_full_pipeline(bag_file_name: str, target_object: str, frame_skip: int, resize_width: int):
    """
    Executes the entire Locate3D pipeline sequentially.
    """
    
    bag_file_path = BAG_INPUT_DIR / bag_file_name
    text_input = f"the {target_object}"
    
    print("="*80)
    print(f"🤖 STARTING AUTOMATED LOCATE3D PIPELINE (Target: '{target_object}')")
    print(f"   Input Directory: {BAG_INPUT_DIR}")
    print("="*80)
    
    # --- STEP 1: EXTRACTION ---
    print("\n[STEP 1/3] Running Data Extraction...")
    
    try:
        success_extract = extractor.run_extraction(bag_file_path)
        
        if not success_extract:
            print("❌ Extraction failed or yielded no data. Stopping pipeline.")
            return

    except AttributeError as e:
        print(f"❌ Extraction module needs 'run_extraction(bag_file_path)'. Error: {e}")
        return
        
    print("✅ Extraction complete.")

    # --- STEP 2: PREPROCESSING ---
    print("\n[STEP 2/3] Running Feature Preprocessing...")
    
    try:
        success_preprocess = preprocessor.preprocess_custom_scene(
            dataset_path=DATASET_ROOT,
            output_path=CACHE_PATH,
            frame_skip=frame_skip,
            resize=resize_width 
        )
        
        if not success_preprocess:
            print("❌ Preprocessing failed. Stopping pipeline.")
            return

    except AttributeError as e:
        print(f"❌ Preprocessing module needs 'preprocess_custom_scene(...)'. Error: {e}")
        return
        
    print("✅ Preprocessing complete.")


    # --- STEP 3: INFERENCE ---
    print(f"\n[STEP 3/3] Running Inference for: '{text_input}'...")
    
    try:
        inferencer.run_inference(
            cache_path=Path(CACHE_PATH), 
            target_object=target_object
        )

    except AttributeError as e:
        print(f"❌ Inference module needs 'run_inference(cache_path, target_object)'. Error: {e}")
        return
        
    print("\n" + "="*80)
    print("🎉 PIPELINE COMPLETED SUCCESSFULLY")
    print("="*80)


if __name__ == "__main__":
    # --- Command Line Argument Parsing ---
    parser = argparse.ArgumentParser(description=f"Automated Locate3D Pipeline. Place .bag files in {BAG_INPUT_DIR.name}/.")
    
    # REQUIRED ARGUMENT: The Bag File Name
    parser.add_argument("--bag_name", type=str, required=True,
                        help="The name of the ROS bag file (e.g., 20251110_173337.bag). REQUIRED.")
    
    # OPTIONAL ARGUMENTS:
    parser.add_argument("--target_object", type=str,
                        default="chair",
                        help="The name of the object to locate (e.g., 'chair', 'cup'). Defaults to 'chair'.")
    
    parser.add_argument("--frame_skip", type=int, 
                        default=FRAME_SKIP,
                        help=f"Number of frames to skip during extraction (Default: {FRAME_SKIP}).")
    
    parser.add_argument("--resize", type=int, 
                        default=RESIZE_WIDTH,
                        help=f"Target width for image resizing before feature extraction (Default: {RESIZE_WIDTH}).")
    
    args = parser.parse_args()
    
    # Pass all configured parameters to the core function
    run_full_pipeline(
        bag_file_name=args.bag_name, 
        target_object=args.target_object,
        frame_skip=args.frame_skip,
        resize_width=args.resize
    )