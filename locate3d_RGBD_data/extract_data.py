import os
import cv2
import struct
import numpy as np
import argparse
import shutil
from pathlib import Path
from rosbags.highlevel import AnyReader

# --- Dynamic Project Root Calculation ---
try:
    SCRIPT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SCRIPT_DIR.parent
except NameError:
    PROJECT_ROOT = Path(os.getcwd())

# ================= STABLE CONFIGURATION =================
# Fixed Output Root: Where extracted images/depth/poses go
GLOBAL_OUTPUT_ROOT = str(PROJECT_ROOT / "locate3d_RGBD_data")

# Fixed Input Directory: Where the bag files MUST be placed
BAG_INPUT_DIR = PROJECT_ROOT / "locate3d_RGBD_data" / "bag_files"

# The ROS topics are fixed as requested.
TOPICS = {
    "color":      "/device_0/sensor_1/Color_0/image/data",
    "depth":      "/device_0/sensor_0/Depth_0/image/data",
    "color_info": "/device_0/sensor_1/Color_0/info/camera_info",
    "depth_info": "/device_0/sensor_0/Depth_0/info/camera_info"
}
# =================================================================

def cleanup_and_setup_dirs():
    """Removes the entire output directory tree and recreates the necessary structure."""
    output_path = Path(GLOBAL_OUTPUT_ROOT)
    
    # 1. DELETE existing data (excluding the bag_files input directory)
    for sub in ["color", "depth", "pose", "intrinsics"]:
        path = output_path / sub
        if path.exists():
            shutil.rmtree(path)
            
    print(f"[CLEANUP] Old extracted data removed from {output_path}. Creating new structure.")

    # 2. CREATE parent and subdirectories
    output_path.mkdir(parents=True, exist_ok=True)
    for sub in ["color", "depth", "pose", "intrinsics"]:
        path = output_path / sub
        path.mkdir(exist_ok=True)
        
    # Ensure the fixed input directory exists as well
    BAG_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("          New output structure created.")


# --- CORE LOGIC FUNCTIONS (No change to implementation) ---

def parse_manual_image(rawdata):
    """Manually parses the binary data to ignore the padding."""
    offset = 0
    offset += 12 
    (fname_len,) = struct.unpack_from('<I', rawdata, offset)
    offset += 4 + fname_len
    height, width = struct.unpack_from('<II', rawdata, offset)
    offset += 8
    (enc_len,) = struct.unpack_from('<I', rawdata, offset)
    offset += 4
    encoding = rawdata[offset:offset+enc_len].decode('utf-8', 'ignore')
    offset += enc_len
    offset += 1 + 4
    (data_len,) = struct.unpack_from('<I', rawdata, offset)
    offset += 4
    pixel_data = rawdata[offset:offset+data_len]
    return width, height, encoding, pixel_data

def save_intrinsics(reader, rawdata, typ, name):
    """Saves camera intrinsic matrix K."""
    try:
        msg = reader.deserialize(rawdata, typ)
        path_k = os.path.join(GLOBAL_OUTPUT_ROOT, "intrinsics", f"{name}_K.txt")
        K = np.array(msg.K).reshape(3, 3)
        np.savetxt(path_k, K, fmt='%.6f')
        print(f"[SUCCESS] Saved {name} Intrinsics.")
    except Exception as e:
        print(f"[WARNING] Could not save {name} intrinsics: {e}")

def process_and_save(width, height, encoding, data_bytes, path):
    """Processes raw pixel data and saves to disk."""
    data_arr = np.frombuffer(data_bytes, dtype=np.uint8)
    
    img = None
    if encoding == "rgb8":
        img = data_arr.reshape((height, width, 3))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif encoding == "bgr8":
        img = data_arr.reshape((height, width, 3))
    elif encoding in ("mono16", "16UC1", "z16"):
        img = data_arr.view(np.uint16).reshape((height, width))
    
    if img is not None:
        cv2.imwrite(path, img)

# --- Main Callable Function ---
def run_extraction(bag_file_path: Path) -> bool:
    """
    Main extraction logic, using the globally defined OUTPUT_ROOT and TOPICS.
    """
    if not bag_file_path.exists():
        print(f"[ERROR] BAG file not found at expected location: {bag_file_path}")
        return False
    
    cleanup_and_setup_dirs()
    
    print(f"Starting extraction from: {bag_file_path.name}")
    print(f"Outputting to fixed path: {GLOBAL_OUTPUT_ROOT}")

    count_color = 0

    try:
        with AnyReader([bag_file_path]) as reader:
            connections = [x for x in reader.connections if x.topic in TOPICS.values()]
            
            for connection, timestamp, rawdata in reader.messages(connections=connections):
                ts_str = str(timestamp)

                if connection.topic == TOPICS["color"]:
                    w, h, enc, pixels = parse_manual_image(rawdata)
                    save_path = os.path.join(GLOBAL_OUTPUT_ROOT, "color", f"{ts_str}.png")
                    process_and_save(w, h, enc, pixels, save_path)
                    
                    pose_path = os.path.join(GLOBAL_OUTPUT_ROOT, "pose", f"{ts_str}.txt")
                    np.savetxt(pose_path, np.eye(4), fmt='%.6f')
                    
                    count_color += 1
                    if count_color % 20 == 0: print(f"Extracted {count_color} color frames...")

                elif connection.topic == TOPICS["depth"]:
                    w, h, enc, pixels = parse_manual_image(rawdata)
                    save_path = os.path.join(GLOBAL_OUTPUT_ROOT, "depth", f"{ts_str}.png")
                    process_and_save(w, h, enc, pixels, save_path)

                elif connection.topic == TOPICS["color_info"]:
                    save_intrinsics(reader, rawdata, connection.msgtype, "color")
                elif connection.topic == TOPICS["depth_info"]:
                    save_intrinsics(reader, rawdata, connection.msgtype, "depth")
    
    except Exception as e:
        print(f"[FATAL] An error occurred during extraction: {e}")
        return False

    print("Extraction Complete.")
    print(f"Total Color Frames Extracted: {count_color}")
    return count_color > 0


def main_cli():
    """Handles command-line arguments for manual execution."""
    parser = argparse.ArgumentParser(description=f"Extracts RGB-D data from a ROS Bag file. Looks for bags in the fixed directory: {BAG_INPUT_DIR.name}/")
    
    parser.add_argument("bag_file_name", type=str, 
                        help="The name of the ROS bag file (e.g., 20251110_173337.bag). This argument is REQUIRED.")
    
    args = parser.parse_args()
    
    # Construct the full path using the fixed input directory
    full_bag_path = BAG_INPUT_DIR / args.bag_file_name
    
    run_extraction(full_bag_path)


if __name__ == "__main__":
    main_cli()