import cv2
import numpy as np
import glob

# Get the first depth file
depth_files = glob.glob("locate3d_sample/depth/*.png")

if depth_files:
    filename = depth_files[0]
    img = cv2.imread(filename, cv2.IMREAD_UNCHANGED)
    
    print(f"File: {filename}")
    print(f"Total Pixels: {img.size}")
    
    # Check for Error Values
    count_zero = np.sum(img == 0)
    count_max  = np.sum(img == 65535)
    
    print(f"Pixels with value 0 (Too Close/Invalid): {count_zero}")
    print(f"Pixels with value 65535 (Too Far/Error): {count_max}")
    
    # Filter out the invalid values to see the REAL data
    valid_mask = (img > 0) & (img < 65535)
    valid_pixels = img[valid_mask]
    
    if len(valid_pixels) > 0:
        print("\n--- VALID DATA FOUND ---")
        print(f"Valid Pixel Count: {len(valid_pixels)}")
        print(f"Min Distance: {np.min(valid_pixels)} mm ({np.min(valid_pixels)/1000:.2f} m)")
        print(f"Max Distance: {np.max(valid_pixels)} mm ({np.max(valid_pixels)/1000:.2f} m)")
        print(f"Average Dist: {np.mean(valid_pixels):.0f} mm")
    else:
        print("\n[CRITICAL WARNING] No valid depth data found! Image is only zeros and max values.")
else:
    print("No files found.")