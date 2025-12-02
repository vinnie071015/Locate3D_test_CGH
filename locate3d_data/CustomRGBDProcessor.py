import os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from natsort import natsorted

class CustomRGBDDataset:
    """
    Dataset loader for the specific folder structure created by the extraction script.
    - Reads 3x3 Intrinsic Matrices from text files.
    - Handles 16-bit Depth (Millimeters -> Meters).
    """
    # CHANGED: RealSense depth is in mm. 1000mm = 1 meter.
    # If your downstream model expects scale 1.0 = 1 meter, use 1000.0.
    DEPTH_SCALE_FACTOR = 1000.0 

    def __init__(self, path, frame_skip=1, target_size=None):
        """
        Args:
            path (str): Root path to the dataset (e.g. locate3d_sample)
            frame_skip (int): Skip every N frames.
            target_size (tuple): Optional (width, height) to resize images to. 
                                 If None, uses the original image size.
        """
        self.dataset_path = Path(path)
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")

        # Updated Paths based on your extraction script
        self.color_dir = self.dataset_path / "color"
        self.depth_dir = self.dataset_path / "depth"
        self.pose_dir = self.dataset_path / "pose"
        
        # CHANGED: Pointing to the specific matrix file we generated
        self.intrinsics_file = self.dataset_path / "intrinsics" / "color_K.txt"
        
        self.frame_skip = frame_skip
        self.target_size = target_size

        self._check_paths()
        self.intrinsic_matrix = self._load_intrinsics()

    def _check_paths(self):
        for d in (self.color_dir, self.depth_dir, self.pose_dir, self.intrinsics_file):
            if not d.exists():
                raise FileNotFoundError(f"Missing required file/folder: {d}")

    def _load_intrinsics(self):
        """
        Loads the 3x3 Camera Matrix (K) from the raw text file.
        """
        try:
            # CHANGED: Use numpy to read the matrix directly
            K = np.loadtxt(str(self.intrinsics_file), dtype=np.float32)
            
            # If we resize the images, we MUST scale the intrinsics (fx, fy, cx, cy)
            if self.target_size is not None:
                # We need the original image size to calculate scaling ratios
                # Let's peek at the first color image to get original dims
                first_img = next(self.color_dir.glob("*.png"))
                with Image.open(first_img) as img:
                    orig_w, orig_h = img.size
                
                target_w, target_h = self.target_size
                scale_x = target_w / orig_w
                scale_y = target_h / orig_h
                
                # Apply scaling to Intrinsics
                K[0, 0] *= scale_x # fx
                K[1, 1] *= scale_y # fy
                K[0, 2] *= scale_x # cx
                K[1, 2] *= scale_y # cy
                
                self.width, self.height = target_w, target_h
            else:
                # If no resize, determine size from first image
                first_img = next(self.color_dir.glob("*.png"))
                with Image.open(first_img) as img:
                    self.width, self.height = img.size

            print(f"[INFO] Loaded Intrinsics:\n{K}")
            print(f"[INFO] Image Resolution: {self.width}x{self.height}")
            return K

        except Exception as e:
            print(f"[ERROR] Failed to load intrinsics matrix: {e}")
            raise

    def get_camera_views(self):
        # Sort files to ensure alignment
        color_files = natsorted(list(self.color_dir.glob("*.png")))
        depth_files = natsorted(list(self.depth_dir.glob("*.png")))
        pose_files = natsorted(list(self.pose_dir.glob("*.txt")))

        # --- SYNC CHECK ---
        # Since we extracted raw data, Color and Depth might have different counts 
        # if the stream dropped frames. Ideally, we match them.
        # For now, we take the minimum common length.
        num_frames = min(len(color_files), len(depth_files), len(pose_files))
        
        if num_frames == 0:
            raise RuntimeError("No matching frames found!")

        # Apply skip
        indices = list(range(0, num_frames, self.frame_skip))
        print(f"[INFO] Processing {len(indices)} frames...")

        images, depths, poses = [], [], []

        for i in indices:
            c_path = color_files[i]
            d_path = depth_files[i]
            p_path = pose_files[i]

            # --- LOAD POSE ---
            try:
                pose = np.loadtxt(str(p_path)).reshape(4, 4).astype(np.float32)
                # Simple check for valid pose matrix
                if np.isnan(pose).any() or np.isinf(pose).any():
                    continue
            except Exception:
                continue
            
            # --- LOAD COLOR ---
            with Image.open(c_path) as img:
                if (self.width, self.height) != img.size:
                    img = img.resize((self.width, self.height), Image.BILINEAR)
                # Convert to Tensor (H, W, 3) and Normalize 0-1
                img_tensor = torch.from_numpy(np.array(img)).float() / 255.0
            
            # --- LOAD DEPTH ---
            # 16-bit PNGs are mode 'I' or 'I;16' in PIL
            d_pil = Image.open(d_path)
            
            if (self.width, self.height) != d_pil.size:
                d_pil = d_pil.resize((self.width, self.height), Image.NEAREST)
            
            # Convert to float numpy array
            d_np = np.array(d_pil).astype(np.float32)
            
            # CHANGED: 16-bit images are 2D arrays (H, W). 
            # We don't need [:, :, 0] unless it was saved as RGB (which it wasn't).
            if d_np.ndim == 3:
                d_np = d_np[:, :, 0] # Safety check just in case

            # Scaling: mm -> meters
            d_tensor = torch.from_numpy(d_np / self.DEPTH_SCALE_FACTOR)

            images.append(img_tensor)
            depths.append(d_tensor)
            poses.append(torch.from_numpy(pose))

        if not images:
            raise RuntimeError("All frames failed to load!")

        # Create batch of Intrinsic matrices
        K_tensor = torch.from_numpy(self.intrinsic_matrix).unsqueeze(0).repeat(len(images), 1, 1)

        return {
            "cam_to_world": torch.stack(poses),     # (N, 4, 4)
            "cam_K": K_tensor,                      # (N, 3, 3)
            "rgb": torch.stack(images),             # (N, H, W, 3)
            "depth_zbuffer": torch.stack(depths)    # (N, H, W)
        }