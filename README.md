# Locate3D Custom Pipeline Automation

This project implements an automated, end-to-end pipeline for **Locate3D**, allowing users to extract data from a ROS Bag file, preprocess it into a 3D point cloud with large-scale feature embeddings (CLIP, DINO), and infer the 3D bounding box coordinates for a specific target object described in natural language.

The entire process is managed via a single Python script, `orchestrate_pipeline.py`.

## 🚀 Pipeline Overview

The pipeline executes three sequential steps:

1.  **Extraction:** Converts raw ROS Bag data (`.bag`) into images, depth maps, and placeholder poses. (Handled by `locate3d_RGBD_data/extract_data.py`)

2.  **Preprocessing:** Merges images/depth with poses to create a featured 3D point cloud (`scene_001.pt`), using VRAM-safe sequential processing. (Handled by `preprocessing/run_custom_preprocessing.py`)

3.  **Inference:** Loads the featured point cloud and predicts the bounding box coordinates (Center: X, Y, Z; Size: W, H, D) based on a text query. (Handled by `examples/run_custom_inference.py`)

## 📋 Prerequisites

### 1. Project Dependencies

This project relies on several specialized libraries, including PyTorch, rosbags, numpy, and specialized project modules (`Locate3D`, `FeatureLifter3D`).

### 2. Data File Placement (Crucial Step)

The pipeline is configured for maximum portability. It expects the raw ROS Bag files to be placed in a single, fixed input directory:

**Required Input Path:** `./locate3d_RGBD_data/bag_files/`

**Action:** Before running the pipeline, please create this folder and place your target `.bag` file inside it.

```bash
# Create the necessary input directory
mkdir -p locate3d_RGBD_data/bag_files/

# Copy your recording here (Example)
cp /path/to/your/recording.bag locate3d_RGBD_data/bag_files/
```

## ⚙️ Running the Automated Pipeline

The entry point for the entire workflow is the `orchestrate_pipeline.py` script.

### Syntax

```bash
python orchestrate_pipeline.py --bag_name <BAG_FILENAME> [OPTIONS...]
```

### Mandatory Input

| Argument | Description | Example |
| :--- | :--- | :--- |
| `--bag_name` | **REQUIRED.** The file name of the ROS bag located in `./locate3d_RGBD_data/bag_files/`. | `20251110_173337.bag` |

### Optional Configuration Arguments

These arguments control the quality, speed, and target of the pipeline:

| Argument | Default | Step Affected | Description |
| :--- | :--- | :--- | :--- |
| `--target_object` | `chair` | Inference (Step 3) | The natural language term used to locate the object. |
| `--frame_skip` | `10` | Preprocessing (Step 2) | Process every $N^{th}$ frame. Lower skip = denser point cloud but slower processing. |
| `--resize` | `320` | Preprocessing (Step 2) | Target width for input images before feature extraction (e.g., `320` results in $320 \times 240$ images). |

### Example Execution

To run the pipeline on `my_scene.bag`, target a `"keyboard"`, and skip only 5 frames for higher quality:

```bash
python orchestrate_pipeline.py \
    --bag_name my_scene.bag \
    --target_object "keyboard" \
    --frame_skip 5 \
    --resize 640
```

## 💾 Output Location

All extracted images, depth maps, and the final featured point cloud will be saved within the project directory structure, ensuring a clean separation of generated files.

| Output Component | Location | Purpose |
| :--- | :--- | :--- |
| **Extracted Data** | `./locate3d_RGBD_data/{color, depth, pose, intrinsics}/` | Input for the preprocessing step. |
| **Point Cloud Cache** | `./cache/Custom/scene_001.pt` | The single, featured 3D point cloud used for inference. This file is **overwritten** with every successful run. |