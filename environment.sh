#!/bin/bash

# --- CONFIGURATION FOR SPEED ---
# 1. Target ONLY your GPU (RTX 2070 Super)
# This prevents compiling for 3090/4090/H100, saving massive time.
export TORCH_CUDA_ARCH_LIST="7.5"

# 2. Limit parallel compilation jobs to prevent RAM overflow
export MAX_JOBS=4

# 3. Ensure CUDA path is visible
export PATH=/usr/local/cuda/bin:$PATH

echo "=========================================="
echo "🚀 Starting Optimized Installation for RTX 2070 Super"
echo "Target Arch: Turing (7.5)"
echo "Target Flash-Attn: v1.x (v2 not supported on 2070)"
echo "=========================================="

# --- STEP 1: CREATE ENVIRONMENT ---
# Assumes environment_version2.yml does NOT contain flash-attn or PyG
echo "[1/5] Creating Conda Environment..."
conda env create -f environment_version1.yml --force

# --- STEP 2: ACTIVATE ENVIRONMENT ---
# Initialize Conda hook for shell script support
eval "$(conda shell.bash hook)"
conda activate locate-3d

# Verify activation
if [[ "$CONDA_DEFAULT_ENV" != "locate-3d" ]]; then
    echo "❌ Error: Failed to activate environment. Exiting."
    exit 1
fi

# --- STEP 3: INSTALL PYG (PRE-COMPILED) ---
echo "[3/5] Installing PyG Libraries (Binaries)..."
# Using -f link to avoid local compilation time
pip install torch-scatter torch-cluster torch-geometric -f https://data.pyg.org/whl/torch-2.3.1+cu121.html

# --- STEP 4: PREPARE BUILD TOOLS ---
echo "[4/5] Installing Build Tools (Ninja)..."
# Ninja is required for fast parallel compilation
pip install packaging ninja

# --- STEP 5: INSTALL FLASH ATTENTION (Fixed for RTX 2070) ---
echo "[5/5] Compiling Flash Attention v1 (Optimized)..."

# CRITICAL CHANGE HERE:
# 1. "flash-attn<2": Forces version 1.x (v2 crashes on RTX 2070)
# 2. --no-build-isolation: Uses the already installed PyTorch/Ninja
# 3. --no-cache-dir: Prevents using broken cached builds from previous attempts
pip install "flash-attn<2" --no-build-isolation --no-cache-dir

echo "=========================================="
echo "✅ Installation Complete!"
echo "Run 'conda activate locate-3d' to start using it."
echo "=========================================="