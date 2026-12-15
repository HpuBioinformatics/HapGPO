#!/bin/bash

# GMPPO Environment Setup Script (CUDA GPU Required)
set -e

echo "=== GMPPO Environment Setup ==="

if ! command -v conda &> /dev/null; then
    echo "Error: Conda is not installed or not in PATH."
    echo "Please install Miniconda/Anaconda first: https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

if ! command -v nvidia-smi &> /dev/null; then
    echo "Warning: nvidia-smi not found. GMPPO requires a CUDA-capable GPU for mamba-ssm."
fi

echo "Creating conda environment 'gmppo' from environment.yml..."
conda env create -f environment.yml

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gmppo

if [ -f "install_tools.py" ]; then
    echo ""
    echo "Installing external bioinformatics tools..."
    python install_tools.py
fi

echo ""
echo "=== GMPPO Setup Complete ==="
echo "Activate the environment with:"
echo "  conda activate gmppo"
echo ""
echo "Verify installation:"
echo "  python -c \"import torch, dgl, mamba_ssm; print('CUDA:', torch.cuda.is_available())\""
echo "  python GMPPO.py --help"
