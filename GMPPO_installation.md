# GMPPO Installation Guide

This guide describes how to set up the **GMPPO** environment and external bioinformatics tools.

## Prerequisites

### System & Hardware Requirements
- **Linux** (x86_64)
- **NVIDIA GPU with CUDA support** (required for `mamba-ssm` / `GraphMambaCut`, tested with CUDA 12.8)
- **Conda or Miniconda**
- **Git**, **Make**, and **GCC/G++** (for compiling external bioinformatics tools)

## Installation Methods

### Method 1: Automated Setup (Recommended)

Run the unified setup script to create the `gmppo` Conda environment and compile external tools:

```bash
chmod +x setup.sh
./setup.sh
```

This script will:
1. Create the `gmppo` Conda environment from `environment.yml` (Python 3.9, PyTorch 2.8.0 + CUDA 12.8, DGL 2.1.0, `mamba-ssm`, `sb3-contrib`, etc.).
2. Run `install_tools.py` to download and compile `hifiasm`, `yak`, and `PBSIM3` into `vendor/`.

### Method 2: Step-by-Step Manual Setup

#### 1. Create the Conda Environment
```bash
conda env create -f environment.yml
conda activate gmppo
```

#### 2. Compile External Bioinformatics Tools
Run the helper script:
```bash
python install_tools.py
```

Or compile them manually inside `vendor/`:

1. **hifiasm** (v0.25.0):
   ```bash
   mkdir -p vendor && cd vendor
   git clone [https://github.com/chhylp123/hifiasm.git](https://github.com/chhylp123/hifiasm.git) --branch 0.25.0 --single-branch hifiasm
   cd hifiasm && make
   ```

2. **yak**:
   ```bash
   cd vendor
   git clone [https://github.com/lh3/yak.git](https://github.com/lh3/yak.git) yak
   cd yak && make
   ```

3. **PBSIM3** (optional, for synthetic read simulation):
   ```bash
   cd vendor
   git clone [https://github.com/yukiteruono/pbsim3.git](https://github.com/yukiteruono/pbsim3.git) pbsim3
   cd pbsim3 && ./configure && make
   ```

## Verification

Activate the environment and verify core dependencies, CUDA availability, and CLI entry points:

```bash
conda activate gmppo

# 1. Verify PyTorch, CUDA, DGL, Mamba, and SB3-Contrib
python -c "import torch, dgl, mamba_ssm, sb3_contrib; print('CUDA available:', torch.cuda.is_available())"

# 2. Verify main pipeline and decoding CLI
python GMPPO.py --help
python decoding/GMP_Decoding_Main.py --help
```

## Troubleshooting

1. **Compilation Errors for External Tools**:
   - Ensure `gcc`, `g++`, `make`, and `zlib` headers are installed (e.g., `sudo apt-get install build-essential zlib1g-dev` on Ubuntu).
2. **CUDA / `mamba-ssm` Issues**:
   - Check NVIDIA driver status with `nvidia-smi`.
   - Ensure your PyTorch CUDA version matches your installed `mamba-ssm` wheel and system driver.
3. **NumPy / DGL Compatibility**:
   - Keep `numpy==1.26.4` (as pinned in `environment.yml`); `dgl==2.1.0` is not compatible with NumPy 2.x.

## File Structure After Installation

```
GMPPO/
├── vendor/                    # Compiled external tools
│   ├── hifiasm/               # hifiasm binary (vendor/hifiasm/hifiasm)
│   ├── yak/                   # yak binary (vendor/yak/yak)
│   └── pbsim3/                # PBSIM3 binary (vendor/pbsim3/src/pbsim)
├── environment.yml            # Unified Conda environment (GPU)
├── install_tools.py           # External tool build script
├── setup.sh                   # Automated setup script
└── GMPPO_installation.md            # This file
```
