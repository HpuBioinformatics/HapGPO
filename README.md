# HapGPO

**Phased Diploid *de novo* Genome Assembly via Dual-Branch Graph-Mamba and Proximal Policy Optimization**

[![Python 3.9](https://img.shields.io/badge/python-3.9-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8.0%20(CUDA%2012.8)-red.svg)](https://pytorch.org/)
[![DGL 2.1](https://img.shields.io/badge/DGL-2.1.0-green.svg)](https://www.dgl.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

**HapGPO** is a deep learning and reinforcement learning framework for phased diploid *de novo* genome assembly from PacBio HiFi reads and trio k-mer data. It combines heterogeneous graph representation learning with sequential decision-making to resolve complex assembly graphs into accurate maternal and paternal haplotypes:

1. **Trio-Aware Unitig Graph Construction (`data_gen/`)**: Converts `hifiasm` unitig graphs and parental `yak` k-mer databases into scale-invariant, ML-ready DGL/NetworkX assembly graphs.
2. **Decoupled Dual-Branch Edge Scoring & Pruning (`training/`)**: Uses `GAMModel` with two parameter-independent branches:
   - **Score Branch (`DirectedLineGATv2`)**: Operates on a sparse directed line graph with path-continuation and branch-competition attention to score candidate edges.
   - **Cut Branch (`GraphMambaCut`)**: Combines Random Walk Structural Encoding (RWSE), directional GINE layers, and bidirectional Graph-Mamba blocks to detect and prune malicious (cross-strand / cross-chromosome) edges.
3. **RL-Guided Haplotype Decoding (`decoding/`)**: Integrates `PathMambaModel` sequence-context scoring with a permutation-equivariant `MaskablePPO` policy to traverse branching regions and reconstruct phased diploid contigs (`hap1.fasta` and `hap2.fasta`).

## Prerequisites

- **OS**: Linux (x86_64)
- **GPU**: NVIDIA GPU with CUDA support (**required** for `mamba-ssm` CUDA kernels; tested with CUDA 12.8)
- **Tools**: Conda/Miniconda, Git, Make, GCC/G++

## Quick Start & Installation

### Option 1: Automated Setup (Recommended)

```bash
chmod +x setup.sh
./setup.sh
```

This creates the `HapGPO` Conda environment from `environment.yml` and compiles external bioinformatics tools (`hifiasm`, `yak`, `PBSIM3`) into `vendor/`.

### Option 2: Manual Setup

```bash
# 1. Create and activate the Conda environment
conda env create -f environment.yml
conda activate HapGPO

# 2. Compile external bioinformatics tools into vendor/
python install_tools.py
```

For detailed instructions and troubleshooting, see [HapGPO_installation.md](HapGPO_installation.md).

## Pre-trained Model Weights

Pre-trained weights are included in `model_weights/` so you can run diploid genome assembly directly without retraining:

| File | Description |
|---|---|
| `GAM_edge4d_full32_best.pt` | Dual-branch `GAMModel` weights (edge scoring & malicious-edge pruning) |
| `path_mamba_ic002_trained.pt` | `PathMambaModel` weights for path-context coherence scoring |
| `ppo_bippo_32g_agent.zip` | `MaskablePPO` RL policy archive (**keep as `.zip`**, do not extract) |
| `max_out_degree.txt` | Action-space dimension metadata (`K=16`) required by the PPO policy |

## Usage

### 1. End-to-End Diploid Genome Assembly (Recommended)

Run the complete pipeline (`yak` -> `hifiasm` -> graph construction -> dual-branch scoring -> PPO decoding) from raw reads:

```bash
conda activate HapGPO

python HapGPO.py \
    --reads /path/to/child_hifi/*.fastq.gz \
    --pat_reads /path/to/paternal/*.fastq.gz \
    --mat_reads /path/to/maternal/*.fastq.gz \
    --out /path/to/output_dir \
    --sample sample_name \
    --threads 32 \
    --device cuda:0
```

If you already have `hifiasm` GFA / `yak` outputs or a pre-built dataset directory:

```bash
# Reuse existing hifiasm GFA and parental yak files
python HapGPO.py \
    --hifiasm_dir /path/to/hifiasm_out \
    --out /path/to/output_dir \
    --sample sample_name \
    --device cuda:0

# Run decoding directly on a pre-built dataset directory
python HapGPO.py \
    --dataset_dir /path/to/dataset \
    --skip_graph_build \
    --out /path/to/output_dir \
    --sample sample_name \
    --device cuda:0
```

Outputs are written to `<out>/assembly/hap1.fasta` (paternal) and `<out>/assembly/hap2.fasta` (maternal).

### 2. Step-by-Step Pipeline & Training

#### (a) Data Generation
```bash
python data_gen/GMP_Unitig_Produced.py \
    --data_path /path/to/dataset \
    --config configs/GMP_Simulation.yml
```

#### (b) Dual-Branch `GAMModel` Training
```bash
python training/train.py \
    --data_path /path/to/training/dgl_graphs \
    --data_config configs/GMP_Simulation.yml \
    --hyper_config configs/config.yml \
    --device cuda:0 \
    --run_name HapGPO_gam_run \
    --wandb your_wandb_project
```

Optional `--arch_mode` supports `dual` (default), `linegat_only`, and `mamba_only` for ablation studies.

#### (c) Standalone PPO Decoding
```bash
python decoding/GMP_Decoding_Main.py \
    --model model_weights/GAM_edge4d_full32_best.pt \
    --config configs/config.yml \
    --strategy_config decoding/GMP_Decode_Config.yml \
    --dataset /path/to/dataset \
    --filename sample_name \
    --strategy ppo \
    --device cuda:0 \
    --ass_out_dir /path/to/output/
```

#### (d) PPO Policy Training (Optional)
```bash
python decoding/GMP_Train_PPO.py --help
```

## Project Structure

```
HapGPO/
├── HapGPO.py                       # End-to-end diploid genome assembly entry point
├── data_gen/                      # Unitig graph generation and pruning
│   ├── GMP_Unitig_Produced.py
│   └── GMP_Unitig_Pruning.py
├── training/                      # Dual-branch GAMModel architecture and training
│   ├── GAM.py
│   ├── train.py
│   └── utils.py
├── decoding/                      # Graph pruning, PathMamba, and MaskablePPO decoding
│   ├── GMP_Decoding_Main.py
│   ├── GMP_Decode_Pipeline.py
│   ├── GMP_Path_Search.py
│   ├── GMP_Graph_Pruning.py
│   ├── GMP_Visited_Mask.py
│   ├── GMP_Path_Mamba.py
│   ├── GMP_PPO_Policy.py
│   ├── GMP_RL_Feature_Env.py
│   ├── GMP_Multi_Graph_Env.py
│   ├── GMP_Train_PPO.py
│   ├── GMP_Eval_Metrics.py
│   └── GMP_Decode_Config.yml
├── model_weights/                 # Pre-trained GAM, PathMamba, and MaskablePPO weights
│   ├── GAM_edge4d_full32_best.pt
│   ├── path_mamba_ic002_trained.pt
│   ├── ppo_bippo_32g_agent.zip
│   └── max_out_degree.txt
├── configs/                       # Model and dataset YAML configurations
├── environment.yml                # Unified Conda environment (CUDA GPU)
├── setup.sh                       # Automated environment & tool setup script
├── install_tools.py               # External bioinformatics tool compiler
├── HapGPO_installation.md          # Detailed installation & troubleshooting guide
└── LICENSE                        # MIT License
```

## Configuration

- `configs/config.yml`: Model architecture and training hyperparameters.
- `configs/GMP_Simulation.yml`: Dataset and path configuration template.
- `decoding/GMP_Decode_Config.yml`: Decoding thresholds, `PathMamba`, and `MaskablePPO` parameters.

When using `python install_tools.py`, external binaries are placed under `vendor/`:
- `hifiasm`: `vendor/hifiasm/hifiasm`
- `yak`: `vendor/yak/yak`
- `PBSIM3`: `vendor/pbsim3/src/pbsim`

## Dependencies

- **Deep Learning & RL**: PyTorch (`2.8.0` + CUDA `12.8`), DGL (`2.1.0`), `mamba-ssm` (`2.3.1`), Gymnasium (`1.0.0`), Stable-Baselines3 (`2.7.1`), SB3-Contrib (`2.7.1`)
- **Scientific & Bioinformatics**: NumPy (`1.26.4`), SciPy, Pandas, Scikit-learn, NetworkX, Biopython, Edlib, PyLiftover, PyYAML, tqdm, Weights & Biases
- **External Tools**: `hifiasm` (v0.25.0), `yak`, `PBSIM3` (optional, for read simulation)

## Citation

If you use HapGPO in your research, please cite:

```bibtex
@article{HapGPO2026,
  title={HapGPO: Phased Diploid de novo Genome Assembly via Dual-Branch Graph-Mamba and Proximal Policy Optimization},
  author={HapGPO Authors},
  year={2026},
  note={Manuscript in preparation}
}
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Uses [hifiasm](https://github.com/chhylp123/hifiasm) and [yak](https://github.com/lh3/yak) for initial unitig graph construction and trio k-mer binning.
- Builds upon concepts from [GNNome](https://github.com/lbcb-sci/GNNome) and [DipGNNome](https://github.com/lbcb-sci/DipGNNome).
