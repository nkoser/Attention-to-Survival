# Attention-to-Survival Fusion for Hip-Fracture Risk Prediction

Official implementation of **Attention-to-Survival Fusion (ATSF)**, a multimodal survival analysis framework for long-term hip-fracture risk prediction from pelvic radiographs and clinical risk factors.

ATSF combines radiographic image features with structured clinical variables through attention-based fusion and predicts time-dependent fracture risk with a deep conditional transformation model (DCTM) survival head.

## Repository Scope

This repository contains the code required for the main experimental pipeline:

- ATSF multimodal model with ViT image encoder, clinical tokenization, attention fusion, and DCTM head.
- Deep learning baseline with frozen ResNet-50 image features, clinical risk factors, and DCTM head.
- CoxPH and FRAX-style clinical baselines.
- Evaluation utilities for C-index, AUC, bootstrap confidence intervals, Kaplan-Meier analysis, and attention visualization.
- Privacy-safe configuration templates with relative paths.

The repository intentionally does **not** include raw data, CSV tables, radiographs, generated figures, model weights, checkpoints, W&B runs, pretrained model archives, or manuscript PDFs.

## Structure

```text
config/                 Training, evaluation, and sweep configs
dataset/                Dataset wrappers and image preprocessing
models/                 ATSF, DCTM, and baseline model definitions
evaluation/             Metric, bootstrap, and Kaplan-Meier utilities
create_pseudo_report/   Clinical encoding utilities used by the pipeline
examples/               Synthetic CSV templates for the expected data layout
data/                   Local data placeholder, ignored by Git
results/                Local output placeholder, ignored by Git
```

## Installation

Create an environment with Python 3.10+ and install the dependencies:

```bash
pip install -r requirements.txt
```

Install the PyTorch build appropriate for your CUDA version if the default wheel is not suitable for your system.

## Data Setup

Place local data under `data/` or update the paths in `config/*.yaml`.

Synthetic CSV templates are provided in `examples/`:

- `examples/pseudo_train_val.csv`
- `examples/pseudo_test.csv`

The training CSV referenced by `config/base_config.yaml` should contain at least:

- `ID`, `Path`, `Side`, `use`
- `V1HIPF`, `V1HIPI`
- all clinical variables listed in `data.continuous` and `data.categorical`

`Path` is interpreted relative to `data_dir`.

## Training

Train the ATSF model:

```bash
python train_fusion_model_dctm.py
```

Train the deep learning baseline:

```bash
python train_dl_baseline_model.py
```

By default, W&B logging is disabled and outputs are written under `runs/`.

## Evaluation

Run model inference from the checkpoint configured in `config/evaluation_config.yaml`:

```bash
python test_dctm.py
```

Run CoxPH / FRAX-style baselines:

```bash
python calculate_cox_models.py
```

Compute bootstrapped C-index and AUC summaries:

```bash
python evaluation/evaluate_results.py --help
```

Generated predictions, metrics, attention maps, and plots should be written under `results/`.

## Reproducibility Notes

- Config defaults are relative and privacy-safe.
- Checkpoints and generated artifacts are ignored by Git.
- The default ATSF config follows the multimodal bilateral setup used for the main results.
- The DL baseline uses a frozen ResNet-50 feature extractor, matching the experimental setup.

## Citation

If you use this code, please cite the corresponding MIDL 2026 paper. BibTeX metadata can be added here once the final proceedings entry is available.
