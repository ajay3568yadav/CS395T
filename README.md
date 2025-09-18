# CSE395T: Transformer Optimization Research

This repository contains research on transformer model optimization, including quantization-aware training, model scaling, and various performance optimization techniques.

## Project Structure

```
├── src/                    # Source code
│   ├── models/            # Model definitions
│   ├── data/              # Data loading utilities
│   ├── training/          # Training pipelines
│   └── utils/             # Utility functions
├── scripts/               # Executable scripts
├── analysis/              # Analysis and comparison tools
├── experiments/           # Saved models and training artifacts
├── results/               # Analysis results and outputs
├── data/                  # Data and cache files
├── configs/               # Configuration files
```

## Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### Training Models

#### Normal Training
```bash
# Basic training with config file
python scripts/train_models.py --config configs/training_configs/normal_training.yaml --model_size 1M

# Override specific parameters
python scripts/train_models.py --config configs/training_configs/normal_training.yaml --model_size 30M --num_epochs 5 --batch_size 16

# Training without config file (uses default configuration system)
python scripts/train_models.py --model_size 10M --num_epochs 3
```

#### Quantization-Aware Training (QAT)
```bash
# Basic QAT training
python scripts/train_qat.py --config configs/training_configs/qat_training.yaml --model_size 30M

# Override QAT parameters
python scripts/train_qat.py --model_size 30M --num_epochs 3 --batch_size 16 --learning_rate 5e-5
```

#### Command Line Options
- `--model_size`: Choose from `1M`, `10M`, `20M`, `30M` 
- `--num_epochs`: Number of training epochs (overrides config)
- `--batch_size`: Training batch size (overrides config)
- `--learning_rate`: Learning rate (overrides config)
- `--config`: Path to YAML config file (optional)

### Running Analysis
```bash
# Compare normal vs QAT models
python analysis/model_comparison/normal_vs_qat.py

# Context length analysis
python analysis/model_comparison/perplexity_analysis.py

# Model scaling analysis
python analysis/model_scaling/size_analysis.py

# Optimization analysis
python analysis/optimization_analysis/optimization_study.py
```

## Configuration System

This project uses YAML configuration files for reproducible experiments:

- `configs/model_configs/`: Model architecture definitions (1M, 10M, 20M, 30M parameters)
- `configs/training_configs/`: Training hyperparameters (normal_training.yaml, qat_training.yaml)
- `configs/data_configs/`: Dataset configurations (wikitext103.yaml)

### Configuration Loading Priority
1. Command line arguments (highest priority)
2. YAML config file (if specified with `--config`)
3. Default configuration system (lowest priority)

### Example: Override Training Parameters
```bash
# Use config file but override epochs and batch size
python scripts/train_models.py \
  --config configs/training_configs/normal_training.yaml \
  --model_size 1M \
  --num_epochs 1 \
  --batch_size 8
```

## Key Components

- **Model Architecture**: Small transformer implementation with attention mechanisms
- **Training**: Normal and quantization-aware training pipelines
- **Optimization**: FlashAttention, gradient checkpointing, mixed precision
- **Analysis**: Model comparison, scaling analysis, performance profiling

## Results

- **Model Scaling**: Evaluated 1M, 10M, 20M, and 30M parameter models
- **QAT vs Normal**: 12.4% perplexity increase with quantization-aware training
- **Context Length**: Performance degradation with longer contexts across all model sizes

## License

This project is for educational/research purposes as part of CS395T coursework.
