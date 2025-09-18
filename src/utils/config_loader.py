#!/usr/bin/env python3
"""
Configuration Loading Utilities

This module provides utilities for loading and merging YAML configuration files
for different experiments and model configurations.
"""

import yaml
import os
from typing import Dict, Any, Optional
from pathlib import Path

class ConfigLoader:
    """Utility class for loading and managing configuration files"""
    
    def __init__(self, config_root: str = "configs"):
        """Initialize config loader with root config directory"""
        self.config_root = Path(config_root)
        
    def load_yaml(self, config_path: str) -> Dict[str, Any]:
        """Load a YAML configuration file"""
        full_path = self.config_root / config_path
        
        if not full_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {full_path}")
            
        with open(full_path, 'r') as f:
            config = yaml.safe_load(f)
            
        return config
    
    def load_model_config(self, model_size: str) -> Dict[str, Any]:
        """Load model configuration for a specific size"""
        config_path = f"model_configs/transformer_{model_size}.yaml"
        return self.load_yaml(config_path)
    
    def load_training_config(self, training_type: str = "normal_training") -> Dict[str, Any]:
        """Load training configuration"""
        config_path = f"training_configs/{training_type}.yaml"
        return self.load_yaml(config_path)
    
    def load_data_config(self, dataset: str = "wikitext103") -> Dict[str, Any]:
        """Load data configuration"""
        config_path = f"data_configs/{dataset}.yaml"
        return self.load_yaml(config_path)
    
    def merge_configs(self, *configs: Dict[str, Any]) -> Dict[str, Any]:
        """Merge multiple configuration dictionaries"""
        merged = {}
        
        for config in configs:
            for key, value in config.items():
                if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                    # Recursively merge dictionaries
                    merged[key] = self.merge_configs(merged[key], value)
                else:
                    merged[key] = value
                    
        return merged
    
    def load_experiment_config(self, 
                             model_size: str, 
                             training_type: str = "normal_training",
                             dataset: str = "wikitext103") -> Dict[str, Any]:
        """Load complete experiment configuration"""
        model_config = self.load_model_config(model_size)
        training_config = self.load_training_config(training_type)
        data_config = self.load_data_config(dataset)
        
        # Merge all configurations
        experiment_config = self.merge_configs(model_config, training_config, data_config)
        
        # Add experiment metadata
        experiment_config['experiment'] = {
            'model_size': model_size,
            'training_type': training_type,
            'dataset': dataset,
            'name': f"{training_type}_{model_size}_{dataset}"
        }
        
        return experiment_config
    
    def save_config(self, config: Dict[str, Any], output_path: str):
        """Save configuration to YAML file"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, indent=2)
    
    def list_available_configs(self) -> Dict[str, list]:
        """List all available configuration files"""
        configs = {
            'models': [],
            'training': [],
            'data': []
        }
        
        # List model configs
        model_dir = self.config_root / "model_configs"
        if model_dir.exists():
            configs['models'] = [f.stem for f in model_dir.glob("*.yaml")]
        
        # List training configs
        training_dir = self.config_root / "training_configs"
        if training_dir.exists():
            configs['training'] = [f.stem for f in training_dir.glob("*.yaml")]
            
        # List data configs
        data_dir = self.config_root / "data_configs"
        if data_dir.exists():
            configs['data'] = [f.stem for f in data_dir.glob("*.yaml")]
            
        return configs


def load_config_from_args(args) -> Dict[str, Any]:
    """Helper function to load config from command line arguments"""
    loader = ConfigLoader()
    
    model_size = getattr(args, 'model_size', '30M')
    training_type = getattr(args, 'training_type', 'normal_training')
    dataset = getattr(args, 'dataset', 'wikitext103')
    
    config = loader.load_experiment_config(model_size, training_type, dataset)
    
    # Override with command line arguments if provided
    if hasattr(args, 'batch_size') and args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if hasattr(args, 'learning_rate') and args.learning_rate:
        config['training']['learning_rate'] = args.learning_rate
    if hasattr(args, 'num_epochs') and args.num_epochs:
        config['training']['num_epochs'] = args.num_epochs
    
    return config


if __name__ == "__main__":
    loader = ConfigLoader()
    
    # List available configs
    available = loader.list_available_configs()
    print("Available configurations:")
    for category, configs in available.items():
        print(f"  {category}: {configs}")
    
    # Load a complete experiment configuration
    config = loader.load_experiment_config("30M", "normal_training", "wikitext103")
    print(f"\nExperiment config loaded: {config['experiment']['name']}")
    print(f"Model parameters: {config['model']['estimated_params']:,}")
    print(f"Training epochs: {config['training']['num_epochs']}")
