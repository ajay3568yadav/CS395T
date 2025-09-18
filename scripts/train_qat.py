import sys
import os
import argparse
import torch

# Add the project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.qat_trainer import train_qat_model, prepare_model_for_qat, get_model_config
from src.models.transformer import SmallTransformer
from src.data.loader import create_dataloaders
from src.utils.config_loader import ConfigLoader

def main():
    parser = argparse.ArgumentParser(description='Train models with Quantization-Aware Training')
    parser.add_argument('--model_size', type=str, default='30M', 
                       choices=['30M'],  # Currently only 30M is supported in QAT
                       help='Model size to train')
    parser.add_argument('--config', type=str, help='Path to QAT config file')
    parser.add_argument('--num_epochs', type=int, help='Number of epochs (overrides config)')
    parser.add_argument('--batch_size', type=int, help='Batch size (overrides config)')
    parser.add_argument('--learning_rate', type=float, help='Learning rate (overrides config)')
    
    args = parser.parse_args()
    
    # Load QAT configuration
    if args.config:
        import yaml
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        # Load QAT configuration from config system
        loader = ConfigLoader()
        model_config = loader.load_model_config(args.model_size)
        training_config = loader.load_training_config('qat_training')
        data_config = loader.load_data_config('wikitext103')
        
        # Merge configurations
        config = loader.merge_configs(model_config, training_config, data_config)
        config['experiment'] = {
            'model_size': args.model_size,
            'training_type': 'qat_training',
            'dataset': 'wikitext103',
            'name': f"qat_training_{args.model_size}_wikitext103"
        }
    
    # Override with command line arguments
    if args.num_epochs:
        config['training']['num_epochs'] = args.num_epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.learning_rate:
        config['training']['learning_rate'] = args.learning_rate
    
    print("QUANTIZATION-AWARE TRAINING (QAT)")
    print("=" * 60)
    print(f"Training {args.model_size} model with QAT")
    print(f"Experiment: {config['experiment']['name']}")
    print(f"Model: {config['model']['estimated_params']:,} parameters")
    print(f"Quantization: {config['quantization']['qconfig']}")
    print("=" * 60)
    
    # Device setup - QAT works better on single GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} (Single GPU mode for QAT)")
    
    try:
        # Load data
        print("Loading WikiText-103 dataset...")
        train_loader, val_loader, test_loader, vocab_size, tokenizer = create_dataloaders(
            seq_len=config['training']['seq_len'],
            batch_size=config['training']['batch_size'],
            num_workers=config['training']['num_workers'],
            cache_dir=config['data']['cache_dir'],
            distributed=False  # No distributed sampling for QAT
        )
        
        # Create model with same config as normal training (no optimizations for QAT)
        model = SmallTransformer(
            vocab_size=vocab_size,
            d_model=config['model']['d_model'],
            n_heads=config['model']['n_heads'],
            n_layers=config['model']['n_layers'],
            max_seq_len=config['model']['max_seq_len'],
            d_ff=config['model']['d_ff'],
            dropout=config['model']['dropout'],
            use_sdp_attention=config['optimizations']['use_sdp_attention'],  # Disabled for QAT
            use_gradient_checkpointing=config['optimizations']['use_gradient_checkpointing']  # Disabled for QAT
        ).to(device)
        
        print(f"QAT Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
        
        # Setup checkpoint directory
        checkpoint_dir = config['quantization']['checkpoint_dir']
        model_save_dir = config['quantization']['model_save_dir']
        
        # Train model with QAT
        print(f"\nStarting QAT training for {config['training']['num_epochs']} epochs...")
        trained_model, history = train_qat_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            model_config=config['model'],
            num_epochs=config['training']['num_epochs'],
            learning_rate=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay'],
            grad_clip=config['training']['grad_clip'],
            checkpoint_dir=checkpoint_dir
        )
        
        print(f"\nQAT Training completed successfully!")
        print(f"QAT model saved in '{checkpoint_dir}' directory")
        print("This model can now be converted to INT8 for deployment")
        
    except Exception as e:
        print(f"QAT Training failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())