import sys
import os
import argparse
import torch

# Add the project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.trainer import train_model, evaluate_model, save_model_weights
from src.models.transformer import SmallTransformer
from src.data.loader import create_dataloaders
from src.utils.config_loader import ConfigLoader, load_config_from_args

def main():
    parser = argparse.ArgumentParser(description='Train transformer models')
    parser.add_argument('--model_size', type=str, default='30M', 
                       choices=['1M', '10M', '20M', '30M'],
                       help='Model size to train')
    parser.add_argument('--config', type=str, help='Path to config file (overrides other args)')
    parser.add_argument('--num_epochs', type=int, help='Number of epochs (overrides config)')
    parser.add_argument('--batch_size', type=int, help='Batch size (overrides config)')
    parser.add_argument('--learning_rate', type=float, help='Learning rate (overrides config)')
    parser.add_argument('--training_type', type=str, default='normal_training',
                       choices=['normal_training'], help='Training configuration type')
    parser.add_argument('--dataset', type=str, default='wikitext103', help='Dataset configuration')
    
    args = parser.parse_args()
    
    # Load configuration
    if args.config:
        # Load from specific config file
        import yaml
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        
        if 'experiment' not in config:
            config['experiment'] = {
                'name': f"{args.training_type}_{args.model_size}",
                'model_size': args.model_size,
                'training_type': args.training_type
            }
        
        # Need to load model config separately when using direct YAML
        from src.utils.config_loader import ConfigLoader
        loader = ConfigLoader()
        model_config = loader.load_model_config(args.model_size)
        config['model'] = model_config['model']
        config['optimizations'] = model_config['optimizations']
        
        # Set up directory paths
        config['training']['checkpoint_dir'] = f'experiments/checkpoints/{args.training_type}/{args.model_size}'
        config['training']['model_save_dir'] = f'experiments/models/{args.training_type}/{args.model_size}'
        
    else:
        # Load from configuration system
        config = load_config_from_args(args)
    
    # Override with command line arguments (applies to both config loading methods)
    if args.num_epochs:
        config['training']['num_epochs'] = args.num_epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.learning_rate:
        config['training']['learning_rate'] = args.learning_rate
    
    print(f"Training {args.model_size} model with {args.training_type} configuration")
    print(f"Experiment: {config['experiment']['name']}")
    print(f"Model: {config['model']['estimated_params']:,} parameters")
    print("=" * 60)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    try:
        # Load data
        print("Loading WikiText-103 dataset...")
        
        # Handle different config structures and ensure proper types
        cache_dir = config.get('data', {}).get('cache_dir', 'data/cache_new')
        seq_len = int(config['training']['seq_len'])
        batch_size = int(config['training']['batch_size'])
        num_workers = int(config['training']['num_workers'])
        
        train_loader, val_loader, test_loader, vocab_size, tokenizer = create_dataloaders(
            seq_len=seq_len,
            batch_size=batch_size,
            num_workers=num_workers,
            cache_dir=cache_dir
        )
        
        # Create model
        model = SmallTransformer(
            vocab_size=vocab_size,
            d_model=config['model']['d_model'],
            n_heads=config['model']['n_heads'],
            n_layers=config['model']['n_layers'],
            max_seq_len=config['model']['max_seq_len'],
            d_ff=config['model']['d_ff'],
            dropout=config['model']['dropout'],
            use_sdp_attention=config['optimizations']['use_sdp_attention'],
            use_gradient_checkpointing=config['optimizations']['use_gradient_checkpointing']
        ).to(device)
        
        print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
        
        # Train model
        print(f"\nStarting training for {config['training']['num_epochs']} epochs...")
        
        # Ensure proper type conversion for training parameters
        num_epochs = int(config['training']['num_epochs'])
        learning_rate = float(config['training']['learning_rate'])
        weight_decay = float(config['training']['weight_decay'])
        grad_clip = float(config['training']['grad_clip'])
        
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            num_epochs=num_epochs,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            checkpoint_dir=config['training']['checkpoint_dir']
        )
        
        # Save final model
        model_save_dir = config['training']['model_save_dir']
        os.makedirs(model_save_dir, exist_ok=True)
        model_save_path = os.path.join(model_save_dir, f"model_{args.model_size}_params_final.pt")
        save_model_weights(model, model_save_path)
        
        # Final evaluation
        print("\nEvaluating on test set...")
        test_loss, test_ppl = evaluate_model(model, test_loader, device)
        print(f"Final Test Loss: {test_loss:.4f}, Test PPL: {test_ppl:.2f}")
        
        print(f"\nTraining completed successfully!")
        print(f"Model saved to: {model_save_path}")
        
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())