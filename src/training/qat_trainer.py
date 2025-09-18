import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.quantization as quant
from torch.quantization import QConfig, default_observer
import math
import time
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import json

from src.models.transformer import SmallTransformer
from src.data.loader import create_dataloaders

def calculate_perplexity(loss):
    """Convert loss to perplexity"""
    return math.exp(loss)

def prepare_model_for_qat(model, device):
    """Prepare model for quantization-aware training"""
    
    # Set quantization configuration
    # Use float_qparams_weight_only_qconfig for embedding layers
    model.qconfig = quant.float_qparams_weight_only_qconfig
    
    # Prepare model for QAT
    model_prepared = quant.prepare_qat(model)
    
    print("Model prepared for Quantization-Aware Training")
    print(f"QConfig: {model.qconfig}")
    
    return model_prepared

def evaluate_model(model, dataloader, device, distributed=False, is_quantized=False):
    """Evaluate model on validation/test set"""
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for input_ids, targets in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            
            # For QAT models, we don't use mixed precision during evaluation
            if is_quantized:
                logits, loss = model(input_ids, targets)
            else:
                with torch.amp.autocast('cuda'):
                    logits, loss = model(input_ids, targets)
            
            total_loss += loss.item() * targets.numel()
            total_tokens += targets.numel()
    
    # Reduce across processes if DDP
    if distributed:
        loss_tensor = torch.tensor([total_loss, total_tokens], dtype=torch.float64, device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        total_loss = loss_tensor[0].item()
        total_tokens = int(loss_tensor[1].item())

    avg_loss = total_loss / total_tokens
    perplexity = calculate_perplexity(avg_loss)
    
    return avg_loss, perplexity

def save_checkpoint(model, optimizer, epoch, train_loss, val_loss, checkpoint_dir, model_config):
    """Save model checkpoint with quantization info"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
        'model_config': model_config,
        'quantization_aware': True,  # Flag to indicate this is a QAT model
    }
    checkpoint_path = os.path.join(checkpoint_dir, f'qat_checkpoint_epoch_{epoch}.pt')
    torch.save(checkpoint, checkpoint_path)
    print(f"QAT Checkpoint saved: {checkpoint_path}")

def convert_to_quantized_model(model_prepared):
    """Convert QAT model to fully quantized model"""
    model_prepared.eval()
    model_quantized = quant.convert(model_prepared)
    return model_quantized

def train_qat_model(
    model, 
    train_loader, 
    val_loader, 
    device, 
    model_config,
    num_epochs=5,
    learning_rate=1e-4,
    weight_decay=0.01,
    grad_clip=1.0,
    checkpoint_dir='qat_checkpoints',
    save_every=1,
    distributed=False
):
    """Main QAT training function"""
    
    # Prepare model for QAT
    model = prepare_model_for_qat(model, device)
    
    # Setup optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Training history
    train_losses = []
    val_losses = []
    train_perplexities = []
    val_perplexities = []
    
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    if rank == 0:
        print(f"Starting QAT training on {device} (world_size={world_size})")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    best_val_loss = float('inf')
    best_ckpt_path = None

    for epoch in range(num_epochs):
        # Set epoch for DistributedSampler to reshuffle each epoch
        if distributed and hasattr(train_loader, 'sampler') and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        
        # Training phase
        model.train()
        epoch_loss = 0
        epoch_tokens = 0
        
        progress_bar = tqdm(train_loader, desc=f"QAT Epoch {epoch+1}/{num_epochs}") if rank == 0 else train_loader
        
        for batch_idx, (input_ids, targets) in enumerate(progress_bar):
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass without mixed precision for QAT
            logits, loss = model(input_ids, targets)
            
            # Backward pass
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            
            # Update metrics
            epoch_loss += loss.item() * targets.numel()
            epoch_tokens += targets.numel()
            
            # Update progress bar
            current_loss = epoch_loss / epoch_tokens
            current_ppl = calculate_perplexity(current_loss)
            if rank == 0 and hasattr(progress_bar, 'set_postfix'):
                progress_bar.set_postfix({
                    'Loss': f'{current_loss:.4f}',
                    'PPL': f'{current_ppl:.2f}',
                    'LR': f'{optimizer.param_groups[0]["lr"]:.2e}'
                })
        
        # Calculate epoch metrics
        avg_train_loss = epoch_loss / epoch_tokens
        train_ppl = calculate_perplexity(avg_train_loss)
        
        # Validation phase
        avg_val_loss, val_ppl = evaluate_model(model, val_loader, device, 
                                               distributed=distributed, is_quantized=True)
        
        # Update learning rate
        scheduler.step()
        
        # Store metrics
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_perplexities.append(train_ppl)
        val_perplexities.append(val_ppl)
        
        # Print epoch results
        if rank == 0:
            print(f"\nQAT Epoch {epoch+1}/{num_epochs} Results:")
            print(f"Train Loss: {avg_train_loss:.4f}, Train PPL: {train_ppl:.2f}")
            print(f"Val Loss: {avg_val_loss:.4f}, Val PPL: {val_ppl:.2f}")
            print("-" * 60)
        
        # Save checkpoint
        if rank == 0 and (epoch + 1) % save_every == 0:
            save_checkpoint(model, optimizer, epoch+1, avg_train_loss, avg_val_loss, 
                          checkpoint_dir, model_config)

        # Track and save best based on validation loss
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_ckpt_path = os.path.join(checkpoint_dir, 'qat_best.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'train_loss': avg_train_loss,
                'model_config': model_config,
                'quantization_aware': True,
            }, best_ckpt_path)
            if rank == 0:
                print(f"Best QAT checkpoint updated: {best_ckpt_path} (val_loss={best_val_loss:.4f})")
    
    return model, {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_perplexities': train_perplexities,
        'val_perplexities': val_perplexities
    }

def plot_training_curves(history, save_path='qat_training_curves.png'):
    """Plot training and validation curves for QAT"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    epochs = range(1, len(history['train_losses']) + 1)
    
    # Loss curves
    ax1.plot(epochs, history['train_losses'], 'b-', label='Train Loss')
    ax1.plot(epochs, history['val_losses'], 'r-', label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('QAT Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Perplexity curves
    ax2.plot(epochs, history['train_perplexities'], 'b-', label='Train PPL')
    ax2.plot(epochs, history['val_perplexities'], 'r-', label='Val PPL')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Perplexity')
    ax2.set_title('QAT Training and Validation Perplexity')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def get_model_config():
    """Get the 30M model configuration used in normal training"""

    return {'d_model': 256, 'n_heads': 8, 'n_layers': 6, 'd_ff': 1024}

def train_qat_30m_model(config, common_config):
    """Train the 30M model with QAT"""
    model_size = "30M"
    print(f"\n{'='*60}")
    print(f"TRAINING QAT MODEL: {model_size}")
    print(f"{'='*60}")
    
    # Device setup - QAT works better on single GPU
    # Disable DDP for QAT to avoid synchronization issues
    distributed = False  # Force single GPU for QAT
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    rank = 0  # Rank 0 for single GPU
    print(f"Using device: {device} (Single GPU mode for QAT)")
    
    # Load data
    if rank == 0:
        print("Loading WikiText-103 dataset...")
    train_loader, val_loader, test_loader, vocab_size, tokenizer = create_dataloaders(
        seq_len=common_config['seq_len'],
        batch_size=common_config['batch_size'],
        num_workers=4,
        distributed=False  # No distributed sampling for QAT
    )
    
    # Create model with same config as normal training (no optimizations)
    model = SmallTransformer(
        vocab_size=vocab_size,
        d_model=config['d_model'],
        n_heads=config['n_heads'],
        n_layers=config['n_layers'],
        max_seq_len=common_config['seq_len'],
        d_ff=config['d_ff'],
        dropout=common_config['dropout'],
        use_sdp_attention=False,  # No FlashAttention
        use_gradient_checkpointing=False  # No gradient checkpointing
    ).to(device)
    
    if rank == 0:
        print(f"QAT Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Setup checkpoint directory
    checkpoint_dir = f'qat_trained_models_{model_size}'
    
    # Train model with QAT
    trained_model, history = train_qat_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        model_config={**config, 'vocab_size': vocab_size, 'max_seq_len': common_config['seq_len']},
        num_epochs=common_config['num_epochs'],
        learning_rate=common_config['learning_rate'],
        weight_decay=common_config['weight_decay'],
        grad_clip=common_config['grad_clip'],
        checkpoint_dir=checkpoint_dir,
        distributed=distributed
    )
    
    # Save final QAT model
    if rank == 0:
        final_model_path = os.path.join(checkpoint_dir, f'qat_model_{model_size}_params_final.pt')
        torch.save({
            'model_state_dict': trained_model.state_dict(),
            'model_config': {**config, 'vocab_size': vocab_size, 'max_seq_len': common_config['seq_len']},
            'quantization_aware': True,
        }, final_model_path)
        print(f"Final QAT model saved: {final_model_path}")
        
        # Plot training curves
        plot_save_path = os.path.join(checkpoint_dir, f'qat_training_curves_{model_size}.png')
        plot_training_curves(history, save_path=plot_save_path)
        
        # Save training history
        history_path = os.path.join(checkpoint_dir, f'qat_training_history_{model_size}.json')
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)
        print(f"Training history saved: {history_path}")
    
    # Final evaluation on test set
    if rank == 0:
        print("Evaluating QAT model on test set...")
        test_loss, test_ppl = evaluate_model(trained_model, test_loader, device, is_quantized=True)
        print(f"QAT Test Loss: {test_loss:.4f}, Test PPL: {test_ppl:.2f}")
        
        # Save test results
        test_results = {
            'model_size': model_size,
            'test_loss': test_loss,
            'test_perplexity': test_ppl,
            'quantization_aware': True
        }
        
        test_results_path = os.path.join(checkpoint_dir, f'qat_test_results_{model_size}.json')
        with open(test_results_path, 'w') as f:
            json.dump(test_results, f, indent=2)
        print(f"Test results saved: {test_results_path}")
    
    if distributed:
        dist.destroy_process_group()
    
    return trained_model, history

def main():
    """Main function to train the 30M QAT model"""
    print("QUANTIZATION-AWARE TRAINING (QAT) - 30M MODEL")
    print("="*60)
    print("Training 30M model with the same configuration as normal training,")
    print("but with quantization-aware training enabled for fair comparison.")
    print("="*60)
    
    # Common configuration (same as normal training)
    common_config = {
        'seq_len': 256,
        'batch_size': 32,  # Matches reduced batch size from model_size_performance_analysis.py
        'dropout': 0.1,
        'num_epochs': 5,   # Matches normal training epochs
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'grad_clip': 1.0,
    }
    
    # Get 30M model configuration
    config = get_model_config()
    
    # Train the 30M model with QAT
    try:
        print("\nStarting QAT training for 30M model...")
        trained_model, history = train_qat_30m_model(config, common_config)
        print("Completed QAT training for 30M model")
    except Exception as e:
        print(f"Error training 30M model: {e}")
        return
    
    print("\n" + "="*60)
    print("QAT TRAINING COMPLETED!")
    print("="*60)
    print("QAT model saved in 'qat_trained_models_30M/' directory")
    print("This model can now be compared with the normal trained 30M model")
    print("for perplexity and performance analysis.")

if __name__ == "__main__":
    main()
