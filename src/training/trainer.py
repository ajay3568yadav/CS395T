import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import math
import time
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

from src.models.transformer import SmallTransformer
from src.data.loader import create_dataloaders

def calculate_perplexity(loss):
    """Convert loss to perplexity"""
    return math.exp(loss)

def evaluate_model(model, dataloader, device, distributed=False):
    """Evaluate model on validation/test set"""
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for input_ids, targets in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            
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

def save_checkpoint(model, optimizer, epoch, train_loss, val_loss, checkpoint_dir):
    """Save model checkpoint"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
    }
    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch}.pt')
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved: {checkpoint_path}")

def save_model_weights(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Model weights saved: {path}")

def train_model(
    model, 
    train_loader, 
    val_loader, 
    device, 
    num_epochs=5,
    learning_rate=1e-4,
    weight_decay=0.01,
    grad_clip=1.0,
    checkpoint_dir='checkpoints',
    save_every=1,
    distributed=False
):
    """Main training function"""
    
    # Setup optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Mixed precision scaler
    scaler = GradScaler('cuda')
    
    # Training history
    train_losses = []
    val_losses = []
    train_perplexities = []
    val_perplexities = []
    
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    if rank == 0:
        print(f"Starting training on {device} (world_size={world_size})")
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
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}") if rank == 0 else train_loader
        
        for batch_idx, (input_ids, targets) in enumerate(progress_bar):
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass with mixed precision
            with torch.amp.autocast('cuda'):
                logits, loss = model(input_ids, targets)
            
            # Backward pass
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            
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
        avg_val_loss, val_ppl = evaluate_model(model, val_loader, device, distributed=distributed)
        
        # Update learning rate
        scheduler.step()
        
        # Store metrics
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_perplexities.append(train_ppl)
        val_perplexities.append(val_ppl)
        
        # Print epoch results
        if rank == 0:
            print(f"\nEpoch {epoch+1}/{num_epochs} Results:")
            print(f"Train Loss: {avg_train_loss:.4f}, Train PPL: {train_ppl:.2f}")
            print(f"Val Loss: {avg_val_loss:.4f}, Val PPL: {val_ppl:.2f}")
            print("-" * 60)
        
        # Save checkpoint
        if rank == 0 and (epoch + 1) % save_every == 0:
            save_checkpoint(model, optimizer, epoch+1, avg_train_loss, avg_val_loss, checkpoint_dir)

        # Track and save best based on validation loss
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_ckpt_path = os.path.join(checkpoint_dir, 'best.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'train_loss': avg_train_loss,
            }, best_ckpt_path)
            if rank == 0:
                print(f"Best checkpoint updated: {best_ckpt_path} (val_loss={best_val_loss:.4f})")
    
    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_perplexities': train_perplexities,
        'val_perplexities': val_perplexities
    }

def plot_training_curves(history, save_path='training_curves.png'):
    """Plot training and validation curves"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    epochs = range(1, len(history['train_losses']) + 1)
    
    # Loss curves
    ax1.plot(epochs, history['train_losses'], 'b-', label='Train Loss')
    ax1.plot(epochs, history['val_losses'], 'r-', label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Perplexity curves
    ax2.plot(epochs, history['train_perplexities'], 'b-', label='Train PPL')
    ax2.plot(epochs, history['val_perplexities'], 'r-', label='Val PPL')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Perplexity')
    ax2.set_title('Training and Validation Perplexity')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

# Main training script
if __name__ == "__main__":
    # Configuration
    config = {
        'seq_len': 256,          # Sequence length
        'batch_size': 32,          # Batch size (reduced for 4-GPU training)
        'd_model': 256,          # Model dimension
        'n_heads': 8,            # Number of attention heads
        'n_layers': 4,           # Number of transformer layers
        'd_ff': 1024,            # Feed-forward dimension
        'dropout': 0.1,          # Dropout rate
        'num_epochs': 10,        # Number of training epochs
        'learning_rate': 1e-4,   # Learning rate
        'weight_decay': 0.01,    # Weight decay
        'grad_clip': 1.0,        # Gradient clipping
    }
    
    # Device setup
    # Distributed init
    distributed = int(os.environ.get('WORLD_SIZE', '1')) > 1
    if distributed:
        dist.init_process_group(backend='nccl')
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if (not distributed) or dist.get_rank() == 0:
        print(f"Using device: {device}")
    
    # Load data
    print("Loading WikiText-103 dataset...")
    train_loader, val_loader, test_loader, vocab_size, tokenizer = create_dataloaders(
        seq_len=config['seq_len'],
        batch_size=config['batch_size'],
        num_workers=4,
        distributed=distributed
    )
    
    # Create model
    model = SmallTransformer(
        vocab_size=vocab_size,
        d_model=config['d_model'],
        n_heads=config['n_heads'],
        n_layers=config['n_layers'],
        max_seq_len=config['seq_len'],
        d_ff=config['d_ff'],
        dropout=config['dropout']
    ).to(device)

    if distributed:
        model = DDP(model, device_ids=[device.index], output_device=device.index)
    
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Train model
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=config['num_epochs'],
        learning_rate=config['learning_rate'],
        weight_decay=config['weight_decay'],
        grad_clip=config['grad_clip'],
        distributed=distributed
    )
    
    # Plot training curves
    plot_training_curves(history)
    
    # Final evaluation on test set
    if (not distributed) or dist.get_rank() == 0:
        print("Evaluating on test set...")
        test_loss, test_ppl = evaluate_model(model, test_loader, device)
        print(f"Test Loss: {test_loss:.4f}, Test PPL: {test_ppl:.2f}")
        print("Training completed!")

    if distributed:
        dist.destroy_process_group()