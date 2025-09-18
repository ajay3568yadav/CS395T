#!/usr/bin/env python3
"""
Compare Normal vs QAT Model Performance

This script compares the perplexity and performance metrics between
normally trained models and quantization-aware trained (QAT) models.
"""

import torch
import torch.quantization
import json
import os
import sys
import math
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Add project root to Python path for imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.models.transformer import SmallTransformer
from src.data.loader import create_dataloaders
import numpy as np

def load_model_and_evaluate(model_path, model_config, device, test_loader, is_qat=False):
    """Load a model and evaluate its performance"""
    
    try:
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device)
        
        # Extract model config
        if 'model_config' in checkpoint:
            config = checkpoint['model_config']
        else:
            config = model_config
        
        # Create model
        model = SmallTransformer(
            vocab_size=config['vocab_size'],
            d_model=config['d_model'],
            n_heads=config['n_heads'],
            n_layers=config['n_layers'],
            max_seq_len=config['max_seq_len'],
            d_ff=config['d_ff'],
            dropout=0.1,
            use_sdp_attention=False,
            use_gradient_checkpointing=False
        ).to(device)
        
        # Load state dict
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        # Handle DDP saved models
        if any(key.startswith('module.') for key in state_dict.keys()):
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        
        if is_qat:
            # For QAT models, prepare model exactly as during training
            model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
            torch.quantization.prepare_qat(model, inplace=True)
            
            # Load the QAT state dict (includes quantization parameters)
            try:
                model.load_state_dict(state_dict, strict=False)
                print(f"  QAT model loaded successfully")
            except Exception as e:
                print(f"  Warning: Partial QAT model loading: {e}")
                # Try to load only the basic model weights
                basic_state_dict = {}
                for key, value in state_dict.items():
                    # Skip quantization-specific keys and try to load basic weights
                    if not any(skip_word in key for skip_word in ['activation_post_process', 'weight_fake_quant']):
                        basic_state_dict[key] = value
                model.load_state_dict(basic_state_dict, strict=False)
            
            # Keep model in QAT mode for evaluation
            model.eval()
        else:
            # Normal model loading
            model.load_state_dict(state_dict)
        
        # Evaluate model
        model.eval()
        total_loss = 0
        total_tokens = 0
        
        with torch.no_grad():
            for input_ids, targets in test_loader:
                input_ids = input_ids.to(device)
                targets = targets.to(device)
                
                if is_qat:
                    # For QAT models, don't use mixed precision
                    logits, loss = model(input_ids, targets)
                else:
                    # For normal models, use mixed precision
                    with torch.amp.autocast('cuda'):
                        logits, loss = model(input_ids, targets)
                
                total_loss += loss.item() * targets.numel()
                total_tokens += targets.numel()
        
        avg_loss = total_loss / total_tokens
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        return avg_loss, perplexity, True
        
    except Exception as e:
        print(f"Error loading model {model_path}: {e}")
        return None, None, False

def compare_models():
    """Compare normal vs QAT models"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load test data
    print("Loading test dataset...")
    _, _, test_loader, vocab_size, _ = create_dataloaders(
        seq_len=256,
        batch_size=16,
        num_workers=2
    )
    
    # Model configuration for 30M model only (matches actual config from model_size_performance.json for fair cmparison)
    # This gives 30,536,192 actual parameters as used in normal training
    model_config = {'d_model': 256, 'n_heads': 8, 'n_layers': 6, 'd_ff': 1024}
    model_config.update({'vocab_size': vocab_size, 'max_seq_len': 256})
    
    results = []
    
    # Only evaluate 30M model
    model_size = '30M'
    config = model_config
    print(f"\nEvaluating {model_size} models...")
    
    # Model paths in the new structure
    normal_path = f'experiments/models/normal/{model_size}/model_{model_size}_params_best.pt'
    qat_path = f'experiments/models/qat/{model_size}/qat_model_{model_size}_params_final.pt'
    qat_best_path = f'experiments/models/qat/{model_size}/qat_best.pt'
    
    # different QAT paths
    qat_model_path = None
    if os.path.exists(qat_best_path):
        qat_model_path = qat_best_path
    elif os.path.exists(qat_path):
        qat_model_path = qat_path
    
    # Evaluate normal model
    normal_loss, normal_ppl, normal_success = None, None, False
    if os.path.exists(normal_path):
        normal_loss, normal_ppl, normal_success = load_model_and_evaluate(
            normal_path, config, device, test_loader, is_qat=False
        )
        if normal_success:
            print(f"  Normal model - Loss: {normal_loss:.4f}, Perplexity: {normal_ppl:.2f}")
    else:
        print(f"  Normal model not found: {normal_path}")
    
    # Evaluate QAT model
    qat_loss, qat_ppl, qat_success = None, None, False
    if qat_model_path:
        qat_loss, qat_ppl, qat_success = load_model_and_evaluate(
            qat_model_path, config, device, test_loader, is_qat=True
        )
        if qat_success:
            print(f"  QAT model - Loss: {qat_loss:.4f}, Perplexity: {qat_ppl:.2f}")
    else:
        print(f"  QAT model not found")
    
    # Calculate differences
    if normal_success and qat_success:
        ppl_diff = qat_ppl - normal_ppl
        ppl_percent_change = (ppl_diff / normal_ppl) * 100
        print(f"  Perplexity difference: {ppl_diff:+.2f} ({ppl_percent_change:+.1f}%)")
    
    # Store results
    results.append({
        'model_size': model_size,
        'normal_loss': normal_loss,
        'normal_perplexity': normal_ppl,
        'qat_loss': qat_loss,
        'qat_perplexity': qat_ppl,
        'normal_available': normal_success,
        'qat_available': qat_success,
        'perplexity_difference': qat_ppl - normal_ppl if (normal_success and qat_success) else None,
        'perplexity_percent_change': ((qat_ppl - normal_ppl) / normal_ppl * 100) if (normal_success and qat_success) else None
    })
    
    return results

def create_comparison_plots(results):
    """Create comparison plots"""
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Filter for available results
    available_results = df[(df['normal_available'] == True) & (df['qat_available'] == True)]
    
    if len(available_results) == 0:
        print("No models available for comparison")
        return
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Creates comparison plots - simpler layout for single model
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Perplexity Comparison (Bar Chart)
    model_sizes = available_results['model_size']
    x = np.arange(len(model_sizes))
    width = 0.35
    
    normal_ppls = available_results['normal_perplexity']
    qat_ppls = available_results['qat_perplexity']
    
    bars1 = ax1.bar(x - width/2, normal_ppls, width, label='Normal Training', 
                    color='#1f77b4', alpha=0.8, edgecolor='black')
    bars2 = ax1.bar(x + width/2, qat_ppls, width, label='QAT Training', 
                    color='#ff7f0e', alpha=0.8, edgecolor='black')
    
    ax1.set_xlabel('Model Size', fontweight='bold')
    ax1.set_ylabel('Perplexity', fontweight='bold')
    ax1.set_title('Perplexity Comparison: Normal vs QAT', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_sizes)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # value labels
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
    
    for bar in bars2:
        height = bar.get_height()
        ax1.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
    
    # Plot 2: Percentage Change and Difference
    ppl_percent_changes = available_results['perplexity_percent_change']
    ppl_diffs = available_results['perplexity_difference']
    
    # Show both percentage and absolute difference
    color = 'green' if ppl_percent_changes.iloc[0] <= 0 else 'red'
    
    ax2.bar(['Percentage Change'], [ppl_percent_changes.iloc[0]], 
            color=color, alpha=0.7, edgecolor='black', width=0.4)
    ax2.set_ylabel('Perplexity Change (%)', fontweight='bold')
    ax2.set_title('QAT Impact on 30M Model', fontweight='bold')
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    ax2.annotate(f'{ppl_percent_changes.iloc[0]:+.1f}%',
                xy=(0, ppl_percent_changes.iloc[0]),
                xytext=(0, 3 if ppl_percent_changes.iloc[0] > 0 else -15), 
                textcoords="offset points",
                ha='center', va='bottom' if ppl_percent_changes.iloc[0] > 0 else 'top', 
                fontsize=12, fontweight='bold')
    
    textstr = f'Absolute Difference:\n{ppl_diffs.iloc[0]:+.2f} points'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax2.text(0.02, 0.98, textstr, transform=ax2.transAxes, fontsize=10,
            verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('normal_vs_qat_comparison.png', dpi=300, bbox_inches='tight')
    print("Comparison plot saved: normal_vs_qat_comparison.png")
    plt.show()

def main():
    """Main comparison function for 30M model"""
    print("NORMAL vs QAT MODEL COMPARISON - 30M MODEL")
    print("="*60)
    
    # Compare models
    results = compare_models()
    
    # Save results to CSV
    df = pd.DataFrame(results)
    df.to_csv('normal_vs_qat_comparison.csv', index=False)
    print("\nComparison results saved: normal_vs_qat_comparison.csv")
    
    # Create plots
    create_comparison_plots(results)
    
    # Print summary
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    
    available_results = df[(df['normal_available'] == True) & (df['qat_available'] == True)]
    
    if len(available_results) > 0:
        avg_ppl_change = available_results['perplexity_percent_change'].mean()
        print(f"Average perplexity change: {avg_ppl_change:+.1f}%")
        
        better_count = len(available_results[available_results['perplexity_difference'] < 0])
        worse_count = len(available_results[available_results['perplexity_difference'] > 0])
        
        print(f"Models with better perplexity (QAT < Normal): {better_count}")
        print(f"Models with worse perplexity (QAT > Normal): {worse_count}")
    else:
        print("No models available for comparison")
        print("Make sure both normal and QAT models are trained")

if __name__ == "__main__":
    main()