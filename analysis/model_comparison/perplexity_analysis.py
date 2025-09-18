#!/usr/bin/env python3
"""
Perplexity vs Context Length Analysis

This script loads different-sized trained models and evaluates their perplexity
scores across various context lengths (64, 128, 256, 512, 1024).

Results are saved to CSV and visualized in plots.
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
import json
from tqdm import tqdm
from collections import defaultdict
import math

# Add project root to Python path for imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import local modules
from src.models.transformer import SmallTransformer
from src.data.loader import create_dataloaders

class PPLContextAnalyzer:
    def __init__(self, device='cuda'):
        self.device = device
        self.results = defaultdict(list)
        
        # Model configurations from the trained models
        self.model_configs = {
            '1M': {
                'd_model': 32, 
                'n_heads': 4, 
                'n_layers': 1, 
                'd_ff': 128,
                'actual_params': 3237408,
                'model_path': 'experiments/models/normal/1M/model_1M_params_best.pt'
            },
            '10M': {
                'd_model': 128, 
                'n_heads': 4, 
                'n_layers': 2, 
                'd_ff': 512,
                'actual_params': 13295360,
                'model_path': 'experiments/models/normal/10M/model_10M_params_best.pt'
            },
            '20M': {
                'd_model': 128, 
                'n_heads': 8, 
                'n_layers': 12, 
                'd_ff': 512,
                'actual_params': 15278080,
                'model_path': 'experiments/models/normal/20M/model_20M_params_best.pt'
            },
            '30M': {
                'd_model': 256, 
                'n_heads': 8, 
                'n_layers': 6, 
                'd_ff': 1024,
                'actual_params': 30536192,
                'model_path': 'experiments/models/normal/30M/model_30M_params_best.pt'
            }
        }
        
        # Context lengths to evaluate
        self.context_lengths = [64, 128, 256, 512, 1024]
        
    def load_model(self, model_config, vocab_size=50257):
        """Load a model with the given configuration"""
        model_path = model_config['model_path']
        
        if os.path.exists(model_path):
            print(f"Loading model weights from {model_path}")
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Check if checkpoint has model_config and use it
            if 'model_config' in checkpoint:
                saved_config = checkpoint['model_config']
                print(f"Using saved model config: {saved_config}")
                model = SmallTransformer(
                    vocab_size=saved_config['vocab_size'],
                    d_model=saved_config['d_model'],
                    n_heads=saved_config['n_heads'],
                    n_layers=saved_config['n_layers'],
                    max_seq_len=saved_config['max_seq_len'],  # Use original max_seq_len
                    d_ff=saved_config['d_ff'],
                    dropout=0.1
                ).to(self.device)
                # Store the max sequence length for this model
                model._original_max_seq_len = saved_config['max_seq_len']
            else:
                # Fallback to provided config
                model = SmallTransformer(
                    vocab_size=vocab_size,
                    d_model=model_config['d_model'],
                    n_heads=model_config['n_heads'],
                    n_layers=model_config['n_layers'],
                    max_seq_len=512,  # default
                    d_ff=model_config['d_ff'],
                    dropout=0.1
                ).to(self.device)
                model._original_max_seq_len = 512
            
            # Load the actual model weights
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model.eval()
        else:
            print(f"Warning: Model file {model_path} not found. Using random weights.")
            model = SmallTransformer(
                vocab_size=vocab_size,
                d_model=model_config['d_model'],
                n_heads=model_config['n_heads'],
                n_layers=model_config['n_layers'],
                max_seq_len=512,  # Conservative default
                d_ff=model_config['d_ff'],
                dropout=0.1
            ).to(self.device)
            model._original_max_seq_len = 512
            
        return model
    
    def calculate_perplexity_for_context_length(self, model, dataloader, context_length, max_batches=100):
        """Calculate perplexity for a specific context length"""
        model.eval()
        total_loss = 0
        total_tokens = 0
        
        with torch.no_grad():
            batch_count = 0
            for input_ids, targets in tqdm(dataloader, desc=f"Context {context_length}", leave=False):
                if batch_count >= max_batches:
                    break
                    
                # Truncate to the specified context length
                if input_ids.size(1) > context_length:
                    input_ids = input_ids[:, :context_length]
                    targets = targets[:, :context_length]
                elif input_ids.size(1) < context_length:
                    # Skip sequences that are too short
                    continue
                
                input_ids = input_ids.to(self.device)
                targets = targets.to(self.device)
                
                try:
                    with torch.amp.autocast('cuda'):
                        logits, loss = model(input_ids, targets)
                    
                    total_loss += loss.item() * targets.numel()
                    total_tokens += targets.numel()
                    
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        print(f"OOM error at context length {context_length}, skipping batch")
                        torch.cuda.empty_cache()
                        continue
                    else:
                        raise e
                
                batch_count += 1
        
        if total_tokens == 0:
            return float('inf')
            
        avg_loss = total_loss / total_tokens
        perplexity = math.exp(avg_loss)
        
        return perplexity
    
    def evaluate_all_models(self, max_batches_per_context=50):
        """Evaluate all models across all context lengths"""
        print("Starting PPL vs Context Length Analysis")
        print("=" * 60)
        
        # Load test data for each context length
        print("Loading test datasets...")
        
        # Create dataloaders for different context lengths
        dataloaders = {}
        for context_length in self.context_lengths:
            try:
                _, _, test_loader, vocab_size, tokenizer = create_dataloaders(
                    seq_len=context_length,
                    batch_size=8,  # Smaller batch size for memory efficiency
                    num_workers=2,
                    cache_dir='data/cache_new'
                )
                dataloaders[context_length] = test_loader
                print(f"Created test loader for context length {context_length}")
            except Exception as e:
                print(f"Error creating dataloader for context {context_length}: {e}")
                continue
        
        # Evaluate each model
        for model_name, model_config in self.model_configs.items():
            print(f"\nEvaluating {model_name} model ({model_config['actual_params']:,} params)")
            print("-" * 40)
            
            try:
                # Load the model
                model = self.load_model(model_config, vocab_size)
                
                # Evaluate across context lengths
                for context_length in self.context_lengths:
                    if context_length not in dataloaders:
                        print(f"Skipping context length {context_length} (no dataloader)")
                        continue
                    
                    # Skip context lengths longer than model's max sequence length
                    if hasattr(model, '_original_max_seq_len') and context_length > model._original_max_seq_len:
                        print(f"Skipping context length {context_length} (exceeds model's max_seq_len of {model._original_max_seq_len})")
                        # Store NaN for skipped evaluations
                        self.results['model_name'].append(model_name)
                        self.results['model_params'].append(model_config['actual_params'])
                        self.results['context_length'].append(context_length)
                        self.results['perplexity'].append(float('nan'))
                        continue
                        
                    print(f"Evaluating context length {context_length}...")
                    
                    try:
                        ppl = self.calculate_perplexity_for_context_length(
                            model, 
                            dataloaders[context_length], 
                            context_length,
                            max_batches=max_batches_per_context
                        )
                        
                        # Store results
                        self.results['model_name'].append(model_name)
                        self.results['model_params'].append(model_config['actual_params'])
                        self.results['context_length'].append(context_length)
                        self.results['perplexity'].append(ppl)
                        
                        print(f"Context {context_length}: PPL = {ppl:.2f}")
                        
                    except Exception as e:
                        print(f"Error evaluating context {context_length}: {e}")
                        # Store NaN for failed evaluations
                        self.results['model_name'].append(model_name)
                        self.results['model_params'].append(model_config['actual_params'])
                        self.results['context_length'].append(context_length)
                        self.results['perplexity'].append(float('nan'))
                
                # Clean up model to save memory
                del model
                torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"Error loading/evaluating {model_name} model: {e}")
                continue
    
    def save_results_to_csv(self, filename='ppl_context_length_results.csv'):
        """Save results to CSV file"""
        df = pd.DataFrame(self.results)
        df.to_csv(filename, index=False)
        print(f"\nResults saved to {filename}")
        return df
    
    def create_visualization(self, df, save_path='ppl_context_length_analysis.png'):
        """Create visualization plots"""
        # Check if we have any data
        if df.empty or 'model_name' not in df.columns:
            print("No data available for visualization. Creating empty plot.")
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
            ax.text(0.5, 0.5, 'No data available\nModel loading failed', 
                   ha='center', va='center', fontsize=16, transform=ax.transAxes)
            ax.set_title('Perplexity vs Context Length Analysis - No Data')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.show()
            return fig
        
        plt.style.use('default')
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot 1: Line plot showing PPL vs context length for each model
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        markers = ['o', 's', '^', 'D']
        
        plotted_any = False
        for i, model in enumerate(['1M', '10M', '20M', '30M']):
            model_data = df[df['model_name'] == model]
            if not model_data.empty:
                ax1.plot(model_data['context_length'], model_data['perplexity'], 
                        marker=markers[i], linewidth=2, markersize=8, 
                        color=colors[i], label=f'{model} ({model_data.iloc[0]["model_params"]/1e6:.1f}M params)')
                plotted_any = True
        
        if not plotted_any:
            ax1.text(0.5, 0.5, 'No model data available', ha='center', va='center', transform=ax1.transAxes)
        
        ax1.set_xlabel('Context Length', fontsize=12)
        ax1.set_ylabel('Perplexity', fontsize=12)
        ax1.set_title('Perplexity vs Context Length by Model Size', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        if plotted_any:
            ax1.set_yscale('log')
        
        # Plot 2: Heatmap showing relative performance
        if plotted_any:
            pivot_df = df.pivot(index='model_name', columns='context_length', values='perplexity')
            pivot_df = pivot_df.reindex(['1M', '10M', '20M', '30M'])  # Order by model size
            
            # Create heatmap
            im = ax2.imshow(pivot_df.values, cmap='viridis_r', aspect='auto')
            
            # Set ticks and labels
            ax2.set_xticks(range(len(pivot_df.columns)))
            ax2.set_xticklabels(pivot_df.columns)
            ax2.set_yticks(range(len(pivot_df.index)))
            ax2.set_yticklabels([f'{model}\n({df[df["model_name"]==model].iloc[0]["model_params"]/1e6:.1f}M)' 
                                for model in pivot_df.index])
            
            # Add text annotations
            for i in range(len(pivot_df.index)):
                for j in range(len(pivot_df.columns)):
                    value = pivot_df.iloc[i, j]
                    if not np.isnan(value):
                        ax2.text(j, i, f'{value:.1f}', ha='center', va='center', 
                                color='white' if value > pivot_df.values[~np.isnan(pivot_df.values)].mean() else 'black',
                                fontweight='bold', fontsize=9)
            
            ax2.set_xlabel('Context Length', fontsize=12)
            ax2.set_ylabel('Model Size', fontsize=12)
            ax2.set_title('Perplexity Heatmap\n(Lower is Better)', fontsize=14, fontweight='bold')
            
            # Add colorbar
            cbar = plt.colorbar(im, ax=ax2, shrink=0.8)
            cbar.set_label('Perplexity', fontsize=12)
        else:
            ax2.text(0.5, 0.5, 'No data for heatmap', ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('Perplexity Heatmap - No Data')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
        plt.show()
        
        return fig
    
    def print_summary(self, df):
        """Print a summary of results"""
        print("\n" + "=" * 60)
        print("PERPLEXITY vs CONTEXT LENGTH ANALYSIS SUMMARY")
        print("=" * 60)
        
        if df.empty or 'model_name' not in df.columns:
            print("No results available - all models failed to load.")
            return
        
        for model in ['1M', '10M', '20M', '30M']:
            model_data = df[df['model_name'] == model]
            if not model_data.empty:
                print(f"\n{model} Model ({model_data.iloc[0]['model_params']/1e6:.1f}M parameters):")
                for _, row in model_data.iterrows():
                    if not np.isnan(row['perplexity']):
                        print(f"  Context {row['context_length']:4d}: PPL = {row['perplexity']:8.2f}")
                    else:
                        print(f"  Context {row['context_length']:4d}: PPL = {'N/A':>8}")
        
        # Find best model for each context length
        if 'context_length' in df.columns and not df['context_length'].empty:
            print(f"\nBest Model by Context Length:")
            print("-" * 30)
            for context in sorted(df['context_length'].unique()):
                context_data = df[df['context_length'] == context].dropna(subset=['perplexity'])
                if not context_data.empty:
                    best = context_data.loc[context_data['perplexity'].idxmin()]
                    print(f"Context {context:4d}: {best['model_name']} (PPL = {best['perplexity']:.2f})")

def main():
    """Main function to run the analysis"""
    print("Perplexity vs Context Length Analysis")
    print("=" * 60)
    print("This script evaluates different model sizes across context lengths:")
    print("- Context lengths: 64, 128, 256, 512, 1024")
    print("- Model sizes: 1M, 10M, 20M, 30M parameters")
    print("=" * 60)
    
    # Check if CUDA is available
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"Using GPU: {torch.cuda.get_device_name()}")
    else:
        device = 'cpu'
        print("Using CPU (this will be slow)")
    
    # Create analyzer
    analyzer = PPLContextAnalyzer(device=device)
    
    # Run evaluation
    try:
        analyzer.evaluate_all_models(max_batches_per_context=50)
        
        # Save results
        df = analyzer.save_results_to_csv('ppl_context_length_results.csv')
        
        # Create visualization
        analyzer.create_visualization(df, 'ppl_context_length_analysis.png')
        
        # Print summary
        analyzer.print_summary(df)
        
        print(f"\n{'='*60}")
        print("ANALYSIS COMPLETED SUCCESSFULLY!")
        print("Files generated:")
        print("- ppl_context_length_results.csv")
        print("- ppl_context_length_analysis.png")
        print("='*60")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
