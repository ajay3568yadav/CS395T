#!/usr/bin/env python3
"""
Optimization Strategy Analysis Script

This script analyzes different optimization strategies for transformer models:
1. Gradient Checkpointing - Memory usage analysis
2. FlashAttention - Throughput, memory, and accuracy analysis
3. Distributed Data Parallel (DDP) - Throughput analysis

Each strategy is analyzed independently to avoid interference.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import time
import psutil
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import numpy as np
import json
import os
import sys
import gc
from collections import defaultdict
import argparse

# Add project root to Python path for imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.models.transformer import SmallTransformer
from src.data.loader import create_dataloaders

class OptimizationAnalyzer:
    def __init__(self, device='cuda', results_dir='optimization_results'):
        self.device = device
        self.results_dir = results_dir
        self.results = defaultdict(list)
        os.makedirs(results_dir, exist_ok=True)
        
    def get_gpu_memory_usage(self):
        """Get current GPU memory usage in MB"""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            return {
                'allocated': torch.cuda.memory_allocated() / 1024**2,
                'reserved': torch.cuda.memory_reserved() / 1024**2,
                'max_allocated': torch.cuda.max_memory_allocated() / 1024**2,
                'max_reserved': torch.cuda.max_memory_reserved() / 1024**2
            }
        return {'allocated': 0, 'reserved': 0, 'max_allocated': 0, 'max_reserved': 0}
    
    def reset_peak_memory_stats(self):
        """Reset peak memory tracking"""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    
    def measure_throughput(self, model, dataloader, num_batches=50, use_mixed_precision=True):
        """Measure training throughput"""
        model.train()
        
        scaler = torch.amp.GradScaler('cuda') if use_mixed_precision else None
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        
        if not use_mixed_precision:
            model = model.float()
        
        # Warmup
        warmup_batches = 10
        for i, (input_ids, targets) in enumerate(dataloader):
            if i >= warmup_batches:
                break
            input_ids, targets = input_ids.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)
            
            if use_mixed_precision:
                with torch.amp.autocast('cuda'):
                    logits, loss = model(input_ids, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits, loss = model(input_ids, targets)
                loss.backward()
                optimizer.step()
            
            optimizer.zero_grad()
        
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        
        # Actual measurement
        start_time = time.time()
        total_tokens = 0
        
        for i, (input_ids, targets) in enumerate(dataloader):
            if i >= num_batches:
                break
                
            input_ids, targets = input_ids.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)
            total_tokens += targets.numel()
            
            if use_mixed_precision:
                with torch.amp.autocast('cuda'):
                    logits, loss = model(input_ids, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits, loss = model(input_ids, targets)
                loss.backward()
                optimizer.step()
            
            optimizer.zero_grad()
        
        torch.cuda.synchronize()
        end_time = time.time()
        
        elapsed_time = end_time - start_time
        tokens_per_sec = total_tokens / elapsed_time
        batches_per_sec = num_batches / elapsed_time
        
        return {
            'tokens_per_sec': tokens_per_sec,
            'batches_per_sec': batches_per_sec,
            'total_time': elapsed_time,
            'total_tokens': total_tokens
        }
    
    def evaluate_model_accuracy(self, model, dataloader, device):
        """Evaluate model accuracy (perplexity)"""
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
        
        avg_loss = total_loss / total_tokens
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        return avg_loss, perplexity
    
    def get_model_configs(self):
        """Get different model size configurations"""
        return {
            '1M': {'d_model': 128, 'n_heads': 4, 'n_layers': 2, 'd_ff': 512},
            '10M': {'d_model': 256, 'n_heads': 8, 'n_layers': 4, 'd_ff': 1024},
            '20M': {'d_model': 384, 'n_heads': 8, 'n_layers': 6, 'd_ff': 1536},
            '30M': {'d_model': 512, 'n_heads': 8, 'n_layers': 8, 'd_ff': 2048}
        }
    
    def analyze_gradient_checkpointing(self, vocab_size, baseline_model_path='checkpoints/best.pt'):
        """
        Analyze gradient checkpointing on/off vs memory usage for baseline model
        """
        print("=" * 60)
        print("GRADIENT CHECKPOINTING ANALYSIS")
        print("=" * 60)
        
        # Load baseline model configuration
        if os.path.exists(baseline_model_path):
            checkpoint = torch.load(baseline_model_path, map_location=self.device)
            print(f"Loaded baseline model from {baseline_model_path}")
            
            # Extract model configuration from checkpoint
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                # Handle DDP-saved models (remove 'module.' prefix)
                if any(key.startswith('module.') for key in state_dict.keys()):
                    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                
                # Infer model configuration from state dict
                vocab_size = state_dict['token_embedding.weight'].shape[0]
                d_model = state_dict['token_embedding.weight'].shape[1]
                max_seq_len = state_dict['position_embedding.weight'].shape[0]
                n_layers = len([k for k in state_dict.keys() if k.startswith('blocks.') and k.endswith('.attention.w_q.weight')])
                
                # Infer other parameters
                n_heads = 8  # Default assumption
                d_ff = d_model * 4  # Common ratio
                
                print(f"Inferred model config: vocab_size={vocab_size}, d_model={d_model}, max_seq_len={max_seq_len}, n_layers={n_layers}")
            else:
                print("No model_state_dict found in checkpoint, using default config")
                checkpoint = None
        else:
            print(f"Baseline model not found at {baseline_model_path}, using default config")
            checkpoint = None
        
        # Use inferred or default configuration
        if checkpoint and 'model_state_dict' in checkpoint:
            model_config = {
                'd_model': d_model,
                'n_heads': n_heads,
                'n_layers': n_layers,
                'd_ff': d_ff,
                'dropout': 0.1
            }
            # Test multiple context lengths, but only load baseline weights when compatible
            context_lengths = [128, 256, 512, 1024]
            # Filter out context lengths larger than reasonable limits
            context_lengths = [ctx for ctx in context_lengths if ctx <= 1024]
            print(f"Testing context lengths: {context_lengths}")
            print(f"Baseline model max_seq_len: {max_seq_len} (weights will only be loaded when compatible)")
        else:
            model_config = {
                'd_model': 256,
                'n_heads': 8,
                'n_layers': 4,
                'd_ff': 1024,
                'dropout': 0.1
            }
            context_lengths = [128, 256, 512, 1024]
        
        batch_size = 16
        
        for ctx_len in tqdm(context_lengths, desc="Gradient Checkpointing Analysis"):
            for use_checkpointing in [False, True]:
                try:
                    # Create model
                    model = SmallTransformer(
                        vocab_size=vocab_size,
                        max_seq_len=ctx_len,
                        use_gradient_checkpointing=use_checkpointing,
                        **model_config
                    ).to(self.device)
                    
                    # Load baseline weights only if context length matches the baseline model
                    weights_loaded = False
                    if checkpoint and 'model_state_dict' in checkpoint and ctx_len == max_seq_len:
                        try:
                            state_dict = checkpoint['model_state_dict']
                            # Handle DDP-saved models (remove 'module.' prefix)
                            if any(key.startswith('module.') for key in state_dict.keys()):
                                state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                            model.load_state_dict(state_dict)
                            weights_loaded = True
                        except Exception as e:
                            print(f"    Could not load baseline weights for ctx_len={ctx_len}: {e}")
                            weights_loaded = False
                    
                    # Create dummy data
                    input_ids = torch.randint(0, vocab_size, (batch_size, ctx_len), device=self.device)
                    targets = torch.randint(0, vocab_size, (batch_size, ctx_len), device=self.device)
                    
                    # Reset memory stats
                    self.reset_peak_memory_stats()
                    torch.cuda.empty_cache()
                    
                    # Measure memory during forward + backward pass
                    model.train()
                    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
                    scaler = torch.amp.GradScaler('cuda')
                    
                    with torch.amp.autocast('cuda'):
                        logits, loss = model(input_ids, targets)
                    
                    scaler.scale(loss).backward()
                    
                    torch.cuda.synchronize()
                    memory_stats = self.get_gpu_memory_usage()
                    
                    result = {
                        'context_length': ctx_len,
                        'batch_size': batch_size,
                        'gradient_checkpointing': use_checkpointing,
                        'allocated_mb': memory_stats['allocated'],
                        'reserved_mb': memory_stats['reserved'],
                        'max_allocated_mb': memory_stats['max_allocated'],
                        'max_reserved_mb': memory_stats['max_reserved'],
                        'baseline_weights_loaded': weights_loaded
                    }
                    
                    self.results['gradient_checkpointing'].append(result)
                    
                    print(f"  Context: {ctx_len}, Checkpointing: {use_checkpointing}, Memory: {memory_stats['max_allocated']:.0f}MB")
                    
                    # Cleanup
                    del model, optimizer, scaler, input_ids, targets, logits, loss
                    torch.cuda.empty_cache()
                    
                except Exception as e:
                    print(f"Error in gradient checkpointing analysis: {e}")
                    continue
        
        print("Gradient checkpointing analysis completed!")
    
    def analyze_flash_attention_throughput(self, vocab_size):
        """
        Analyze FlashAttention on/off throughput across different model sizes and context lengths
        """
        print("=" * 60)
        print("FLASH ATTENTION THROUGHPUT ANALYSIS")
        print("=" * 60)
        
        model_configs = self.get_model_configs()
        context_lengths = [128, 256, 512, 1024, 2048]
        batch_size = 8  # Smaller batch for larger models
        
        for model_size, config in model_configs.items():
            print(f"\nAnalyzing {model_size} model...")
            
            for ctx_len in tqdm(context_lengths, desc=f"{model_size} model"):
                for use_flash_attention in [False, True]:
                    try:
                        # Create model
                        model = SmallTransformer(
                            vocab_size=vocab_size,
                            max_seq_len=ctx_len,
                            use_sdp_attention=use_flash_attention,
                            **config
                        ).to(self.device)
                        
                        # Create dataloader
                        from torch.utils.data import DataLoader, TensorDataset
                        input_ids = torch.randint(0, vocab_size, (batch_size * 100, ctx_len))
                        targets = torch.randint(0, vocab_size, (batch_size * 100, ctx_len))
                        dataset = TensorDataset(input_ids, targets)
                        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
                        
                        # Measure throughput
                        throughput_stats = self.measure_throughput(model, dataloader, num_batches=20)
                        
                        result = {
                            'model_size': model_size,
                            'context_length': ctx_len,
                            'batch_size': batch_size,
                            'flash_attention': use_flash_attention,
                            'tokens_per_sec': throughput_stats['tokens_per_sec'],
                            'batches_per_sec': throughput_stats['batches_per_sec']
                        }
                        
                        self.results['flash_attention_throughput'].append(result)
                        
                        print(f"    Context: {ctx_len}, FlashAttention: {use_flash_attention}, Throughput: {throughput_stats['tokens_per_sec']:.0f} tokens/sec")
                        
                        # Cleanup
                        del model, dataloader, dataset, input_ids, targets
                        torch.cuda.empty_cache()
                        
                    except Exception as e:
                        print(f"Error in FlashAttention throughput analysis: {e}")
                        continue
        
        print("FlashAttention throughput analysis completed!")
    
    def analyze_flash_attention_memory(self, vocab_size, baseline_model_path='checkpoints/best.pt'):
        """
        Analyze FlashAttention on/off memory usage with baseline model
        """
        print("=" * 60)
        print("FLASH ATTENTION MEMORY ANALYSIS")
        print("=" * 60)
        
        # Load baseline model if available
        if os.path.exists(baseline_model_path):
            checkpoint = torch.load(baseline_model_path, map_location=self.device)
            print(f"Loaded baseline model from {baseline_model_path}")
            
            # Extract model configuration from checkpoint
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                # Handle DDP-saved models (remove 'module.' prefix)
                if any(key.startswith('module.') for key in state_dict.keys()):
                    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                
                # Infer model configuration from state dict
                vocab_size = state_dict['token_embedding.weight'].shape[0]
                d_model = state_dict['token_embedding.weight'].shape[1]
                max_seq_len = state_dict['position_embedding.weight'].shape[0]
                n_layers = len([k for k in state_dict.keys() if k.startswith('blocks.') and k.endswith('.attention.w_q.weight')])
                
                # Infer other parameters
                n_heads = 8  # Default assumption
                d_ff = d_model * 4  # Common ratio
                
                print(f"Inferred model config: vocab_size={vocab_size}, d_model={d_model}, max_seq_len={max_seq_len}, n_layers={n_layers}")
            else:
                print("No model_state_dict found in checkpoint, using default config")
                checkpoint = None
        else:
            print(f"Baseline model not found at {baseline_model_path}, using default config")
            checkpoint = None
        
        # Use inferred or default configuration
        if checkpoint and 'model_state_dict' in checkpoint:
            model_config = {
                'd_model': d_model,
                'n_heads': n_heads,
                'n_layers': n_layers,
                'd_ff': d_ff,
                'dropout': 0.1
            }
            # Test multiple context lengths for memory analysis
            context_lengths = [128, 256, 512, 1024]
            # Only keep lengths that are reasonable
            context_lengths = [ctx for ctx in context_lengths if ctx <= 1024]
        else:
            model_config = {
                'd_model': 256,
                'n_heads': 8,
                'n_layers': 4,
                'd_ff': 1024,
                'dropout': 0.1
            }
            context_lengths = [128, 256, 512, 1024, 2048]
        
        batch_size = 16
        
        for ctx_len in tqdm(context_lengths, desc="FlashAttention Memory Analysis"):
            for use_flash_attention in [False, True]:
                try:
                    # Create model
                    model = SmallTransformer(
                        vocab_size=vocab_size,
                        max_seq_len=ctx_len,
                        use_sdp_attention=use_flash_attention,
                        **model_config
                    ).to(self.device)
                    
                    # Load baseline weights if available
                    if checkpoint and 'model_state_dict' in checkpoint:
                        state_dict = checkpoint['model_state_dict']
                        # Handle DDP-saved models (remove 'module.' prefix)
                        if any(key.startswith('module.') for key in state_dict.keys()):
                            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                        model.load_state_dict(state_dict)
                    
                    # Create dummy data
                    input_ids = torch.randint(0, vocab_size, (batch_size, ctx_len), device=self.device)
                    targets = torch.randint(0, vocab_size, (batch_size, ctx_len), device=self.device)
                    
                    # Reset memory stats
                    self.reset_peak_memory_stats()
                    torch.cuda.empty_cache()
                    
                    # Measure memory during forward + backward pass for more meaningful comparison
                    model.train()
                    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
                    
                    with torch.amp.autocast('cuda'):
                        logits, loss = model(input_ids, targets)
                    
                    loss.backward()  # Include backward pass to see memory differences
                    
                    torch.cuda.synchronize()
                    memory_stats = self.get_gpu_memory_usage()
                    
                    # Cleanup optimizer
                    del optimizer
                    
                    result = {
                        'context_length': ctx_len,
                        'batch_size': batch_size,
                        'flash_attention': use_flash_attention,
                        'allocated_mb': memory_stats['allocated'],
                        'reserved_mb': memory_stats['reserved'],
                        'max_allocated_mb': memory_stats['max_allocated'],
                        'max_reserved_mb': memory_stats['max_reserved']
                    }
                    
                    self.results['flash_attention_memory'].append(result)
                    
                    print(f"  Context: {ctx_len}, FlashAttention: {use_flash_attention}, Memory: {memory_stats['max_allocated']:.0f}MB")
                    
                    # Cleanup
                    del model, input_ids, targets, logits, loss
                    torch.cuda.empty_cache()
                    
                except Exception as e:
                    print(f"Error in FlashAttention memory analysis: {e}")
                    continue
        
        print("FlashAttention memory analysis completed!")
    
    def analyze_flash_attention_accuracy(self, vocab_size):
        """
        Analyze FlashAttention on/off accuracy across different model sizes
        """
        print("=" * 60)
        print("FLASH ATTENTION ACCURACY ANALYSIS")
        print("=" * 60)
        
        model_configs = self.get_model_configs()
        context_length = 256
        batch_size = 16
        
        # Try to load real validation data if available
        try:
            from src.data.loader import create_dataloaders
            _, val_dataloader, _, _, _ = create_dataloaders(
                seq_len=context_length,
                batch_size=batch_size,
                num_workers=2
            )
            print("Using real validation data for accuracy analysis")
        except:
            # Fallback to synthetic data
            from torch.utils.data import DataLoader, TensorDataset
            val_input_ids = torch.randint(0, vocab_size, (batch_size * 50, context_length))
            val_targets = torch.randint(0, vocab_size, (batch_size * 50, context_length))
            val_dataset = TensorDataset(val_input_ids, val_targets)
            val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
            print("Using synthetic validation data for accuracy analysis")
        
        for model_size, config in tqdm(model_configs.items(), desc="FlashAttention Accuracy Analysis"):
            for use_flash_attention in [False, True]:
                try:
                    # Try to load trained model first
                    trained_model_path = f'trained_models_{model_size}/model_{model_size}_params_best.pt'
                    
                    # Try to get model config from saved model if available
                    model_config_to_use = config.copy()
                    if os.path.exists(trained_model_path):
                        try:
                            trained_checkpoint = torch.load(trained_model_path, map_location='cpu')
                            if 'model_config' in trained_checkpoint:
                                saved_config = trained_checkpoint['model_config']
                                print(f"    Using saved model config for {model_size}: {saved_config}")
                                model_config_to_use = saved_config
                            elif 'model_state_dict' in trained_checkpoint:
                                # Try to infer config from state dict
                                state_dict = trained_checkpoint['model_state_dict']
                                if any(key.startswith('module.') for key in state_dict.keys()):
                                    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                                
                                # Infer some parameters
                                if 'token_embedding.weight' in state_dict:
                                    inferred_vocab = state_dict['token_embedding.weight'].shape[0]
                                    inferred_d_model = state_dict['token_embedding.weight'].shape[1]
                                    model_config_to_use['d_model'] = inferred_d_model
                                    print(f"    Inferred d_model={inferred_d_model} for {model_size}")
                        except Exception as e:
                            print(f"    Could not extract config from {model_size}: {e}")
                    
                    # Prepare model arguments, avoiding duplicate vocab_size
                    model_args = {
                        'vocab_size': vocab_size,
                        'max_seq_len': context_length,
                        'use_sdp_attention': use_flash_attention,
                    }
                    
                    # Add config parameters, but don't override vocab_size and max_seq_len
                    for key, value in model_config_to_use.items():
                        if key not in ['vocab_size', 'max_seq_len']:
                            model_args[key] = value
                    
                    model = SmallTransformer(**model_args).to(self.device)
                    
                    # Load trained weights if available
                    weights_loaded = False
                    if os.path.exists(trained_model_path):
                        try:
                            trained_state = torch.load(trained_model_path, map_location=self.device)
                            
                            # Handle different save formats
                            if 'model_state_dict' in trained_state:
                                # Checkpoint format with nested structure
                                state_dict = trained_state['model_state_dict']
                            else:
                                # Direct state dict format
                                state_dict = trained_state
                            
                            # Handle DDP-saved models (remove 'module.' prefix if present)
                            if any(key.startswith('module.') for key in state_dict.keys()):
                                state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                            
                            model.load_state_dict(state_dict)
                            weights_loaded = True
                            print(f"    Loaded trained weights for {model_size} model")
                        except Exception as e:
                            print(f"    Could not load trained weights for {model_size}: {e}")
                            print(f"    Using randomly initialized model")
                            weights_loaded = False
                    else:
                        print(f"    No trained model found at {trained_model_path}, using random weights")
                        weights_loaded = False
                    
                    # Evaluate accuracy
                    loss, perplexity = self.evaluate_model_accuracy(model, val_dataloader, self.device)
                    
                    result = {
                        'model_size': model_size,
                        'context_length': context_length,
                        'batch_size': batch_size,
                        'flash_attention': use_flash_attention,
                        'loss': loss,
                        'perplexity': perplexity,
                        'trained_weights': weights_loaded
                    }
                    
                    self.results['flash_attention_accuracy'].append(result)
                    
                    print(f"  Model: {model_size}, FlashAttention: {use_flash_attention}, Loss: {loss:.4f}, PPL: {perplexity:.2f}")
                    
                    # Cleanup
                    del model
                    torch.cuda.empty_cache()
                    
                except Exception as e:
                    print(f"Error in FlashAttention accuracy analysis: {e}")
                    continue
        
        print("FlashAttention accuracy analysis completed!")
    
    def analyze_ddp_throughput(self, vocab_size):
        """
        Analyze DDP on/off throughput across different model sizes
        """
        print("=" * 60)
        print("DDP THROUGHPUT ANALYSIS")
        print("=" * 60)
        
        model_configs = self.get_model_configs()
        context_length = 256
        batch_size = 8
        
        num_gpus = torch.cuda.device_count()
        print(f"Available GPUs: {num_gpus}")
        
        if num_gpus < 2:
            print("Warning: DDP requires multiple GPUs. Only single-GPU analysis will be performed.")
        
        for model_size, config in tqdm(model_configs.items(), desc="DDP Throughput Analysis"):
            for use_ddp in [False, True]:
                try:
                    # Skip DDP if only one GPU available
                    if use_ddp and num_gpus < 2:
                        print(f"  Skipping DDP for {model_size}: insufficient GPUs")
                        continue
                    
                    # Create model
                    model = SmallTransformer(
                        vocab_size=vocab_size,
                        max_seq_len=context_length,
                        **config
                    ).to(self.device)
                    
                    # Wrap with DDP if requested and multiple GPUs available
                    actual_gpus = 1
                    if use_ddp and num_gpus > 1:
                        # Initialize DDP if not already done
                        if not dist.is_initialized():
                            import os
                            os.environ['MASTER_ADDR'] = 'localhost'
                            os.environ['MASTER_PORT'] = '12355'
                            dist.init_process_group(backend='nccl', rank=0, world_size=1)
                        
                        model = DDP(model, device_ids=[self.device.index], output_device=self.device.index)
                        actual_gpus = num_gpus
                    
                    # Create dataloader
                    from torch.utils.data import DataLoader, TensorDataset
                    input_ids = torch.randint(0, vocab_size, (batch_size * 100, context_length))
                    targets = torch.randint(0, vocab_size, (batch_size * 100, context_length))
                    dataset = TensorDataset(input_ids, targets)
                    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
                    
                    # Measure throughput
                    throughput_stats = self.measure_throughput(model, dataloader, num_batches=20)
                    
                    result = {
                        'model_size': model_size,
                        'context_length': context_length,
                        'batch_size': batch_size,
                        'ddp': use_ddp,
                        'num_gpus': actual_gpus,
                        'tokens_per_sec': throughput_stats['tokens_per_sec'],
                        'batches_per_sec': throughput_stats['batches_per_sec']
                    }
                    
                    self.results['ddp_throughput'].append(result)
                    
                    print(f"  Model: {model_size}, DDP: {use_ddp}, GPUs: {actual_gpus}, Throughput: {throughput_stats['tokens_per_sec']:.0f} tokens/sec")
                    
                    # Cleanup
                    del model, dataloader, dataset, input_ids, targets
                    torch.cuda.empty_cache()
                    
                except Exception as e:
                    print(f"Error in DDP throughput analysis for {model_size}, DDP={use_ddp}: {e}")
                    continue
        
        # Cleanup DDP if initialized
        if dist.is_initialized():
            dist.destroy_process_group()
        
        print("DDP throughput analysis completed!")
    
    def plot_results(self):
        """Create plots for all analysis results"""
        print("=" * 60)
        print("CREATING PLOTS")
        print("=" * 60)
        
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. Gradient Checkpointing Memory Analysis
        if self.results['gradient_checkpointing']:
            df = pd.DataFrame(self.results['gradient_checkpointing'])
            
            if len(df) > 0:
                fig, ax = plt.subplots(1, 1, figsize=(12, 8))
                
                for checkpointing in [False, True]:
                    data = df[df['gradient_checkpointing'] == checkpointing]
                    if len(data) > 0:
                        label = 'With Checkpointing' if checkpointing else 'Without Checkpointing'
                        # Sort by context length for proper line plotting
                        data = data.sort_values('context_length')
                        ax.plot(data['context_length'], data['max_allocated_mb'], 
                               'o-', label=label, linewidth=2, markersize=8)
                
                ax.set_xlabel('Context Length')
                ax.set_ylabel('Peak GPU Memory (MB)')
                ax.set_title('Gradient Checkpointing: Memory Usage vs Context Length')
                ax.legend()
                ax.grid(True, alpha=0.3)
                
                # Only use log scale if we have multiple context lengths
                unique_contexts = df['context_length'].nunique()
                if unique_contexts > 1:
                    ax.set_xscale('log', base=2)
                
                plt.tight_layout()
                plt.savefig(f'{self.results_dir}/gradient_checkpointing_memory.png', dpi=300, bbox_inches='tight')
                plt.show()
            else:
                print("No gradient checkpointing data to plot")
        
        # 2. FlashAttention Throughput Analysis
        if self.results['flash_attention_throughput']:
            df = pd.DataFrame(self.results['flash_attention_throughput'])
            
            fig, ax = plt.subplots(1, 1, figsize=(14, 8))
            
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
            markers = ['o', 's', '^', 'D']
            
            for i, model_size in enumerate(df['model_size'].unique()):
                model_data = df[df['model_size'] == model_size]
                
                for j, flash_att in enumerate([False, True]):
                    data = model_data[model_data['flash_attention'] == flash_att]
                    if len(data) > 0:
                        data = data.sort_values('context_length')
                        
                        label = f'{model_size} - {"FlashAttention" if flash_att else "Standard"}'
                        linestyle = '-' if flash_att else '--'
                        linewidth = 2.5 if flash_att else 2
                        markersize = 8 if flash_att else 6
                        alpha = 1.0 if flash_att else 0.7
                        
                        ax.plot(data['context_length'], data['tokens_per_sec'], 
                               marker=markers[i % len(markers)], label=label, 
                               linewidth=linewidth, markersize=markersize, 
                               color=colors[i % len(colors)], linestyle=linestyle,
                               alpha=alpha, markeredgewidth=1, markeredgecolor='white')
            
            ax.set_xlabel('Context Length', fontsize=12)
            ax.set_ylabel('Throughput (Tokens/Second)', fontsize=12)
            ax.set_title('FlashAttention: Throughput vs Context Length Across Model Sizes', fontsize=14, fontweight='bold')
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_xscale('log', base=2)
            
            ax.tick_params(axis='both', which='major', labelsize=10)
            
            plt.tight_layout()
            plt.savefig(f'{self.results_dir}/flash_attention_throughput.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        # 3. FlashAttention Memory Analysis
        if self.results['flash_attention_memory']:
            df = pd.DataFrame(self.results['flash_attention_memory'])
            
            if len(df) > 0:
                fig, ax = plt.subplots(1, 1, figsize=(12, 8))
                
                for flash_att in [False, True]:
                    data = df[df['flash_attention'] == flash_att]
                    if len(data) > 0:
                        # Sort by context length for proper line plotting
                        data = data.sort_values('context_length')
                        
                        label = 'With FlashAttention' if flash_att else 'Without FlashAttention'
                        color = '#2ca02c' if flash_att else '#d62728'
                        marker = 's' if flash_att else 'o'
                        linestyle = '-' if flash_att else '--'
                        
                        ax.plot(data['context_length'], data['max_allocated_mb'], 
                               marker=marker, label=label, linewidth=2.5, markersize=8,
                               color=color, linestyle=linestyle, markeredgewidth=1, 
                               markeredgecolor='white')
                
                ax.set_xlabel('Context Length', fontsize=12)
                ax.set_ylabel('Peak GPU Memory (MB)', fontsize=12)
                ax.set_title('FlashAttention: Memory Usage vs Context Length', fontsize=14, fontweight='bold')
                ax.legend(fontsize=11)
                ax.grid(True, alpha=0.3)
                
                # Only use log scale if we have multiple context lengths
                unique_contexts = df['context_length'].nunique()
                if unique_contexts > 1:
                    ax.set_xscale('log', base=2)
                
                ax.tick_params(axis='both', which='major', labelsize=10)
                
                plt.tight_layout()
                plt.savefig(f'{self.results_dir}/flash_attention_memory.png', dpi=300, bbox_inches='tight')
                plt.show()
            else:
                print("No FlashAttention memory data to plot")
        
        # 4. FlashAttention Accuracy Analysis
        if self.results['flash_attention_accuracy']:
            df = pd.DataFrame(self.results['flash_attention_accuracy'])
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # Loss comparison
            for flash_att in [False, True]:
                data = df[df['flash_attention'] == flash_att]
                label = 'With FlashAttention' if flash_att else 'Without FlashAttention'
                ax1.plot(data['model_size'], data['loss'], 'o-', label=label, linewidth=2, markersize=8)
            
            ax1.set_xlabel('Model Size')
            ax1.set_ylabel('Loss')
            ax1.set_title('FlashAttention: Loss vs Model Size')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Perplexity comparison
            for flash_att in [False, True]:
                data = df[df['flash_attention'] == flash_att]
                label = 'With FlashAttention' if flash_att else 'Without FlashAttention'
                ax2.plot(data['model_size'], data['perplexity'], 'o-', label=label, linewidth=2, markersize=8)
            
            ax2.set_xlabel('Model Size')
            ax2.set_ylabel('Perplexity')
            ax2.set_title('FlashAttention: Perplexity vs Model Size')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(f'{self.results_dir}/flash_attention_accuracy.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        # 5. DDP Throughput Analysis
        if self.results['ddp_throughput']:
            df = pd.DataFrame(self.results['ddp_throughput'])
            
            fig, ax = plt.subplots(1, 1, figsize=(12, 8))
            
            for ddp in [False, True]:
                data = df[df['ddp'] == ddp]
                label = 'With DDP' if ddp else 'Without DDP'
                ax.plot(data['model_size'], data['tokens_per_sec'], 'o-', label=label, linewidth=2, markersize=8)
            
            ax.set_xlabel('Model Size')
            ax.set_ylabel('Throughput (Tokens/Second)')
            ax.set_title('DDP: Throughput vs Model Size')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(f'{self.results_dir}/ddp_throughput.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        print(f"All plots saved to {self.results_dir}/")
    
    def save_results(self):
        """Save all results to CSV and JSON files"""
        print("=" * 60)
        print("SAVING RESULTS")
        print("=" * 60)
        
        for analysis_name, data in self.results.items():
            if data:
                # Save as CSV
                df = pd.DataFrame(data)
                csv_path = f'{self.results_dir}/{analysis_name}.csv'
                df.to_csv(csv_path, index=False)
                print(f"Saved {csv_path}")
                
                # Save as JSON
                json_path = f'{self.results_dir}/{analysis_name}.json'
                with open(json_path, 'w') as f:
                    json.dump(data, f, indent=2)
                print(f"Saved {json_path}")
        
        print(f"All results saved to {self.results_dir}/")


def main():
    parser = argparse.ArgumentParser(description='Optimization Strategy Analysis')
    parser.add_argument('--analysis', type=str, choices=['gradient_checkpointing', 'flash_attention', 'ddp', 'all'],
                       default='all', help='Which analysis to run')
    parser.add_argument('--vocab_size', type=int, default=50000, help='Vocabulary size (will be overridden by baseline model if available)')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--results_dir', type=str, default='optimization_results', help='Results directory')
    
    args = parser.parse_args()
    
    # Initialize analyzer
    analyzer = OptimizationAnalyzer(device=args.device, results_dir=args.results_dir)
    
    print(f"Starting optimization analysis on {args.device}")
    print(f"Results will be saved to {args.results_dir}")
    print(f"GPU: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")
    print("=" * 60)
    
    # Get vocab_size from baseline model if available
    baseline_model_path = 'checkpoints/best.pt'
    vocab_size = args.vocab_size
    
    if os.path.exists(baseline_model_path):
        try:
            checkpoint = torch.load(baseline_model_path, map_location='cpu')
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                if any(key.startswith('module.') for key in state_dict.keys()):
                    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                vocab_size = state_dict['token_embedding.weight'].shape[0]
                print(f"Using vocab_size from baseline model: {vocab_size}")
        except Exception as e:
            print(f"Could not extract vocab_size from baseline model: {e}")
            print(f"Using default vocab_size: {vocab_size}")
    
    # Run analyses based on selection
    if args.analysis in ['gradient_checkpointing', 'all']:
        analyzer.analyze_gradient_checkpointing(vocab_size)
    
    if args.analysis in ['flash_attention', 'all']:
        analyzer.analyze_flash_attention_throughput(vocab_size)
        analyzer.analyze_flash_attention_memory(vocab_size)
        analyzer.analyze_flash_attention_accuracy(vocab_size)
    
    if args.analysis in ['ddp', 'all']:
        analyzer.analyze_ddp_throughput(vocab_size)
    
    # Save results and create plots
    analyzer.save_results()
    analyzer.plot_results()
    
    print("=" * 60)
    print("ANALYSIS COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
