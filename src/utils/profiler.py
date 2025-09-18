import torch
import torch.nn as nn
import time
import psutil
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import numpy as np
from collections import defaultdict
import gc
from src.models.transformer import SmallTransformer
from src.data.loader import create_dataloaders

class GPUProfiler:
    def __init__(self, device='cuda'):
        self.device = device
        self.results = defaultdict(list)
        
    def get_gpu_memory_usage(self):
        """Get current GPU memory usage in MB"""
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # Ensure all operations are complete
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
        
        # Setup mixed precision if requested
        scaler = torch.amp.GradScaler('cuda') if use_mixed_precision else None
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        
        # Force model precision for FP32 test
        if not use_mixed_precision:
            model = model.float()
        
        # Warmup - critical for accurate measurements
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
        
        # Clear cache and reset memory stats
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
    
    def profile_context_length_memory(self, vocab_size, model_config, batch_size=16):
        """Profile GPU memory usage across different context lengths"""
        print("Profiling context length vs GPU memory usage...")
        
        # Test context lengths: 64, 128, 256, 512, 768, 1024, 1280, 1536, 1792, 2048
        context_lengths = [64, 128, 256, 512, 768, 1024, 1280, 1536, 1792, 2048]
        
        # Load cached tokens once to avoid repeated downloads
        print("Loading cached WikiText tokens...")
        from src.data.loader import WikiTextDataset
        cached_dataset = WikiTextDataset(split='train', seq_len=256, cache_dir='cache')
        
        for ctx_len in tqdm(context_lengths, desc="Context Length Profiling"):
            try:
                # Create dummy data with the specific context length
                input_ids = torch.randint(0, vocab_size, (batch_size, ctx_len), device=self.device)
                targets = torch.randint(0, vocab_size, (batch_size, ctx_len), device=self.device)
                
                # Create model with this context length
                model = SmallTransformer(
                    vocab_size=vocab_size,
                    d_model=model_config['d_model'],
                    n_heads=model_config['n_heads'],
                    n_layers=model_config['n_layers'],
                    max_seq_len=ctx_len,
                    d_ff=model_config['d_ff'],
                    dropout=model_config['dropout']
                ).to(self.device)
                
                # Reset memory stats
                self.reset_peak_memory_stats()
                torch.cuda.empty_cache()
                
                # Measure memory usage during forward pass
                model.eval()
                with torch.no_grad():
                    with torch.amp.autocast('cuda'):
                        logits, loss = model(input_ids, targets)
                
                # Get memory stats
                memory_stats = self.get_gpu_memory_usage()
                
                result = {
                    'context_length': ctx_len,
                    'batch_size': batch_size,
                    'allocated_mb': memory_stats['allocated'],
                    'reserved_mb': memory_stats['reserved'],
                    'max_allocated_mb': memory_stats['max_allocated'],
                    'max_reserved_mb': memory_stats['max_reserved']
                }
                
                self.results['context_length_memory'].append(result)
                
                # Cleanup
                del model
                del input_ids, targets, logits, loss
                torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"Error profiling context length {ctx_len}: {e}")
                continue
        
        print(f"Completed context length profiling. Tested {len(context_lengths)} different lengths.")
    
    def profile_batch_size_memory(self, vocab_size, model_config, context_length=256):
        """Profile GPU memory usage across different batch sizes"""
        print("Profiling batch size vs GPU memory usage...")
        
        batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        
        for batch_size in tqdm(batch_sizes, desc="Batch Size Memory Profiling"):
            try:
                # Create dummy data with the specific batch size
                input_ids = torch.randint(0, vocab_size, (batch_size, context_length), device=self.device)
                targets = torch.randint(0, vocab_size, (batch_size, context_length), device=self.device)
                
                # Create model
                model = SmallTransformer(
                    vocab_size=vocab_size,
                    d_model=model_config['d_model'],
                    n_heads=model_config['n_heads'],
                    n_layers=model_config['n_layers'],
                    max_seq_len=context_length,
                    d_ff=model_config['d_ff'],
                    dropout=model_config['dropout']
                ).to(self.device)
                
                # Reset memory stats
                self.reset_peak_memory_stats()
                torch.cuda.empty_cache()
                
                # Measure memory usage during forward pass
                model.eval()
                with torch.no_grad():
                    with torch.amp.autocast('cuda'):
                        logits, loss = model(input_ids, targets)
                
                # Get memory stats
                memory_stats = self.get_gpu_memory_usage()
                
                result = {
                    'batch_size': batch_size,
                    'context_length': context_length,
                    'allocated_mb': memory_stats['allocated'],
                    'reserved_mb': memory_stats['reserved'],
                    'max_allocated_mb': memory_stats['max_allocated'],
                    'max_reserved_mb': memory_stats['max_reserved']
                }
                
                self.results['batch_size_memory'].append(result)
                
                # Cleanup
                del model
                del input_ids, targets, logits, loss
                torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"Error profiling batch size {batch_size}: {e}")
                continue
        
        print(f"Completed batch size memory profiling. Tested {len(batch_sizes)} different batch sizes.")
    
    def profile_batch_size_throughput(self, vocab_size, model_config, context_length=256):
        """Profile throughput across different batch sizes"""
        print("Profiling batch size vs throughput...")
        
        batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        
        # Load cached dataset once
        print("Loading cached WikiText dataset...")
        from src.data.loader import WikiTextDataset
        cached_dataset = WikiTextDataset(split='train', seq_len=context_length, cache_dir='cache')
        
        for batch_size in tqdm(batch_sizes, desc="Batch Size Throughput Profiling"):
            try:
                from torch.utils.data import DataLoader
                train_loader = DataLoader(
                    cached_dataset, 
                    batch_size=batch_size, 
                    shuffle=False, 
                    num_workers=2
                )
                
                # Create model
                model = SmallTransformer(
                    vocab_size=vocab_size,
                    d_model=model_config['d_model'],
                    n_heads=model_config['n_heads'],
                    n_layers=model_config['n_layers'],
                    max_seq_len=context_length,
                    d_ff=model_config['d_ff'],
                    dropout=model_config['dropout']
                ).to(self.device)
                
                # Measure throughput
                throughput_stats = self.measure_throughput(model, train_loader, num_batches=20, use_mixed_precision=True)
                
                result = {
                    'batch_size': batch_size,
                    'context_length': context_length,
                    'tokens_per_sec': throughput_stats['tokens_per_sec'],
                    'batches_per_sec': throughput_stats['batches_per_sec'],
                    'mixed_precision': True
                }
                
                self.results['batch_size_throughput'].append(result)
                
                # Cleanup - only delete variables that exist in this method
                del model, train_loader
                torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"Error profiling batch size {batch_size} throughput: {e}")
                continue
        
        print(f"Completed batch size throughput profiling. Tested {len(batch_sizes)} different batch sizes.")
    
    def profile_mixed_precision_memory(self, vocab_size, model_config, context_length=256):
        """Profile GPU memory usage with mixed precision on/off across batch sizes"""
        print("Profiling mixed precision vs GPU memory usage...")
        
        batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        mixed_precision_modes = [False, True]  # FP32, Mixed Precision
        
        for use_mixed_precision in mixed_precision_modes:
            precision_name = "Mixed Precision" if use_mixed_precision else "FP32"
            print(f"Testing {precision_name}...")
            
            for batch_size in tqdm(batch_sizes, desc=f"{precision_name} Memory Profiling"):
                try:
                    # Create dummy data instead of dataloader
                    input_ids = torch.randint(0, vocab_size, (batch_size, context_length), device=self.device)
                    targets = torch.randint(0, vocab_size, (batch_size, context_length), device=self.device)
                    
                    # Create model
                    model = SmallTransformer(
                        vocab_size=vocab_size,
                        d_model=model_config['d_model'],
                        n_heads=model_config['n_heads'],
                        n_layers=model_config['n_layers'],
                        max_seq_len=context_length,
                        d_ff=model_config['d_ff'],
                        dropout=model_config['dropout']
                    ).to(self.device)
                    
                    # Force model precision for FP32 test
                    if not use_mixed_precision:
                        model = model.float()
                    
                    # Reset memory stats
                    self.reset_peak_memory_stats()
                    torch.cuda.empty_cache()
                    
                    # Measure memory usage during forward pass
                    model.eval()
                    with torch.no_grad():
                        if use_mixed_precision:
                            with torch.amp.autocast('cuda'):
                                logits, loss = model(input_ids, targets)
                        else:
                            logits, loss = model(input_ids, targets)
                    
                    # Get memory stats
                    memory_stats = self.get_gpu_memory_usage()
                    
                    result = {
                        'batch_size': batch_size,
                        'context_length': context_length,
                        'mixed_precision': use_mixed_precision,
                        'precision_name': precision_name,
                        'allocated_mb': memory_stats['allocated'],
                        'reserved_mb': memory_stats['reserved'],
                        'max_allocated_mb': memory_stats['max_allocated'],
                        'max_reserved_mb': memory_stats['max_reserved']
                    }
                    
                    self.results['mixed_precision_memory'].append(result)
                    
                    # Cleanup
                    del model
                    del input_ids, targets, logits, loss
                    torch.cuda.empty_cache()
                    
                except Exception as e:
                    print(f"Error profiling batch size {batch_size} with {precision_name}: {e}")
                    continue
        
        print(f"Completed mixed precision memory profiling. Tested {len(batch_sizes)} batch sizes for each precision mode.")
    
    def profile_mixed_precision_throughput(self, vocab_size, model_config, context_length=256):
        """Profile throughput with mixed precision on/off across batch sizes"""
        print("Profiling mixed precision vs throughput...")
        
        batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        mixed_precision_modes = [False, True]  # FP32, Mixed Precision
        
        # Load cached dataset once
        print("Loading cached WikiText dataset...")
        from src.data.loader import WikiTextDataset
        cached_dataset = WikiTextDataset(split='train', seq_len=context_length, cache_dir='cache')
        
        for use_mixed_precision in mixed_precision_modes:
            precision_name = "Mixed Precision" if use_mixed_precision else "FP32"
            print(f"Testing {precision_name} throughput...")
            
            for batch_size in tqdm(batch_sizes, desc=f"{precision_name} Throughput Profiling"):
                try:
                    # Create dataloader using cached dataset
                    from torch.utils.data import DataLoader
                    train_loader = DataLoader(
                        cached_dataset, 
                        batch_size=batch_size, 
                        shuffle=False, 
                        num_workers=2
                    )
                    
                    # Create model
                    model = SmallTransformer(
                        vocab_size=vocab_size,
                        d_model=model_config['d_model'],
                        n_heads=model_config['n_heads'],
                        n_layers=model_config['n_layers'],
                        max_seq_len=context_length,
                        d_ff=model_config['d_ff'],
                        dropout=model_config['dropout']
                    ).to(self.device)
                    
                    # Measure throughput
                    throughput_stats = self.measure_throughput(model, train_loader, num_batches=20, use_mixed_precision=use_mixed_precision)
                    
                    result = {
                        'batch_size': batch_size,
                        'context_length': context_length,
                        'mixed_precision': use_mixed_precision,
                        'precision_name': precision_name,
                        'tokens_per_sec': throughput_stats['tokens_per_sec'],
                        'batches_per_sec': throughput_stats['batches_per_sec']
                    }
                    
                    self.results['mixed_precision_throughput'].append(result)
                    
                    # Cleanup - only delete variables that exist in this method
                    del model, train_loader
                    torch.cuda.empty_cache()
                    
                except Exception as e:
                    print(f"Error profiling batch size {batch_size} throughput with {precision_name}: {e}")
                    continue
        
        print(f"Completed mixed precision throughput profiling. Tested {len(batch_sizes)} batch sizes for each precision mode.")

    def profile_mixed_precision_comparison(self, vocab_size, model_config, train_loader):
        """Compare mixed precision on/off for memory and throughput"""
        print("Profiling: Mixed Precision On/Off Comparison")
        
        ctx_len = 512  # Using longer context to see more dramatic differences
        batch_size = 16  # Larger batch size for better Tensor Core utilization
        
        results_dict = {}
        
        for use_mp in [False, True]:
            precision_name = "Mixed Precision" if use_mp else "FP32"
            print(f"  Testing {precision_name}...")
            
            # Clear memory thoroughly
            torch.cuda.empty_cache()
            gc.collect()
            torch.cuda.synchronize()
            time.sleep(1)  # Give GPU time to clean up
            self.reset_peak_memory_stats()
            
            # Create model fresh each time
            config = model_config.copy()
            config['max_seq_len'] = ctx_len
            model = SmallTransformer(vocab_size=vocab_size, **config).to(self.device)
            
            # Force model to specific precision for FP32 test
            if not use_mp:
                model = model.float()  # Ensure FP32
            
            # Create dataloader
            from torch.utils.data import DataLoader
            dataset = train_loader.dataset
            temp_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
            
            # Measure memory usage with multiple forward/backward passes for accuracy
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            
            # Warmup
            for i, (input_ids, targets) in enumerate(temp_loader):
                if i >= 3:  # 3 warmup batches
                    break
                input_ids, targets = input_ids.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)
                
                if use_mp:
                    scaler = torch.cuda.amp.GradScaler()
                    with torch.cuda.amp.autocast():
                        logits, loss = model(input_ids, targets)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    logits, loss = model(input_ids, targets)
                    loss.backward()
                    optimizer.step()
                
                optimizer.zero_grad()
            
            # Reset memory tracking after warmup
            torch.cuda.empty_cache()
            self.reset_peak_memory_stats()
            
            # Actual memory measurement
            input_ids = torch.randint(0, vocab_size, (batch_size, ctx_len), device=self.device)
            targets = torch.randint(0, vocab_size, (batch_size, ctx_len), device=self.device)
            
            if use_mp:
                scaler = torch.amp.GradScaler('cuda')
                with torch.amp.autocast('cuda'):
                    logits, loss = model(input_ids, targets)
                scaler.scale(loss).backward()
            else:
                logits, loss = model(input_ids, targets)
                loss.backward()
            
            torch.cuda.synchronize()
            memory_stats = self.get_gpu_memory_usage()
            
            # Verify memory stats are valid
            if not all(key in memory_stats for key in ['allocated', 'reserved', 'max_allocated', 'max_reserved']):
                raise RuntimeError(f"Memory stats incomplete: {memory_stats}")
            
            # Measure throughput with fresh model and optimizer
            del optimizer, input_ids, targets, logits, loss
            if 'scaler' in locals():
                del scaler
                
            torch.cuda.empty_cache()
            
            throughput_stats = self.measure_throughput(
                model, temp_loader, num_batches=50, use_mixed_precision=use_mp
            )
            
            results_dict[use_mp] = {
                'mixed_precision': use_mp,
                'precision_name': precision_name,
                'allocated_mb': memory_stats['allocated'],
                'reserved_mb': memory_stats['reserved'],
                'max_allocated_mb': memory_stats['max_allocated'],
                'max_reserved_mb': memory_stats['max_reserved'],
                'tokens_per_sec': throughput_stats['tokens_per_sec'],
                'batches_per_sec': throughput_stats['batches_per_sec'],
                'batch_size': batch_size,
                'context_length': ctx_len
            }
            
            print(f"    {precision_name} - Memory: {memory_stats['max_allocated']:.0f}MB, Throughput: {throughput_stats['tokens_per_sec']:.0f} tokens/sec")
            
            del model, temp_loader
            torch.cuda.empty_cache()
            gc.collect()
        
        # Store results
        for result in results_dict.values():
            self.results['mixed_precision_comparison'].append(result)
            
        # Print comparison
        fp32_memory = results_dict[False]['max_allocated_mb']
        mp_memory = results_dict[True]['max_allocated_mb']
        fp32_throughput = results_dict[False]['tokens_per_sec']
        mp_throughput = results_dict[True]['tokens_per_sec']
        
        print(f"  Memory Reduction: {((fp32_memory - mp_memory) / fp32_memory * 100):.1f}%")
        print(f"  Throughput Improvement: {((mp_throughput - fp32_throughput) / fp32_throughput * 100):.1f}%")
    
    def run_full_profile(self, vocab_size, model_config):
        """Run all profiling tests using cached data"""
        print("Starting GPU Performance Profiling")
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"Using vocab_size: {vocab_size}")
        print("-" * 60)
        
        # Run all profiling tests
        self.profile_context_length_memory(vocab_size, model_config, batch_size=16)
        self.profile_batch_size_memory(vocab_size, model_config, context_length=256)
        self.profile_batch_size_throughput(vocab_size, model_config, context_length=256)
        self.profile_mixed_precision_memory(vocab_size, model_config, context_length=256)
        self.profile_mixed_precision_throughput(vocab_size, model_config, context_length=256)
        
        print("Profiling completed!")
        return self.results
    
    def plot_results(self, save_dir='profiling_results'):
        """Plot all profiling results"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. Context Length vs Memory
        if self.results['context_length_memory']:
            df = pd.DataFrame(self.results['context_length_memory'])
            
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
            ax.plot(df['context_length'], df['max_allocated_mb'], 'o-', label='Peak Allocated', linewidth=2, markersize=8)
            ax.plot(df['context_length'], df['max_reserved_mb'], 's-', label='Peak Reserved', linewidth=2, markersize=8)
            ax.set_xlabel('Context Length')
            ax.set_ylabel('GPU Memory (MB)')
            ax.set_title('GPU Memory Usage vs Context Length')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f'{save_dir}/context_length_vs_memory.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        # 2. Batch Size vs Memory
        if self.results['batch_size_memory']:
            df = pd.DataFrame(self.results['batch_size_memory'])
            
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
            ax.plot(df['batch_size'], df['max_allocated_mb'], 'o-', label='Peak Allocated', linewidth=2, markersize=8)
            ax.plot(df['batch_size'], df['max_reserved_mb'], 's-', label='Peak Reserved', linewidth=2, markersize=8)
            ax.set_xlabel('Batch Size')
            ax.set_ylabel('GPU Memory (MB)')
            ax.set_title('GPU Memory Usage vs Batch Size')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f'{save_dir}/batch_size_vs_memory.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        # 3. Batch Size vs Throughput
        if self.results['batch_size_throughput']:
            df = pd.DataFrame(self.results['batch_size_throughput'])
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            ax1.plot(df['batch_size'], df['tokens_per_sec'], 'o-', linewidth=2, markersize=8, color='blue')
            ax1.set_xlabel('Batch Size')
            ax1.set_ylabel('Tokens/Second')
            ax1.set_title('Token Throughput vs Batch Size')
            ax1.grid(True, alpha=0.3)
            
            ax2.plot(df['batch_size'], df['batches_per_sec'], 'o-', linewidth=2, markersize=8, color='red')
            ax2.set_xlabel('Batch Size')
            ax2.set_ylabel('Batches/Second')
            ax2.set_title('Batch Throughput vs Batch Size')
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(f'{save_dir}/batch_size_vs_throughput.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        # 4. Mixed Precision Memory Comparison
        if self.results['mixed_precision_memory']:
            df = pd.DataFrame(self.results['mixed_precision_memory'])
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # Separate data by precision mode
            fp32_data = df[df['mixed_precision'] == False]
            mp_data = df[df['mixed_precision'] == True]
            
            # Plot allocated memory
            ax1.plot(fp32_data['batch_size'], fp32_data['max_allocated_mb'], 'o-', 
                    label='FP32', linewidth=2, markersize=8, color='orange')
            ax1.plot(mp_data['batch_size'], mp_data['max_allocated_mb'], 's-', 
                    label='Mixed Precision', linewidth=2, markersize=8, color='green')
            ax1.set_xlabel('Batch Size')
            ax1.set_ylabel('Peak Allocated Memory (MB)')
            ax1.set_title('GPU Memory Usage: FP32 vs Mixed Precision')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.set_xscale('log', base=2)
            
            # Plot reserved memory
            ax2.plot(fp32_data['batch_size'], fp32_data['max_reserved_mb'], 'o-', 
                    label='FP32', linewidth=2, markersize=8, color='orange')
            ax2.plot(mp_data['batch_size'], mp_data['max_reserved_mb'], 's-', 
                    label='Mixed Precision', linewidth=2, markersize=8, color='green')
            ax2.set_xlabel('Batch Size')
            ax2.set_ylabel('Peak Reserved Memory (MB)')
            ax2.set_title('GPU Reserved Memory: FP32 vs Mixed Precision')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            ax2.set_xscale('log', base=2)
            
            plt.tight_layout()
            plt.savefig(f'{save_dir}/mixed_precision_memory_comparison.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        # 5. Mixed Precision Throughput Comparison
        if self.results['mixed_precision_throughput']:
            df = pd.DataFrame(self.results['mixed_precision_throughput'])
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # Separate data by precision mode
            fp32_data = df[df['mixed_precision'] == False]
            mp_data = df[df['mixed_precision'] == True]
            
            # Plot token throughput
            ax1.plot(fp32_data['batch_size'], fp32_data['tokens_per_sec'], 'o-', 
                    label='FP32', linewidth=2, markersize=8, color='orange')
            ax1.plot(mp_data['batch_size'], mp_data['tokens_per_sec'], 's-', 
                    label='Mixed Precision', linewidth=2, markersize=8, color='green')
            ax1.set_xlabel('Batch Size')
            ax1.set_ylabel('Tokens/Second')
            ax1.set_title('Token Throughput: FP32 vs Mixed Precision')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.set_xscale('log', base=2)
            
            # Plot batch throughput
            ax2.plot(fp32_data['batch_size'], fp32_data['batches_per_sec'], 'o-', 
                    label='FP32', linewidth=2, markersize=8, color='orange')
            ax2.plot(mp_data['batch_size'], mp_data['batches_per_sec'], 's-', 
                    label='Mixed Precision', linewidth=2, markersize=8, color='green')
            ax2.set_xlabel('Batch Size')
            ax2.set_ylabel('Batches/Second')
            ax2.set_title('Batch Throughput: FP32 vs Mixed Precision')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            ax2.set_xscale('log', base=2)
            
            plt.tight_layout()
            plt.savefig(f'{save_dir}/mixed_precision_throughput_comparison.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        # 6. Mixed Precision Comparison (Single Point)
        if self.results['mixed_precision_comparison']:
            df = pd.DataFrame(self.results['mixed_precision_comparison'])
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # Memory comparison
            mp_labels = ['FP32', 'Mixed Precision']
            memory_allocated = [df[df['mixed_precision'] == False]['max_allocated_mb'].iloc[0],
                              df[df['mixed_precision'] == True]['max_allocated_mb'].iloc[0]]
            memory_reserved = [df[df['mixed_precision'] == False]['max_reserved_mb'].iloc[0],
                             df[df['mixed_precision'] == True]['max_reserved_mb'].iloc[0]]
            
            x = np.arange(len(mp_labels))
            width = 0.35
            
            ax1.bar(x - width/2, memory_allocated, width, label='Peak Allocated', alpha=0.8)
            ax1.bar(x + width/2, memory_reserved, width, label='Peak Reserved', alpha=0.8)
            ax1.set_xlabel('Precision Mode')
            ax1.set_ylabel('GPU Memory (MB)')
            ax1.set_title('Memory Usage: FP32 vs Mixed Precision')
            ax1.set_xticks(x)
            ax1.set_xticklabels(mp_labels)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Throughput comparison
            tokens_per_sec = [df[df['mixed_precision'] == False]['tokens_per_sec'].iloc[0],
                            df[df['mixed_precision'] == True]['tokens_per_sec'].iloc[0]]
            
            ax2.bar(mp_labels, tokens_per_sec, alpha=0.8, color=['orange', 'green'])
            ax2.set_xlabel('Precision Mode')
            ax2.set_ylabel('Tokens/Second')
            ax2.set_title('Throughput: FP32 vs Mixed Precision')
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(f'{save_dir}/mixed_precision_comparison.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        print(f"All plots saved to {save_dir}/")

    def save_results_to_csv(self, save_dir='profiling_results'):
        """Save all results to CSV files"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        for test_name, data in self.results.items():
            if data:
                df = pd.DataFrame(data)
                df.to_csv(f'{save_dir}/{test_name}.csv', index=False)
                print(f"Saved {test_name}.csv")

if __name__ == "__main__":
    from src.models.transformer import SmallTransformer
    from src.data.loader import create_dataloaders
    
    # Configuration
    model_config = {
        'd_model': 256,
        'n_heads': 8,
        'n_layers': 4,
        'd_ff': 1024,
        'dropout': 0.1
    }
    
    # Load cached data for profiling
    print("Loading cached WikiText data for profiling...")
    from data_loader import WikiTextDataset
    cached_dataset = WikiTextDataset(split='train', seq_len=256, cache_dir='cache')
    vocab_size = cached_dataset.tokenizer.vocab_size
    print(f"Using vocab_size: {vocab_size}")
    
    # Run comprehensive profiling
    profiler = GPUProfiler()
    
    print("Starting comprehensive GPU profiling...")
    
    # Run all profiling tests
    results = profiler.run_full_profile(vocab_size, model_config)
    
    # Save results and create plots
    profiler.save_results_to_csv()
    profiler.plot_results()
    
    print("Comprehensive GPU profiling completed!")
    print("All results saved to 'profiling_results/' directory")