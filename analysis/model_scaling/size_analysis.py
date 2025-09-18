import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import math
import time
import os
import sys
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import numpy as np
from collections import defaultdict

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from src.models.transformer import SmallTransformer
from src.data.loader import create_dataloaders

# Additional imports for evaluation datasets
from datasets import load_dataset
from transformers import AutoTokenizer
import re

class ModelSizeAnalyzer:
    def __init__(self, device='cuda'):
        self.device = device
        self.results = defaultdict(list)
        
    def calculate_model_parameters(self, d_model, n_heads, n_layers, d_ff, vocab_size, max_seq_len):
        """Calculate approximate number of parameters for a given model configuration"""
        # Token embedding
        token_emb_params = vocab_size * d_model
        
        # Position embedding
        pos_emb_params = max_seq_len * d_model
        
        # Transformer blocks
        # Each block has: attention (4 linear layers) + feedforward (2 linear layers) + layer norms
        attention_params = 4 * d_model * d_model  # Q, K, V, O projections
        feedforward_params = d_model * d_ff + d_ff * d_model  # Two linear layers
        layer_norm_params = 2 * d_model * 2  # 2 layer norms per block (weight + bias)
        
        block_params = attention_params + feedforward_params + layer_norm_params
        total_block_params = n_layers * block_params
        
        # Output head (no bias)
        output_head_params = d_model * vocab_size
        
        # Final layer norm
        final_ln_params = d_model * 2
        
        total_params = (token_emb_params + pos_emb_params + 
                       total_block_params + output_head_params + final_ln_params)
        
        return total_params
    
    def find_model_config_for_target_params(self, target_params, vocab_size=50257, max_seq_len=256):
        """Find model configuration that gives approximately target number of parameters"""
        best_config = None
        best_diff = float('inf')
        
        # Search space for different model sizes
        configs = [
            # (d_model, n_heads, n_layers, d_ff)
            (32, 4, 1, 128),    # ~0.5M params
            (64, 4, 1, 256),    # ~1M params
            (64, 4, 2, 256),    # ~2M params
            (128, 4, 2, 512),   # ~5M params
            (128, 8, 4, 512),   # ~10M params
            (128, 8, 6, 512),   # ~15M params
            (128, 8, 8, 512),   # ~20M params
            (128, 8, 10, 512),  # ~25M params
            (128, 8, 12, 512),  # ~30M params
            (256, 8, 4, 1024),  # ~40M params
            (256, 8, 6, 1024),  # ~60M params
        ]
        
        for d_model, n_heads, n_layers, d_ff in configs:
            params = self.calculate_model_parameters(d_model, n_heads, n_layers, d_ff, vocab_size, max_seq_len)
            diff = abs(params - target_params)
            
            if diff < best_diff:
                best_diff = diff
                best_config = {
                    'd_model': d_model,
                    'n_heads': n_heads,
                    'n_layers': n_layers,
                    'd_ff': d_ff,
                    'vocab_size': vocab_size,
                    'max_seq_len': max_seq_len,
                    'estimated_params': params
                }
        
        return best_config
    
    def train_model(self, model, train_loader, val_loader, num_epochs=5, learning_rate=1e-4, 
                   model_name="model", save_dir="trained_models", use_ddp=False):
        """Train a model for specified epochs with optional DDP"""
        import os
        
        # Setup optimizer and scaler
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        scaler = GradScaler('cuda')
        
        # Setup DDP if requested
        if use_ddp and torch.cuda.device_count() > 1:
            local_rank = torch.distributed.get_rank() % torch.cuda.device_count()
            # Move model to the correct device first
            model = model.to(f'cuda:{local_rank}')
            model = DDP(model, device_ids=[local_rank], output_device=local_rank)
            print(f"Using DDP with {torch.cuda.device_count()} GPUs, local rank: {local_rank}")
        
        best_val_loss = float('inf')
        best_model_path = None
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        for epoch in range(num_epochs):
            # Set epoch for DistributedSampler
            if use_ddp and hasattr(train_loader, 'sampler') and hasattr(train_loader.sampler, 'set_epoch'):
                train_loader.sampler.set_epoch(epoch)
            
            # Training
            model.train()
            epoch_loss = 0
            epoch_tokens = 0
            
            for input_ids, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False):
                input_ids = input_ids.to(self.device)
                targets = targets.to(self.device)
                
                optimizer.zero_grad()
                
                with torch.amp.autocast('cuda'):
                    logits, loss = model(input_ids, targets)
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
                epoch_loss += loss.item() * targets.numel()
                epoch_tokens += targets.numel()
                
                # Clearing cache periodically to avoid memory buildup
                if epoch_tokens % (128 * 256) == 0:  # Every ~32K tokens
                    torch.cuda.empty_cache()
            
            # Validation
            model.eval()
            val_loss = 0
            val_tokens = 0
            
            with torch.no_grad():
                for input_ids, targets in val_loader:
                    input_ids = input_ids.to(self.device)
                    targets = targets.to(self.device)
                    
                    with torch.amp.autocast('cuda'):
                        logits, loss = model(input_ids, targets)
                    
                    val_loss += loss.item() * targets.numel()
                    val_tokens += targets.numel()
            
            avg_val_loss = val_loss / val_tokens
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                
                # Save best model
                if not use_ddp or (use_ddp and torch.distributed.get_rank() == 0):
                    best_model_path = os.path.join(save_dir, f"{model_name}_best.pt")
                    model_to_save = model.module if use_ddp else model
                    torch.save({
                        'model_state_dict': model_to_save.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'epoch': epoch + 1,
                        'val_loss': avg_val_loss,
                        'model_config': {
                            'd_model': model_to_save.d_model,
                            'n_heads': model_to_save.blocks[0].attention.n_heads,
                            'n_layers': len(model_to_save.blocks),
                            'd_ff': model_to_save.blocks[0].feed_forward.linear1.out_features,
                            'vocab_size': model_to_save.token_embedding.num_embeddings,
                            'max_seq_len': model_to_save.max_seq_len
                        }
                    }, best_model_path)
                    print(f"Best model saved: {best_model_path}")
            
            # Clear cache after each epoch
            torch.cuda.empty_cache()
        
        # Save final model
        if not use_ddp or (use_ddp and torch.distributed.get_rank() == 0):
            final_model_path = os.path.join(save_dir, f"{model_name}_final.pt")
            model_to_save = model.module if use_ddp else model
            torch.save({
                'model_state_dict': model_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': num_epochs,
                'val_loss': avg_val_loss,
                'model_config': {
                    'd_model': model_to_save.d_model,
                    'n_heads': model_to_save.blocks[0].attention.n_heads,
                    'n_layers': len(model_to_save.blocks),
                    'd_ff': model_to_save.blocks[0].feed_forward.linear1.out_features,
                    'vocab_size': model_to_save.token_embedding.num_embeddings,
                    'max_seq_len': model_to_save.max_seq_len
                }
            }, final_model_path)
            print(f"Final model saved: {final_model_path}")
        
        return best_val_loss, best_model_path
    
    def evaluate_language_modeling(self, model, test_loader):
        """Evaluate model on language modeling task (WikiText-2)"""
        model.eval()
        total_loss = 0
        total_tokens = 0
        
        with torch.no_grad():
            for input_ids, targets in tqdm(test_loader, desc="Evaluating LM", leave=False):
                input_ids = input_ids.to(self.device)
                targets = targets.to(self.device)
                
                with torch.amp.autocast('cuda'):
                    logits, loss = model(input_ids, targets)
                
                total_loss += loss.item() * targets.numel()
                total_tokens += targets.numel()
        
        avg_loss = total_loss / total_tokens
        perplexity = math.exp(avg_loss)
        
        return {
            'loss': avg_loss,
            'perplexity': perplexity
        }
    
    def load_sst2_data(self):
        """Load SST-2 dataset for sentiment classification"""
        try:
            dataset = load_dataset("glue", "sst2")
            tokenizer = AutoTokenizer.from_pretrained('gpt2')
            tokenizer.pad_token = tokenizer.eos_token
            return dataset, tokenizer
        except Exception as e:
            print(f"Error loading SST-2: {e}")
            return None, None
    
    def evaluate_classification(self, model, dataset, tokenizer, max_samples=1000):
        """Evaluate model on SST-2 sentiment classification"""
        if dataset is None or tokenizer is None:
            return {'accuracy': 0.0, 'error': 'Dataset not available'}
        
        model.eval()
        correct = 0
        total = 0
        
        # Use test set if available, otherwise validation set
        test_data = dataset.get('test', dataset.get('validation', None))
        if test_data is None:
            return {'accuracy': 0.0, 'error': 'No test data available'}
        
        # Limited samples for faster evaluation
        samples = min(max_samples, len(test_data))
        
        with torch.no_grad():
            for i in tqdm(range(samples), desc="Evaluating Classification", leave=False):
                text = test_data[i]['sentence']
                label = test_data[i]['label']
                
                # Tokenize text
                inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=256)
                input_ids = inputs['input_ids'].to(self.device)
                
                # Get model prediction
                with torch.amp.autocast('cuda'):
                    logits, _ = model(input_ids)
                
                # Use last token for classification
                last_token_logits = logits[0, -1, :]
                
                # Simple classification: predict positive if logits are high
                predicted = 1 if last_token_logits.mean() > 0 else 0
                
                if predicted == label:
                    correct += 1
                total += 1
        
        accuracy = correct / total if total > 0 else 0.0
        
        return {
            'accuracy': accuracy,
            'correct': correct,
            'total': total
        }
    
    def load_squad_data(self):
        """Load SQuAD v1.1 dataset for question answering"""
        try:
            dataset = load_dataset("squad")
            tokenizer = AutoTokenizer.from_pretrained('gpt2')
            tokenizer.pad_token = tokenizer.eos_token
            return dataset, tokenizer
        except Exception as e:
            print(f"Error loading SQuAD: {e}")
            return None, None
    
    def evaluate_qa(self, model, dataset, tokenizer, max_samples=100):
        """Evaluate model on SQuAD v1.1 question answering"""
        if dataset is None or tokenizer is None:
            return {'f1': 0.0, 'error': 'Dataset not available'}
        
        model.eval()
        total_f1 = 0
        total_samples = 0
        
        # Use validation set
        val_data = dataset.get('validation', None)
        if val_data is None:
            return {'f1': 0.0, 'error': 'No validation data available'}
        
        # Limit samples for faster evaluation
        samples = min(max_samples, len(val_data))
        
        with torch.no_grad():
            for i in tqdm(range(samples), desc="Evaluating QA", leave=False):
                question = val_data[i]['question']
                context = val_data[i]['context']
                answer = val_data[i]['answers']['text'][0] if val_data[i]['answers']['text'] else ""
                
                # Create input: question + context
                input_text = f"Question: {question} Context: {context}"
                inputs = tokenizer(input_text, return_tensors='pt', truncation=True, max_length=512)
                input_ids = inputs['input_ids'].to(self.device)
                
                # Get model prediction
                with torch.amp.autocast('cuda'):
                    logits, _ = model(input_ids)
                
                # Simple QA: generate text after context
                # This is a simplified approach without fine-tuning
                predicted_text = self.generate_text(model, tokenizer, input_text, max_length=50)
                
                # Calculate F1 score
                f1 = self.calculate_f1(answer, predicted_text)
                total_f1 += f1
                total_samples += 1
        
        avg_f1 = total_f1 / total_samples if total_samples > 0 else 0.0
        
        return {
            'f1': avg_f1,
            'total_samples': total_samples
        }
    
    def generate_text(self, model, tokenizer, prompt, max_length=50):
        """Simple text generation for QA evaluation"""
        model.eval()
        input_ids = tokenizer.encode(prompt, return_tensors='pt').to(self.device)
        
        with torch.no_grad():
            for _ in range(max_length):
                with torch.amp.autocast('cuda'):
                    logits, _ = model(input_ids)
                
                # Get next token
                next_token_logits = logits[0, -1, :]
                next_token = torch.argmax(next_token_logits, dim=-1)
                
                # Append to input - fix fortensor dimension issue
                next_token = next_token.unsqueeze(0).unsqueeze(0)  # Make it [1, 1]
                input_ids = torch.cat([input_ids, next_token], dim=1)
                
                # Stop if we hit EOS token
                if next_token.item() == tokenizer.eos_token_id:
                    break
        
        # Decode generated text
        generated_text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
        return generated_text[len(prompt):].strip()
    
    def calculate_f1(self, ground_truth, prediction):
        """Calculate F1 score between ground truth and prediction"""
        def normalize_text(text):
            return re.sub(r'[^a-zA-Z0-9\s]', '', text.lower())
        
        gt_tokens = set(normalize_text(ground_truth).split())
        pred_tokens = set(normalize_text(prediction).split())
        
        if len(gt_tokens) == 0 and len(pred_tokens) == 0:
            return 1.0
        if len(gt_tokens) == 0 or len(pred_tokens) == 0:
            return 0.0
        
        common_tokens = gt_tokens.intersection(pred_tokens)
        precision = len(common_tokens) / len(pred_tokens)
        recall = len(common_tokens) / len(gt_tokens)
        
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * (precision * recall) / (precision + recall)
        return f1
    
    def run_analysis(self, target_params_list=[1_000_000, 10_000_000, 20_000_000, 30_000_000], 
                    use_ddp=True, batch_size=128):
        """Run complete model size analysis"""
        print("Starting Model Size vs Task Performance Analysis")
        print(f"Target parameter counts: {target_params_list}")
        print(f"Using DDP: {use_ddp}, Batch size: {batch_size}")
        print("-" * 60)
        
        # Setup distributed training if requested
        if use_ddp and torch.cuda.device_count() > 1:
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group(backend='nccl')
            local_rank = torch.distributed.get_rank()
            torch.cuda.set_device(local_rank)
            self.device = torch.device(f'cuda:{local_rank}')
            print(f"Using DDP with {torch.cuda.device_count()} GPUs, local rank: {local_rank}")
        
        # Load base data for training
        print("Loading WikiText-103 for training...")
        train_loader, val_loader, test_loader, vocab_size, tokenizer = create_dataloaders(
            seq_len=256, batch_size=batch_size, num_workers=4, distributed=use_ddp
        )
        
        # Load evaluation datasets
        print("Loading evaluation datasets...")
        sst2_dataset, sst2_tokenizer = self.load_sst2_data()
        squad_dataset, squad_tokenizer = self.load_squad_data()
        
        for target_params in target_params_list:
            print(f"\nAnalyzing {target_params:,} parameter model...")
            
            # Find model configuration
            config = self.find_model_config_for_target_params(target_params, vocab_size)
            print(f"Model config: {config}")
            
            # Check if model already exists
            import os
            model_name = f"model_{target_params//1_000_000}M_params"
            save_dir = f"trained_models_{target_params//1_000_000}M"
            best_model_path = os.path.join(save_dir, f"{model_name}_best.pt")
            
            if os.path.exists(best_model_path):
                print(f"Found existing trained model: {best_model_path}")
                print("Loading pre-trained model...")
                
                # Load existing model (device assignment will be handled by DDP)
                checkpoint = torch.load(best_model_path, map_location='cpu')
                model = SmallTransformer(
                    vocab_size=config['vocab_size'],
                    d_model=config['d_model'],
                    n_heads=config['n_heads'],
                    n_layers=config['n_layers'],
                    max_seq_len=config['max_seq_len'],
                    d_ff=config['d_ff'],
                    dropout=0.1
                )
                
                # Load state dict (handle DDP prefix if needed)
                state_dict = checkpoint['model_state_dict']
                if any(key.startswith('module.') for key in state_dict.keys()):
                    print("Detected DDP checkpoint, stripping 'module.' prefix...")
                    new_state_dict = {}
                    for key, value in state_dict.items():
                        if key.startswith('module.'):
                            new_key = key[7:]
                            new_state_dict[new_key] = value
                        else:
                            new_state_dict[key] = value
                    state_dict = new_state_dict
                
                model.load_state_dict(state_dict)
                best_val_loss = checkpoint.get('val_loss', 0.0)
                print(f"Loaded model with validation loss: {best_val_loss:.4f}")
                
                # Move model to the correct device
                if torch.distributed.is_initialized() and torch.cuda.device_count() > 1:
                    local_rank = torch.distributed.get_rank() % torch.cuda.device_count()
                    model = model.to(f'cuda:{local_rank}')
                    print(f"Moved loaded model to cuda:{local_rank}")
                else:
                    model = model.to(self.device)
                    print(f"Moved loaded model to {self.device}")
                
            else:
                print("No existing model found, training from scratch...")
                
                # Create model (device assignment will be handled by DDP)
                model = SmallTransformer(
                    vocab_size=config['vocab_size'],
                    d_model=config['d_model'],
                    n_heads=config['n_heads'],
                    n_layers=config['n_layers'],
                    max_seq_len=config['max_seq_len'],
                    d_ff=config['d_ff'],
                    dropout=0.1
                )
                
                # Move model to the correct device
                if torch.distributed.is_initialized() and torch.cuda.device_count() > 1:
                    local_rank = torch.distributed.get_rank() % torch.cuda.device_count()
                    model = model.to(f'cuda:{local_rank}')
                    print(f"Moved new model to cuda:{local_rank}")
                else:
                    model = model.to(self.device)
                    print(f"Moved new model to {self.device}")
                
                # Train model
                print("Training model...")
                best_val_loss, model_path = self.train_model(
                    model, train_loader, val_loader, 
                    num_epochs=5, 
                    model_name=model_name,
                    save_dir=save_dir,
                    use_ddp=use_ddp
                )
            
            actual_params = sum(p.numel() for p in model.parameters())
            print(f"Actual parameters: {actual_params:,}")
            
            # Ensure model is on the correct device for evaluation
            if torch.distributed.is_initialized() and torch.cuda.device_count() > 1:
                local_rank = torch.distributed.get_rank() % torch.cuda.device_count()
                model = model.to(f'cuda:{local_rank}')
                print(f"Ensured model is on cuda:{local_rank} for evaluation")
            
            # Evaluate on all tasks
            print("Evaluating on Language Modeling...")
            lm_results = self.evaluate_language_modeling(model, test_loader)
            
            print("Evaluating on Classification (SST-2)...")
            cls_results = self.evaluate_classification(model, sst2_dataset, sst2_tokenizer)
            
            print("Evaluating on Question Answering (SQuAD)...")
            qa_results = self.evaluate_qa(model, squad_dataset, squad_tokenizer)
            
            # Store results
            result = {
                'target_params': target_params,
                'actual_params': actual_params,
                'd_model': config['d_model'],
                'n_heads': config['n_heads'],
                'n_layers': config['n_layers'],
                'd_ff': config['d_ff'],
                'best_val_loss': best_val_loss,
                'lm_perplexity': lm_results['perplexity'],
                'lm_loss': lm_results['loss'],
                'cls_accuracy': cls_results['accuracy'],
                'qa_f1': qa_results['f1']
            }
            
            self.results['model_performance'].append(result)
            
            print(f"Results: PPL={lm_results['perplexity']:.2f}, "
                  f"Acc={cls_results['accuracy']:.3f}, F1={qa_results['f1']:.3f}")
            
            # Cleanup
            del model
            torch.cuda.empty_cache()
        
        print("\nAnalysis completed!")
        return self.results
    
    def save_results(self, save_dir='model_size_results'):
        """Save results to CSV and JSON"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        # Save to CSV
        df = pd.DataFrame(self.results['model_performance'])
        csv_path = os.path.join(save_dir, 'model_size_performance.csv')
        df.to_csv(csv_path, index=False)
        print(f"Results saved to: {csv_path}")
        
        # Save to JSON
        json_path = os.path.join(save_dir, 'model_size_performance.json')
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"Results saved to: {json_path}")
        
        return df
    
    def plot_results(self, save_dir='model_size_results'):
        """Create visualization plots"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        df = pd.DataFrame(self.results['model_performance'])
        
        # Prepare x positions and labels (1M, 10M, 20M, 30M)
        x = np.arange(len(df))
        if 'target_params' in df.columns:
            x_labels = [f"{int(tp/1_000_000)}M" for tp in df['target_params']]
        else:
            x_labels = [f"{int(round(ap/1e6))}M" for ap in df['actual_params']]
        
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create subplots: Perplexity, Best Val Loss, LM Loss, QA F1, d_ff
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # 1. LM Perplexity
        axes[0, 0].plot(x, df['lm_perplexity'], 'o-', linewidth=2, markersize=8, color='blue')
        axes[0, 0].set_xlabel('Model Size')
        axes[0, 0].set_ylabel('Perplexity (lower is better)')
        axes[0, 0].set_title('Language Modeling: Perplexity vs Model Size')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(x_labels)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Best Validation Loss
        if 'best_val_loss' in df.columns:
            axes[0, 1].plot(x, df['best_val_loss'], 'o-', linewidth=2, markersize=8, color='purple')
            axes[0, 1].set_xlabel('Model Size')
            axes[0, 1].set_ylabel('Validation Loss (lower is better)')
            axes[0, 1].set_title('Best Validation Loss vs Model Size')
            axes[0, 1].set_xticks(x)
            axes[0, 1].set_xticklabels(x_labels)
            axes[0, 1].grid(True, alpha=0.3)
        else:
            axes[0, 1].axis('off')
        
        # 3. LM Loss
        if 'lm_loss' in df.columns:
            axes[0, 2].plot(x, df['lm_loss'], 'o-', linewidth=2, markersize=8, color='teal')
            axes[0, 2].set_xlabel('Model Size')
            axes[0, 2].set_ylabel('LM Loss (lower is better)')
            axes[0, 2].set_title('Language Modeling Loss vs Model Size')
            axes[0, 2].set_xticks(x)
            axes[0, 2].set_xticklabels(x_labels)
            axes[0, 2].grid(True, alpha=0.3)
        else:
            axes[0, 2].axis('off')
        
        # 4. QA F1 Score
        axes[1, 0].plot(x, df['qa_f1'], 'o-', linewidth=2, markersize=8, color='red')
        axes[1, 0].set_xlabel('Model Size')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].set_title('Question Answering: F1 vs Model Size')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(x_labels)
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. d_ff (bar plot)
        axes[1, 1].bar(x, df['d_ff'], color='orange', alpha=0.8)
        axes[1, 1].set_xlabel('Model Size')
        axes[1, 1].set_ylabel('d_ff')
        axes[1, 1].set_title('Feedforward Dimension (d_ff) vs Model Size')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(x_labels)
        axes[1, 1].grid(True, axis='y', alpha=0.3)
        
        # 6. Empty or future use
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plot_path = os.path.join(save_dir, 'model_size_performance_analysis.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Plots saved to: {plot_path}")
        
        # Create detailed results table (exclude cls_accuracy as requested)
        cols_to_show = [c for c in ['actual_params', 'lm_perplexity', 'lm_loss', 'best_val_loss', 'qa_f1', 'd_ff'] if c in df.columns]
        print("\nDetailed Results:")
        print(df[cols_to_show].round(4))

def main():
    """Main execution function"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Available GPUs: {torch.cuda.device_count()}")
    
    # Create analyzer
    analyzer = ModelSizeAnalyzer(device=device)
    
    # Check if we're running in distributed mode
    use_ddp = torch.distributed.is_initialized()
    
    # Run analysis with DDP and appropriate batch size for memory
    results = analyzer.run_analysis(
        target_params_list=[1_000_000, 10_000_000, 20_000_000, 30_000_000],
        use_ddp=use_ddp,
        batch_size=32  # Reduced batch size for DDP to avoid OOM
    )
    
    # Save results (only on rank 0 if using DDP)
    if not use_ddp or torch.distributed.get_rank() == 0:
        df = analyzer.save_results()
        analyzer.plot_results()
        print("\nModel Size vs Task Performance Analysis Complete!")
        print("All results saved to 'model_size_results/' directory")
        print("Trained models saved to 'trained_models_*M/' directories")
    
    # Cleanup DDP
    if use_ddp:
        torch.distributed.destroy_process_group()

if __name__ == "__main__":
    main()
