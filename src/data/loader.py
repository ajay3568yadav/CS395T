import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from datasets import load_dataset
from transformers import GPT2Tokenizer
import numpy as np
import os
import hashlib

class WikiTextDataset(Dataset):
    def __init__(self, split='train', seq_len=512, tokenizer=None, cache_dir='cache'):
        self.seq_len = seq_len
        self.cache_dir = cache_dir
        
        # Load WikiText-103 dataset
        print(f"Loading WikiText-103 {split} split...")
        dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split=split)
        
        # Initialize tokenizer
        if tokenizer is None:
            self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            self.tokenizer = tokenizer
            
        # Build cache key
        os.makedirs(self.cache_dir, exist_ok=True)
        tokenizer_id = getattr(self.tokenizer, 'name_or_path', 'gpt2')
        key = f"wikitext-103-raw-v1|{split}|tok={tokenizer_id}|vocab={self.tokenizer.vocab_size}"
        cache_hash = hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]
        cache_file = os.path.join(self.cache_dir, f"tokens_{cache_hash}.npy")

        if os.path.exists(cache_file):
            print(f"Loading cached tokens from {cache_file}...")
            self.tokens = np.load(cache_file, mmap_mode=None)
        else:
            # Tokenize all text (batched) and cache
            print("Tokenizing text (first time)... this may take a while")
            texts = [ex['text'] for ex in dataset if len(ex['text'].strip()) > 0]
            enc = self.tokenizer(
                texts,
                add_special_tokens=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            flat = []
            for ids in enc['input_ids']:
                if ids:
                    flat.extend(ids)
            self.tokens = np.array(flat, dtype=np.int64)
            np.save(cache_file, self.tokens)
            print(f"Cached tokenized IDs to {cache_file}")

        print(f"Total tokens: {len(self.tokens):,}")
        
        # Calculate number of sequences
        self.num_sequences = len(self.tokens) // seq_len
        print(f"Number of {seq_len}-token sequences: {self.num_sequences:,}")
        
    def __len__(self):
        return self.num_sequences
    
    def __getitem__(self, idx):
        start_idx = idx * self.seq_len
        end_idx = start_idx + self.seq_len + 1  # +1 for target
        
        sequence = self.tokens[start_idx:end_idx]
        
        # Input and target (shifted by 1)
        input_ids = torch.as_tensor(sequence[:-1], dtype=torch.long)
        targets = torch.as_tensor(sequence[1:], dtype=torch.long)
        
        return input_ids, targets

def create_dataloaders(seq_len=512, batch_size=8, num_workers=4, cache_dir='cache', distributed=False):
    """Create train, validation, and test dataloaders for WikiText-103"""
    
    # Initialize tokenizer once
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    # Create datasets
    train_dataset = WikiTextDataset('train', seq_len, tokenizer, cache_dir=cache_dir)
    val_dataset = WikiTextDataset('validation', seq_len, tokenizer, cache_dir=cache_dir)
    test_dataset = WikiTextDataset('test', seq_len, tokenizer, cache_dir=cache_dir)
    
    # Samplers for DDP
    train_sampler = DistributedSampler(train_dataset) if distributed else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if distributed else None
    test_sampler = DistributedSampler(test_dataset, shuffle=False) if distributed else None
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=(train_sampler is None), 
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        sampler=test_sampler,
        num_workers=num_workers,
        pin_memory=True
    )
    
    vocab_size = tokenizer.vocab_size
    
    return train_loader, val_loader, test_loader, vocab_size, tokenizer

if __name__ == "__main__":
    # Test the data loader
    train_loader, val_loader, test_loader, vocab_size, tokenizer = create_dataloaders(
        seq_len=128, batch_size=4
    )
    
    print(f"Vocabulary size: {vocab_size:,}")
    print(f"Train batches: {len(train_loader):,}")
    print(f"Val batches: {len(val_loader):,}")
    print(f"Test batches: {len(test_loader):,}")
    
    # Test one batch
    for batch_idx, (input_ids, targets) in enumerate(train_loader):
        print(f"\nBatch {batch_idx}:")
        print(f"Input shape: {input_ids.shape}")
        print(f"Target shape: {targets.shape}")
        
        # Decode first sequence to check
        decoded = tokenizer.decode(input_ids[0][:50])
        print(f"Sample text: {decoded[:100]}...")
        break