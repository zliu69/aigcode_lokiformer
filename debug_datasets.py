#!/usr/bin/env python3
# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
"""Debug script for train_valid_test_datasets_provider function."""

import os
import sys
import torch
import torch.distributed as dist
from megatron.training import initialize_megatron
from megatron.core import mpu

def main():
    """Main debug function."""
    # Initialize Megatron arguments (this will handle distributed setup)
    initialize_megatron(
        extra_args_provider=None,
        args_defaults={'tokenizer_type': 'GPT2BPETokenizer'}
    )
    
    # Import here after initialization
    from megatron.training import get_args, get_tokenizer, print_rank_0
    from pretrain_mamba_moe_exp import train_valid_test_datasets_provider
    
    args = get_args()
    
    # Initialize tokenizer for decoding
    tokenizer = get_tokenizer()
    print_rank_0(f"Tokenizer initialized: {type(tokenizer).__name__}")
    print_rank_0(f"Tokenizer vocab size: {tokenizer.vocab_size}")
    
    # Set is_distributed flag
    train_valid_test_datasets_provider.is_distributed = True
    
    # Calculate train_val_test_num_samples
    # This is typically calculated from train_samples and split ratios
    train_samples = getattr(args, 'train_samples', 1000)
    split = getattr(args, 'split', '99,1,0').split(',')
    split = [float(s) for s in split]
    total = sum(split)
    split_ratios = [s / total for s in split]
    
    train_val_test_num_samples = [
        int(train_samples * split_ratios[0]),
        int(train_samples * split_ratios[1]),
        int(train_samples * split_ratios[2])
    ]
    
    print_rank_0(f"Debug: train_val_test_num_samples = {train_val_test_num_samples}")
    print_rank_0("=" * 80)
    print_rank_0("Starting train_valid_test_datasets_provider debug...")
    print_rank_0("=" * 80)
    
    # Set breakpoint here for debugging
    # Uncomment the line below to start debugging with ipdb
    # import ipdb; ipdb.set_trace()
    
    # Call the function to debug
    try:
        train_ds, valid_ds, test_ds = train_valid_test_datasets_provider(train_val_test_num_samples)
        
        print_rank_0("=" * 80)
        print_rank_0("Successfully created datasets!")
        print_rank_0(f"train_ds: {train_ds}")
        print_rank_0(f"valid_ds: {valid_ds}")
        print_rank_0(f"test_ds: {test_ds}")
        print_rank_0("=" * 80)
        
        # Try to get a sample batch for debugging
        if train_ds is not None:
            print_rank_0("Trying to get a sample from train_ds...")
            try:
                # Get iterator
                data_iterator = iter(train_ds)
                sample = next(data_iterator)
                print_rank_0(f"Sample batch keys: {sample.keys() if isinstance(sample, dict) else 'Not a dict'}")
                print_rank_0(f"Sample batch type: {type(sample)}")
                
                # Decode tokens to check data processing
                if isinstance(sample, dict):
                    print_rank_0("=" * 80)
                    print_rank_0("Decoding sample data...")
                    print_rank_0("=" * 80)
                    
                    # Get tokens and labels
                    tokens = sample.get('tokens', None)
                    labels = sample.get('labels', None)
                    attention_mask = sample.get('attention_mask', None)
                    position_ids = sample.get('position_ids', None)
                    
                    if tokens is not None:
                        # Convert to numpy or list if it's a tensor
                        if torch.is_tensor(tokens):
                            tokens_np = tokens.cpu().numpy()
                        else:
                            tokens_np = tokens
                        
                        # Decode tokens
                        # Handle 2D arrays (batch, seq_len)
                        if len(tokens_np.shape) == 2:
                            for i in range(min(2, tokens_np.shape[0])):  # Decode first 2 samples
                                seq_tokens = tokens_np[i]
                                # Remove padding tokens (usually 0 or eos token)
                                non_pad_mask = seq_tokens != 0
                                if attention_mask is not None:
                                    if torch.is_tensor(attention_mask):
                                        attn_mask_np = attention_mask.cpu().numpy()
                                    else:
                                        attn_mask_np = attention_mask
                                    if len(attn_mask_np.shape) == 2:
                                        non_pad_mask = attn_mask_np[i] > 0
                                
                                valid_tokens = seq_tokens[non_pad_mask]
                                print_rank_0(f"\n--- Sample {i} ---")
                                print_rank_0(f"Token IDs shape: {seq_tokens.shape}")
                                print_rank_0(f"Valid tokens (first 100): {valid_tokens[:100]}")
                                
                                # Decode tokens to text
                                try:
                                    # Try to decode using tokenizer
                                    # HuggingFaceTokenizer has detokenize method or _tokenizer.decode
                                    if hasattr(tokenizer, 'detokenize'):
                                        decoded_text = tokenizer.detokenize(valid_tokens.tolist())
                                        print_rank_0(f"Decoded text (first 8192 chars):\n{decoded_text[:8192]}")
                                    elif hasattr(tokenizer, '_tokenizer') and hasattr(tokenizer._tokenizer, 'decode'):
                                        decoded_text = tokenizer._tokenizer.decode(valid_tokens.tolist())
                                        print_rank_0(f"Decoded text (first 8192 chars):\n{decoded_text[:8192]}")
                                    elif hasattr(tokenizer, 'decode'):
                                        decoded_text = tokenizer.decode(valid_tokens.tolist())
                                        print_rank_0(f"Decoded text (first 8192 chars):\n{decoded_text[:8192]}")
                                    else:
                                        print_rank_0(f"Tokenizer doesn't have decode method. Type: {type(tokenizer)}")
                                        print_rank_0(f"Tokenizer attributes: {dir(tokenizer)}")
                                except Exception as decode_error:
                                    print_rank_0(f"Error decoding tokens: {decode_error}")
                                    import traceback
                                    traceback.print_exc()
                                
                                # Show labels if available
                                if labels is not None:
                                    if torch.is_tensor(labels):
                                        labels_np = labels.cpu().numpy()
                                    else:
                                        labels_np = labels
                                    if len(labels_np.shape) == 2:
                                        seq_labels = labels_np[i]
                                        valid_labels = seq_labels[non_pad_mask]
                                        # Count non-padded and non-ignored labels
                                        non_ignore_labels = valid_labels[valid_labels != -100]
                                        print_rank_0(f"\nLabels shape: {seq_labels.shape}")
                                        print_rank_0(f"Valid labels count: {len(valid_labels)}")
                                        print_rank_0(f"Non-ignored labels (-100) count: {len(non_ignore_labels)}")
                                        print_rank_0(f"Label token IDs (first 100): {non_ignore_labels[:100]}")
                                        
                                        # Decode labels to text
                                        if len(non_ignore_labels) > 0:
                                            try:
                                                # Try to decode using tokenizer
                                                if hasattr(tokenizer, 'detokenize'):
                                                    decoded_labels = tokenizer.detokenize(non_ignore_labels.tolist())
                                                    print_rank_0(f"Decoded labels (first 8192 chars):\n{decoded_labels[:8192]}")
                                                elif hasattr(tokenizer, '_tokenizer') and hasattr(tokenizer._tokenizer, 'decode'):
                                                    decoded_labels = tokenizer._tokenizer.decode(non_ignore_labels.tolist())
                                                    print_rank_0(f"Decoded labels (first 8192 chars):\n{decoded_labels[:8192]}")
                                                elif hasattr(tokenizer, 'decode'):
                                                    decoded_labels = tokenizer.decode(non_ignore_labels.tolist())
                                                    print_rank_0(f"Decoded labels (first 8192 chars):\n{decoded_labels[:8192]}")
                                                else:
                                                    print_rank_0(f"Tokenizer doesn't have decode method for labels. Type: {type(tokenizer)}")
                                            except Exception as decode_error:
                                                print_rank_0(f"Error decoding labels: {decode_error}")
                                                import traceback
                                                traceback.print_exc()
                                        else:
                                            print_rank_0("No non-ignored labels to decode (all labels are -100)")
                        else:
                            # 1D array
                            valid_tokens = tokens_np
                            print_rank_0(f"Token IDs shape: {tokens_np.shape}")
                            print_rank_0(f"Token IDs (first 100): {valid_tokens[:100]}")
                            
                            try:
                                # Try to decode using tokenizer
                                # HuggingFaceTokenizer has detokenize method or _tokenizer.decode
                                if hasattr(tokenizer, 'detokenize'):
                                    decoded_text = tokenizer.detokenize(valid_tokens.tolist())
                                    print_rank_0(f"Decoded text:\n{decoded_text[:8192]}")
                                elif hasattr(tokenizer, '_tokenizer') and hasattr(tokenizer._tokenizer, 'decode'):
                                    decoded_text = tokenizer._tokenizer.decode(valid_tokens.tolist())
                                    print_rank_0(f"Decoded text:\n{decoded_text[:8192]}")
                                elif hasattr(tokenizer, 'decode'):
                                    decoded_text = tokenizer.decode(valid_tokens.tolist())
                                    print_rank_0(f"Decoded text:\n{decoded_text[:8192]}")
                                else:
                                    print_rank_0(f"Tokenizer doesn't have decode method. Type: {type(tokenizer)}")
                                    print_rank_0(f"Tokenizer attributes: {dir(tokenizer)}")
                            except Exception as decode_error:
                                print_rank_0(f"Error decoding tokens: {decode_error}")
                                import traceback
                                traceback.print_exc()
                    
                    print_rank_0("=" * 80)
                    
            except Exception as e:
                print_rank_0(f"Error getting sample: {e}")
                import traceback
                traceback.print_exc()
                
    except Exception as e:
        print_rank_0(f"Error in train_valid_test_datasets_provider: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    print_rank_0("Debug session completed. Exiting...")
    
    # Cleanup
    if dist.is_initialized():
        dist.destroy_process_group()

if __name__ == "__main__":
    main()

