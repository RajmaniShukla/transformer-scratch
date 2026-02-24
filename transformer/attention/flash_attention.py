"""Flash Attention implementation (memory-efficient attention)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FlashAttention(nn.Module):
    """
    Memory-efficient Flash Attention implementation.
    
    This is a simplified version that uses PyTorch's scaled_dot_product_attention
    with the flash attention backend when available.
    
    For a true from-scratch Flash Attention, you'd implement the tiling algorithm
    that processes attention in blocks to reduce memory usage from O(n²) to O(n).
    """
    
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout_p = dropout
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        is_causal: bool = False
    ) -> torch.Tensor:
        """
        Compute attention using PyTorch's optimized implementation.
        
        Args:
            query: (batch, n_heads, seq_len, d_head)
            key: (batch, n_heads, seq_len, d_head)
            value: (batch, n_heads, seq_len, d_head)
            mask: Optional attention mask
            is_causal: Whether to apply causal mask
            
        Returns:
            output: (batch, n_heads, seq_len, d_head)
        """
        # Use PyTorch 2.0's scaled_dot_product_attention which uses
        # Flash Attention or Memory-Efficient Attention backends when possible
        dropout_p = self.dropout_p if self.training else 0.0
        
        output = F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=mask,
            dropout_p=dropout_p,
            is_causal=is_causal
        )
        
        return output


class FlashAttentionFromScratch(nn.Module):
    """
    Flash Attention implemented from scratch using block-wise computation.
    
    This implementation demonstrates the core algorithm:
    1. Divide Q, K, V into blocks
    2. Compute attention block by block
    3. Rescale and accumulate outputs
    
    This reduces memory from O(n²) to O(n) by not materializing the full
    attention matrix.
    """
    
    def __init__(
        self,
        block_size: int = 64,
        dropout: float = 0.1
    ):
        super().__init__()
        self.block_size = block_size
        self.dropout_p = dropout
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        is_causal: bool = False
    ) -> torch.Tensor:
        """
        Block-wise attention computation.
        
        Args:
            query: (batch, n_heads, seq_q, d_head)
            key: (batch, n_heads, seq_k, d_head)
            value: (batch, n_heads, seq_k, d_head)
        """
        batch_size, n_heads, seq_q, d_head = query.shape
        seq_k = key.size(2)
        
        scale = 1.0 / math.sqrt(d_head)
        
        # Initialize output and normalization accumulators
        output = torch.zeros_like(query)
        lse = torch.full(
            (batch_size, n_heads, seq_q, 1),
            float('-inf'),
            device=query.device,
            dtype=query.dtype
        )  # Log-sum-exp for numerical stability
        
        # Process key/value blocks
        num_kv_blocks = (seq_k + self.block_size - 1) // self.block_size
        
        for kv_block_idx in range(num_kv_blocks):
            kv_start = kv_block_idx * self.block_size
            kv_end = min(kv_start + self.block_size, seq_k)
            
            # Get key/value block
            k_block = key[:, :, kv_start:kv_end, :]
            v_block = value[:, :, kv_start:kv_end, :]
            
            # Compute attention scores for this block
            scores = torch.matmul(query, k_block.transpose(-2, -1)) * scale
            
            # Apply causal mask if needed
            if is_causal:
                # Create causal mask for this block
                q_positions = torch.arange(seq_q, device=query.device)
                k_positions = torch.arange(kv_start, kv_end, device=query.device)
                causal_mask = q_positions.unsqueeze(1) < k_positions.unsqueeze(0)
                scores = scores.masked_fill(causal_mask, float('-inf'))
            
            # Apply custom mask if provided
            if mask is not None:
                mask_block = mask[:, :, :, kv_start:kv_end]
                scores = scores.masked_fill(mask_block, float('-inf'))
            
            # Compute block max and new log-sum-exp
            block_max = scores.max(dim=-1, keepdim=True).values
            block_max = torch.where(
                block_max == float('-inf'),
                torch.zeros_like(block_max),
                block_max
            )
            
            # Compute exp(scores - max) for numerical stability
            exp_scores = torch.exp(scores - block_max)
            block_sum = exp_scores.sum(dim=-1, keepdim=True)
            
            # Update running log-sum-exp
            new_max = torch.maximum(lse, block_max)
            old_scale = torch.exp(lse - new_max)
            new_scale = torch.exp(block_max - new_max)
            
            # Rescale accumulated output
            output = output * old_scale
            
            # Add contribution from this block
            output = output + torch.matmul(exp_scores, v_block) * new_scale
            
            # Update log-sum-exp
            lse = new_max + torch.log(
                old_scale * torch.exp(lse - new_max + 1e-6) + 
                new_scale * block_sum
            )
        
        # Normalize output
        output = output / torch.exp(lse)
        
        return output
