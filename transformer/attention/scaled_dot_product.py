"""Scaled Dot-Product Attention implementation."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention from "Attention Is All You Need".
    
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
    
    Supports:
    - Causal masking for autoregressive models
    - Padding mask for variable-length sequences
    - Optional KV cache for efficient generation
    """
    
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        alibi_bias: Optional[torch.Tensor] = None,
        is_causal: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute scaled dot-product attention.
        
        Args:
            query: Query tensor of shape (batch, n_heads, seq_len, d_head)
            key: Key tensor of shape (batch, n_heads, seq_len, d_head)
            value: Value tensor of shape (batch, n_heads, seq_len, d_head)
            mask: Optional attention mask (True = masked positions)
            alibi_bias: Optional ALiBi bias tensor
            is_causal: Whether to apply causal mask
            
        Returns:
            output: Attention output of shape (batch, n_heads, seq_len, d_head)
            attention_weights: Attention weights of shape (batch, n_heads, seq_len, seq_len)
        """
        d_k = query.size(-1)
        
        # Compute attention scores: (batch, n_heads, seq_q, seq_k)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        
        # Add ALiBi bias if provided
        if alibi_bias is not None:
            scores = scores + alibi_bias
        
        # Create causal mask if needed
        if is_causal:
            seq_len = query.size(2)
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=query.device, dtype=torch.bool),
                diagonal=1
            )
            scores = scores.masked_fill(causal_mask, float('-inf'))
        
        # Apply custom mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))
        
        # Softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        output = torch.matmul(attention_weights, value)
        
        return output, attention_weights


class KVCache:
    """
    Key-Value cache for efficient autoregressive generation.
    
    Stores previously computed key and value tensors to avoid
    redundant computation during sequential generation.
    """
    
    def __init__(self):
        self.cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    
    def get(self, layer_idx: int) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Get cached K, V for a layer."""
        return self.cache.get(layer_idx)
    
    def update(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Update cache and return full K, V tensors.
        
        Args:
            layer_idx: Layer index
            key: New key tensor
            value: New value tensor
            
        Returns:
            Full key and value tensors (cached + new)
        """
        if layer_idx in self.cache:
            cached_k, cached_v = self.cache[layer_idx]
            key = torch.cat([cached_k, key], dim=2)
            value = torch.cat([cached_v, value], dim=2)
        
        self.cache[layer_idx] = (key, value)
        return key, value
    
    def clear(self):
        """Clear the cache."""
        self.cache.clear()
    
    @property
    def seq_len(self) -> int:
        """Get current cached sequence length."""
        if not self.cache:
            return 0
        first_key = next(iter(self.cache.values()))[0]
        return first_key.size(2)
