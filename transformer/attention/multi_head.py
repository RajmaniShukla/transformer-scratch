"""Multi-Head Attention implementation."""
import torch
import torch.nn as nn
from typing import Optional

from .scaled_dot_product import ScaledDotProductAttention, KVCache
from ..embeddings.positional import RotaryPositionalEncoding


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention from "Attention Is All You Need".
    
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
    where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
    
    Supports:
    - Self-attention and cross-attention
    - Rotary Position Embedding (RoPE)
    - KV caching for efficient generation
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        use_rope: bool = False,
        rope_theta: float = 10000.0,
        max_seq_len: int = 5000
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        
        # Linear projections
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        
        # Attention
        self.attention = ScaledDotProductAttention(dropout=dropout)
        
        # Rotary Position Embedding
        self.use_rope = use_rope
        if use_rope:
            self.rope = RotaryPositionalEncoding(
                d_head=self.d_head,
                max_seq_len=max_seq_len,
                theta=rope_theta
            )
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        alibi_bias: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        kv_cache: Optional[KVCache] = None,
        layer_idx: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute multi-head attention.
        
        Args:
            query: Query tensor of shape (batch, seq_len, d_model)
            key: Key tensor of shape (batch, seq_len, d_model)
            value: Value tensor of shape (batch, seq_len, d_model)
            mask: Optional attention mask
            alibi_bias: Optional ALiBi bias
            is_causal: Whether to apply causal mask
            kv_cache: Optional KV cache for generation
            layer_idx: Layer index for KV cache
            
        Returns:
            output: Shape (batch, seq_len, d_model)
            attention_weights: Shape (batch, n_heads, seq_len, seq_len)
        """
        batch_size, seq_len, _ = query.size()
        
        # Linear projections and reshape to (batch, n_heads, seq_len, d_head)
        Q = self._reshape_to_heads(self.W_q(query))
        K = self._reshape_to_heads(self.W_k(key))
        V = self._reshape_to_heads(self.W_v(value))
        
        # Apply RoPE if enabled
        if self.use_rope:
            Q, K = self.rope(Q, K)
        
        # Update KV cache if provided
        if kv_cache is not None:
            K, V = kv_cache.update(layer_idx, K, V)
        
        # Compute attention
        attn_output, attn_weights = self.attention(
            Q, K, V,
            mask=mask,
            alibi_bias=alibi_bias,
            is_causal=is_causal
        )
        
        # Reshape back to (batch, seq_len, d_model)
        attn_output = self._reshape_from_heads(attn_output)
        
        # Final linear projection
        output = self.W_o(attn_output)
        
        return output, attn_weights
    
    def _reshape_to_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape from (batch, seq, d_model) to (batch, n_heads, seq, d_head)."""
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, self.n_heads, self.d_head)
        return x.transpose(1, 2)
    
    def _reshape_from_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape from (batch, n_heads, seq, d_head) to (batch, seq, d_model)."""
        batch_size, _, seq_len, _ = x.size()
        x = x.transpose(1, 2)
        return x.contiguous().view(batch_size, seq_len, self.d_model)
