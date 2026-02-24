"""Encoder layers."""
import torch
import torch.nn as nn
from typing import Optional

from ..attention import MultiHeadAttention
from .feed_forward import FeedForward


class EncoderLayer(nn.Module):
    """
    Single Transformer Encoder layer.
    
    Consists of:
    1. Multi-head self-attention
    2. Position-wise feed-forward network
    
    With residual connections and layer normalization.
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        pre_norm: bool = True,
        layer_norm_eps: float = 1e-6,
        use_rope: bool = False
    ):
        super().__init__()
        self.pre_norm = pre_norm
        
        # Self-attention
        self.self_attn = MultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            use_rope=use_rope
        )
        
        # Feed-forward
        self.feed_forward = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout
        )
        
        # Layer norms
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        alibi_bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            mask: Optional attention mask
            alibi_bias: Optional ALiBi bias
            
        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        if self.pre_norm:
            # Pre-LN: norm before attention
            normed = self.norm1(x)
            attn_output, _ = self.self_attn(
                normed, normed, normed,
                mask=mask,
                alibi_bias=alibi_bias
            )
            x = x + self.dropout(attn_output)
            
            normed = self.norm2(x)
            ff_output = self.feed_forward(normed)
            x = x + self.dropout(ff_output)
        else:
            # Post-LN: norm after attention
            attn_output, _ = self.self_attn(x, x, x, mask=mask, alibi_bias=alibi_bias)
            x = self.norm1(x + self.dropout(attn_output))
            
            ff_output = self.feed_forward(x)
            x = self.norm2(x + self.dropout(ff_output))
        
        return x


class Encoder(nn.Module):
    """
    Transformer Encoder stack.
    """
    
    def __init__(
        self,
        n_layers: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        pre_norm: bool = True,
        layer_norm_eps: float = 1e-6,
        use_rope: bool = False
    ):
        super().__init__()
        
        self.layers = nn.ModuleList([
            EncoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                pre_norm=pre_norm,
                layer_norm_eps=layer_norm_eps,
                use_rope=use_rope
            )
            for _ in range(n_layers)
        ])
        
        # Final layer norm (for pre-norm architecture)
        self.norm = nn.LayerNorm(d_model, eps=layer_norm_eps) if pre_norm else None
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        alibi_bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            
        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        for layer in self.layers:
            x = layer(x, mask=mask, alibi_bias=alibi_bias)
        
        if self.norm is not None:
            x = self.norm(x)
        
        return x
