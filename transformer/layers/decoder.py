"""Decoder layers."""
import torch
import torch.nn as nn
from typing import Optional

from ..attention import MultiHeadAttention
from ..attention.scaled_dot_product import KVCache
from .feed_forward import FeedForward


class DecoderLayer(nn.Module):
    """
    Single Transformer Decoder layer.
    
    Consists of:
    1. Masked multi-head self-attention
    2. Multi-head cross-attention (optional, for encoder-decoder)
    3. Position-wise feed-forward network
    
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
        use_rope: bool = False,
        has_cross_attention: bool = False
    ):
        super().__init__()
        self.pre_norm = pre_norm
        self.has_cross_attention = has_cross_attention
        
        # Masked self-attention
        self.self_attn = MultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            use_rope=use_rope
        )
        
        # Cross-attention (for encoder-decoder)
        if has_cross_attention:
            self.cross_attn = MultiHeadAttention(
                d_model=d_model,
                n_heads=n_heads,
                dropout=dropout
            )
            self.norm_cross = nn.LayerNorm(d_model, eps=layer_norm_eps)
        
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
        encoder_output: Optional[torch.Tensor] = None,
        self_attn_mask: Optional[torch.Tensor] = None,
        cross_attn_mask: Optional[torch.Tensor] = None,
        alibi_bias: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        layer_idx: int = 0
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            encoder_output: Encoder output for cross-attention
            self_attn_mask: Mask for self-attention
            cross_attn_mask: Mask for cross-attention
            alibi_bias: ALiBi bias for self-attention
            kv_cache: KV cache for generation
            layer_idx: Layer index for KV cache
            
        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        if self.pre_norm:
            # Pre-LN architecture
            # Self-attention
            normed = self.norm1(x)
            attn_output, _ = self.self_attn(
                normed, normed, normed,
                mask=self_attn_mask,
                alibi_bias=alibi_bias,
                is_causal=True,
                kv_cache=kv_cache,
                layer_idx=layer_idx
            )
            x = x + self.dropout(attn_output)
            
            # Cross-attention (if encoder-decoder)
            if self.has_cross_attention and encoder_output is not None:
                normed = self.norm_cross(x)
                cross_output, _ = self.cross_attn(
                    normed, encoder_output, encoder_output,
                    mask=cross_attn_mask
                )
                x = x + self.dropout(cross_output)
            
            # Feed-forward
            normed = self.norm2(x)
            ff_output = self.feed_forward(normed)
            x = x + self.dropout(ff_output)
        else:
            # Post-LN architecture
            attn_output, _ = self.self_attn(
                x, x, x,
                mask=self_attn_mask,
                alibi_bias=alibi_bias,
                is_causal=True,
                kv_cache=kv_cache,
                layer_idx=layer_idx
            )
            x = self.norm1(x + self.dropout(attn_output))
            
            if self.has_cross_attention and encoder_output is not None:
                cross_output, _ = self.cross_attn(x, encoder_output, encoder_output, mask=cross_attn_mask)
                x = self.norm_cross(x + self.dropout(cross_output))
            
            ff_output = self.feed_forward(x)
            x = self.norm2(x + self.dropout(ff_output))
        
        return x


class Decoder(nn.Module):
    """
    Transformer Decoder stack.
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
        use_rope: bool = False,
        has_cross_attention: bool = False
    ):
        super().__init__()
        
        self.layers = nn.ModuleList([
            DecoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                pre_norm=pre_norm,
                layer_norm_eps=layer_norm_eps,
                use_rope=use_rope,
                has_cross_attention=has_cross_attention
            )
            for _ in range(n_layers)
        ])
        
        # Final layer norm (for pre-norm architecture)
        self.norm = nn.LayerNorm(d_model, eps=layer_norm_eps) if pre_norm else None
    
    def forward(
        self,
        x: torch.Tensor,
        encoder_output: Optional[torch.Tensor] = None,
        self_attn_mask: Optional[torch.Tensor] = None,
        cross_attn_mask: Optional[torch.Tensor] = None,
        alibi_bias: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            
        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        for idx, layer in enumerate(self.layers):
            x = layer(
                x,
                encoder_output=encoder_output,
                self_attn_mask=self_attn_mask,
                cross_attn_mask=cross_attn_mask,
                alibi_bias=alibi_bias,
                kv_cache=kv_cache,
                layer_idx=idx
            )
        
        if self.norm is not None:
            x = self.norm(x)
        
        return x
