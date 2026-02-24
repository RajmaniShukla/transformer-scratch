"""Transformer configuration."""
from dataclasses import dataclass, field
from typing import Optional, Literal


@dataclass
class TransformerConfig:
    """Configuration for Transformer model."""
    
    # Model architecture
    vocab_size: int = 32000
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 2048
    max_seq_len: int = 2048
    
    # Regularization
    dropout: float = 0.1
    attention_dropout: float = 0.1
    
    # Layer norm
    layer_norm_eps: float = 1e-6
    pre_norm: bool = True  # Pre-LN vs Post-LN
    
    # Position encoding
    position_encoding: Literal["sinusoidal", "learned", "rope", "alibi"] = "sinusoidal"
    rope_theta: float = 10000.0
    
    # Attention
    use_flash_attention: bool = False
    use_kv_cache: bool = False
    
    # Architecture variant
    architecture: Literal["encoder", "decoder", "encoder-decoder"] = "decoder"
    tie_embeddings: bool = True
    
    # Initialization
    init_std: float = 0.02
    
    # Padding
    pad_token_id: int = 0
    
    @property
    def d_head(self) -> int:
        """Dimension per attention head."""
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads
    
    def validate(self):
        """Validate configuration."""
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.vocab_size > 0, "vocab_size must be positive"
        assert self.n_layers > 0, "n_layers must be positive"
        return self
