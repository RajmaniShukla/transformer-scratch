"""Main Transformer model."""
import torch
import torch.nn as nn
from typing import Optional

from .config import TransformerConfig
from .embeddings import (
    TokenEmbedding,
    SinusoidalPositionalEncoding,
    LearnedPositionalEncoding,
    ALiBiPositionalEncoding,
)
from .layers import Encoder, Decoder
from .attention.scaled_dot_product import KVCache


class TransformerModel(nn.Module):
    """
    Complete Transformer model supporting encoder, decoder, and encoder-decoder variants.
    
    This implementation supports:
    - Decoder-only (GPT-style)
    - Encoder-only (BERT-style)
    - Encoder-Decoder (T5/BART-style)
    
    With optional:
    - Flash Attention
    - RoPE / ALiBi position encodings
    - KV caching for efficient generation
    """
    
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config.validate()
        
        # Token embedding
        self.token_embedding = TokenEmbedding(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            padding_idx=config.pad_token_id
        )
        
        # Position encoding
        use_rope = config.position_encoding == "rope"
        self.use_alibi = config.position_encoding == "alibi"
        
        if config.position_encoding == "sinusoidal":
            self.pos_encoding = SinusoidalPositionalEncoding(
                d_model=config.d_model,
                max_seq_len=config.max_seq_len,
                dropout=config.dropout
            )
        elif config.position_encoding == "learned":
            self.pos_encoding = LearnedPositionalEncoding(
                d_model=config.d_model,
                max_seq_len=config.max_seq_len,
                dropout=config.dropout
            )
        elif config.position_encoding == "alibi":
            self.alibi = ALiBiPositionalEncoding(
                n_heads=config.n_heads,
                max_seq_len=config.max_seq_len
            )
            self.pos_encoding = nn.Dropout(config.dropout)
        else:  # rope - handled in attention
            self.pos_encoding = nn.Dropout(config.dropout)
        
        # Encoder (for encoder-only or encoder-decoder)
        if config.architecture in ["encoder", "encoder-decoder"]:
            self.encoder = Encoder(
                n_layers=config.n_layers,
                d_model=config.d_model,
                n_heads=config.n_heads,
                d_ff=config.d_ff,
                dropout=config.dropout,
                pre_norm=config.pre_norm,
                layer_norm_eps=config.layer_norm_eps,
                use_rope=use_rope
            )
        else:
            self.encoder = None
        
        # Decoder (for decoder-only or encoder-decoder)
        if config.architecture in ["decoder", "encoder-decoder"]:
            self.decoder = Decoder(
                n_layers=config.n_layers,
                d_model=config.d_model,
                n_heads=config.n_heads,
                d_ff=config.d_ff,
                dropout=config.dropout,
                pre_norm=config.pre_norm,
                layer_norm_eps=config.layer_norm_eps,
                use_rope=use_rope,
                has_cross_attention=(config.architecture == "encoder-decoder")
            )
        else:
            self.decoder = None
        
        # Output head
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # Tie embeddings
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.embedding.weight
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module: nn.Module):
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_input_ids: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        return_logits: bool = True
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            input_ids: Input token IDs (batch, seq_len)
            attention_mask: Attention mask (1 = attend, 0 = ignore)
            encoder_input_ids: Encoder input for encoder-decoder
            encoder_attention_mask: Encoder attention mask
            kv_cache: KV cache for generation
            return_logits: Whether to return logits or hidden states
            
        Returns:
            Logits of shape (batch, seq_len, vocab_size) or hidden states
        """
        # Get ALiBi bias if using
        alibi_bias = None
        if self.use_alibi:
            seq_len = input_ids.size(1)
            alibi_bias = self.alibi(seq_len, input_ids.device)
        
        # Encoder-only
        if self.config.architecture == "encoder":
            x = self.token_embedding(input_ids)
            x = self.pos_encoding(x)
            
            mask = self._create_padding_mask(attention_mask)
            x = self.encoder(x, mask=mask, alibi_bias=alibi_bias)
        
        # Decoder-only
        elif self.config.architecture == "decoder":
            x = self.token_embedding(input_ids)
            x = self.pos_encoding(x)
            
            x = self.decoder(
                x,
                alibi_bias=alibi_bias,
                kv_cache=kv_cache
            )
        
        # Encoder-Decoder
        else:
            # Encode
            encoder_x = self.token_embedding(encoder_input_ids)
            encoder_x = self.pos_encoding(encoder_x)
            encoder_mask = self._create_padding_mask(encoder_attention_mask)
            encoder_output = self.encoder(encoder_x, mask=encoder_mask)
            
            # Decode
            x = self.token_embedding(input_ids)
            x = self.pos_encoding(x)
            x = self.decoder(
                x,
                encoder_output=encoder_output,
                alibi_bias=alibi_bias,
                kv_cache=kv_cache
            )
        
        if return_logits:
            return self.lm_head(x)
        return x
    
    def _create_padding_mask(
        self,
        attention_mask: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Create padding mask for attention."""
        if attention_mask is None:
            return None
        # Convert to boolean mask (True = masked)
        # Shape: (batch, 1, 1, seq_len) for broadcasting
        return (attention_mask == 0).unsqueeze(1).unsqueeze(2)
    
    @property
    def num_parameters(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    @property
    def num_trainable_parameters(self) -> int:
        """Get number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(
    vocab_size: int = 32000,
    d_model: int = 512,
    n_heads: int = 8,
    n_layers: int = 6,
    d_ff: int = 2048,
    **kwargs
) -> TransformerModel:
    """Convenience function to create a model."""
    config = TransformerConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        **kwargs
    )
    return TransformerModel(config)
