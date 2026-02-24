"""Token embedding layer."""
import math
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """
    Token embedding layer with optional scaling.
    
    Converts token indices to dense vectors of dimension d_model.
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        padding_idx: int = 0,
        scale: bool = True
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.d_model = d_model
        self.scale = scale
        self.scale_factor = math.sqrt(d_model) if scale else 1.0
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Token indices of shape (batch_size, seq_len)
            
        Returns:
            Embeddings of shape (batch_size, seq_len, d_model)
        """
        return self.embedding(x) * self.scale_factor
