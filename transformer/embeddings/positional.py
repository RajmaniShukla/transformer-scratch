"""Positional encoding implementations."""
import math
import torch
import torch.nn as nn
from typing import Optional


class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding from "Attention Is All You Need".
    
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    
    def __init__(self, d_model: int, max_seq_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            
        Returns:
            Tensor with positional encoding added
        """
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class LearnedPositionalEncoding(nn.Module):
    """Learned positional embeddings."""
    
    def __init__(self, d_model: int, max_seq_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(p=dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
        """
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        x = x + self.embedding(positions)
        return self.dropout(x)


class RotaryPositionalEncoding(nn.Module):
    """
    Rotary Position Embedding (RoPE) from "RoFormer".
    
    Applies rotation to query and key vectors based on position.
    """
    
    def __init__(self, d_head: int, max_seq_len: int = 5000, theta: float = 10000.0):
        super().__init__()
        self.d_head = d_head
        self.max_seq_len = max_seq_len
        self.theta = theta
        
        # Precompute frequencies
        inv_freq = 1.0 / (theta ** (torch.arange(0, d_head, 2).float() / d_head))
        self.register_buffer('inv_freq', inv_freq)
        
        # Cache for cos/sin
        self._cos_cached = None
        self._sin_cached = None
        self._seq_len_cached = 0
    
    def _update_cache(self, seq_len: int, device: torch.device):
        """Update cos/sin cache if needed."""
        if seq_len > self._seq_len_cached:
            self._seq_len_cached = seq_len
            t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
            freqs = torch.einsum('i,j->ij', t, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            self._cos_cached = emb.cos()[None, None, :, :]
            self._sin_cached = emb.sin()[None, None, :, :]
    
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary position embedding to query and key.
        
        Args:
            q: Query tensor of shape (batch, n_heads, seq_len, d_head)
            k: Key tensor of shape (batch, n_heads, seq_len, d_head)
            position_ids: Optional position indices
            
        Returns:
            Rotated query and key tensors
        """
        seq_len = q.size(2)
        self._update_cache(seq_len, q.device)
        
        cos = self._cos_cached[:, :, :seq_len, :]
        sin = self._sin_cached[:, :, :seq_len, :]
        
        q_embed = self._apply_rotary(q, cos, sin)
        k_embed = self._apply_rotary(k, cos, sin)
        
        return q_embed, k_embed
    
    def _apply_rotary(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor
    ) -> torch.Tensor:
        """Apply rotary embedding to tensor."""
        # Split into two halves
        x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
        # Rotate
        return torch.cat([
            x1 * cos[..., :x1.shape[-1]] - x2 * sin[..., :x1.shape[-1]],
            x2 * cos[..., :x2.shape[-1]] + x1 * sin[..., :x2.shape[-1]]
        ], dim=-1)


class ALiBiPositionalEncoding(nn.Module):
    """
    Attention with Linear Biases (ALiBi).
    
    Adds linear bias to attention scores based on position distance.
    No position embeddings added to input.
    """
    
    def __init__(self, n_heads: int, max_seq_len: int = 5000):
        super().__init__()
        self.n_heads = n_heads
        
        # Compute slopes for each head
        # Using geometric sequence: 2^(-8/n), 2^(-16/n), ...
        slopes = self._get_slopes(n_heads)
        self.register_buffer('slopes', slopes)
        
        # Cache bias matrix
        self._bias_cached = None
        self._seq_len_cached = 0
    
    def _get_slopes(self, n_heads: int) -> torch.Tensor:
        """Get ALiBi slopes for each attention head."""
        def get_slopes_power_of_2(n):
            start = 2 ** (-(2 ** -(math.log2(n) - 3)))
            ratio = start
            return [start * (ratio ** i) for i in range(n)]
        
        if math.log2(n_heads).is_integer():
            return torch.tensor(get_slopes_power_of_2(n_heads))
        else:
            # Handle non-power-of-2
            closest_power = 2 ** math.floor(math.log2(n_heads))
            slopes = get_slopes_power_of_2(closest_power)
            extra = get_slopes_power_of_2(2 * closest_power)[0::2][:n_heads - closest_power]
            return torch.tensor(slopes + extra)
    
    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Get ALiBi bias matrix.
        
        Args:
            seq_len: Sequence length
            device: Device to create tensor on
            
        Returns:
            Bias tensor of shape (1, n_heads, seq_len, seq_len)
        """
        if seq_len > self._seq_len_cached:
            self._seq_len_cached = seq_len
            # Create position difference matrix
            positions = torch.arange(seq_len, device=device)
            relative_positions = positions.unsqueeze(0) - positions.unsqueeze(1)
            # Multiply by slopes: (n_heads, 1, 1) * (1, seq, seq)
            self._bias_cached = self.slopes.to(device).view(1, -1, 1, 1) * relative_positions.unsqueeze(0).unsqueeze(0)
        
        return self._bias_cached[:, :, :seq_len, :seq_len]
