"""Feed-Forward Network layer."""
import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.
    
    FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
    
    Also supports gated variants (SwiGLU, GeGLU) used in modern LLMs.
    """
    
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "relu",  # relu, gelu, swiglu, geglu
        bias: bool = True
    ):
        super().__init__()
        self.activation_name = activation
        
        if activation in ["swiglu", "geglu"]:
            # Gated variants use 3 projections
            self.w1 = nn.Linear(d_model, d_ff, bias=bias)
            self.w2 = nn.Linear(d_ff, d_model, bias=bias)
            self.w3 = nn.Linear(d_model, d_ff, bias=bias)  # Gate
        else:
            # Standard FFN
            self.w1 = nn.Linear(d_model, d_ff, bias=bias)
            self.w2 = nn.Linear(d_ff, d_model, bias=bias)
        
        self.dropout = nn.Dropout(dropout)
        
        # Activation functions
        self.activations = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "silu": nn.SiLU(),  # Used in LLaMA
        }
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            
        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        if self.activation_name == "swiglu":
            # SwiGLU: SiLU(xW_1) * (xW_3)
            return self.dropout(self.w2(
                nn.functional.silu(self.w1(x)) * self.w3(x)
            ))
        elif self.activation_name == "geglu":
            # GeGLU: GELU(xW_1) * (xW_3)
            return self.dropout(self.w2(
                nn.functional.gelu(self.w1(x)) * self.w3(x)
            ))
        else:
            # Standard: activation(xW_1)W_2
            activation = self.activations.get(self.activation_name, nn.ReLU())
            return self.dropout(self.w2(activation(self.w1(x))))


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    
    RMSNorm is more efficient than LayerNorm as it doesn't
    compute mean and variance, only RMS.
    Used in LLaMA and other modern LLMs.
    """
    
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMS normalization."""
        # Calculate RMS
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        # Normalize and scale
        return x / rms * self.weight
