"""Quantization utilities for inference optimization."""
import torch
import torch.nn as nn
from typing import Literal
from dataclasses import dataclass


@dataclass
class QuantizationConfig:
    """Quantization configuration."""
    dtype: Literal["int8", "int4"] = "int8"
    per_channel: bool = True
    symmetric: bool = True


class QuantizedLinear(nn.Module):
    """
    Quantized linear layer for efficient inference.
    
    Stores weights in lower precision and dequantizes during forward pass.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        dtype: str = "int8"
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dtype = dtype
        
        # Quantized weights (stored as int8)
        self.register_buffer(
            'weight_quantized',
            torch.zeros(out_features, in_features, dtype=torch.int8)
        )
        
        # Scale and zero point for dequantization
        self.register_buffer('scale', torch.ones(out_features))
        self.register_buffer('zero_point', torch.zeros(out_features, dtype=torch.int8))
        
        # Bias (kept in fp32)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with dequantization."""
        # Dequantize weights
        weight = (self.weight_quantized.float() - self.zero_point.unsqueeze(1).float()) * self.scale.unsqueeze(1)
        
        return nn.functional.linear(x, weight, self.bias)
    
    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        dtype: str = "int8"
    ) -> 'QuantizedLinear':
        """Create quantized layer from regular linear layer."""
        quantized = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            dtype=dtype
        )
        
        # Quantize weights
        weight = linear.weight.data
        
        if dtype == "int8":
            # Per-channel quantization
            scale = weight.abs().max(dim=1).values / 127.0
            scale = torch.clamp(scale, min=1e-8)
            weight_quantized = torch.round(weight / scale.unsqueeze(1)).clamp(-128, 127).to(torch.int8)
            
            quantized.weight_quantized.copy_(weight_quantized)
            quantized.scale.copy_(scale)
            quantized.zero_point.zero_()
        
        # Copy bias
        if linear.bias is not None:
            quantized.bias.data.copy_(linear.bias.data)
        
        return quantized


def quantize_model(
    model: nn.Module,
    dtype: str = "int8",
    target_modules: list[str] = None
) -> nn.Module:
    """
    Quantize model linear layers.
    
    Args:
        model: Model to quantize
        dtype: Quantization dtype (int8, int4)
        target_modules: Specific modules to quantize (None = all linear)
        
    Returns:
        Quantized model
    """
    modules_to_replace = []
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if target_modules is None or any(t in name for t in target_modules):
                modules_to_replace.append((name, module))
    
    for name, module in modules_to_replace:
        parts = name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        
        quantized = QuantizedLinear.from_linear(module, dtype=dtype)
        setattr(parent, parts[-1], quantized)
    
    return model


def dequantize_model(model: nn.Module) -> nn.Module:
    """
    Convert quantized model back to fp32.
    
    Args:
        model: Quantized model
        
    Returns:
        Dequantized model
    """
    modules_to_replace = []
    
    for name, module in model.named_modules():
        if isinstance(module, QuantizedLinear):
            modules_to_replace.append((name, module))
    
    for name, module in modules_to_replace:
        parts = name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        
        # Create regular linear
        linear = nn.Linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None
        )
        
        # Dequantize weights
        weight = (module.weight_quantized.float() - module.zero_point.unsqueeze(1).float()) * module.scale.unsqueeze(1)
        linear.weight.data.copy_(weight)
        
        if module.bias is not None:
            linear.bias.data.copy_(module.bias.data)
        
        setattr(parent, parts[-1], linear)
    
    return model


def compute_model_size(model: nn.Module) -> dict:
    """Compute model size in memory."""
    total_params = 0
    total_bytes = 0
    
    for name, param in model.named_parameters():
        total_params += param.numel()
        total_bytes += param.numel() * param.element_size()
    
    for name, buffer in model.named_buffers():
        total_bytes += buffer.numel() * buffer.element_size()
    
    return {
        "total_params": total_params,
        "total_bytes": total_bytes,
        "total_mb": total_bytes / (1024 * 1024),
    }
