"""LoRA (Low-Rank Adaptation) implementation."""
import math
import torch
import torch.nn as nn
from typing import Optional


class LoRALayer(nn.Module):
    """
    Low-Rank Adaptation layer.
    
    LoRA decomposes weight updates into two low-rank matrices:
    W' = W + BA where B is (d_out, r) and A is (r, d_in)
    
    This allows efficient fine-tuning with much fewer parameters.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        merge_weights: bool = False
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.merge_weights = merge_weights
        self.merged = False
        
        # LoRA matrices
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        
        # Dropout
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        
        # Initialize
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize LoRA parameters."""
        # A is initialized with Kaiming uniform, B with zeros
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
    
    def forward(self, x: torch.Tensor, original_weight: torch.Tensor) -> torch.Tensor:
        """
        Apply LoRA adaptation.
        
        Args:
            x: Input tensor
            original_weight: Original linear layer weight
            
        Returns:
            Output with LoRA adaptation applied
        """
        # Original forward
        result = nn.functional.linear(x, original_weight)
        
        if not self.merged:
            # Add LoRA contribution: x @ A.T @ B.T * scaling
            lora_output = self.lora_dropout(x)
            lora_output = lora_output @ self.lora_A.T @ self.lora_B.T
            result = result + lora_output * self.scaling
        
        return result
    
    def merge(self, original_weight: torch.Tensor) -> torch.Tensor:
        """Merge LoRA weights into original weight."""
        if self.merged:
            return original_weight
        
        # W' = W + B @ A * scaling
        delta = (self.lora_B @ self.lora_A) * self.scaling
        merged_weight = original_weight + delta
        self.merged = True
        return merged_weight
    
    def unmerge(self, merged_weight: torch.Tensor) -> torch.Tensor:
        """Unmerge LoRA weights from merged weight."""
        if not self.merged:
            return merged_weight
        
        delta = (self.lora_B @ self.lora_A) * self.scaling
        original_weight = merged_weight - delta
        self.merged = False
        return original_weight


class LinearWithLoRA(nn.Module):
    """Linear layer with LoRA adaptation."""
    
    def __init__(
        self,
        original_linear: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0
    ):
        super().__init__()
        self.original_linear = original_linear
        self.lora = LoRALayer(
            in_features=original_linear.in_features,
            out_features=original_linear.out_features,
            rank=rank,
            alpha=alpha,
            dropout=dropout
        )
        
        # Freeze original weights
        for param in self.original_linear.parameters():
            param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with LoRA."""
        return self.lora(x, self.original_linear.weight) + (
            self.original_linear.bias if self.original_linear.bias is not None else 0
        )
    
    def merge_weights(self):
        """Merge LoRA into original weights."""
        self.original_linear.weight.data = self.lora.merge(self.original_linear.weight.data)
    
    def unmerge_weights(self):
        """Unmerge LoRA from weights."""
        self.original_linear.weight.data = self.lora.unmerge(self.original_linear.weight.data)


def apply_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_modules: Optional[list[str]] = None
) -> nn.Module:
    """
    Apply LoRA to a model's linear layers.
    
    Args:
        model: Model to adapt
        rank: LoRA rank
        alpha: LoRA alpha (scaling factor)
        dropout: Dropout rate
        target_modules: List of module name patterns to target (default: attention projections)
    """
    if target_modules is None:
        target_modules = ["W_q", "W_k", "W_v", "W_o"]
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # Check if this module should be adapted
            should_adapt = any(target in name for target in target_modules)
            
            if should_adapt:
                # Replace with LoRA version
                parent_name = ".".join(name.split(".")[:-1])
                child_name = name.split(".")[-1]
                
                parent = model.get_submodule(parent_name) if parent_name else model
                
                lora_linear = LinearWithLoRA(
                    original_linear=module,
                    rank=rank,
                    alpha=alpha,
                    dropout=dropout
                )
                
                setattr(parent, child_name, lora_linear)
    
    return model


def merge_lora(model: nn.Module) -> nn.Module:
    """Merge all LoRA weights into original weights."""
    for module in model.modules():
        if isinstance(module, LinearWithLoRA):
            module.merge_weights()
    return model
