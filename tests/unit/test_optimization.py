"""Tests for optimization modules."""
import pytest
import torch
import torch.nn as nn
from optimization import apply_lora, merge_lora, quantize_model, dequantize_model
from optimization.lora import LoRALayer, LinearWithLoRA
from optimization.quantization import QuantizedLinear, compute_model_size


class TestLoRA:
    """Tests for LoRA."""
    
    def test_lora_layer(self):
        """Test basic LoRA layer."""
        lora = LoRALayer(in_features=256, out_features=512, rank=8)
        x = torch.randn(2, 16, 256)
        weight = torch.randn(512, 256)
        
        output = lora(x, weight)
        
        assert output.shape == (2, 16, 512)
    
    def test_lora_merge_unmerge(self):
        """Test LoRA merge and unmerge."""
        lora = LoRALayer(in_features=64, out_features=128, rank=4, alpha=8.0)
        original_weight = torch.randn(128, 64)
        
        # Merge
        merged = lora.merge(original_weight)
        assert lora.merged
        assert merged.shape == original_weight.shape
        
        # Unmerge
        unmerged = lora.unmerge(merged)
        assert not lora.merged
        assert torch.allclose(unmerged, original_weight, atol=1e-5)
    
    def test_apply_lora_to_model(self):
        """Test applying LoRA to a model."""
        # Simple model with linear layers
        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.W_q = nn.Linear(64, 64)
                self.W_k = nn.Linear(64, 64)
                self.fc = nn.Linear(64, 32)
            
            def forward(self, x):
                return self.fc(self.W_q(x) + self.W_k(x))
        
        model = SimpleModel()
        original_params = sum(p.numel() for p in model.parameters())
        
        # Apply LoRA
        model = apply_lora(model, rank=4, target_modules=["W_q", "W_k"])
        
        # Check LoRA was applied
        assert isinstance(model.W_q, LinearWithLoRA)
        assert isinstance(model.W_k, LinearWithLoRA)
        assert isinstance(model.fc, nn.Linear)  # Not targeted
        
        # Check trainable params decreased
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert trainable < original_params


class TestQuantization:
    """Tests for quantization."""
    
    def test_quantized_linear(self):
        """Test quantized linear layer."""
        linear = nn.Linear(256, 512)
        quantized = QuantizedLinear.from_linear(linear, dtype="int8")
        
        x = torch.randn(2, 16, 256)
        output = quantized(x)
        
        assert output.shape == (2, 16, 512)
    
    def test_quantization_accuracy(self):
        """Test quantization preserves approximate accuracy."""
        linear = nn.Linear(128, 256)
        quantized = QuantizedLinear.from_linear(linear, dtype="int8")
        
        x = torch.randn(4, 32, 128)
        
        original_output = linear(x)
        quantized_output = quantized(x)
        
        # Should be close (within quantization error)
        relative_error = (original_output - quantized_output).abs().mean() / original_output.abs().mean()
        assert relative_error < 0.05  # Less than 5% error
    
    def test_quantize_model(self):
        """Test quantizing a full model."""
        model = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )
        
        original_size = compute_model_size(model)
        
        quantized_model = quantize_model(model, dtype="int8")
        quantized_size = compute_model_size(quantized_model)
        
        # Quantized should be smaller
        assert quantized_size["total_bytes"] < original_size["total_bytes"]
    
    def test_dequantize_model(self):
        """Test dequantizing a model."""
        model = nn.Sequential(
            nn.Linear(64, 128),
            nn.Linear(128, 64)
        )
        
        quantized = quantize_model(model, dtype="int8")
        dequantized = dequantize_model(quantized)
        
        # Should be back to regular Linear
        assert isinstance(dequantized[0], nn.Linear)
        assert isinstance(dequantized[1], nn.Linear)
