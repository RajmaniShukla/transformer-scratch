"""Tests for attention mechanisms."""
import pytest
import torch
from transformer.attention import ScaledDotProductAttention, MultiHeadAttention


class TestScaledDotProductAttention:
    """Tests for scaled dot-product attention."""
    
    @pytest.fixture
    def attention(self):
        return ScaledDotProductAttention(dropout=0.0)
    
    def test_output_shape(self, attention):
        """Test output shape matches input."""
        batch, n_heads, seq_len, d_head = 2, 8, 16, 64
        q = torch.randn(batch, n_heads, seq_len, d_head)
        k = torch.randn(batch, n_heads, seq_len, d_head)
        v = torch.randn(batch, n_heads, seq_len, d_head)
        
        output, weights = attention(q, k, v)
        
        assert output.shape == (batch, n_heads, seq_len, d_head)
        assert weights.shape == (batch, n_heads, seq_len, seq_len)
    
    def test_attention_weights_sum_to_one(self, attention):
        """Test attention weights sum to 1 along last dimension."""
        q = torch.randn(2, 4, 8, 32)
        k = torch.randn(2, 4, 8, 32)
        v = torch.randn(2, 4, 8, 32)
        
        _, weights = attention(q, k, v)
        
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)
    
    def test_causal_mask(self, attention):
        """Test causal masking prevents future attention."""
        q = torch.randn(1, 1, 4, 32)
        k = torch.randn(1, 1, 4, 32)
        v = torch.randn(1, 1, 4, 32)
        
        _, weights = attention(q, k, v, is_causal=True)
        
        # Upper triangle (future positions) should be 0
        for i in range(4):
            for j in range(i + 1, 4):
                assert weights[0, 0, i, j].item() < 1e-6


class TestMultiHeadAttention:
    """Tests for multi-head attention."""
    
    @pytest.fixture
    def mha(self):
        return MultiHeadAttention(d_model=512, n_heads=8, dropout=0.0)
    
    def test_output_shape(self, mha):
        """Test output shape."""
        batch, seq_len, d_model = 2, 16, 512
        x = torch.randn(batch, seq_len, d_model)
        
        output, weights = mha(x, x, x)
        
        assert output.shape == (batch, seq_len, d_model)
        assert weights.shape == (batch, 8, seq_len, seq_len)
    
    def test_cross_attention(self, mha):
        """Test cross-attention with different sequence lengths."""
        batch, seq_q, seq_k, d_model = 2, 8, 16, 512
        q = torch.randn(batch, seq_q, d_model)
        k = torch.randn(batch, seq_k, d_model)
        v = torch.randn(batch, seq_k, d_model)
        
        output, weights = mha(q, k, v)
        
        assert output.shape == (batch, seq_q, d_model)
        assert weights.shape == (batch, 8, seq_q, seq_k)
    
    def test_with_rope(self):
        """Test with rotary position embedding."""
        mha = MultiHeadAttention(d_model=256, n_heads=4, dropout=0.0, use_rope=True)
        x = torch.randn(2, 16, 256)
        
        output, _ = mha(x, x, x)
        
        assert output.shape == (2, 16, 256)
