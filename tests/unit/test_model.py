"""Tests for Transformer model."""
import pytest
import torch
from transformer import TransformerConfig, TransformerModel, create_model


class TestTransformerModel:
    """Tests for TransformerModel."""
    
    @pytest.fixture
    def config(self):
        return TransformerConfig(
            vocab_size=1000,
            d_model=256,
            n_heads=4,
            n_layers=2,
            d_ff=512,
            max_seq_len=128,
            dropout=0.0
        )
    
    def test_decoder_only(self, config):
        """Test decoder-only model."""
        config.architecture = "decoder"
        model = TransformerModel(config)
        
        input_ids = torch.randint(0, config.vocab_size, (2, 32))
        output = model(input_ids)
        
        assert output.shape == (2, 32, config.vocab_size)
    
    def test_encoder_only(self, config):
        """Test encoder-only model."""
        config.architecture = "encoder"
        model = TransformerModel(config)
        
        input_ids = torch.randint(0, config.vocab_size, (2, 32))
        output = model(input_ids)
        
        assert output.shape == (2, 32, config.vocab_size)
    
    def test_encoder_decoder(self, config):
        """Test encoder-decoder model."""
        config.architecture = "encoder-decoder"
        model = TransformerModel(config)
        
        encoder_ids = torch.randint(0, config.vocab_size, (2, 32))
        decoder_ids = torch.randint(0, config.vocab_size, (2, 16))
        
        output = model(decoder_ids, encoder_input_ids=encoder_ids)
        
        assert output.shape == (2, 16, config.vocab_size)
    
    def test_different_position_encodings(self, config):
        """Test different position encoding types."""
        for pos_enc in ["sinusoidal", "learned", "rope", "alibi"]:
            config.position_encoding = pos_enc
            config.architecture = "decoder"
            model = TransformerModel(config)
            
            input_ids = torch.randint(0, config.vocab_size, (2, 16))
            output = model(input_ids)
            
            assert output.shape == (2, 16, config.vocab_size)
    
    def test_create_model_helper(self):
        """Test create_model helper function."""
        model = create_model(
            vocab_size=5000,
            d_model=128,
            n_heads=2,
            n_layers=1
        )
        
        assert isinstance(model, TransformerModel)
        assert model.config.vocab_size == 5000
    
    def test_parameter_count(self, config):
        """Test parameter counting."""
        model = TransformerModel(config)
        
        assert model.num_parameters > 0
        assert model.num_trainable_parameters == model.num_parameters


class TestKVCache:
    """Tests for KV caching."""
    
    def test_cached_generation(self):
        """Test that KV cache produces same results as non-cached."""
        config = TransformerConfig(
            vocab_size=100,
            d_model=64,
            n_heads=2,
            n_layers=2,
            d_ff=128,
            dropout=0.0,
            architecture="decoder"
        )
        model = TransformerModel(config)
        model.eval()
        
        input_ids = torch.randint(0, 100, (1, 8))
        
        # Full forward
        with torch.no_grad():
            full_output = model(input_ids)
        
        # Incremental with cache
        from transformer.attention.scaled_dot_product import KVCache
        cache = KVCache()
        
        with torch.no_grad():
            # Process token by token
            for i in range(8):
                token = input_ids[:, i:i+1]
                cached_output = model(token, kv_cache=cache)
        
        # Last token output should match
        assert torch.allclose(full_output[:, -1, :], cached_output[:, 0, :], atol=1e-4)
