"""
Model Tests
Unit tests for LSTM model components.
"""

import pytest
import torch
import numpy as np
import pandas as pd
from pathlib import Path

from src.models.lstm_model import LSTMModelWrapper


class TestLSTMModelWrapper:
    """Test LSTM model wrapper functionality"""
    
    def test_model_initialization(self, sample_config):
        """Test model initialization with different configurations"""
        model = LSTMModelWrapper(
            input_size=10,
            hidden_size=64,
            num_layers=2,
            output_size=6,
            dropout=0.2,
            bidirectional=False,
            attention=False
        )
        
        assert model.input_size == 10
        assert model.hidden_size == 64
        assert model.num_layers == 2
        assert model.output_size == 6
        assert model.dropout == 0.2
        assert model.bidirectional is False
        assert model.attention is False
    
    def test_model_with_attention(self):
        """Test model with attention mechanism"""
        model = LSTMModelWrapper(
            input_size=10,
            hidden_size=64,
            num_layers=2,
            output_size=6,
            attention=True
        )
        
        assert model.attention is True
    
    def test_model_bidirectional(self):
        """Test bidirectional LSTM"""
        model = LSTMModelWrapper(
            input_size=10,
            hidden_size=64,
            num_layers=2,
            output_size=6,
            bidirectional=True
        )
        
        assert model.bidirectional is True
    
    def test_forward_pass(self):
        """Test forward pass through the model"""
        model = LSTMModelWrapper(
            input_size=5,
            hidden_size=32,
            num_layers=1,
            output_size=6
        )
        
        # Create dummy input
        batch_size = 4
        sequence_length = 12
        x = torch.randn(batch_size, sequence_length, 5)
        
        # Forward pass
        output = model(x)
        
        # Check output shape
        assert output.shape == (batch_size, 6)
    
    def test_forward_pass_different_batch_sizes(self):
        """Test forward pass with different batch sizes"""
        model = LSTMModelWrapper(
            input_size=5,
            hidden_size=32,
            num_layers=1,
            output_size=6
        )
        
        sequence_length = 12
        
        for batch_size in [1, 4, 8, 16]:
            x = torch.randn(batch_size, sequence_length, 5)
            output = model(x)
            assert output.shape == (batch_size, 6)
    
    def test_model_device_cpu(self):
        """Test model device on CPU"""
        model = LSTMModelWrapper(
            input_size=5,
            hidden_size=32,
            num_layers=1,
            output_size=6
        )
        
        device = model.device
        assert device.type == 'cpu'
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_model_device_gpu(self):
        """Test model device on GPU"""
        model = LSTMModelWrapper(
            input_size=5,
            hidden_size=32,
            num_layers=1,
            output_size=6,
            device='cuda'
        )
        
        assert model.device.type == 'cuda'
    
    def test_save_and_load_model(self, temp_dir):
        """Test saving and loading model"""
        model = LSTMModelWrapper(
            input_size=5,
            hidden_size=32,
            num_layers=1,
            output_size=6
        )
        
        model_path = temp_dir / "test_model.pt"
        model.save_model(str(model_path))
        
        assert model_path.exists()
        
        # Create new model and load
        loaded_model = LSTMModelWrapper(
            input_size=5,
            hidden_size=32,
            num_layers=1,
            output_size=6
        )
        loaded_model.load_model(str(model_path))
        
        # Check that models produce same output
        x = torch.randn(4, 12, 5)
        model.eval()
        loaded_model.eval()
        
        with torch.no_grad():
            output1 = model(x)
            output2 = loaded_model(x)
        
        assert torch.allclose(output1, output2, atol=1e-6)
    
    def test_parameter_count(self):
        """Test model parameter count"""
        model = LSTMModelWrapper(
            input_size=5,
            hidden_size=32,
            num_layers=2,
            output_size=6
        )
        
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params > 0
    
    def test_model_training_mode(self):
        """Test model training and evaluation modes"""
        model = LSTMModelWrapper(
            input_size=5,
            hidden_size=32,
            num_layers=1,
            output_size=6
        )
        
        # Training mode
        model.train()
        assert model.training is True
        
        # Evaluation mode
        model.eval()
        assert model.training is False


class TestLSTMPredictor:
    """Test LSTM predictor functionality"""
    
    def test_predictor_initialization(self, sample_model):
        """Test predictor initialization"""
        from src.models.predict import LSTMPredictor
        
        predictor = LSTMPredictor(
            model_path=str(sample_model['model_path']),
            scaler_path=str(sample_model['scaler_path'])
        )
        
        assert predictor.sequence_length == 12
        assert predictor.forecast_horizon == 6
    
    def test_predict(self, sample_model, sample_data):
        """Test prediction functionality"""
        from src.models.predict import LSTMPredictor
        
        predictor = LSTMPredictor(
            model_path=str(sample_model['model_path']),
            scaler_path=str(sample_model['scaler_path'])
        )
        
        result = predictor.predict(sample_data)
        
        assert 'forecast' in result
        assert 'forecast_dates' in result
        assert len(result['forecast']) == 6
        assert len(result['forecast_dates']) == 6
    
    def test_predict_with_confidence_intervals(self, sample_model, sample_data):
        """Test prediction with confidence intervals"""
        from src.models.predict import LSTMPredictor
        
        predictor = LSTMPredictor(
            model_path=str(sample_model['model_path']),
            scaler_path=str(sample_model['scaler_path'])
        )
        
        result = predictor.predict(
            sample_data,
            return_confidence_intervals=True
        )
        
        assert 'forecast' in result
        assert 'confidence_intervals' in result
        assert 'lower' in result['confidence_intervals']
        assert 'upper' in result['confidence_intervals']
    
    def test_predict_scenario(self, sample_model, sample_data):
        """Test scenario-based prediction"""
        from src.models.predict import LSTMPredictor
        
        predictor = LSTMPredictor(
            model_path=str(sample_model['model_path']),
            scaler_path=str(sample_model['scaler_path'])
        )
        
        adjustments = {
            'unemployment_rate_delta': 0.01,
            'gdp_growth_delta': -0.01,
            'market_index_multiplier': 0.9
        }
        
        result = predictor.predict_scenario(sample_data, adjustments)
        
        assert 'forecast' in result
        assert 'forecast_dates' in result
        assert len(result['forecast']) == 6


class TestTraining:
    """Test training functionality"""
    
    def test_trainer_initialization(self, sample_config, train_val_test_split):
        """Test trainer initialization"""
        from src.models.train import LSTMTrainer
        
        train_df, val_df, test_df = train_val_test_split
        
        trainer = LSTMTrainer(sample_config)
        
        assert trainer.config == sample_config
        assert trainer.config['training']['num_epochs'] == 2
    
    def test_training_step(self, sample_config, train_val_test_split):
        """Test single training step"""
        from src.models.train import LSTMTrainer
        from src.models.lstm_model import LSTMModelWrapper
        from src.features import FeatureBuilder
        
        train_df, val_df, test_df = train_val_test_split
        
        # Build features
        feature_builder = FeatureBuilder(sample_config)
        features = feature_builder.build_features(train_df, val_df, test_df)
        
        # Create model
        input_size = features['X_train'].shape[2]
        model = LSTMModelWrapper(
            input_size=input_size,
            hidden_size=32,
            num_layers=1,
            output_size=6
        )
        
        # Create trainer
        trainer = LSTMTrainer(sample_config)
        trainer.model = model
        
        # Create dataloaders
        train_loader = trainer._create_dataloader(
            features['X_train'],
            features['y_train'],
            batch_size=4
        )
        
        # Get a batch
        for batch in train_loader:
            x_batch, y_batch = batch
            loss = trainer._train_step(x_batch, y_batch)
            assert loss is not None
            assert loss.item() > 0
            break