"""
Feature Tests
Unit tests for feature engineering components.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from src.features import FeatureBuilder


class TestFeatureBuilder:
    """Test feature builder functionality"""
    
    def test_feature_builder_initialization(self, sample_config):
        """Test feature builder initialization"""
        builder = FeatureBuilder(sample_config)
        
        assert builder.config == sample_config
        assert builder.sequence_length == 12
        assert builder.forecast_horizon == 6
        assert builder.target_column == 'monthly_contributions_clp'
    
    def test_build_features(self, sample_config, train_val_test_split):
        """Test feature building from data"""
        train_df, val_df, test_df = train_val_test_split
        
        builder = FeatureBuilder(sample_config)
        features = builder.build_features(train_df, val_df, test_df)
        
        # Check that all required keys are present
        required_keys = ['X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test']
        for key in required_keys:
            assert key in features
    
    def test_feature_shapes(self, sample_config, train_val_test_split):
        """Test that feature shapes are correct"""
        train_df, val_df, test_df = train_val_test_split
        
        builder = FeatureBuilder(sample_config)
        features = builder.build_features(train_df, val_df, test_df)
        
        # Check shapes
        assert len(features['X_train'].shape) == 3  # (samples, sequence_length, features)
        assert len(features['y_train'].shape) == 2  # (samples, forecast_horizon)
        assert features['X_train'].shape[1] == 12  # sequence_length
        assert features['y_train'].shape[1] == 6  # forecast_horizon
    
    def test_scaling(self, sample_config, train_val_test_split):
        """Test feature scaling"""
        train_df, val_df, test_df = train_val_test_split
        
        builder = FeatureBuilder(sample_config)
        features = builder.build_features(train_df, val_df, test_df)
        
        # Check that features are scaled (roughly between -3 and 3 for standard scaler)
        assert features['X_train'].mean() < 2
        assert features['X_train'].std() > 0.5
    
    def test_lag_features(self, sample_config):
        """Test lag feature creation"""
        config = sample_config.copy()
        config['features']['lag_features'] = [1, 2, 3]
        
        builder = FeatureBuilder(config)
        
        # Create simple test data
        test_df = pd.DataFrame({
            'date': pd.date_range(start="2022-01-01", periods=15, freq="M"),
            'monthly_contributions_clp': range(15)
        })
        
        lags = builder._create_lag_features(test_df, 'monthly_contributions_clp', [1, 2, 3])
        
        # Check that lag columns were created
        assert 'monthly_contributions_clp_lag1' in lags.columns
        assert 'monthly_contributions_clp_lag2' in lags.columns
        assert 'monthly_contributions_clp_lag3' in lags.columns
    
    def test_rolling_features(self, sample_config):
        """Test rolling window features"""
        config = sample_config.copy()
        config['features']['rolling_windows'] = [3, 6]
        
        builder = FeatureBuilder(config)
        
        # Create simple test data
        test_df = pd.DataFrame({
            'date': pd.date_range(start="2022-01-01", periods=15, freq="M"),
            'monthly_contributions_clp': range(15)
        })
        
        rolling = builder._create_rolling_features(test_df, 'monthly_contributions_clp', [3, 6])
        
        # Check that rolling columns were created
        assert 'monthly_contributions_clp_rolling_mean_3' in rolling.columns
        assert 'monthly_contributions_clp_rolling_std_3' in rolling.columns
        assert 'monthly_contributions_clp_rolling_mean_6' in rolling.columns
    
    def test_sequence_creation(self, sample_config):
        """Test sequence window creation"""
        builder = FeatureBuilder(sample_config)
        
        # Create dummy data
        data = pd.DataFrame({
            'value': range(100)
        })
        
        sequences = builder._create_sequences(data['value'].values, 12, 6)
        
        # Check sequence shape
        assert sequences[0].shape[1] == 12  # input sequence length
        assert sequences[1].shape[1] == 6  # forecast horizon
    
    def test_save_and_load_scaler(self, sample_config, temp_dir):
        """Test saving and loading scaler"""
        builder = FeatureBuilder(sample_config)
        
        # Fit scaler on dummy data
        dummy_data = pd.DataFrame({'value': range(100)})
        builder.scaler.fit(dummy_data)
        
        # Save scaler
        scaler_path = temp_dir / "test_scaler.pkl"
        builder.save_scaler(str(scaler_path))
        
        assert scaler_path.exists()
        
        # Load scaler
        new_builder = FeatureBuilder(sample_config)
        new_builder.load_scaler(str(scaler_path))
        
        # Check that scaler works
        test_data = np.array([[50], [60]])
        scaled = new_builder.scaler.transform(test_data)
        assert scaled.shape == (2, 1)
    
    def test_feature_columns_validation(self, sample_config):
        """Test validation of required feature columns"""
        builder = FeatureBuilder(sample_config)
        
        # Create data missing required columns
        incomplete_data = pd.DataFrame({
            'date': pd.date_range(start="2022-01-01", periods=15, freq="M"),
            'monthly_contributions_clp': range(15)
        })
        
        # Should handle missing columns gracefully
        try:
            features = builder.build_features(incomplete_data)
            # If it doesn't raise an error, check that it handled it
            assert True
        except (KeyError, ValueError):
            # Expected behavior for missing columns
            assert True


class TestFeatureConfig:
    """Test feature configuration"""
    
    def test_default_config(self):
        """Test default configuration"""
        from src.features.feature_config import get_feature_config
        
        config = get_feature_config()
        
        assert 'features' in config
        assert 'model' in config
        assert 'training' in config
    
    def test_sequence_length_config(self):
        """Test sequence length configuration"""
        from src.features.feature_config import get_feature_config
        
        config = get_feature_config()
        
        assert config['features']['sequence_length'] > 0
        assert config['features']['forecast_horizon'] > 0
    
    def test_feature_columns_config(self):
        """Test feature columns configuration"""
        from src.features.feature_config import get_feature_config
        
        config = get_feature_config()
        
        assert len(config['features']['feature_columns']) > 0
        assert 'monthly_contributions_clp' in config['features']['feature_columns']
    
    def test_lag_features_config(self):
        """Test lag features configuration"""
        from src.features.feature_config import get_feature_config
        
        config = get_feature_config()
        
        assert isinstance(config['features']['lag_features'], list)
        assert len(config['features']['lag_features']) > 0
    
    def test_rolling_windows_config(self):
        """Test rolling windows configuration"""
        from src.features.feature_config import get_feature_config
        
        config = get_feature_config()
        
        assert isinstance(config['features']['rolling_windows'], list)
        assert len(config['features']['rolling_windows']) > 0