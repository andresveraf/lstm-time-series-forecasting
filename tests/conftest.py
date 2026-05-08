"""
Pytest Configuration and Fixtures
Shared fixtures for testing LSTM forecasting components.
"""

import pytest
import pandas as pd
import numpy as np
import torch
from pathlib import Path
import tempfile
import shutil

import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))


@pytest.fixture(scope="session")
def sample_data():
    """Generate sample time series data for testing"""
    np.random.seed(42)
    
    dates = pd.date_range(start="2022-01-01", periods=60, freq="M")
    
    data = pd.DataFrame({
        'date': dates,
        'monthly_contributions_clp': 150000000 + np.cumsum(np.random.randn(60) * 5000000),
        'new_customers': 500 + np.random.randn(60) * 50,
        'market_index': 1000 + np.cumsum(np.random.randn(60) * 10),
        'unemployment_rate': 0.07 + np.random.randn(60) * 0.005,
        'gdp_growth': 0.03 + np.random.randn(60) * 0.002
    })
    
    return data


@pytest.fixture(scope="session")
def train_val_test_split(sample_data):
    """Split data into train, validation, and test sets"""
    n = len(sample_data)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    
    train_df = sample_data.iloc[:train_end].copy()
    val_df = sample_data.iloc[train_end:val_end].copy()
    test_df = sample_data.iloc[val_end:].copy()
    
    return train_df, val_df, test_df


@pytest.fixture(scope="function")
def temp_dir():
    """Create temporary directory for test files"""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture(scope="function")
def sample_config():
    """Sample configuration dictionary"""
    return {
        'features': {
            'sequence_length': 12,
            'forecast_horizon': 6,
            'target_column': 'monthly_contributions_clp',
            'feature_columns': [
                'monthly_contributions_clp',
                'new_customers',
                'market_index',
                'unemployment_rate',
                'gdp_growth'
            ],
            'lag_features': [1, 2, 3, 6, 12],
            'rolling_windows': [3, 6, 12],
            'scale_features': True
        },
        'model': {
            'hidden_size': 64,
            'num_layers': 2,
            'output_size': 6,
            'dropout': 0.2,
            'bidirectional': False,
            'attention': False
        },
        'training': {
            'num_epochs': 2,
            'batch_size': 8,
            'learning_rate': 0.001,
            'optimizer': 'Adam',
            'loss': 'MSELoss',
            'early_stopping': {
                'patience': 5,
                'min_delta': 1e-4
            },
            'scheduler': {
                'type': 'ReduceLROnPlateau',
                'patience': 3,
                'factor': 0.5
            }
        },
        'prediction': {
            'num_samples': 10,
            'confidence_level': 0.95
        }
    }


@pytest.fixture(scope="function")
def sample_model(temp_dir, sample_config):
    """Create and save a sample trained model"""
    from src.models.lstm_model import LSTMModelWrapper
    from src.features import FeatureBuilder
    
    # Create feature builder and generate dummy features
    feature_builder = FeatureBuilder(sample_config)
    
    # Create dummy data
    dummy_data = pd.DataFrame({
        'date': pd.date_range(start="2022-01-01", periods=24, freq="M"),
        'monthly_contributions_clp': 150000000 + np.random.randn(24) * 10000000,
        'new_customers': 500 + np.random.randn(24) * 50,
        'market_index': 1000 + np.random.randn(24) * 50,
        'unemployment_rate': 0.07 + np.random.randn(24) * 0.005,
        'gdp_growth': 0.03 + np.random.randn(24) * 0.002
    })
    
    features = feature_builder.build_features(
        dummy_data[:18],
        test_df=dummy_data[18:21],
        val_df=dummy_data[21:]
    )
    
    # Create model
    input_size = features['X_train'].shape[2]
    model = LSTMModelWrapper(
        input_size=input_size,
        hidden_size=32,
        num_layers=1,
        output_size=6,
        dropout=0.1
    )
    
    # Save model
    model_path = temp_dir / "test_model.pt"
    model.save_model(str(model_path))
    
    # Save scaler
    scaler_path = temp_dir / "test_scaler.pkl"
    feature_builder.save_scaler(str(scaler_path))
    
    return {
        'model': model,
        'model_path': model_path,
        'scaler_path': scaler_path,
        'feature_builder': feature_builder
    }


@pytest.fixture(scope="function")
def test_client(sample_model):
    """Create FastAPI test client"""
    from fastapi.testclient import TestClient
    from src.api.app import app
    
    client = TestClient(app)
    
    # Monkey patch the predictor loading to use our test model
    import src.api.app as api_app
    original_get_predictor = api_app.get_predictor
    
    def mock_get_predictor():
        from src.models.predict import LSTMPredictor
        predictor = LSTMPredictor(
            model_path=str(sample_model['model_path']),
            scaler_path=str(sample_model['scaler_path'])
        )
        return predictor
    
    api_app.get_predictor = mock_get_predictor
    
    yield client
    
    # Restore original function
    api_app.get_predictor = original_get_predictor


@pytest.fixture(scope="function")
def sample_historical_data():
    """Sample historical data for API requests"""
    dates = pd.date_range(start="2022-01-01", periods=15, freq="M")
    
    data = []
    for date in dates:
        data.append({
            'date': date.strftime('%Y-%m-%d'),
            'monthly_contributions_clp': 150000000 + np.random.randn() * 10000000,
            'new_customers': int(500 + np.random.randn() * 50),
            'market_index': 1000 + np.random.randn() * 50,
            'unemployment_rate': 0.07 + np.random.randn() * 0.005,
            'gdp_growth': 0.03 + np.random.randn() * 0.002
        })
    
    return data