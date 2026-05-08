#!/usr/bin/env python3
"""
Training script for LSTM forecasting model.
Generates synthetic data, trains the model, and saves artifacts.
"""

import os
import sys
import yaml
import logging
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.lstm_model import LSTMPredictor
from src.features.build_features import FeatureBuilder
from src.models.train import Trainer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def generate_data(config: dict) -> pd.DataFrame:
    """Generate synthetic training data."""
    logger.info("Generating synthetic training data...")
    
    # Import data generator
    sys.path.append(str(Path(__file__).parent.parent / "data"))
    from generate_synthetic_data import generate_pension_data
    
    # Generate data
    df = generate_pension_data(
        start_date="2020-01-01",
        end_date="2024-12-31",
        trend_growth=config['data']['trend_growth'],
        seasonality_strength=config['data']['seasonality_strength'],
        noise_level=config['data']['noise_level']
    )
    
    logger.info(f"Generated {len(df)} months of data")
    return df


def prepare_data(
    df: pd.DataFrame,
    config: dict,
    feature_builder: FeatureBuilder
) -> tuple:
    """Prepare data for training."""
    logger.info("Preparing data for training...")
    
    # Build features
    features = feature_builder.build_features(df)
    
    # Create sequences
    sequences, targets = feature_builder.create_sequences(
        features,
        sequence_length=config['model']['sequence_length'],
        forecast_horizon=config['model']['forecast_horizon']
    )
    
    # Split into train and validation
    train_size = int(len(sequences) * 0.8)
    
    X_train = sequences[:train_size]
    y_train = targets[:train_size]
    X_val = sequences[train_size:]
    y_val = targets[train_size:]
    
    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Validation samples: {len(X_val)}")
    
    return (X_train, y_train), (X_val, y_val), features


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: dict,
    feature_builder: FeatureBuilder
) -> LSTMPredictor:
    """Train the LSTM model."""
    logger.info("Training LSTM model...")
    
    # Create model
    input_size = X_train.shape[2]
    model = LSTMPredictor(
        input_size=input_size,
        hidden_size=config['model']['hidden_size'],
        num_layers=config['model']['num_layers'],
        dropout=config['model']['dropout'],
        bidirectional=config['model']['bidirectional']
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        learning_rate=config['training']['learning_rate'],
        batch_size=config['training']['batch_size'],
        epochs=config['training']['epochs'],
        early_stopping_patience=config['training']['early_stopping_patience']
    )
    
    # Train
    history = trainer.fit(X_train, y_train, X_val, y_val)
    
    logger.info(f"Training completed. Best validation loss: {min(history['val_loss']):.4f}")
    
    return model


def save_artifacts(
    model: LSTMPredictor,
    feature_builder: FeatureBuilder,
    config: dict
):
    """Save model and scaler artifacts."""
    logger.info("Saving model artifacts...")
    
    # Create models directory
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    # Save model
    model_path = models_dir / "lstm_model.pt"
    torch.save(model.state_dict(), model_path)
    logger.info(f"Model saved to {model_path}")
    
    # Save scaler
    scaler_path = models_dir / "scaler.pkl"
    import pickle
    with open(scaler_path, 'wb') as f:
        pickle.dump(feature_builder.scaler, f)
    logger.info(f"Scaler saved to {scaler_path}")
    
    # Save model config
    config_path = models_dir / "model_config.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(config['model'], f)
    logger.info(f"Model config saved to {config_path}")


def main():
    """Main training pipeline."""
    logger.info("=" * 80)
    logger.info("LSTM Time Series Forecasting - Training Pipeline")
    logger.info("=" * 80)
    
    # Load configuration
    config = load_config()
    
    # Generate synthetic data
    df = generate_data(config)
    
    # Initialize feature builder
    feature_builder = FeatureBuilder(
        target_column='monthly_contributions_clp',
        feature_columns=[
            'monthly_contributions_clp', 'new_customers',
            'market_index', 'unemployment_rate', 'gdp_growth'
        ]
    )
    
    # Prepare data
    (X_train, y_train), (X_val, y_val), features = prepare_data(
        df, config, feature_builder
    )
    
    # Train model
    model = train_model(X_train, y_train, X_val, y_val, config, feature_builder)
    
    # Save artifacts
    save_artifacts(model, feature_builder, config)
    
    logger.info("=" * 80)
    logger.info("Training pipeline completed successfully!")
    logger.info("=" * 80)
    logger.info("\nNext steps:")
    logger.info("1. Run the API: ./scripts/run_api.sh")
    logger.info("2. Run the dashboard: ./scripts/run_dashboard.sh")
    logger.info("3. Or use Docker: cd docker && docker-compose up")


if __name__ == "__main__":
    main()