"""
LSTM Model Prediction Module
Handles inference with confidence intervals using Monte Carlo dropout.
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import yaml

from .lstm_model import LSTMModelWrapper
from ..features import FeatureBuilder


class LSTMPredictor:
    """
    Predictor class for LSTM time series forecasting
    Handles loading trained models and making predictions with confidence intervals
    """
    
    def __init__(
        self,
        model_path: str,
        scaler_path: str,
        config_path: Optional[str] = None,
        device: str = None
    ):
        """
        Initialize predictor
        
        Args:
            model_path: Path to trained model checkpoint
            scaler_path: Path to saved scaler
            config_path: Path to config.yaml (optional)
            device: Device to use for inference
        """
        # Load configuration
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config.yaml"
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.prediction_config = self.config.get('prediction', {})
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Load model
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Initialize model
        self.model = LSTMForecastModel(
            input_size=checkpoint['input_size'],
            hidden_size=checkpoint['hidden_size'],
            num_layers=checkpoint['num_layers'],
            output_size=checkpoint['output_size'],
            dropout=checkpoint['dropout'],
            bidirectional=checkpoint['bidirectional'],
            attention=checkpoint['attention']
        ).to(self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"✓ Model loaded on {self.device}")
        
        # Load scaler and feature builder
        print(f"Loading scaler from {scaler_path}...")
        self.feature_builder = FeatureBuilder(self.config)
        self.feature_builder.load_scaler(scaler_path)
        
        # Store model parameters
        self.input_size = checkpoint['input_size']
        self.output_size = checkpoint['output_size']
        self.sequence_length = self.config['features']['sequence_length']
        self.forecast_horizon = self.config['features']['forecast_horizon']
        
    def predict(
        self,
        historical_data: pd.DataFrame,
        return_confidence_intervals: bool = True
    ) -> Dict:
        """
        Generate forecasts from historical data
        
        Args:
            historical_data: DataFrame with historical time series data
            return_confidence_intervals: Whether to calculate confidence intervals
        
        Returns:
            Dictionary with forecasts and optional confidence intervals
        """
        # Prepare features
        features = self._prepare_features(historical_data)
        
        # Convert to tensor
        X = torch.FloatTensor(features).unsqueeze(0).to(self.device)
        
        # Generate predictions
        if return_confidence_intervals:
            n_samples = self.prediction_config.get('num_samples', 100)
            mean_pred, lower_bound, upper_bound = self.model.predict_with_uncertainty(
                X,
                n_samples=n_samples
            )
            
            # Inverse transform
            mean_pred = self.feature_builder.inverse_transform_predictions(mean_pred)
            lower_bound = self.feature_builder.inverse_transform_predictions(lower_bound)
            upper_bound = self.feature_builder.inverse_transform_predictions(upper_bound)
        else:
            # Single prediction
            with torch.no_grad():
                predictions = self.model(X)
                mean_pred = predictions.cpu().numpy()
            
            # Inverse transform
            mean_pred = self.feature_builder.inverse_transform_predictions(mean_pred)
            lower_bound = None
            upper_bound = None
        
        # Generate forecast dates
        last_date = pd.to_datetime(historical_data['date'].iloc[-1])
        forecast_dates = pd.date_range(
            start=last_date + pd.DateOffset(months=1),
            periods=self.forecast_horizon,
            freq='M'
        )
        
        result = {
            'forecast': mean_pred.flatten().tolist(),
            'forecast_dates': forecast_dates.strftime('%Y-%m-%d').tolist(),
            'model_info': {
                'model_type': 'LSTM',
                'sequence_length': self.sequence_length,
                'forecast_horizon': self.forecast_horizon,
                'confidence_level': self.prediction_config.get('confidence_level', 0.95) if return_confidence_intervals else None
            }
        }
        
        if return_confidence_intervals:
            result['confidence_intervals'] = {
                'lower': lower_bound.flatten().tolist(),
                'upper': upper_bound.flatten().tolist()
            }
        
        return result
    
    def predict_scenario(
        self,
        historical_data: pd.DataFrame,
        adjustments: Dict[str, float]
    ) -> Dict:
        """
        Generate scenario-based forecasts by adjusting economic variables
        
        Args:
            historical_data: Historical data
            adjustments: Dictionary with adjustments to apply
                - 'unemployment_rate_delta': Add to unemployment rate
                - 'gdp_growth_delta': Add to GDP growth
                - 'market_index_multiplier': Multiply market index
        
        Returns:
            Dictionary with scenario forecasts
        """
        # Apply adjustments to historical data
        adjusted_data = historical_data.copy()
        
        if 'unemployment_rate_delta' in adjustments:
            adjusted_data['unemployment_rate'] += adjustments['unemployment_rate_delta']
        
        if 'gdp_growth_delta' in adjustments:
            adjusted_data['gdp_growth'] += adjustments['gdp_growth_delta']
        
        if 'market_index_multiplier' in adjustments:
            adjusted_data['market_index'] *= adjustments['market_index_multiplier']
        
        # Generate prediction with adjusted data
        result = self.predict(adjusted_data, return_confidence_intervals=True)
        
        # Add scenario information
        result['scenario_adjustments'] = adjustments
        
        return result
    
    def _prepare_features(self, data: pd.DataFrame) -> np.ndarray:
        """
        Prepare features for prediction
        
        Args:
            data: Input dataframe
        
        Returns:
            Prepared feature array
        """
        # Ensure we have enough data
        if len(data) < self.sequence_length:
            raise ValueError(
                f"Need at least {self.sequence_length} months of historical data, "
                f"got {len(data)}"
            )
        
        # Take the most recent sequence_length months
        data = data.tail(self.sequence_length).copy()
        
        # Add engineered features
        data = self.feature_builder.add_lag_features(data)
        data = self.feature_builder.add_rolling_features(data)
        data = self.feature_builder.add_calendar_features(data)
        
        # Scale features
        data_scaled = self.feature_builder.scale_features(
            data,
            test_df=None,
            val_df=None
        )[0]
        
        # Get feature columns
        feature_cols = self.feature_builder.feature_columns
        
        # Drop NaN values
        data_scaled = data_scaled.dropna()
        
        if len(data_scaled) < self.sequence_length:
            raise ValueError(
                f"Not enough data after feature engineering. "
                f"Need {self.sequence_length} rows, got {len(data_scaled)}"
            )
        
        # Take the last sequence_length rows
        sequence_data = data_scaled[feature_cols].tail(self.sequence_length).values
        
        return sequence_data
    
    def evaluate(
        self,
        test_data: pd.DataFrame
    ) -> Dict:
        """
        Evaluate model on test data
        
        Args:
            test_data: Test dataframe
        
        Returns:
            Dictionary with evaluation metrics
        """
        # Prepare features
        features = self.feature_builder.build_features(
            test_data,
            test_df=None,
            val_df=None
        )
        
        X_test = features['X_test']
        y_test = features['y_test']
        
        # Convert to tensor
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        
        # Generate predictions
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X_test_tensor)
            predictions_np = predictions.cpu().numpy()
        
        # Inverse transform
        predictions_original = self.feature_builder.inverse_transform_predictions(predictions_np)
        y_test_original = self.feature_builder.inverse_transform_predictions(y_test)
        
        # Calculate metrics
        mae = np.mean(np.abs(predictions_original - y_test_original))
        rmse = np.sqrt(np.mean((predictions_original - y_test_original) ** 2))
        
        # MAPE (avoid division by zero)
        mape = np.mean(np.abs((y_test_original - predictions_original) / (y_test_original + 1e-8))) * 100
        
        return {
            'mae': float(mae),
            'rmse': float(rmse),
            'mape': float(mape),
            'predictions': predictions_original.tolist(),
            'actuals': y_test_original.tolist()
        }


# Helper function for quick predictions
def predict_from_csv(
    csv_path: str,
    model_path: str,
    scaler_path: str,
    config_path: Optional[str] = None
) -> Dict:
    """
    Make predictions from a CSV file
    
    Args:
        csv_path: Path to CSV file with historical data
        model_path: Path to trained model
        scaler_path: Path to scaler
        config_path: Path to config.yaml
    
    Returns:
        Prediction dictionary
    """
    # Load data
    data = pd.read_csv(csv_path)
    
    # Create predictor
    predictor = LSTMPredictor(model_path, scaler_path, config_path)
    
    # Generate predictions
    return predictor.predict(data)


if __name__ == "__main__":
    # Test prediction
    import sys
    sys.path.append(str(Path(__file__).parent.parent.parent))
    
    print("LSTM Prediction Module")
    print("="*60)
    
    # Paths
    model_dir = Path(__file__).parent.parent.parent / "models"
    model_path = model_dir / "best_lstm_model.pt"
    scaler_path = model_dir / "scaler.pkl"
    data_path = Path(__file__).parent.parent.parent / "data" / "processed" / "test.csv"
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first using: python scripts/train.py")
        sys.exit(1)
    
    # Load test data
    print(f"\nLoading test data from {data_path}...")
    test_data = pd.read_csv(data_path)
    
    # Create predictor
    predictor = LSTMPredictor(str(model_path), str(scaler_path))
    
    # Make predictions
    print("\nGenerating forecasts...")
    result = predictor.predict(test_data)
    
    print("\nForecast Results:")
    print(f"  - Forecast horizon: {len(result['forecast'])} months")
    print(f"  - First forecast: {result['forecast'][0]:,.0f} CLP")
    print(f"  - Last forecast: {result['forecast'][-1]:,.0f} CLP")
    
    if 'confidence_intervals' in result:
        print(f"\nConfidence Intervals (95%):")
        for i, (forecast, lower, upper) in enumerate(zip(
            result['forecast'],
            result['confidence_intervals']['lower'],
            result['confidence_intervals']['upper']
        )):
            print(f"  Month {i+1}: {forecast:,.0f} CLP ({lower:,.0f} - {upper:,.0f})")
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    metrics = predictor.evaluate(test_data)
    print(f"\nMetrics:")
    print(f"  - MAE: {metrics['mae']:,.0f} CLP")
    print(f"  - RMSE: {metrics['rmse']:,.0f} CLP")
    print(f"  - MAPE: {metrics['mape']:.2f}%")