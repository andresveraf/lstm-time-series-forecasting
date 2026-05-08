"""
Feature Engineering for LSTM Time Series Forecasting
Creates sequences, lag features, rolling statistics, and calendar features.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import pickle
import yaml
from typing import Tuple, Dict, Optional

from .feature_config import FeatureConfig


class FeatureBuilder:
    """
    Build features for LSTM time series forecasting
    Handles lag features, rolling statistics, calendar features, scaling, and sequence creation
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize FeatureBuilder
        
        Args:
            config: Configuration dictionary (loads from config.yaml if None)
        """
        if config is None:
            config = self._load_config()
        
        self.feature_config = self._create_feature_config(config)
        self.scaler = None
        self.feature_columns = None
        
    def _load_config(self) -> Dict:
        """Load configuration from config.yaml"""
        config_path = Path(__file__).parent.parent.parent / "config.yaml"
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _create_feature_config(self, config: Dict) -> FeatureConfig:
        """Create FeatureConfig from config dictionary"""
        features_config = config.get('features', {})
        
        return FeatureConfig(
            target=features_config.get('target', 'monthly_contributions_clp'),
            predictors=features_config.get('predictors', []),
            sequence_length=features_config.get('sequence_length', 12),
            forecast_horizon=features_config.get('forecast_horizon', 6),
            lags=features_config.get('lags', [1, 3, 6, 12]),
            rolling_windows=features_config.get('rolling_windows', [3, 6]),
            include_month_sin=features_config.get('include_month_sin', True),
            include_month_cos=features_config.get('include_month_cos', True),
            include_quarter=features_config.get('include_quarter', True),
        )
    
    def add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add lag features for all variables
        
        Args:
            df: Input dataframe with time series data
        
        Returns:
            DataFrame with lag features added
        """
        df = df.copy()
        
        for col in self.feature_config.all_features:
            for lag in self.feature_config.lags:
                df[f'{col}_lag_{lag}'] = df[col].shift(lag)
        
        return df
    
    def add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add rolling mean and std features
        
        Args:
            df: Input dataframe
        
        Returns:
            DataFrame with rolling features added
        """
        df = df.copy()
        
        for col in self.feature_config.all_features:
            for window in self.feature_config.rolling_windows:
                df[f'{col}_rolling_mean_{window}'] = df[col].rolling(window=window).mean()
                df[f'{col}_rolling_std_{window}'] = df[col].rolling(window=window).std()
        
        return df
    
    def add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add calendar-based features (month sin/cos, quarter)
        
        Args:
            df: Input dataframe with 'date' column
        
        Returns:
            DataFrame with calendar features added
        """
        df = df.copy()
        
        # Ensure date is datetime
        if 'date' not in df.columns:
            raise ValueError("DataFrame must have 'date' column")
        
        df['date'] = pd.to_datetime(df['date'])
        
        # Month cyclical features
        if self.feature_config.include_month_sin:
            df['month_sin'] = np.sin(2 * np.pi * df['date'].dt.month / 12)
        
        if self.feature_config.include_month_cos:
            df['month_cos'] = np.cos(2 * np.pi * df['date'].dt.month / 12)
        
        # Quarter one-hot encoding
        if self.feature_config.include_quarter:
            df['quarter'] = df['date'].dt.quarter
            df_quarter = pd.get_dummies(df['quarter'], prefix='quarter')
            # Ensure all quarters are present
            for q in range(1, 5):
                col = f'quarter_{q}'
                if col not in df_quarter.columns:
                    df_quarter[col] = 0
            df = pd.concat([df, df_quarter], axis=1)
        
        return df
    
    def scale_features(
        self,
        train_df: pd.DataFrame,
        test_df: Optional[pd.DataFrame] = None,
        val_df: Optional[pd.DataFrame] = None
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """
        Scale features using MinMaxScaler fit on training data only
        
        Args:
            train_df: Training data
            test_df: Test data (optional)
            val_df: Validation data (optional)
        
        Returns:
            Scaled dataframes
        """
        # Get feature columns (exclude date and target)
        feature_cols = [col for col in train_df.columns 
                       if col not in ['date', self.feature_config.target]]
        
        self.feature_columns = feature_cols
        
        # Initialize and fit scaler on training data
        self.scaler = MinMaxScaler()
        train_scaled = train_df.copy()
        train_scaled[feature_cols] = self.scaler.fit_transform(train_df[feature_cols])
        
        # Scale target separately (for inverse transform)
        target_scaler = MinMaxScaler()
        train_scaled[[self.feature_config.target]] = target_scaler.fit_transform(
            train_df[[self.feature_config.target]]
        )
        
        # Store target scaler
        self.target_scaler = target_scaler
        
        # Scale test and validation if provided
        test_scaled = None
        if test_df is not None:
            test_scaled = test_df.copy()
            test_scaled[feature_cols] = self.scaler.transform(test_df[feature_cols])
            test_scaled[[self.feature_config.target]] = self.target_scaler.transform(
                test_df[[self.feature_config.target]]
            )
        
        val_scaled = None
        if val_df is not None:
            val_scaled = val_df.copy()
            val_scaled[feature_cols] = self.scaler.transform(val_df[feature_cols])
            val_scaled[[self.feature_config.target]] = self.target_scaler.transform(
                val_df[[self.feature_config.target]]
            )
        
        return train_scaled, test_scaled, val_scaled
    
    def create_sequences(
        self,
        df: pd.DataFrame,
        predict: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Create input sequences and targets for LSTM
        
        Args:
            df: Scaled dataframe
            predict: If True, only return sequences (no targets needed)
        
        Returns:
            X: Input sequences (n_samples, sequence_length, n_features)
            y: Target values (n_samples, forecast_horizon) or None
        """
        # Get feature columns
        if self.feature_columns is None:
            raise ValueError("Must call scale_features() first")
        
        feature_cols = self.feature_columns
        
        # Drop rows with NaN (from lag/rolling features)
        df_clean = df.dropna().reset_index(drop=True)
        
        if len(df_clean) < self.feature_config.sequence_length:
            raise ValueError(
                f"Not enough data for sequences. "
                f"Need at least {self.feature_config.sequence_length} rows, "
                f"got {len(df_clean)}"
            )
        
        # Create sequences
        X, y = [], []
        
        for i in range(len(df_clean) - self.feature_config.sequence_length - self.feature_config.forecast_horizon + 1):
            # Input sequence
            seq = df_clean[feature_cols].iloc[i:i + self.feature_config.sequence_length].values
            X.append(seq)
            
            # Target (future values)
            if not predict:
                target = df_clean[self.feature_config.target].iloc[
                    i + self.feature_config.sequence_length:
                    i + self.feature_config.sequence_length + self.feature_config.forecast_horizon
                ].values
                y.append(target)
        
        X = np.array(X)
        y = np.array(y) if not predict else None
        
        print(f"Created {len(X)} sequences of shape {X.shape}")
        
        return X, y
    
    def build_features(
        self,
        train_df: pd.DataFrame,
        test_df: Optional[pd.DataFrame] = None,
        val_df: Optional[pd.DataFrame] = None
    ) -> Dict[str, np.ndarray]:
        """
        Complete feature engineering pipeline
        
        Args:
            train_df: Training dataframe
            test_df: Test dataframe (optional)
            val_df: Validation dataframe (optional)
        
        Returns:
            Dictionary with X_train, y_train, X_test, y_test, X_val, y_val
        """
        print("Starting feature engineering pipeline...")
        print(f"  - Input features: {self.feature_config.all_features}")
        
        # Step 1: Add engineered features
        print("  - Adding lag features...")
        train_df = self.add_lag_features(train_df)
        if test_df is not None:
            test_df = self.add_lag_features(test_df)
        if val_df is not None:
            val_df = self.add_lag_features(val_df)
        
        print("  - Adding rolling features...")
        train_df = self.add_rolling_features(train_df)
        if test_df is not None:
            test_df = self.add_rolling_features(test_df)
        if val_df is not None:
            val_df = self.add_rolling_features(val_df)
        
        print("  - Adding calendar features...")
        train_df = self.add_calendar_features(train_df)
        if test_df is not None:
            test_df = self.add_calendar_features(test_df)
        if val_df is not None:
            val_df = self.add_calendar_features(val_df)
        
        # Step 2: Scale features
        print("  - Scaling features...")
        train_scaled, test_scaled, val_scaled = self.scale_features(
            train_df, test_df, val_df
        )
        
        # Step 3: Create sequences
        print("  - Creating sequences...")
        X_train, y_train = self.create_sequences(train_scaled)
        
        result = {
            'X_train': X_train,
            'y_train': y_train
        }
        
        if test_scaled is not None:
            X_test, y_test = self.create_sequences(test_scaled)
            result['X_test'] = X_test
            result['y_test'] = y_test
        
        if val_scaled is not None:
            X_val, y_val = self.create_sequences(val_scaled)
            result['X_val'] = X_val
            result['y_val'] = y_val
        
        print(f"\n✓ Feature engineering complete!")
        print(f"  - Training sequences: {X_train.shape}")
        if 'X_test' in result:
            print(f"  - Test sequences: {result['X_test'].shape}")
        if 'X_val' in result:
            print(f"  - Validation sequences: {result['X_val'].shape}")
        print(f"  - Input size: {X_train.shape[2]} features")
        print(f"  - Sequence length: {X_train.shape[1]}")
        print(f"  - Forecast horizon: {y_train.shape[1]}")
        
        return result
    
    def inverse_transform_predictions(
        self,
        predictions: np.ndarray
    ) -> np.ndarray:
        """
        Inverse transform scaled predictions back to original scale
        
        Args:
            predictions: Scaled predictions
        
        Returns:
            Predictions in original scale
        """
        if self.target_scaler is None:
            raise ValueError("Scaler not fitted. Call build_features() first.")
        
        # Reshape if needed
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)
        elif predictions.ndim == 2 and predictions.shape[1] > 1:
            # Multiple forecast horizons
            predictions = predictions.reshape(-1, 1)
        
        return self.target_scaler.inverse_transform(predictions)
    
    def save_scaler(self, path: str):
        """Save fitted scalers to disk"""
        scaler_data = {
            'feature_scaler': self.scaler,
            'target_scaler': self.target_scaler,
            'feature_columns': self.feature_columns,
            'feature_config': self.feature_config
        }
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(scaler_data, f)
        
        print(f"✓ Saved scalers to {path}")
    
    def load_scaler(self, path: str):
        """Load fitted scalers from disk"""
        with open(path, 'rb') as f:
            scaler_data = pickle.load(f)
        
        self.scaler = scaler_data['feature_scaler']
        self.target_scaler = scaler_data['target_scaler']
        self.feature_columns = scaler_data['feature_columns']
        self.feature_config = scaler_data['feature_config']
        
        print(f"✓ Loaded scalers from {path}")


def main():
    """Main execution function for testing"""
    print("Feature Engineering Module")
    print("="*60)
    
    # Load sample data
    data_path = Path(__file__).parent.parent.parent / "data" / "processed" / "train.csv"
    
    if not data_path.exists():
        print(f"Error: {data_path} not found. Run data generation first.")
        return
    
    train_df = pd.read_csv(data_path)
    
    # Initialize feature builder
    builder = FeatureBuilder()
    
    # Build features
    features = builder.build_features(train_df)
    
    print("\nFeature shapes:")
    for key, value in features.items():
        print(f"  {key}: {value.shape}")


if __name__ == "__main__":
    main()