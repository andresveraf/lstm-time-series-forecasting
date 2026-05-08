"""
Feature Engineering Configuration
Defines feature columns, transformers, and preprocessing parameters.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class FeatureConfig:
    """Configuration for feature engineering"""
    
    # Target variable
    target: str = 'monthly_contributions_clp'
    
    # Predictor features
    predictors: List[str] = field(default_factory=lambda: [
        'new_customers',
        'market_index',
        'unemployment_rate',
        'gdp_growth'
    ])
    
    # All features (predictors + target)
    @property
    def all_features(self) -> List[str]:
        """Return all feature columns including target"""
        return [self.target] + self.predictors
    
    # Sequence parameters
    sequence_length: int = 12  # Lookback window (months)
    forecast_horizon: int = 6  # Forecast horizon (months)
    
    # Lag features (months to look back)
    lags: List[int] = field(default_factory=lambda: [1, 3, 6, 12])
    
    # Rolling statistics windows (months)
    rolling_windows: List[int] = field(default_factory=lambda: [3, 6])
    
    # Calendar features
    include_month_sin: bool = True
    include_month_cos: bool = True
    include_quarter: bool = True
    
    # Scaling
    scale_features: bool = True
    scaler_type: str = 'MinMaxScaler'  # Options: MinMaxScaler, StandardScaler
    
    # Feature selection
    select_features: bool = False
    max_features: Optional[int] = None
    
    # Validation
    min_sequence_length: int = 12  # Minimum samples required for valid sequences
    
    def get_feature_columns(self) -> List[str]:
        """
        Get list of all feature column names after engineering
        
        Returns:
            List of feature names including engineered features
        """
        features = self.all_features.copy()
        
        # Add lag features
        for lag in self.lags:
            features.extend([f'{col}_lag_{lag}' for col in self.all_features])
        
        # Add rolling features
        for window in self.rolling_windows:
            features.extend([f'{col}_rolling_mean_{window}' for col in self.all_features])
            features.extend([f'{col}_rolling_std_{window}' for col in self.all_features])
        
        # Add calendar features
        if self.include_month_sin:
            features.append('month_sin')
        if self.include_month_cos:
            features.append('month_cos')
        if self.include_quarter:
            features.extend([f'quarter_{q}' for q in range(1, 5)])
        
        return features
    
    def get_input_size(self) -> int:
        """
        Calculate input dimension for LSTM model
        
        Returns:
            Number of input features after engineering
        """
        # Base features
        n_features = len(self.all_features)
        
        # Lag features
        n_features += len(self.all_features) * len(self.lags)
        
        # Rolling features
        n_features += len(self.all_features) * len(self.rolling_windows) * 2  # mean + std
        
        # Calendar features
        if self.include_month_sin:
            n_features += 1
        if self.include_month_cos:
            n_features += 1
        if self.include_quarter:
            n_features += 4
        
        return n_features


# Default configuration instance
default_config = FeatureConfig()