"""
Features Module
Handles feature engineering, scaling, and sequence creation for LSTM time series forecasting.
"""

from .feature_config import FeatureConfig, default_config
from .build_features import FeatureBuilder

__all__ = ['FeatureConfig', 'default_config', 'FeatureBuilder']