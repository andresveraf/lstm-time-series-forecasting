"""
API Module
FastAPI application for LSTM forecasting with REST endpoints.
"""

from .app import app, get_predictor

__all__ = ['app', 'get_predictor']