"""
FastAPI Schemas
Pydantic models for request/response validation.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from datetime import datetime


class ForecastRequest(BaseModel):
    """Request model for forecasting endpoint"""
    
    historical_data: List[Dict[str, float]] = Field(
        ...,
        description="Historical time series data (last 12+ months required)"
    )
    
    return_confidence_intervals: bool = Field(
        default=True,
        description="Whether to calculate confidence intervals"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "historical_data": [
                    {
                        "date": "2022-01-01",
                        "monthly_contributions_clp": 150000000,
                        "new_customers": 500,
                        "market_index": 1000,
                        "unemployment_rate": 0.07,
                        "gdp_growth": 0.03
                    }
                ],
                "return_confidence_intervals": True
            }
        }


class ScenarioAdjustment(BaseModel):
    """Model for scenario adjustments"""
    
    unemployment_rate_delta: Optional[float] = Field(
        default=None,
        description="Adjustment to unemployment rate (e.g., 0.01 for +1%)",
        ge=-0.05,
        le=0.05
    )
    
    gdp_growth_delta: Optional[float] = Field(
        default=None,
        description="Adjustment to GDP growth (e.g., 0.01 for +1%)",
        ge=-0.05,
        le=0.05
    )
    
    market_index_multiplier: Optional[float] = Field(
        default=None,
        description="Multiplier for market index (e.g., 1.1 for +10%)",
        ge=0.5,
        le=1.5
    )
    
    new_customers_delta: Optional[float] = Field(
        default=None,
        description="Adjustment to new customers (absolute number)",
        ge=-500,
        le=500
    )


class ScenarioRequest(BaseModel):
    """Request model for scenario-based forecasting"""
    
    historical_data: List[Dict[str, float]] = Field(
        ...,
        description="Historical time series data"
    )
    
    adjustments: ScenarioAdjustment = Field(
        ...,
        description="Scenario adjustments to apply"
    )
    
    scenario_name: Optional[str] = Field(
        default="Custom Scenario",
        description="Name for the scenario"
    )
    
    return_confidence_intervals: bool = Field(
        default=True,
        description="Whether to calculate confidence intervals"
    )


class ForecastValue(BaseModel):
    """Single forecast value with optional confidence interval"""
    
    date: str = Field(..., description="Forecast date (YYYY-MM-DD)")
    value: float = Field(..., description="Forecasted value in CLP")
    lower_bound: Optional[float] = Field(None, description="Lower confidence bound")
    upper_bound: Optional[float] = Field(None, description="Upper confidence bound")


class ModelInfo(BaseModel):
    """Model information"""
    
    model_type: str = Field(..., description="Type of model (LSTM)")
    sequence_length: int = Field(..., description="Input sequence length in months")
    forecast_horizon: int = Field(..., description="Forecast horizon in months")
    confidence_level: Optional[float] = Field(None, description="Confidence interval level")
    trained_date: Optional[str] = Field(None, description="Model training date")


class ForecastResponse(BaseModel):
    """Response model for forecasting endpoint"""
    
    success: bool = Field(..., description="Whether the forecast was successful")
    forecast: List[ForecastValue] = Field(..., description="Forecast values")
    model_info: ModelInfo = Field(..., description="Model information")
    summary: Dict[str, float] = Field(..., description="Summary statistics")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "forecast": [
                    {
                        "date": "2023-01-31",
                        "value": 165000000,
                        "lower_bound": 155000000,
                        "upper_bound": 175000000
                    }
                ],
                "model_info": {
                    "model_type": "LSTM",
                    "sequence_length": 12,
                    "forecast_horizon": 6,
                    "confidence_level": 0.95
                },
                "summary": {
                    "total_forecast": 990000000,
                    "average_monthly": 165000000,
                    "growth_rate": 0.10
                }
            }
        }


class ScenarioResponse(ForecastResponse):
    """Response model for scenario-based forecasting"""
    
    scenario_name: str = Field(..., description="Name of the scenario")
    scenario_adjustments: Dict[str, float] = Field(..., description="Applied adjustments")
    baseline_comparison: Optional[Dict[str, float]] = Field(
        None,
        description="Comparison with baseline forecast"
    )


class HealthResponse(BaseModel):
    """Response model for health check endpoint"""
    
    status: str = Field(..., description="API status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    device: str = Field(..., description="Device being used (cuda/cpu)")
    version: str = Field(..., description="API version")


class ErrorResponse(BaseModel):
    """Response model for errors"""
    
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")