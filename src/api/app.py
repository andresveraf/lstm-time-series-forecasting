"""
FastAPI Application for LSTM Time Series Forecasting
Provides REST API endpoints for forecasting and scenario analysis.
"""

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pathlib import Path
import pandas as pd
import numpy as np
from typing import List
import logging
from datetime import datetime

# Add parent directory to path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from api.schemas import (
    ForecastRequest,
    ForecastResponse,
    ScenarioRequest,
    ScenarioResponse,
    HealthResponse,
    ErrorResponse,
    ForecastValue,
    ModelInfo
)
from models.predict import LSTMPredictor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="LSTM Time Series Forecasting API",
    description="API for forecasting pension fund contributions using LSTM neural networks",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global predictor instance (lazy loaded)
predictor = None


def get_predictor():
    """Get or initialize predictor instance"""
    global predictor
    
    if predictor is None:
        try:
            # Define paths
            model_dir = Path(__file__).parent.parent.parent / "models"
            model_path = model_dir / "best_lstm_model.pt"
            scaler_path = model_dir / "scaler.pkl"
            
            if not model_path.exists():
                raise FileNotFoundError(f"Model not found at {model_path}")
            if not scaler_path.exists():
                raise FileNotFoundError(f"Scaler not found at {scaler_path}")
            
            # Initialize predictor
            predictor = LSTMPredictor(
                model_path=str(model_path),
                scaler_path=str(scaler_path)
            )
            
            logger.info("✓ Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    return predictor


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint"""
    return {
        "message": "LSTM Time Series Forecasting API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "forecast": "/api/v1/forecast",
            "scenario": "/api/v1/scenario",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    try:
        pred = get_predictor()
        
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            device=str(pred.device),
            version="1.0.0"
        )
    except Exception as e:
        return HealthResponse(
            status="unhealthy",
            model_loaded=False,
            device="unknown",
            version="1.0.0"
        )


@app.post(
    "/api/v1/forecast",
    response_model=ForecastResponse,
    tags=["Forecasting"],
    summary="Generate contribution forecasts"
)
async def forecast(request: ForecastRequest):
    """
    Generate 6-month contribution forecasts from historical data.
    
    Requires at least 12 months of historical data including:
    - date (YYYY-MM-DD)
    - monthly_contributions_clp
    - new_customers
    - market_index
    - unemployment_rate
    - gdp_growth
    
    Returns forecast values with optional 95% confidence intervals.
    """
    try:
        # Validate input
        if len(request.historical_data) < 12:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="At least 12 months of historical data required"
            )
        
        # Convert to DataFrame
        df = pd.DataFrame(request.historical_data)
        
        # Validate required columns
        required_cols = [
            'date', 'monthly_contributions_clp', 'new_customers',
            'market_index', 'unemployment_rate', 'gdp_growth'
        ]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Missing required columns: {missing_cols}"
            )
        
        # Get predictor
        pred = get_predictor()
        
        # Generate forecast
        result = pred.predict(
            historical_data=df,
            return_confidence_intervals=request.return_confidence_intervals
        )
        
        # Build forecast values
        forecast_values = []
        for i, (date, value) in enumerate(zip(
            result['forecast_dates'],
            result['forecast']
        )):
            forecast_value = ForecastValue(
                date=date,
                value=value
            )
            
            # Add confidence intervals if available
            if 'confidence_intervals' in result:
                forecast_value.lower_bound = result['confidence_intervals']['lower'][i]
                forecast_value.upper_bound = result['confidence_intervals']['upper'][i]
            
            forecast_values.append(forecast_value)
        
        # Calculate summary statistics
        forecast_array = np.array(result['forecast'])
        total_forecast = forecast_array.sum()
        average_monthly = forecast_array.mean()
        
        # Calculate growth rate (first vs last month)
        growth_rate = (forecast_array[-1] - forecast_array[0]) / forecast_array[0]
        
        summary = {
            "total_forecast": float(total_forecast),
            "average_monthly": float(average_monthly),
            "growth_rate": float(growth_rate)
        }
        
        # Build model info
        model_info = ModelInfo(
            model_type=result['model_info']['model_type'],
            sequence_length=result['model_info']['sequence_length'],
            forecast_horizon=result['model_info']['forecast_horizon'],
            confidence_level=result['model_info'].get('confidence_level'),
            trained_date=datetime.now().strftime("%Y-%m-%d")
        )
        
        return ForecastResponse(
            success=True,
            forecast=forecast_values,
            model_info=model_info,
            summary=summary
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Forecast error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Forecast generation failed: {str(e)}"
        )


@app.post(
    "/api/v1/scenario",
    response_model=ScenarioResponse,
    tags=["Scenarios"],
    summary="Generate scenario-based forecasts"
)
async def forecast_scenario(request: ScenarioRequest):
    """
    Generate forecasts under different economic scenarios.
    
    Adjusts economic variables to model different scenarios:
    - unemployment_rate_delta: Change to unemployment rate (e.g., 0.01 for +1%)
    - gdp_growth_delta: Change to GDP growth (e.g., 0.01 for +1%)
    - market_index_multiplier: Multiply market index (e.g., 1.1 for +10%)
    - new_customers_delta: Change to new customers (absolute number)
    
    Returns scenario forecast with comparison to baseline.
    """
    try:
        # Validate input
        if len(request.historical_data) < 12:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="At least 12 months of historical data required"
            )
        
        # Convert to DataFrame
        df = pd.DataFrame(request.historical_data)
        
        # Validate required columns
        required_cols = [
            'date', 'monthly_contributions_clp', 'new_customers',
            'market_index', 'unemployment_rate', 'gdp_growth'
        ]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Missing required columns: {missing_cols}"
            )
        
        # Get predictor
        pred = get_predictor()
        
        # Build adjustments dictionary
        adjustments = {}
        if request.adjustments.unemployment_rate_delta is not None:
            adjustments['unemployment_rate_delta'] = request.adjustments.unemployment_rate_delta
        if request.adjustments.gdp_growth_delta is not None:
            adjustments['gdp_growth_delta'] = request.adjustments.gdp_growth_delta
        if request.adjustments.market_index_multiplier is not None:
            adjustments['market_index_multiplier'] = request.adjustments.market_index_multiplier
        if request.adjustments.new_customers_delta is not None:
            adjustments['new_customers_delta'] = request.adjustments.new_customers_delta
        
        # Generate baseline forecast first
        baseline_result = pred.predict(
            historical_data=df,
            return_confidence_intervals=request.return_confidence_intervals
        )
        
        # Generate scenario forecast
        scenario_result = pred.predict_scenario(
            historical_data=df,
            adjustments=adjustments
        )
        
        # Build forecast values
        forecast_values = []
        for i, (date, value) in enumerate(zip(
            scenario_result['forecast_dates'],
            scenario_result['forecast']
        )):
            forecast_value = ForecastValue(
                date=date,
                value=value
            )
            
            if 'confidence_intervals' in scenario_result:
                forecast_value.lower_bound = scenario_result['confidence_intervals']['lower'][i]
                forecast_value.upper_bound = scenario_result['confidence_intervals']['upper'][i]
            
            forecast_values.append(forecast_value)
        
        # Calculate summary statistics
        forecast_array = np.array(scenario_result['forecast'])
        baseline_array = np.array(baseline_result['forecast'])
        
        total_forecast = forecast_array.sum()
        average_monthly = forecast_array.mean()
        growth_rate = (forecast_array[-1] - forecast_array[0]) / forecast_array[0]
        
        # Calculate baseline comparison
        baseline_total = baseline_array.sum()
        scenario_diff = total_forecast - baseline_total
        scenario_pct_change = (scenario_diff / baseline_total) * 100
        
        summary = {
            "total_forecast": float(total_forecast),
            "average_monthly": float(average_monthly),
            "growth_rate": float(growth_rate)
        }
        
        # Build model info
        model_info = ModelInfo(
            model_type=scenario_result['model_info']['model_type'],
            sequence_length=scenario_result['model_info']['sequence_length'],
            forecast_horizon=scenario_result['model_info']['forecast_horizon'],
            confidence_level=scenario_result['model_info'].get('confidence_level'),
            trained_date=datetime.now().strftime("%Y-%m-%d")
        )
        
        # Build baseline comparison
        baseline_comparison = {
            "baseline_total": float(baseline_total),
            "scenario_difference": float(scenario_diff),
            "scenario_percent_change": float(scenario_pct_change)
        }
        
        return ScenarioResponse(
            success=True,
            forecast=forecast_values,
            model_info=model_info,
            summary=summary,
            scenario_name=request.scenario_name,
            scenario_adjustments=adjustments,
            baseline_comparison=baseline_comparison
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Scenario forecast error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Scenario forecast generation failed: {str(e)}"
        )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "detail": str(exc)
        }
    )


if __name__ == "__main__":
    import uvicorn
    
    # Run the API
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )