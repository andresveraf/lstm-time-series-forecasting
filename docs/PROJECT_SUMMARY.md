# LSTM Time Series Forecasting - Project Summary

## Overview

This project implements an LSTM (Long Short-Term Memory) neural network for time series forecasting of monthly pension fund contributions. It provides both a REST API and interactive dashboard for generating forecasts and exploring different economic scenarios.

## Key Features

### 1. LSTM Model Architecture
- **PyTorch-based implementation** with customizable hyperparameters
- **Multi-layer LSTM** with optional bidirectional processing
- **Attention mechanism** for improved long-range dependencies
- **Confidence intervals** using Monte Carlo dropout
- **Early stopping** and learning rate scheduling

### 2. Feature Engineering
- **Sequence windowing** for time series data
- **Lag features** (1, 2, 3, 6, 12 months)
- **Rolling statistics** (mean, std for 3, 6, 12 windows)
- **Feature scaling** using StandardScaler
- **Economic indicators** integration

### 3. REST API
- **Forecast endpoint** for standard predictions
- **Scenario endpoint** for what-if analysis
- **Confidence intervals** support
- **Pydantic validation** for request/response
- **OpenAPI documentation** auto-generated

### 4. Interactive Dashboard
- **Forecast explorer** with interactive charts
- **Scenario analysis** tool
- **Model performance** metrics
- **Historical data** visualization
- **Export functionality**

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Streamlit Dashboard                      │
│                    (Port 8501)                               │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI REST API                        │
│                    (Port 8000)                               │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                    LSTM Model + Predictor                    │
│              (PyTorch + Confidence Intervals)                │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                  Feature Builder Pipeline                     │
│           (Scaling, Lags, Rolling Windows)                   │
└─────────────────────────────────────────────────────────────┘
```

## Data Flow

1. **Historical Data** → Feature Builder → Scaled Sequences
2. **Sequences** → LSTM Model → Predictions
3. **Predictions** → Confidence Intervals → API Response
4. **API Response** → Dashboard Visualization

## Model Performance

### Training Configuration
- **Sequence Length**: 12 months
- **Forecast Horizon**: 6 months
- **Hidden Size**: 64 neurons
- **Number of Layers**: 2
- **Dropout**: 0.2
- **Optimizer**: Adam
- **Learning Rate**: 0.001

### Evaluation Metrics
- **Mean Absolute Error (MAE)**: Measures average prediction error
- **Root Mean Squared Error (RMSE)**: Penalizes larger errors
- **Mean Absolute Percentage Error (MAPE)**: Relative error metric
- **R² Score**: Explains variance captured

## Economic Scenarios

### Optimistic Scenario
- GDP growth: +1%
- Unemployment: -0.5%
- Market index: +10%

### Pessimistic Scenario
- GDP growth: -1%
- Unemployment: +0.5%
- Market index: -10%

### Baseline Scenario
- Current economic conditions
- No adjustments to indicators

## Usage Examples

### API Usage

```python
import requests

# Prepare historical data
historical_data = [
    {
        'date': '2022-01-01',
        'monthly_contributions_clp': 150000000,
        'new_customers': 500,
        'market_index': 1000,
        'unemployment_rate': 0.07,
        'gdp_growth': 0.03
    },
    # ... more data
]

# Get forecast
response = requests.post(
    'http://localhost:8000/api/v1/forecast',
    json={'historical_data': historical_data}
)

forecast = response.json()
```

### Dashboard Usage

1. Navigate to `http://localhost:8501`
2. Upload historical data or use sample data
3. Explore forecasts in the "Forecast Explorer" tab
4. Test scenarios in the "Scenario Analysis" tab
5. View model metrics in the "Model Performance" tab

## Deployment

### Docker Deployment

```bash
# Build and start services
cd docker
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### Manual Deployment

```bash
# Run API
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload

# Run Dashboard
streamlit run src/dashboard/app.py --server.port 8501
```

## Technology Stack

- **Deep Learning**: PyTorch, NumPy
- **API**: FastAPI, Uvicorn, Pydantic
- **Dashboard**: Streamlit, Plotly
- **Data**: Pandas, Scikit-learn
- **Testing**: Pytest
- **Containerization**: Docker, Docker Compose

## Project Structure

```
07-lstm-time-series-forecasting/
├── data/                          # Data directory
│   ├── generate_synthetic_data.py # Synthetic data generator
│   ├── raw/                       # Raw data files
│   └── processed/                 # Processed data
├── docs/                          # Documentation
│   ├── PROJECT_SUMMARY.md         # This file
│   ├── API_DOCUMENTATION.md       # API reference
│   └── MODEL_DOCUMENTATION.md     # Model details
├── docker/                        # Docker configuration
│   ├── Dockerfile.api            # API container
│   ├── Dockerfile.dashboard      # Dashboard container
│   └── docker-compose.yml        # Service orchestration
├── models/                        # Trained models
├── scripts/                       # Utility scripts
├── src/                           # Source code
│   ├── api/                       # FastAPI application
│   ├── dashboard/                 # Streamlit dashboard
│   ├── features/                  # Feature engineering
│   └── models/                    # LSTM model & training
├── tests/                         # Unit tests
├── config.yaml                    # Configuration
├── requirements.txt               # Python dependencies
└── README.md                      # Project README
```

## Future Enhancements

1. **Multi-variate forecasting** for multiple economic indicators
2. **Hyperparameter optimization** with Optuna
3. **Model ensemble** combining LSTM with other models
4. **Real-time data** integration with live economic feeds
5. **Backtesting** framework for historical validation
6. **Model explainability** with SHAP values
7. **Automated retraining** pipeline

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests: `pytest tests/`
5. Submit a pull request

## License

MIT License - See LICENSE file for details