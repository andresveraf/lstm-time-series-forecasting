# LSTM Time Series Forecasting - Monthly Contributions

**Type:** Sequence Modeling | **Algorithm:** LSTM (PyTorch) | **Domain:** Financial Forecasting

---

## 🎯 Business Problem

Cash flow unpredictability creates significant challenges for:
- **Resource Planning:** Difficulty allocating staff and infrastructure
- **Investment Decisions:** Uncertainty in capital deployment timing
- **Budget Management:** Inaccurate forecasting leads to shortfalls or excess liquidity

**Solution:** Deploy an LSTM-based forecasting model to predict monthly contribution amounts 6 months in advance, enabling proactive decision-making.

---

## 📊 Dataset

### Synthetic Time Series Data
- **Period:** January 2018 - December 2022 (60 months)
- **Target:** `monthly_contributions_clp` - Monthly contribution amounts in CLP
- **Features:**
  - `new_customers` - New customer acquisitions
  - `market_index` - Market performance indicator
  - `unemployment_rate` - Chile unemployment rate (%)
  - `gdp_growth` - GDP growth rate (%)
- **Characteristics:**
  - Trend component (upward growth)
  - Yearly seasonality (summer dips, year-end spikes)
  - Correlated with economic indicators
  - Realistic Chilean economic patterns

### Data Splits
- **Train:** 48 months (2018-01 to 2021-12)
- **Test:** 6 months (2022-01 to 2022-06)
- **Validation:** 6 months (2022-07 to 2022-12)

---

## 🏗️ Architecture

### Model Specifications
```yaml
Type: Stacked LSTM
Layers: 2
Hidden Units: 128
Dropout: 0.2
Sequence Length: 12 months (lookback window)
Forecast Horizon: 6 months (direct multi-step)
Output: 6 values (one per forecast month)
```

### Feature Engineering
- **Lag Features:** 1, 3, 6, 12-month lags
- **Rolling Statistics:** 3 and 6-month mean/std
- **Calendar Features:** Month (sin/cos encoded), Quarter
- **Scaling:** MinMaxScaler per feature (fit on train only)

---

## 🚀 Quick Start

### Installation
```bash
# Clone repository
cd 07-lstm-time-series-forecasting

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Generate Synthetic Data
```bash
python data/generate_synthetic_data.py
```

### Train Model
```bash
python scripts/train.py
```

### Run API
```bash
# Start FastAPI server
bash scripts/run_api.sh

# API will be available at http://localhost:8000
# API docs at http://localhost:8000/docs
```

### Launch Dashboard
```bash
# Start Streamlit dashboard
bash scripts/run_dashboard.sh

# Dashboard will be available at http://localhost:8501
```

---

## 📡 API Endpoints

### POST /predict
Generate 6-month forecast with confidence intervals.

**Request:**
```json
{
  "historical_data": {
    "date": ["2022-01-01", "2022-02-01", ...],
    "monthly_contributions_clp": [150000000, 155000000, ...],
    "new_customers": [520, 535, ...],
    "market_index": [1050, 1060, ...],
    "unemployment_rate": [0.072, 0.071, ...],
    "gdp_growth": [0.031, 0.032, ...]
  }
}
```

**Response:**
```json
{
  "forecast": [158000000, 162000000, ...],
  "confidence_intervals": {
    "lower": [152000000, 156000000, ...],
    "upper": [164000000, 168000000, ...]
  },
  "forecast_dates": ["2023-01-01", "2023-02-01", ...],
  "model_info": {
    "model_type": "LSTM",
    "sequence_length": 12,
    "forecast_horizon": 6,
    "confidence_level": 0.95
  }
}
```

### POST /predict/scenario
Scenario analysis by adjusting economic variables.

**Request:**
```json
{
  "adjustments": {
    "unemployment_rate_delta": 0.01,  # +1%
    "gdp_growth_delta": -0.005,       # -0.5%
    "market_index_multiplier": 0.95   # -5%
  }
}
```

---

## 📈 Dashboard Features

1. **Forecast Explorer**
   - Historical data visualization
   - 6-month forecast with confidence bands
   - Interactive Plotly charts

2. **Scenario Analysis**
   - Adjust economic indicators via sliders
   - Real-time forecast updates
   - Compare multiple scenarios

3. **Model Performance**
   - Training/validation loss curves
   - Error metrics (MAE, RMSE, MAPE)
   - Residual analysis

4. **Data Explorer**
   - Time series decomposition
   - Trend, seasonality, residual components
   - Feature correlations

---

## 🧪 Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_model.py
```

---

## 🐳 Docker Deployment

### Docker Compose
```bash
# Build and start all services
cd docker
docker-compose up --build

# Services:
# - API: http://localhost:8000
# - Dashboard: http://localhost:8501
```

### Individual Containers
```bash
# API only
docker build -f docker/Dockerfile.api -t lstm-forecast-api .
docker run -p 8000:8000 lstm-forecast-api

# Dashboard only
docker build -f docker/Dockerfile.dashboard -t lstm-forecast-dashboard .
docker run -p 8501:8501 lstm-forecast-dashboard
```

---

## 📁 Project Structure

```
07-lstm-time-series-forecasting/
├── config.yaml                    # Configuration file
├── requirements.txt               # Dependencies
├── README.md                      # This file
├── data/
│   ├── generate_synthetic_data.py # Data generation script
│   ├── raw/                       # Raw data
│   ├── processed/                 # Train/test/val splits
│   └── external/                  # External data sources
├── notebooks/                     # Jupyter notebooks
├── src/
│   ├── models/                    # LSTM model & training
│   ├── features/                  # Feature engineering
│   ├── api/                       # FastAPI endpoints
│   ├── visualization/             # Plotting utilities
│   ├── utils/                     # Helper functions
│   └── dashboard/                 # Streamlit app
├── docker/                        # Docker files
├── scripts/                       # Execution scripts
├── tests/                         # Unit tests
├── docs/                          # Documentation
└── models/                        # Saved model checkpoints
```

---

## 🎓 Key Concepts

### Why LSTM for Time Series?
- **Memory:** Captures long-term dependencies in sequential data
- **Flexibility:** Handles multiple input features simultaneously
- **Non-linear:** Learns complex patterns (trend + seasonality)

### Direct Multi-Step Forecasting
Instead of recursive prediction (where errors compound), our model outputs all 6 months directly, improving accuracy.

### Confidence Intervals via Monte Carlo Dropout
By enabling dropout during inference and running multiple predictions, we estimate uncertainty quantiles without additional models.

---

## 📚 References

- [PyTorch LSTM Documentation](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
- [Time Series Forecasting with LSTMs](https://machinelearningmastery.com/lstm-for-time-series-prediction/)
- [Monte Carlo Dropout](https://arxiv.org/abs/1506.02142)

---

## 📝 License

MIT License - feel free to use this project for learning and development.

---

## 👤 Author

Created as part of a 10-project ML/DL portfolio showcasing end-to-end machine learning systems.

**Technologies:** Python, PyTorch, FastAPI, Streamlit, Docker  
**Domain:** Financial Time Series Forecasting  
**Date:** 2024