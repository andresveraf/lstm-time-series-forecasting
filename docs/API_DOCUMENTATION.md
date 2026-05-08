# LSTM Forecasting API Documentation

## Overview

The LSTM Forecasting API provides RESTful endpoints for time series forecasting and scenario analysis. It's built with FastAPI and provides automatic OpenAPI documentation.

## Base URL

```
http://localhost:8000
```

## Authentication

Currently, the API does not require authentication. For production use, implement API key or OAuth2 authentication.

## Endpoints

### 1. Health Check

**Endpoint:** `GET /health`

**Description:** Check API health status and model availability.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cpu",
  "version": "1.0.0"
}
```

**Status Codes:**
- `200 OK`: API is healthy

---

### 2. Root Endpoint

**Endpoint:** `GET /`

**Description:** Get API information and available endpoints.

**Response:**
```json
{
  "message": "LSTM Time Series Forecasting API",
  "version": "1.0.0",
  "endpoints": {
    "forecast": "/api/v1/forecast",
    "scenario": "/api/v1/scenario",
    "health": "/health",
    "docs": "/docs"
  }
}
```

---

### 3. Generate Forecast

**Endpoint:** `POST /api/v1/forecast`

**Description:** Generate a 6-month forecast based on historical data.

**Request Body:**
```json
{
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
  "return_confidence_intervals": true
}
```

**Parameters:**
- `historical_data` (array, required): Array of historical monthly data points
  - Must contain at least 12 months of data
  - Each object must include all required fields
- `return_confidence_intervals` (boolean, optional): Return confidence intervals (default: true)

**Required Fields:**
- `date` (string): ISO format date (YYYY-MM-DD)
- `monthly_contributions_clp` (number): Monthly contributions in CLP
- `new_customers` (number): Number of new customers
- `market_index` (number): Market index value
- `unemployment_rate` (number): Unemployment rate (0-1)
- `gdp_growth` (number): GDP growth rate (decimal)

**Response:**
```json
{
  "success": true,
  "forecast": [
    {
      "date": "2024-07-01",
      "forecast": 165000000,
      "lower_bound": 155000000,
      "upper_bound": 175000000
    }
  ],
  "model_info": {
    "model_type": "LSTM",
    "sequence_length": 12,
    "forecast_horizon": 6,
    "device": "cpu"
  },
  "summary": {
    "total_forecast": 990000000,
    "average_monthly": 165000000,
    "growth_rate": 0.10,
    "confidence_level": 0.95
  }
}
```

**Status Codes:**
- `200 OK`: Forecast generated successfully
- `400 Bad Request`: Invalid request data
- `500 Internal Server Error`: Server error

**Example:**
```python
import requests

url = "http://localhost:8000/api/v1/forecast"
payload = {
    "historical_data": [
        {
            "date": "2022-01-01",
            "monthly_contributions_clp": 150000000,
            "new_customers": 500,
            "market_index": 1000,
            "unemployment_rate": 0.07,
            "gdp_growth": 0.03
        }
    ] * 12,
    "return_confidence_intervals": True
}

response = requests.post(url, json=payload)
forecast = response.json()
```

---

### 4. Scenario Analysis

**Endpoint:** `POST /api/v1/scenario`

**Description:** Generate forecasts under different economic scenarios.

**Request Body:**
```json
{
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
  "adjustments": {
    "unemployment_rate_delta": 0.01,
    "gdp_growth_delta": -0.01,
    "market_index_multiplier": 0.9,
    "new_customers_delta": -100
  },
  "scenario_name": "Pessimistic Scenario",
  "return_confidence_intervals": true
}
```

**Parameters:**
- `historical_data` (array, required): Array of historical monthly data points
- `adjustments` (object, required): Economic scenario adjustments
  - `unemployment_rate_delta` (number, optional): Change in unemployment rate (-0.05 to 0.05)
  - `gdp_growth_delta` (number, optional): Change in GDP growth (-0.05 to 0.05)
  - `market_index_multiplier` (number, optional): Market index multiplier (0.5 to 1.5)
  - `new_customers_delta` (number, optional): Change in new customers (-500 to 500)
- `scenario_name` (string, optional): Name for the scenario
- `return_confidence_intervals` (boolean, optional): Return confidence intervals

**Response:**
```json
{
  "success": true,
  "forecast": [
    {
      "date": "2024-07-01",
      "forecast": 155000000,
      "lower_bound": 145000000,
      "upper_bound": 165000000
    }
  ],
  "scenario_name": "Pessimistic Scenario",
  "scenario_adjustments": {
    "unemployment_rate_delta": 0.01,
    "gdp_growth_delta": -0.01,
    "market_index_multiplier": 0.9,
    "new_customers_delta": -100
  },
  "baseline_comparison": {
    "baseline_total": 990000000,
    "scenario_total": 930000000,
    "scenario_difference": -60000000,
    "scenario_percent_change": -6.06
  },
  "model_info": {
    "model_type": "LSTM",
    "sequence_length": 12,
    "forecast_horizon": 6,
    "device": "cpu"
  }
}
```

**Status Codes:**
- `200 OK`: Scenario forecast generated successfully
- `400 Bad Request`: Invalid request data
- `500 Internal Server Error`: Server error

**Example:**
```python
import requests

url = "http://localhost:8000/api/v1/scenario"
payload = {
    "historical_data": [
        {
            "date": "2022-01-01",
            "monthly_contributions_clp": 150000000,
            "new_customers": 500,
            "market_index": 1000,
            "unemployment_rate": 0.07,
            "gdp_growth": 0.03
        }
    ] * 12,
    "adjustments": {
        "unemployment_rate_delta": 0.01,
        "gdp_growth_delta": -0.01,
        "market_index_multiplier": 0.9
    },
    "scenario_name": "Recession Scenario"
}

response = requests.post(url, json=payload)
scenario = response.json()
```

---

## Error Responses

All endpoints may return error responses in the following format:

```json
{
  "detail": "Error message describing what went wrong"
}
```

**Common Error Codes:**
- `400 Bad Request`: Invalid request parameters
- `422 Unprocessable Entity`: Validation error
- `500 Internal Server Error`: Server-side error

**Example Errors:**

1. **Insufficient Data:**
```json
{
  "detail": "Insufficient historical data. Need at least 12 months, got 5"
}
```

2. **Missing Fields:**
```json
{
  "detail": "Missing required field: unemployment_rate"
}
```

3. **Invalid Adjustment:**
```json
{
  "detail": "unemployment_rate_delta must be between -0.05 and 0.05"
}
```

---

## Data Types

### HistoricalDataPoint
```typescript
{
  date: string;           // ISO format date
  monthly_contributions_clp: number;  // Positive number
  new_customers: number;  // Non-negative integer
  market_index: number;   // Positive number
  unemployment_rate: number;  // 0-1 range
  gdp_growth: number;     // Decimal (e.g., 0.03 for 3%)
}
```

### ForecastResult
```typescript
{
  date: string;           // Forecast date
  forecast: number;       // Predicted value
  lower_bound?: number;   // Lower confidence bound
  upper_bound?: number;   // Upper confidence bound
}
```

### ScenarioAdjustments
```typescript
{
  unemployment_rate_delta?: number;  // -0.05 to 0.05
  gdp_growth_delta?: number;         // -0.05 to 0.05
  market_index_multiplier?: number;  // 0.5 to 1.5
  new_customers_delta?: number;      // -500 to 500
}
```

---

## Rate Limiting

Currently, no rate limiting is implemented. For production use, consider implementing rate limiting based on:
- IP address
- API key
- User account

Recommended limits:
- 100 requests per minute per IP
- 1000 requests per hour per API key

---

## OpenAPI Documentation

Interactive API documentation is available at:
- **Swagger UI:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

---

## Python Client Example

```python
import requests
from typing import List, Dict, Optional

class LSTMForecastingClient:
    """Python client for LSTM Forecasting API"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.forecast_url = f"{base_url}/api/v1/forecast"
        self.scenario_url = f"{base_url}/api/v1/scenario"
    
    def forecast(
        self,
        historical_data: List[Dict],
        return_confidence_intervals: bool = True
    ) -> Dict:
        """Generate a forecast"""
        payload = {
            "historical_data": historical_data,
            "return_confidence_intervals": return_confidence_intervals
        }
        response = requests.post(self.forecast_url, json=payload)
        response.raise_for_status()
        return response.json()
    
    def scenario(
        self,
        historical_data: List[Dict],
        adjustments: Dict,
        scenario_name: Optional[str] = None,
        return_confidence_intervals: bool = True
    ) -> Dict:
        """Generate a scenario forecast"""
        payload = {
            "historical_data": historical_data,
            "adjustments": adjustments,
            "scenario_name": scenario_name,
            "return_confidence_intervals": return_confidence_intervals
        }
        response = requests.post(self.scenario_url, json=payload)
        response.raise_for_status()
        return response.json()
    
    def health(self) -> Dict:
        """Check API health"""
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()

# Usage
client = LSTMForecastingClient()

# Generate forecast
forecast = client.forecast(historical_data=my_data)

# Generate scenario
scenario = client.scenario(
    historical_data=my_data,
    adjustments={"unemployment_rate_delta": 0.01},
    scenario_name="High Unemployment"
)
```

---

## cURL Examples

### Forecast
```bash
curl -X POST "http://localhost:8000/api/v1/forecast" \
  -H "Content-Type: application/json" \
  -d '{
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
    "return_confidence_intervals": true
  }'
```

### Scenario
```bash
curl -X POST "http://localhost:8000/api/v1/scenario" \
  -H "Content-Type: application/json" \
  -d '{
    "historical_data": [...],
    "adjustments": {
      "unemployment_rate_delta": 0.01,
      "gdp_growth_delta": -0.01,
      "market_index_multiplier": 0.9
    },
    "scenario_name": "Pessimistic"
  }'
```

---

## Best Practices

1. **Data Preparation**
   - Ensure at least 12 months of historical data
   - Include all required fields
   - Use consistent date formats
   - Handle missing values appropriately

2. **Error Handling**
   - Always check response status codes
   - Implement retry logic for transient failures
   - Log errors for debugging

3. **Performance**
   - Batch multiple forecasts when possible
   - Cache results for repeated requests
   - Use compression for large payloads

4. **Security**
   - Validate all input data
   - Implement rate limiting
   - Use HTTPS in production
   - Add authentication/authorization