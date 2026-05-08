"""
API Tests
Unit tests for FastAPI endpoints.
"""

import pytest
from fastapi.testclient import TestClient
import json


class TestHealthEndpoint:
    """Test health check endpoint"""
    
    def test_health_check(self, test_client):
        """Test health check returns correct status"""
        response = test_client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        
        assert 'status' in data
        assert 'model_loaded' in data
        assert 'device' in data
        assert 'version' in data
    
    def test_root_endpoint(self, test_client):
        """Test root endpoint returns API information"""
        response = test_client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        
        assert 'message' in data
        assert 'version' in data
        assert 'endpoints' in data


class TestForecastEndpoint:
    """Test forecast endpoint"""
    
    def test_forecast_with_valid_data(self, test_client, sample_historical_data):
        """Test forecast with valid historical data"""
        request_data = {
            'historical_data': sample_historical_data,
            'return_confidence_intervals': True
        }
        
        response = test_client.post("/api/v1/forecast", json=request_data)
        
        assert response.status_code == 200
        data = response.json()
        
        assert data['success'] is True
        assert 'forecast' in data
        assert 'model_info' in data
        assert 'summary' in data
        assert len(data['forecast']) == 6
    
    def test_forecast_without_confidence_intervals(self, test_client, sample_historical_data):
        """Test forecast without confidence intervals"""
        request_data = {
            'historical_data': sample_historical_data,
            'return_confidence_intervals': False
        }
        
        response = test_client.post("/api/v1/forecast", json=request_data)
        
        assert response.status_code == 200
        data = response.json()
        
        assert data['success'] is True
        assert 'forecast' in data
        # Check that confidence intervals are not included
        for forecast in data['forecast']:
            assert 'lower_bound' not in forecast or forecast['lower_bound'] is None
            assert 'upper_bound' not in forecast or forecast['upper_bound'] is None
    
    def test_forecast_insufficient_data(self, test_client):
        """Test forecast with insufficient historical data"""
        # Create data with only 5 months (less than required 12)
        insufficient_data = [
            {
                'date': '2022-01-01',
                'monthly_contributions_clp': 150000000,
                'new_customers': 500,
                'market_index': 1000,
                'unemployment_rate': 0.07,
                'gdp_growth': 0.03
            }
        ] * 5
        
        request_data = {
            'historical_data': insufficient_data,
            'return_confidence_intervals': True
        }
        
        response = test_client.post("/api/v1/forecast", json=request_data)
        
        assert response.status_code == 400
        data = response.json()
        assert 'detail' in data
    
    def test_forecast_missing_columns(self, test_client, sample_historical_data):
        """Test forecast with missing required columns"""
        # Remove required columns
        incomplete_data = [
            {
                'date': item['date'],
                'monthly_contributions_clp': item['monthly_contributions_clp']
            }
            for item in sample_historical_data
        ]
        
        request_data = {
            'historical_data': incomplete_data,
            'return_confidence_intervals': True
        }
        
        response = test_client.post("/api/v1/forecast", json=request_data)
        
        assert response.status_code == 400
        data = response.json()
        assert 'detail' in data
    
    def test_forecast_summary_statistics(self, test_client, sample_historical_data):
        """Test that forecast summary statistics are correct"""
        request_data = {
            'historical_data': sample_historical_data,
            'return_confidence_intervals': True
        }
        
        response = test_client.post("/api/v1/forecast", json=request_data)
        
        assert response.status_code == 200
        data = response.json()
        
        summary = data['summary']
        assert 'total_forecast' in summary
        assert 'average_monthly' in summary
        assert 'growth_rate' in summary
        
        # Check that values are reasonable
        assert summary['total_forecast'] > 0
        assert summary['average_monthly'] > 0


class TestScenarioEndpoint:
    """Test scenario-based forecast endpoint"""
    
    def test_scenario_forecast(self, test_client, sample_historical_data):
        """Test scenario-based forecasting"""
        adjustments = {
            'unemployment_rate_delta': 0.01,
            'gdp_growth_delta': -0.01,
            'market_index_multiplier': 0.9,
            'new_customers_delta': -100
        }
        
        request_data = {
            'historical_data': sample_historical_data,
            'adjustments': adjustments,
            'scenario_name': 'Pessimistic Scenario',
            'return_confidence_intervals': True
        }
        
        response = test_client.post("/api/v1/scenario", json=request_data)
        
        assert response.status_code == 200
        data = response.json()
        
        assert data['success'] is True
        assert 'forecast' in data
        assert 'scenario_name' in data
        assert 'scenario_adjustments' in data
        assert 'baseline_comparison' in data
        assert data['scenario_name'] == 'Pessimistic Scenario'
    
    def test_scenario_with_partial_adjustments(self, test_client, sample_historical_data):
        """Test scenario with only some adjustments"""
        adjustments = {
            'unemployment_rate_delta': 0.01,
            'gdp_growth_delta': None,
            'market_index_multiplier': None,
            'new_customers_delta': None
        }
        
        request_data = {
            'historical_data': sample_historical_data,
            'adjustments': adjustments,
            'scenario_name': 'Partial Adjustments'
        }
        
        response = test_client.post("/api/v1/scenario", json=request_data)
        
        assert response.status_code == 200
        data = response.json()
        
        assert data['success'] is True
        assert 'unemployment_rate_delta' in data['scenario_adjustments']
    
    def test_scenario_baseline_comparison(self, test_client, sample_historical_data):
        """Test that scenario includes baseline comparison"""
        adjustments = {
            'unemployment_rate_delta': 0.02,
            'gdp_growth_delta': -0.02,
            'market_index_multiplier': 0.8
        }
        
        request_data = {
            'historical_data': sample_historical_data,
            'adjustments': adjustments,
            'scenario_name': 'Recession Scenario'
        }
        
        response = test_client.post("/api/v1/scenario", json=request_data)
        
        assert response.status_code == 200
        data = response.json()
        
        baseline = data['baseline_comparison']
        assert 'baseline_total' in baseline
        assert 'scenario_difference' in baseline
        assert 'scenario_percent_change' in baseline


class TestSchemaValidation:
    """Test Pydantic schema validation"""
    
    def test_forecast_request_schema(self):
        """Test forecast request schema validation"""
        from src.api.schemas import ForecastRequest
        
        # Valid data
        valid_data = {
            'historical_data': [
                {
                    'date': '2022-01-01',
                    'monthly_contributions_clp': 150000000,
                    'new_customers': 500,
                    'market_index': 1000,
                    'unemployment_rate': 0.07,
                    'gdp_growth': 0.03
                }
            ] * 12,
            'return_confidence_intervals': True
        }
        
        request = ForecastRequest(**valid_data)
        assert request.return_confidence_intervals is True
    
    def test_scenario_request_schema(self):
        """Test scenario request schema validation"""
        from src.api.schemas import ScenarioRequest, ScenarioAdjustment
        
        # Valid data
        adjustments = ScenarioAdjustment(
            unemployment_rate_delta=0.01,
            gdp_growth_delta=-0.01,
            market_index_multiplier=0.9,
            new_customers_delta=-100
        )
        
        valid_data = {
            'historical_data': [
                {
                    'date': '2022-01-01',
                    'monthly_contributions_clp': 150000000,
                    'new_customers': 500,
                    'market_index': 1000,
                    'unemployment_rate': 0.07,
                    'gdp_growth': 0.03
                }
            ] * 12,
            'adjustments': adjustments,
            'scenario_name': 'Test Scenario'
        }
        
        request = ScenarioRequest(**valid_data)
        assert request.scenario_name == 'Test Scenario'
    
    def test_scenario_adjustment_constraints(self):
        """Test scenario adjustment constraints"""
        from src.api.schemas import ScenarioAdjustment
        from pydantic import ValidationError
        
        # Test unemployment rate constraint
        with pytest.raises(ValidationError):
            ScenarioAdjustment(unemployment_rate_delta=0.1)  # Too large
        
        # Test market index multiplier constraint
        with pytest.raises(ValidationError):
            ScenarioAdjustment(market_index_multiplier=2.0)  # Too large


class TestErrorResponse:
    """Test error responses"""
    
    def test_model_not_loaded(self, test_client):
        """Test behavior when model is not loaded"""
        # This test would require mocking the predictor to be None
        # For now, we'll skip it as the test client uses a mock predictor
        pass
    
    def test_invalid_json(self, test_client):
        """Test handling of invalid JSON"""
        response = test_client.post(
            "/api/v1/forecast",
            data="invalid json",
            headers={"Content-Type": "application/json"}
        )
        
        assert response.status_code == 422  # Unprocessable Entity


class TestAPIPerformance:
    """Test API performance characteristics"""
    
    def test_forecast_response_time(self, test_client, sample_historical_data):
        """Test that forecast responds in reasonable time"""
        import time
        
        request_data = {
            'historical_data': sample_historical_data,
            'return_confidence_intervals': True
        }
        
        start_time = time.time()
        response = test_client.post("/api/v1/forecast", json=request_data)
        end_time = time.time()
        
        assert response.status_code == 200
        # Should respond within 5 seconds (generous limit for testing)
        assert (end_time - start_time) < 5.0
    
    def test_concurrent_requests(self, test_client, sample_historical_data):
        """Test handling of concurrent requests"""
        import threading
        import time
        
        results = []
        
        def make_request():
            request_data = {
                'historical_data': sample_historical_data,
                'return_confidence_intervals': True
            }
            response = test_client.post("/api/v1/forecast", json=request_data)
            results.append(response.status_code)
        
        # Create 3 concurrent threads
        threads = [threading.Thread(target=make_request) for _ in range(3)]
        
        for thread in threads:
            thread.start()
        
        for thread in threads:
            thread.join()
        
        # All requests should succeed
        assert all(status == 200 for status in results)