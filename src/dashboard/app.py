"""
Streamlit Dashboard for LSTM Time Series Forecasting
Interactive dashboard for exploring forecasts, scenarios, and model performance.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.predict import LSTMPredictor
from features import FeatureBuilder

# Page configuration
st.set_page_config(
    page_title="LSTM Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Session state initialization
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
    st.session_state.predictor = None


@st.cache_resource
def load_model():
    """Load the LSTM model (cached)"""
    try:
        model_dir = Path(__file__).parent.parent.parent / "models"
        model_path = model_dir / "best_lstm_model.pt"
        scaler_path = model_dir / "scaler.pkl"
        
        if not model_path.exists():
            return None, "Model not found. Please train the model first."
        if not scaler_path.exists():
            return None, "Scaler not found. Please train the model first."
        
        predictor = LSTMPredictor(str(model_path), str(scaler_path))
        return predictor, None
    except Exception as e:
        return None, str(e)


def load_sample_data():
    """Load sample historical data"""
    data_dir = Path(__file__).parent.parent.parent / "data" / "processed"
    
    # Try to load generated data
    try:
        train_df = pd.read_csv(data_dir / "train.csv")
        return train_df
    except:
        # Generate sample data if not available
        dates = pd.date_range(start="2022-01-01", periods=60, freq="M")
        np.random.seed(42)
        
        contributions = 150000000 + np.cumsum(np.random.randn(60) * 5000000) + np.arange(60) * 2000000
        contributions += 10000000 * np.sin(np.arange(60) * 2 * np.pi / 12)
        
        data = pd.DataFrame({
            'date': dates,
            'monthly_contributions_clp': contributions,
            'new_customers': 500 + np.random.randn(60) * 50,
            'market_index': 1000 + np.cumsum(np.random.randn(60) * 10),
            'unemployment_rate': 0.07 + np.random.randn(60) * 0.005,
            'gdp_growth': 0.03 + np.random.randn(60) * 0.002
        })
        
        return data


def plot_forecast(historical_data, forecast_result, title="Contribution Forecast"):
    """Create interactive forecast plot"""
    fig = go.Figure()
    
    # Historical data
    fig.add_trace(go.Scatter(
        x=historical_data['date'],
        y=historical_data['monthly_contributions_clp'],
        mode='lines',
        name='Historical',
        line=dict(color='#1f77b4', width=2)
    ))
    
    # Forecast
    forecast_dates = forecast_result['forecast_dates']
    forecast_values = forecast_result['forecast']
    
    fig.add_trace(go.Scatter(
        x=forecast_dates,
        y=forecast_values,
        mode='lines+markers',
        name='Forecast',
        line=dict(color='#ff7f0e', width=2, dash='dash')
    ))
    
    # Confidence intervals
    if 'confidence_intervals' in forecast_result:
        upper_bound = forecast_result['confidence_intervals']['upper']
        lower_bound = forecast_result['confidence_intervals']['lower']
        
        fig.add_trace(go.Scatter(
            x=forecast_dates + forecast_dates[::-1],
            y=upper_bound + lower_bound[::-1],
            fill='toself',
            fillcolor='rgba(255, 127, 14, 0.2)',
            line=dict(color='rgba(255, 255, 255, 0)'),
            name='95% Confidence Interval',
            showlegend=True
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Date',
        yaxis_title='Monthly Contributions (CLP)',
        hovermode='x unified',
        template='plotly_white',
        height=500
    )
    
    return fig


def plot_scenario_comparison(baseline_result, scenario_results):
    """Plot scenario comparison"""
    fig = go.Figure()
    
    # Baseline
    fig.add_trace(go.Scatter(
        x=baseline_result['forecast_dates'],
        y=baseline_result['forecast'],
        mode='lines+markers',
        name='Baseline',
        line=dict(color='#1f77b4', width=3)
    ))
    
    # Scenarios
    colors = ['#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    for i, (scenario_name, result) in enumerate(scenario_results.items()):
        fig.add_trace(go.Scatter(
            x=result['forecast_dates'],
            y=result['forecast'],
            mode='lines+markers',
            name=scenario_name,
            line=dict(color=colors[i % len(colors)], width=2, dash='dash')
        ))
    
    fig.update_layout(
        title="Scenario Comparison",
        xaxis_title='Date',
        yaxis_title='Monthly Contributions (CLP)',
        hovermode='x unified',
        template='plotly_white',
        height=500
    )
    
    return fig


def plot_training_history():
    """Plot training history if available"""
    history_path = Path(__file__).parent.parent.parent / "models" / "training_history.csv"
    
    if not history_path.exists():
        return None
    
    history_df = pd.read_csv(history_path)
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Training & Validation Loss', 'Learning Rate'),
        vertical_spacing=0.15
    )
    
    # Loss plot
    fig.add_trace(
        go.Scatter(y=history_df['train_loss'], name='Train Loss', line=dict(color='#1f77b4')),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(y=history_df['val_loss'], name='Val Loss', line=dict(color='#ff7f0e')),
        row=1, col=1
    )
    
    # Learning rate plot
    fig.add_trace(
        go.Scatter(y=history_df['learning_rate'], name='Learning Rate', line=dict(color='#2ca02c')),
        row=2, col=1
    )
    
    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=2, col=1)
    fig.update_yaxes(title_text="Loss", row=1, col=1)
    fig.update_yaxes(title_text="Learning Rate", row=2, col=1)
    fig.update_layout(template='plotly_white', height=700)
    
    return fig


# Main app
def main():
    # Header
    st.markdown('<h1 class="main-header">📈 LSTM Time Series Forecasting</h1>', unsafe_allow_html=True)
    st.markdown("### Pension Fund Contribution Forecasts with Confidence Intervals")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Select Page", ["Forecast Explorer", "Scenario Analysis", "Model Performance"])
    
    # Load model
    if not st.session_state.model_loaded:
        with st.spinner("Loading model..."):
            predictor, error = load_model()
            if error:
                st.error(f"Error loading model: {error}")
                st.info("Please train the model first using: `python -m src.models.train`")
                return
            st.session_state.predictor = predictor
            st.session_state.model_loaded = True
    
    predictor = st.session_state.predictor
    
    # Page: Forecast Explorer
    if page == "Forecast Explorer":
        st.header("🔍 Forecast Explorer")
        st.write("Upload historical data or use sample data to generate forecasts.")
        
        # Data input
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Input Data")
            use_sample = st.checkbox("Use sample data", value=True)
        
        with col2:
            if use_sample:
                historical_data = load_sample_data()
                st.success(f"Loaded {len(historical_data)} months of sample data")
            else:
                uploaded_file = st.file_uploader("Upload CSV", type=['csv'])
                if uploaded_file:
                    historical_data = pd.read_csv(uploaded_file)
                    st.success(f"Loaded {len(historical_data)} months of data")
                else:
                    st.warning("Please upload a file or use sample data")
                    return
        
        # Data preview
        with st.expander("View Historical Data"):
            st.dataframe(historical_data.tail(12), use_container_width=True)
        
        # Generate forecast button
        if st.button("🚀 Generate Forecast", type="primary", use_container_width=True):
            with st.spinner("Generating forecast..."):
                try:
                    # Use last 12+ months for prediction
                    result = predictor.predict(historical_data, return_confidence_intervals=True)
                    
                    # Display metrics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    forecast_array = np.array(result['forecast'])
                    total = forecast_array.sum()
                    avg = forecast_array.mean()
                    growth = (forecast_array[-1] - forecast_array[0]) / forecast_array[0] * 100
                    
                    col1.metric("Total Forecast (6 months)", f"${total/1e9:.2f}B")
                    col2.metric("Average Monthly", f"${avg/1e6:.1f}M")
                    col3.metric("Growth Rate", f"{growth:+.1f}%")
                    col4.metric("Forecast Horizon", f"{len(result['forecast'])} months")
                    
                    # Plot
                    fig = plot_forecast(historical_data, result)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Detailed table
                    st.subheader("Forecast Details")
                    forecast_df = pd.DataFrame({
                        'Date': result['forecast_dates'],
                        'Forecast (CLP)': result['forecast'],
                        'Lower Bound (CLP)': result.get('confidence_intervals', {}).get('lower', [None]*len(result['forecast'])),
                        'Upper Bound (CLP)': result.get('confidence_intervals', {}).get('upper', [None]*len(result['forecast']))
                    })
                    
                    if 'confidence_intervals' in result:
                        forecast_df['Range Width'] = forecast_df['Upper Bound (CLP)'] - forecast_df['Lower Bound (CLP)']
                        forecast_df['Uncertainty %'] = (forecast_df['Range Width'] / forecast_df['Forecast (CLP)'] * 100).round(1)
                    
                    st.dataframe(forecast_df, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error generating forecast: {str(e)}")
    
    # Page: Scenario Analysis
    elif page == "Scenario Analysis":
        st.header("🎯 Scenario Analysis")
        st.write("Explore how different economic scenarios affect contribution forecasts.")
        
        # Load historical data
        historical_data = load_sample_data()
        
        # Scenario parameters
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Economic Adjustments")
            unemployment_delta = st.slider(
                "Unemployment Rate Change",
                min_value=-0.02, max_value=0.02, value=0.0, step=0.001,
                format="%.3f"
            )
            gdp_delta = st.slider(
                "GDP Growth Change",
                min_value=-0.02, max_value=0.02, value=0.0, step=0.001,
                format="%.3f"
            )
        
        with col2:
            st.subheader("Market Adjustments")
            market_multiplier = st.slider(
                "Market Index Multiplier",
                min_value=0.8, max_value=1.2, value=1.0, step=0.05
            )
            customers_delta = st.slider(
                "New Customers Change",
                min_value=-200, max_value=200, value=0, step=10
            )
        
        # Predefined scenarios
        st.subheader("Predefined Scenarios")
        scenario_cols = st.columns(4)
        
        scenarios = {
            "Optimistic": {
                'unemployment_rate_delta': -0.01,
                'gdp_growth_delta': 0.01,
                'market_index_multiplier': 1.1,
                'new_customers_delta': 100
            },
            "Baseline": {
                'unemployment_rate_delta': 0.0,
                'gdp_growth_delta': 0.0,
                'market_index_multiplier': 1.0,
                'new_customers_delta': 0
            },
            "Pessimistic": {
                'unemployment_rate_delta': 0.01,
                'gdp_growth_delta': -0.01,
                'market_index_multiplier': 0.9,
                'new_customers_delta': -100
            },
            "Recession": {
                'unemployment_rate_delta': 0.02,
                'gdp_growth_delta': -0.02,
                'market_index_multiplier': 0.8,
                'new_customers_delta': -200
            }
        }
        
        selected_scenarios = []
        for i, (name, params) in enumerate(scenarios.items()):
            if scenario_cols[i % 4].button(name, key=f"scenario_{name}"):
                selected_scenarios.append((name, params))
        
        # Custom scenario
        if st.button("Apply Custom Scenario", use_container_width=True):
            custom_params = {
                'unemployment_rate_delta': unemployment_delta,
                'gdp_growth_delta': gdp_delta,
                'market_index_multiplier': market_multiplier,
                'new_customers_delta': customers_delta
            }
            selected_scenarios.append(("Custom", custom_params))
        
        # Generate scenario forecasts
        if selected_scenarios:
            with st.spinner("Generating scenario forecasts..."):
                try:
                    # Get baseline
                    baseline_result = predictor.predict(historical_data)
                    
                    scenario_results = {}
                    for name, params in selected_scenarios:
                        result = predictor.predict_scenario(historical_data, params)
                        scenario_results[name] = result
                    
                    # Plot comparison
                    fig = plot_scenario_comparison(baseline_result, scenario_results)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Comparison table
                    st.subheader("Scenario Comparison")
                    comparison_data = []
                    
                    baseline_total = np.array(baseline_result['forecast']).sum()
                    
                    for name, result in scenario_results.items():
                        total = np.array(result['forecast']).sum()
                        diff = total - baseline_total
                        pct_change = (diff / baseline_total) * 100
                        
                        comparison_data.append({
                            'Scenario': name,
                            'Total 6-Month Forecast': f"${total/1e9:.2f}B",
                            'Difference from Baseline': f"${diff/1e6:+.1f}M",
                            'Percent Change': f"{pct_change:+.1f}%"
                        })
                    
                    st.dataframe(pd.DataFrame(comparison_data), use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error generating scenarios: {str(e)}")
    
    # Page: Model Performance
    elif page == "Model Performance":
        st.header("📊 Model Performance")
        st.write("Training history and model evaluation metrics.")
        
        # Training history plot
        st.subheader("Training History")
        fig = plot_training_history()
        
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No training history found. Train the model first.")
        
        # Model information
        st.subheader("Model Architecture")
        col1, col2, col3 = st.columns(3)
        
        model_info = {
            "Model Type": "LSTM",
            "Sequence Length": predictor.sequence_length,
            "Forecast Horizon": predictor.forecast_horizon,
            "Hidden Size": predictor.model.hidden_size,
            "Num Layers": predictor.model.num_layers,
            "Attention Enabled": predictor.model.attention,
            "Bidirectional": predictor.model.bidirectional,
            "Device": str(predictor.device)
        }
        
        for (key, value), col in zip(model_info.items(), [col1, col2, col3] * ((len(model_info) + 2) // 3)):
            col.metric(key, str(value))
        
        # Parameter count
        n_params = sum(p.numel() for p in predictor.model.parameters())
        st.metric("Total Parameters", f"{n_params:,}")


if __name__ == "__main__":
    main()