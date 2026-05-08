"""
Synthetic Time Series Data Generator
Generates realistic monthly contribution data with trend, seasonality, and economic correlations.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import yaml


def load_config():
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def generate_time_series_with_trend_seasonality(n_months, seed=42):
    """
    Generate monthly contributions with:
    - Upward trend (exponential growth)
    - Yearly seasonality (summer dips, year-end spikes)
    - Random noise
    - Realistic Chilean pension contribution patterns
    
    Args:
        n_months: Number of months to generate
        seed: Random seed for reproducibility
    
    Returns:
        np.array: Monthly contribution amounts in CLP
    """
    np.random.seed(seed)
    
    # Time index
    t = np.arange(n_months)
    
    # 1. Trend component (exponential growth with saturation)
    # Starting at 100M CLP, growing to ~200M CLP over 5 years
    base_value = 100_000_000  # 100 million CLP
    trend = base_value * (1 + 0.005) ** t  # 0.5% monthly growth
    
    # Add saturation effect (growth slows over time)
    saturation = 1 - np.exp(-t / 60)  # Approaches 1 asymptotically
    trend = base_value + 100_000_000 * saturation
    
    # 2. Seasonality component (yearly patterns)
    # Chilean pension patterns: summer (Jan-Feb) dips, year-end (Dec) spikes
    seasonality = np.zeros(n_months)
    
    for i in range(n_months):
        month = i % 12
        
        # Summer dip (January, February)
        if month in [0, 1]:  # Jan, Feb
            seasonality[i] = -0.08  # -8%
        # March recovery
        elif month == 2:
            seasonality[i] = -0.02
        # Winter (June-August) - slight decline
        elif month in [5, 6, 7]:
            seasonality[i] = -0.03
        # Spring recovery (September, October)
        elif month in [8, 9]:
            seasonality[i] = 0.01
        # Year-end spike (November, December)
        elif month in [10, 11]:
            seasonality[i] = 0.12  # +12%
        else:
            seasonality[i] = 0.0
    
    seasonality = seasonality * trend  # Scale by trend
    
    # 3. Cyclical component (multi-year business cycle)
    cycle = 10_000_000 * np.sin(2 * np.pi * t / 36)  # 3-year cycle
    
    # 4. Random noise (increasing over time - more volatility as company grows)
    noise_level = 0.03  # 3% base noise
    noise = np.random.normal(0, noise_level * trend, n_months)
    
    # Combine all components
    contributions = trend + seasonality + cycle + noise
    
    # Ensure positive values (no negative contributions)
    contributions = np.maximum(contributions, 50_000_000)
    
    return contributions.astype(np.int64)


def generate_economic_indicators(n_months, seed=42):
    """
    Generate correlated economic indicators:
    - new_customers: Poisson with seasonality
    - market_index: Random walk with mean-reversion
    - unemployment_rate: Mean-reverting around 7%
    - gdp_growth: Gaussian around 3%
    
    Args:
        n_months: Number of months
        seed: Random seed
    
    Returns:
        dict: Dictionary with 4 economic indicators
    """
    np.random.seed(seed + 1)
    
    # 1. New Customers (Poisson with seasonality)
    base_customers = 500
    customer_seasonality = np.zeros(n_months)
    
    for i in range(n_months):
        month = i % 12
        # Higher in March (year-start planning) and December (bonuses)
        if month in [2, 11]:
            customer_seasonality[i] = 0.2  # +20%
        # Lower in summer
        elif month in [0, 1]:
            customer_seasonality[i] = -0.15
    
    new_customers = np.random.poisson(
        base_customers * (1 + customer_seasonality),
        n_months
    )
    
    # 2. Market Index (random walk with drift and mean-reversion)
    market_index = np.zeros(n_months)
    market_index[0] = 1000  # Starting value
    
    for i in range(1, n_months):
        drift = 0.005  # 0.5% monthly drift
        noise = np.random.normal(0, 0.02)  # 2% volatility
        mean_reversion = (1000 - market_index[i-1]) * 0.05  # Revert to 1000
        
        market_index[i] = market_index[i-1] * (1 + drift + noise) + mean_reversion
    
    # Ensure positive values
    market_index = np.maximum(market_index, 500)
    
    # 3. Unemployment Rate (mean-reverting around 7%)
    unemployment_rate = np.zeros(n_months)
    unemployment_rate[0] = 0.07  # Starting at 7%
    
    for i in range(1, n_months):
        # Mean-reversion to 7%
        mean_reversion = (0.07 - unemployment_rate[i-1]) * 0.1
        noise = np.random.normal(0, 0.005)  # Small random fluctuations
        
        unemployment_rate[i] = unemployment_rate[i-1] + mean_reversion + noise
    
    # Add seasonality (higher unemployment in winter)
    for i in range(n_months):
        month = i % 12
        if month in [5, 6, 7]:  # Winter months
            unemployment_rate[i] += 0.005  # +0.5%
    
    # Clip to realistic range (5% to 10%)
    unemployment_rate = np.clip(unemployment_rate, 0.05, 0.10)
    
    # 4. GDP Growth (Gaussian with yearly patterns)
    base_gdp_growth = 0.03  # 3% average
    gdp_growth = np.random.normal(base_gdp_growth, 0.005, n_months)
    
    # Add seasonality (lower growth in summer)
    for i in range(n_months):
        month = i % 12
        if month in [0, 1]:  # Summer
            gdp_growth[i] -= 0.002
        elif month in [10, 11]:  # Year-end
            gdp_growth[i] += 0.003
    
    # Clip to realistic range (-1% to 6%)
    gdp_growth = np.clip(gdp_growth, -0.01, 0.06)
    
    return {
        'new_customers': new_customers,
        'market_index': market_index,
        'unemployment_rate': unemployment_rate,
        'gdp_growth': gdp_growth
    }


def add_business_correlations(contributions, economic_indicators, seed=42):
    """
    Add realistic business correlations:
    - Contributions correlate positively with new_customers and market_index
    - Contributions correlate negatively with unemployment_rate
    - Contributions correlate positively with gdp_growth
    
    Args:
        contributions: Base contribution time series
        economic_indicators: Dictionary of economic indicators
    
    Returns:
        np.array: Adjusted contributions with correlations
    """
    np.random.seed(seed + 2)
    
    contributions_adj = contributions.copy()
    n_months = len(contributions)
    
    # Normalize indicators to similar scale
    new_customers_norm = (economic_indicators['new_customers'] - 500) / 100  # ~N(0,1)
    market_index_norm = (economic_indicators['market_index'] - 1000) / 100
    unemployment_norm = (economic_indicators['unemployment_rate'] - 0.07) / 0.01
    gdp_norm = (economic_indicators['gdp_growth'] - 0.03) / 0.01
    
    # Apply correlations (5-10% adjustments based on indicators)
    for i in range(n_months):
        # Positive correlation with new customers (+5%)
        customer_effect = contributions[i] * 0.05 * new_customers_norm[i]
        
        # Positive correlation with market index (+8%)
        market_effect = contributions[i] * 0.08 * market_index_norm[i]
        
        # Negative correlation with unemployment (-10%)
        unemployment_effect = -contributions[i] * 0.10 * unemployment_norm[i]
        
        # Positive correlation with GDP growth (+6%)
        gdp_effect = contributions[i] * 0.06 * gdp_norm[i]
        
        # Combine effects with some noise
        total_effect = customer_effect + market_effect + unemployment_effect + gdp_effect
        total_effect *= np.random.uniform(0.8, 1.2)  # Add some randomness
        
        contributions_adj[i] += total_effect
    
    # Ensure positive values
    contributions_adj = np.maximum(contributions_adj, 50_000_000)
    
    return contributions_adj.astype(np.int64)


def generate_dataset(config):
    """
    Generate complete synthetic time series dataset
    
    Args:
        config: Configuration dictionary
    
    Returns:
        pd.DataFrame: Complete dataset with all features
    """
    print("Generating synthetic time series data...")
    
    # Generate date range
    dates = pd.date_range('2018-01-01', '2022-12-31', freq='M')
    n_months = len(dates)
    
    print(f"  - Generating {n_months} months of data (2018-01 to 2022-12)")
    
    # Generate base contributions
    contributions = generate_time_series_with_trend_seasonality(
        n_months,
        seed=config['seed']
    )
    
    # Generate economic indicators
    print("  - Generating economic indicators...")
    economic_indicators = generate_economic_indicators(
        n_months,
        seed=config['seed']
    )
    
    # Add business correlations
    print("  - Adding business correlations...")
    contributions = add_business_correlations(
        contributions,
        economic_indicators,
        seed=config['seed']
    )
    
    # Create DataFrame
    df = pd.DataFrame({
        'date': dates,
        'monthly_contributions_clp': contributions,
        'new_customers': economic_indicators['new_customers'],
        'market_index': economic_indicators['market_index'].astype(np.int64),
        'unemployment_rate': economic_indicators['unemployment_rate'].round(4),
        'gdp_growth': economic_indicators['gdp_growth'].round(4)
    })
    
    print(f"  ✓ Generated {len(df)} months of data")
    print(f"  - Contribution range: {df['monthly_contributions_clp'].min():,.0f} to {df['monthly_contributions_clp'].max():,.0f} CLP")
    print(f"  - Average monthly: {df['monthly_contributions_clp'].mean():,.0f} CLP")
    
    return df


def split_data(df, config):
    """
    Split data into train, test, and validation sets (time-based)
    
    Args:
        df: Complete dataset
        config: Configuration dictionary
    
    Returns:
        tuple: (train_df, test_df, val_df)
    """
    train_months = config['data']['train_months']
    test_months = config['data']['test_months']
    val_months = config['data']['val_months']
    
    print("\nSplitting data into train/test/validation sets...")
    
    # Time-based split
    train_df = df.iloc[:train_months].copy()
    test_df = df.iloc[train_months:train_months + test_months].copy()
    val_df = df.iloc[train_months + test_months:].copy()
    
    print(f"  - Train: {len(train_df)} months ({train_df['date'].min().strftime('%Y-%m')} to {train_df['date'].max().strftime('%Y-%m')})")
    print(f"  - Test: {len(test_df)} months ({test_df['date'].min().strftime('%Y-%m')} to {test_df['date'].max().strftime('%Y-%m')})")
    print(f"  - Validation: {len(val_df)} months ({val_df['date'].min().strftime('%Y-%m')} to {val_df['date'].max().strftime('%Y-%m')})")
    
    return train_df, test_df, val_df


def save_data(df, train_df, test_df, val_df, config):
    """
    Save all datasets to CSV files
    
    Args:
        df: Complete dataset
        train_df: Training set
        test_df: Test set
        val_df: Validation set
        config: Configuration dictionary
    """
    print("\nSaving data to CSV files...")
    
    # Create directories
    raw_dir = Path(config['data']['raw_file']).parent
    processed_dir = Path(config['data']['train_file']).parent
    
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # Save raw data
    raw_path = Path(config['data']['raw_file'])
    df.to_csv(raw_path, index=False)
    print(f"  ✓ Saved raw data: {raw_path}")
    
    # Save processed splits
    train_df.to_csv(config['data']['train_file'], index=False)
    print(f"  ✓ Saved train data: {config['data']['train_file']}")
    
    test_df.to_csv(config['data']['test_file'], index=False)
    print(f"  ✓ Saved test data: {config['data']['test_file']}")
    
    val_df.to_csv(config['data']['val_file'], index=False)
    print(f"  ✓ Saved validation data: {config['data']['val_file']}")
    
    # Save .gitkeep in raw directory
    (raw_dir / '.gitkeep').touch()


def main():
    """Main execution function"""
    # Load configuration
    config = load_config()
    
    # Generate dataset
    df = generate_dataset(config)
    
    # Split data
    train_df, test_df, val_df = split_data(df, config)
    
    # Save data
    save_data(df, train_df, test_df, val_df, config)
    
    print("\n" + "="*60)
    print("✓ Synthetic data generation complete!")
    print("="*60)
    print("\nNext steps:")
    print("  1. Review the generated data:")
    print(f"     - Raw: {config['data']['raw_file']}")
    print(f"     - Train: {config['data']['train_file']}")
    print(f"     - Test: {config['data']['test_file']}")
    print(f"     - Validation: {config['data']['val_file']}")
    print("  2. Run feature engineering:")
    print("     python -m src.features.build_features")
    print("  3. Train the model:")
    print("     python scripts/train.py")


if __name__ == "__main__":
    main()