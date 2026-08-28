"""
Profit Attribution Demo
Demonstrates how to use the new profit attribution functions in the alpha-system
"""
import pandas as pd
import numpy as np
from alpha.validation.metrics import *

def generate_sample_data(n_periods=252):  # 1 year of daily data
    """Generate sample factor returns, regimes, and model predictions"""
    np.random.seed(42)
    
    # Create date index
    dates = pd.date_range('2023-01-01', periods=n_periods, freq='D')
    
    # Generate factor returns (3 factors with different characteristics)
    factor_returns = pd.DataFrame({
        'momentum': np.random.normal(0.0005, 0.015, n_periods),  # Low drift, med vol
        'value': np.random.normal(0.0003, 0.012, n_periods),    # Low drift, low vol  
        'quality': np.random.normal(0.0004, 0.010, n_periods)   # Low drift, lowest vol
    }, index=dates)
    
    # Add some correlation between factors
    factor_returns['value'] += 0.3 * factor_returns['momentum']
    factor_returns['quality'] += 0.2 * factor_returns['momentum'] + 0.2 * factor_returns['value']
    
    # Generate factor weights (simplified - equal weight for demo)
    factor_weights = pd.DataFrame({
        'momentum': 0.33,
        'value': 0.33,
        'quality': 0.34
    }, index=dates)
    
    # Generate regimes (simplified regime detection)
    # Calculate a simple trend signal
    trend_signal = factor_returns['momentum'].rolling(20).mean().fillna(0)
    regimes = pd.Series(
        np.where(trend_signal > 0.001, 'trend_up',
                np.where(trend_signal < -0.001, 'trend_down', 'chop')),
        index=dates
    )
    
    # Generate actual returns (portfolio returns)
    actual_returns = (factor_returns * factor_weights).sum(axis=1)
    
    # Generate model predictions (2 models with different skills)
    model_predictions = {
        'ml_model': pd.Series(
            actual_returns.shift(1).fillna(0) + np.random.normal(0, 0.005, n_periods),
            index=dates
        ),
        'factor_model': pd.Series(
            (factor_returns * pd.Series([0.4, 0.3, 0.3], index=factor_returns.columns)).sum(axis=1).shift(1).fillna(0),
            index=dates
        )
    }
    
    # Model weights (could be optimized)
    model_weights = {
        'ml_model': 0.6,
        'factor_model': 0.4
    }
    
    return {
        'dates': dates,
        'factor_returns': factor_returns,
        'factor_weights': factor_weights,
        'regimes': regimes,
        'actual_returns': actual_returns,
        'model_predictions': model_predictions,
        'model_weights': model_weights
    }

def main():
    print("🔍 Profit Attribution Demo")
    print("=" * 50)
    
    # Generate sample data
    data = generate_sample_data()
    
    print(f"📊 Generated {len(data['dates'])} periods of sample data")
    print(f"📅 Date range: {data['dates'][0].date()} to {data['dates'][-1].date()}")
    print()
    
    # 1. Profit Attribution by Factor
    print("1️⃣  Profit Attribution by Factor")
    print("-" * 40)
    factor_attribution = calculate_profit_attribution_by_factor(
        data['factor_returns'], 
        data['factor_weights']
    )
    print(factor_attribution.to_string(index=False))
    print()
    
    # 2. Profit Attribution by Regime
    print("2️⃣  Profit Attribution by Regime")
    print("-" * 40)
    regime_attribution = calculate_profit_attribution_by_regime(
        data['actual_returns'], 
        data['regimes']
    )
    print(regime_attribution.to_string(index=False))
    print()
    
    # 3. Profit Attribution by Model
    print("3️⃣  Profit Attribution by Model")
    print("-" * 40)
    model_attribution = calculate_profit_attribution_by_model(
        data['model_predictions'],
        data['actual_returns'],
        data['model_weights']
    )
    print(model_attribution.to_string(index=False))
    print()
    
    # 4. Factor Half-Life Analysis
    print("4️⃣  Factor Half-Life Analysis")
    print("-" * 40)
    for factor in data['factor_returns'].columns:
        half_life = calculate_factor_half_life(data['factor_returns'][factor])
        print(f"{factor:10s}: {half_life:3.0f} days")
    print()
    
    # 5. Regime Transition Probabilities
    print("5️⃣  Regime Transition Probability Matrix")
    print("-" * 40)
    transition_prob = calculate_regime_transition_probability(data['regimes'])
    print(transition_prob.to_string())
    print()
    
    # 6. Portfolio Performance Summary
    print("6️⃣  Portfolio Performance Summary")
    print("-" * 40)
    total_return = (1 + data['actual_returns']).prod() - 1
    annual_return = (1 + total_return) ** (252 / len(data['actual_returns'])) - 1
    vol = data['actual_returns'].std() * np.sqrt(252)
    sharpe = annual_return / vol if vol > 0 else 0
    
    print(f"Total Return:     {total_return:>8.2%}")
    print(f"Annual Return:    {annual_return:>8.2%}")
    print(f"Annual Volatility:{vol:>8.2%}")
    print(f"Sharpe Ratio:     {sharpe:>8.2f}")
    print()
    
    print("✅ Profit Attribution Demo Complete!")
    print("💡 These attribution analyses help identify what's driving performance")
    print("   and where to allocate capital for optimal risk-adjusted returns.")

if __name__ == "__main__":
    main()
