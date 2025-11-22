"""
Tests for drawdown analysis module.
"""

import pytest
import numpy as np
import pandas as pd
from quant_finance.core.drawdown import (
    DrawdownAnalyzer,
    StrategyParams,
    simulate_pnl_path,
    calculate_drawdown_series
)


class TestStrategyParams:
    """Test StrategyParams class."""

    def test_sharpe_ratio(self):
        """Test Sharpe ratio calculation."""
        params = StrategyParams(mu=0.1, sigma=1.0)
        assert pytest.approx(params.sharpe_ratio(), rel=0.01) == 0.1

    def test_vol_scaled(self):
        """Test volatility scaling."""
        params = StrategyParams(mu=0.1, sigma=1.0)
        assert pytest.approx(params.vol_scaled(T=252), rel=0.01) == np.sqrt(252)

    def test_normalize_drawdown(self):
        """Test drawdown normalization."""
        params = StrategyParams(mu=0.1, sigma=2.0)
        assert params.normalize_drawdown(4.0) == 2.0


class TestDrawdownAnalyzer:
    """Test DrawdownAnalyzer class."""

    @pytest.fixture
    def analyzer(self):
        """Create analyzer for testing."""
        params = StrategyParams(mu=0.1, sigma=1.0)
        return DrawdownAnalyzer(params)

    def test_initialization(self):
        """Test analyzer initialization."""
        params = StrategyParams(mu=0.1, sigma=1.0)
        analyzer = DrawdownAnalyzer(params)
        assert analyzer.params.mu == 0.1
        assert analyzer.params.sigma == 1.0

    def test_invalid_params(self):
        """Test that invalid parameters raise errors."""
        with pytest.raises(ValueError):
            params = StrategyParams(mu=-0.1, sigma=1.0)
            DrawdownAnalyzer(params)

        with pytest.raises(ValueError):
            params = StrategyParams(mu=0.1, sigma=-1.0)
            DrawdownAnalyzer(params)

    def test_hitting_probability_infinite(self, analyzer):
        """Test infinite horizon hitting probability."""
        prob = analyzer.hitting_probability_infinite(b=2.0)
        assert 0 <= prob <= 1

        # Higher drawdown should have lower probability
        prob_low = analyzer.hitting_probability_infinite(b=1.0)
        prob_high = analyzer.hitting_probability_infinite(b=3.0)
        assert prob_low > prob_high

    def test_hitting_probability_finite(self, analyzer):
        """Test finite horizon hitting probability."""
        prob = analyzer.hitting_probability_finite(b=2.0, T=252)
        assert 0 <= prob <= 1

        # Probability should increase with time horizon
        prob_short = analyzer.hitting_probability_finite(b=2.0, T=50)
        prob_long = analyzer.hitting_probability_finite(b=2.0, T=252)
        assert prob_short < prob_long

    def test_stationary_drawdown_prob(self, analyzer):
        """Test stationary drawdown probability."""
        prob = analyzer.stationary_drawdown_prob(b=2.0)
        assert 0 <= prob <= 1

        # Should equal infinite hitting probability
        prob_inf = analyzer.hitting_probability_infinite(b=2.0)
        assert pytest.approx(prob, rel=1e-6) == prob_inf

    def test_expected_drawdown(self, analyzer):
        """Test expected drawdown calculation."""
        E_dd = analyzer.expected_drawdown()
        assert E_dd > 0

        # Should be σ²/(2μ)
        expected = analyzer.params.sigma ** 2 / (2 * analyzer.params.mu)
        assert pytest.approx(E_dd, rel=1e-6) == expected

    def test_recovery_time_expected(self, analyzer):
        """Test expected recovery time."""
        tau = analyzer.recovery_time_expected(b=2.0)
        assert tau > 0

        # Should be b/μ
        expected = 2.0 / analyzer.params.mu
        assert pytest.approx(tau, rel=1e-6) == expected

    def test_generate_drawdown_table(self, analyzer):
        """Test drawdown table generation."""
        sharpe_ratios = np.array([0.5, 1.0, 1.5])
        b_over_sigma = np.array([0.5, 1.0, 1.5])

        table = analyzer.generate_drawdown_table(sharpe_ratios, b_over_sigma)

        assert table.shape == (len(b_over_sigma), len(sharpe_ratios))
        assert np.all(table >= 0)
        assert np.all(table <= 1)

        # Higher Sharpe should give lower probabilities
        assert np.all(table[:, 0] >= table[:, -1])

    def test_analyze_strategy(self, analyzer):
        """Test comprehensive strategy analysis."""
        results = analyzer.analyze_strategy(b_threshold=2.0, T_horizon=252)

        assert 'strategy_params' in results
        assert 'drawdown_threshold' in results
        assert 'probabilities' in results
        assert 'timing' in results
        assert 'statistics' in results

        # Check that finite probability is included
        assert 'hitting_finite' in results['probabilities']


class TestSimulationFunctions:
    """Test simulation functions."""

    def test_simulate_pnl_path(self):
        """Test PnL path simulation."""
        params = StrategyParams(mu=0.1, sigma=1.0)
        t, X = simulate_pnl_path(params, n_steps=252, dt=1.0, seed=42)

        assert len(t) == 253  # n_steps + 1 (including t=0)
        assert len(X) == 253
        assert X[0] == 0  # Initial condition

    def test_calculate_drawdown_series(self):
        """Test drawdown series calculation."""
        # Create simple PnL path
        pnl = np.array([0, 1, 2, 1.5, 3, 2.5, 4])

        dd = calculate_drawdown_series(pnl)

        assert len(dd) == len(pnl)
        assert dd[0] == 0  # No drawdown at start
        assert dd[2] == 0  # At peak
        assert dd[3] == 0.5  # After drop from 2 to 1.5
        assert dd[4] == 0  # New peak

    def test_drawdown_always_positive(self):
        """Test that drawdown is always non-negative."""
        params = StrategyParams(mu=0.1, sigma=1.0)
        t, X = simulate_pnl_path(params, n_steps=100, seed=42)

        dd = calculate_drawdown_series(X)

        assert np.all(dd >= 0)


@pytest.mark.parametrize("sharpe,b_sigma,expected_prob", [
    (1.0, 1.0, 0.1353),  # From Table 1 in PDF
    (0.5, 0.5, 0.3679),
])
def test_table_values(sharpe, b_sigma, expected_prob):
    """Test against values from Table 1 in PDF."""
    # Construct params with given Sharpe ratio
    mu = sharpe
    sigma = 1.0
    params = StrategyParams(mu=mu, sigma=sigma)
    analyzer = DrawdownAnalyzer(params)

    b = b_sigma * sigma
    prob = analyzer.stationary_drawdown_prob(b)

    assert pytest.approx(prob, rel=0.02) == expected_prob


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
