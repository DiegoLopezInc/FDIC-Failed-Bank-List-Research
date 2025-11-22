"""
Drawdown Analysis Module
Implements formulas from Drawdown_formulas.pdf for quantitative portfolio analysis.

This module provides mathematical tools for analyzing portfolio drawdowns,
including probability calculations, recovery time estimation, and stationary distributions.

Based on: Drawdown Formulas (paleologo@gmail.com, November 19, 2025)
Model: Arithmetic diffusion with drift μ > 0 and volatility σ
    dX_t = μ dt + σ dB_t
    X_0 = 0
"""

import numpy as np
from scipy.stats import norm
from typing import Tuple, Dict, Optional
from dataclasses import dataclass


@dataclass
class StrategyParams:
    """Parameters for a trading strategy."""
    mu: float  # Expected daily PnL (drift)
    sigma: float  # Daily volatility

    def sharpe_ratio(self, T: float = 1.0) -> float:
        """Calculate Sharpe ratio for given horizon T."""
        return np.sqrt(T) * self.mu / self.sigma

    def vol_scaled(self, T: float = 1.0) -> float:
        """Calculate volatility scaled to horizon T."""
        return self.sigma * np.sqrt(T)

    def normalize_drawdown(self, b: float) -> float:
        """Normalize drawdown b by volatility (b_σ = b/σ)."""
        return b / self.sigma


class DrawdownAnalyzer:
    """
    Analyzes portfolio drawdowns using stochastic calculus.

    Provides methods for:
    1. Hitting probability of drawdown limits
    2. Distribution of drawdown values
    3. Expected recovery time and average interval between drawdowns
    """

    def __init__(self, params: StrategyParams):
        """
        Initialize DrawdownAnalyzer with strategy parameters.

        Args:
            params: StrategyParams containing mu (drift) and sigma (volatility)
        """
        self.params = params
        if params.mu <= 0:
            raise ValueError("Drift μ must be positive for drawdown analysis")
        if params.sigma <= 0:
            raise ValueError("Volatility σ must be positive")

    def hitting_probability_infinite(self, b: float) -> float:
        """
        Calculate probability of ever hitting drawdown -b.

        Formula (3): P(b) = exp(-2μb/σ²) = exp(-2b_σ * SR)

        Args:
            b: Drawdown threshold (positive value)

        Returns:
            Probability of X_t ever falling to -b
        """
        if b <= 0:
            raise ValueError("Drawdown b must be positive")

        mu, sigma = self.params.mu, self.params.sigma
        return np.exp(-2 * mu * b / (sigma ** 2))

    def hitting_probability_finite(self, b: float, T: float) -> float:
        """
        Calculate probability of hitting drawdown -b within time horizon [0, T].

        Formula (4-5): Uses inverse Gaussian distribution
        P(b,T) = Φ((-b - μT)/(σ√T)) + exp(-2μb/σ²) * Φ((-b + μT)/(σ√T))

        Args:
            b: Drawdown threshold (positive value)
            T: Time horizon

        Returns:
            Probability of hitting drawdown within [0, T]
        """
        if b <= 0:
            raise ValueError("Drawdown b must be positive")
        if T <= 0:
            raise ValueError("Time horizon T must be positive")

        mu, sigma = self.params.mu, self.params.sigma
        sqrt_T = np.sqrt(T)

        term1 = norm.cdf((-b - mu * T) / (sigma * sqrt_T))
        term2 = np.exp(-2 * mu * b / (sigma ** 2))
        term3 = norm.cdf((-b + mu * T) / (sigma * sqrt_T))

        return term1 + term2 * term3

    def stationary_drawdown_prob(self, b: float) -> float:
        """
        Calculate stationary probability that current drawdown ≥ b.

        Formula (6): P(D_t ≥ b) → exp(-2μb/σ²) as t → ∞

        Args:
            b: Drawdown threshold (positive value)

        Returns:
            Stationary probability of being in drawdown ≥ b
        """
        if b <= 0:
            raise ValueError("Drawdown b must be positive")

        mu, sigma = self.params.mu, self.params.sigma
        return np.exp(-2 * mu * b / (sigma ** 2))

    def expected_drawdown(self) -> float:
        """
        Calculate expected drawdown in stationary regime.

        Formula (7): E(D_t) = σ²/(2μ) or E(D_t)/σ = 1/(2*SR)

        Returns:
            Expected drawdown value
        """
        return self.params.sigma ** 2 / (2 * self.params.mu)

    def expected_drawdown_vol_units(self) -> float:
        """
        Calculate expected drawdown in volatility units.

        Returns:
            E(D_t)/σ = 1/(2*SR)
        """
        SR = self.params.sharpe_ratio()
        return 1 / (2 * SR)

    def recovery_time_expected(self, b: float) -> float:
        """
        Calculate expected time to recover from drawdown -b.

        Formula: E(τ) = b/μ = b_σ/SR

        Args:
            b: Current drawdown magnitude (positive value)

        Returns:
            Expected recovery time
        """
        if b <= 0:
            raise ValueError("Drawdown b must be positive")

        return b / self.params.mu

    def recovery_time_std(self, b: float) -> float:
        """
        Calculate standard deviation of recovery time.

        Formula (9): std(τ) = bσ²/μ³ = √(b_σ/SR) * 1/SR

        Args:
            b: Current drawdown magnitude (positive value)

        Returns:
            Standard deviation of recovery time
        """
        if b <= 0:
            raise ValueError("Drawdown b must be positive")

        mu, sigma = self.params.mu, self.params.sigma
        return b * sigma ** 2 / (mu ** 3)

    def expected_time_in_drawdown(self) -> float:
        """
        Calculate expected time spent in any drawdown (stationary regime).

        Formula (10): Integral over stationary distribution
        Result: σ²/(2μ²) = 1/(2*SR²)

        Returns:
            Expected proportion of time in drawdown
        """
        mu, sigma = self.params.mu, self.params.sigma
        return sigma ** 2 / (2 * mu ** 2)

    def generate_drawdown_table(self,
                                sharpe_ratios: np.ndarray,
                                b_over_sigma: np.ndarray) -> np.ndarray:
        """
        Generate Table 1 from PDF: P(D_t ≥ b) for various Sharpe ratios and b/σ.

        Args:
            sharpe_ratios: Array of Sharpe ratios
            b_over_sigma: Array of b/σ values (normalized drawdowns)

        Returns:
            2D array of probabilities (rows=b/σ, cols=Sharpe)
        """
        table = np.zeros((len(b_over_sigma), len(sharpe_ratios)))

        for i, b_sig in enumerate(b_over_sigma):
            for j, sr in enumerate(sharpe_ratios):
                # P(D_t ≥ b) = exp(-2 * b_σ * SR)
                table[i, j] = np.exp(-2 * b_sig * sr)

        return table

    def analyze_strategy(self, b_threshold: float, T_horizon: Optional[float] = None) -> Dict:
        """
        Comprehensive analysis of a strategy's drawdown characteristics.

        Args:
            b_threshold: Drawdown threshold to analyze
            T_horizon: Optional time horizon for finite-time analysis

        Returns:
            Dictionary with comprehensive drawdown metrics
        """
        SR = self.params.sharpe_ratio()
        b_vol = self.params.normalize_drawdown(b_threshold)

        results = {
            'strategy_params': {
                'mu': self.params.mu,
                'sigma': self.params.sigma,
                'sharpe_ratio': SR,
            },
            'drawdown_threshold': {
                'absolute': b_threshold,
                'vol_units': b_vol,
            },
            'probabilities': {
                'hitting_infinite': self.hitting_probability_infinite(b_threshold),
                'stationary_prob': self.stationary_drawdown_prob(b_threshold),
            },
            'timing': {
                'expected_recovery_time': self.recovery_time_expected(b_threshold),
                'recovery_time_std': self.recovery_time_std(b_threshold),
                'expected_time_in_any_drawdown': self.expected_time_in_drawdown(),
            },
            'statistics': {
                'expected_drawdown': self.expected_drawdown(),
                'expected_drawdown_vol_units': self.expected_drawdown_vol_units(),
            }
        }

        if T_horizon is not None:
            results['probabilities']['hitting_finite'] = self.hitting_probability_finite(
                b_threshold, T_horizon
            )

        return results


def simulate_pnl_path(params: StrategyParams,
                      n_steps: int,
                      dt: float = 1.0,
                      seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate a PnL path using arithmetic diffusion.

    dX_t = μ dt + σ dB_t

    Args:
        params: Strategy parameters (μ, σ)
        n_steps: Number of time steps
        dt: Time step size (default 1.0 for daily)
        seed: Random seed for reproducibility

    Returns:
        Tuple of (time_array, pnl_path)
    """
    if seed is not None:
        np.random.seed(seed)

    # Generate Brownian increments
    dB = np.random.normal(0, np.sqrt(dt), n_steps)

    # Calculate PnL increments: dX = μ dt + σ dB
    dX = params.mu * dt + params.sigma * dB

    # Cumulative sum to get path
    X = np.concatenate([[0], np.cumsum(dX)])
    t = np.arange(n_steps + 1) * dt

    return t, X


def calculate_drawdown_series(pnl_path: np.ndarray) -> np.ndarray:
    """
    Calculate drawdown series from PnL path.

    D_t = max(0≤s≤t) X_s - X_t

    Args:
        pnl_path: Array of cumulative PnL values

    Returns:
        Array of drawdown values (positive when in drawdown)
    """
    running_max = np.maximum.accumulate(pnl_path)
    drawdown = running_max - pnl_path
    return drawdown


if __name__ == "__main__":
    # Example usage and validation
    print("=" * 60)
    print("Drawdown Analysis Example")
    print("=" * 60)

    # Define a strategy with positive drift and volatility
    params = StrategyParams(mu=0.1, sigma=1.0)  # Daily PnL
    analyzer = DrawdownAnalyzer(params)

    print(f"\nStrategy Parameters:")
    print(f"  μ (drift): {params.mu}")
    print(f"  σ (volatility): {params.sigma}")
    print(f"  Sharpe Ratio: {params.sharpe_ratio():.3f}")

    # Analyze a specific drawdown threshold
    b = 2.0  # 2 units of drawdown
    results = analyzer.analyze_strategy(b, T_horizon=252)  # 1 year

    print(f"\nDrawdown Analysis for b = {b}:")
    print(f"  Normalized drawdown (b/σ): {results['drawdown_threshold']['vol_units']:.3f}")
    print(f"  P(ever hit): {results['probabilities']['hitting_infinite']:.4f}")
    print(f"  P(hit in 1 year): {results['probabilities']['hitting_finite']:.4f}")
    print(f"  Expected recovery time: {results['timing']['expected_recovery_time']:.2f} days")
    print(f"  Expected drawdown: {results['statistics']['expected_drawdown']:.3f}")

    # Generate Table 1 from PDF
    print("\n" + "=" * 60)
    print("Table 1: P(D_t ≥ b) - Stationary Drawdown Probabilities")
    print("=" * 60)

    sharpe_ratios = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    b_over_sigma = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5])

    table = analyzer.generate_drawdown_table(sharpe_ratios, b_over_sigma)

    print("\n       ", end="")
    for sr in sharpe_ratios:
        print(f"SR={sr:4.2f}", end="  ")
    print("\nb/σ")

    for i, b_sig in enumerate(b_over_sigma):
        print(f"{b_sig:4.2f}  ", end="")
        for j in range(len(sharpe_ratios)):
            print(f"{table[i, j]:6.1%}", end="  ")
        print()

    print("\n" + "=" * 60)
