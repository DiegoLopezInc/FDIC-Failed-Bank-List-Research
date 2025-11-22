"""
Idiosyncratic Risk Analysis Module
Uses linear algebra and factor models to decompose risk into systematic and idiosyncratic components.

Key Concepts:
- Total Risk = Systematic Risk + Idiosyncratic Risk
- Factor Models: R = α + β₁F₁ + β₂F₂ + ... + βₙFₙ + ε
- PCA for identifying principal factors
- Covariance matrix decomposition
- Exposure analysis to specific factors

This allows isolating positions with exposure only to specific ideas/factors we have information on.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from scipy import linalg
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
import warnings


@dataclass
class FactorExposure:
    """Factor exposure for a security."""
    asset_id: str
    factor_names: List[str]
    betas: np.ndarray  # Factor loadings
    alpha: float  # Idiosyncratic return
    r_squared: float  # Model fit
    residual_vol: float  # Idiosyncratic volatility

    def get_exposure(self, factor_name: str) -> float:
        """Get exposure to specific factor."""
        if factor_name not in self.factor_names:
            return 0.0
        idx = self.factor_names.index(factor_name)
        return self.betas[idx]


@dataclass
class RiskDecomposition:
    """Risk decomposition into systematic and idiosyncratic components."""
    total_variance: float
    systematic_variance: float
    idiosyncratic_variance: float
    factor_contributions: Dict[str, float]

    @property
    def systematic_percentage(self) -> float:
        """Percentage of variance from systematic risk."""
        return self.systematic_variance / self.total_variance if self.total_variance > 0 else 0

    @property
    def idiosyncratic_percentage(self) -> float:
        """Percentage of variance from idiosyncratic risk."""
        return self.idiosyncratic_variance / self.total_variance if self.total_variance > 0 else 0


class FactorModel:
    """
    Multi-factor risk model using linear algebra.

    Decomposes asset returns into:
    1. Systematic risk (explained by factors)
    2. Idiosyncratic risk (asset-specific)

    Model: R_i = α_i + Σ(β_ij * F_j) + ε_i
    """

    def __init__(self, factor_names: Optional[List[str]] = None):
        """
        Initialize factor model.

        Args:
            factor_names: Names of factors (if None, will be derived)
        """
        self.factor_names = factor_names
        self.factor_returns: Optional[pd.DataFrame] = None
        self.asset_exposures: Dict[str, FactorExposure] = {}
        self.covariance_matrix: Optional[np.ndarray] = None

    def fit(self,
            asset_returns: pd.DataFrame,
            factor_returns: Optional[pd.DataFrame] = None,
            use_pca: bool = False,
            n_components: int = 5) -> None:
        """
        Fit factor model to asset returns.

        Args:
            asset_returns: DataFrame of asset returns (assets as columns)
            factor_returns: DataFrame of factor returns (factors as columns)
                          If None, will use PCA to extract factors
            use_pca: Whether to use PCA for factor extraction
            n_components: Number of PCA components if use_pca=True
        """
        # Remove NaN values
        asset_returns = asset_returns.dropna()

        if factor_returns is None or use_pca:
            # Extract factors using PCA
            print(f"Extracting {n_components} factors using PCA...")
            factor_returns = self._extract_pca_factors(asset_returns, n_components)
        else:
            # Align factor returns with asset returns
            factor_returns = factor_returns.loc[asset_returns.index]

        self.factor_returns = factor_returns
        self.factor_names = list(factor_returns.columns)

        # Fit each asset to factors
        print(f"Fitting {len(asset_returns.columns)} assets to {len(self.factor_names)} factors...")

        for asset_id in asset_returns.columns:
            exposure = self._fit_single_asset(
                asset_returns[asset_id],
                factor_returns
            )
            self.asset_exposures[asset_id] = exposure

        # Compute factor covariance matrix
        self.covariance_matrix = factor_returns.cov().values

        print(f"Factor model fitted successfully!")

    def _extract_pca_factors(self,
                            returns: pd.DataFrame,
                            n_components: int) -> pd.DataFrame:
        """Extract principal component factors from returns."""
        pca = PCA(n_components=n_components)

        # Fit PCA
        factor_scores = pca.fit_transform(returns.values)

        # Create factor returns DataFrame
        factor_names = [f'PC{i+1}' for i in range(n_components)]
        factor_returns = pd.DataFrame(
            factor_scores,
            index=returns.index,
            columns=factor_names
        )

        # Store explained variance
        self.explained_variance_ratio_ = pca.explained_variance_ratio_

        print(f"PCA Explained Variance: {pca.explained_variance_ratio_.sum():.2%}")
        for i, var in enumerate(pca.explained_variance_ratio_):
            print(f"  PC{i+1}: {var:.2%}")

        return factor_returns

    def _fit_single_asset(self,
                         asset_return: pd.Series,
                         factor_returns: pd.DataFrame) -> FactorExposure:
        """Fit factor model for single asset using matrix operations."""
        # Align data
        data = pd.concat([asset_return, factor_returns], axis=1).dropna()

        y = data.iloc[:, 0].values  # Asset returns
        X = data.iloc[:, 1:].values  # Factor returns

        # Add constant for alpha
        X_with_const = np.column_stack([np.ones(len(X)), X])

        # Solve using linear algebra: β = (X'X)^(-1) X'y
        # This is more efficient than iterative regression
        try:
            params = linalg.lstsq(X_with_const, y)[0]
        except linalg.LinAlgError:
            # Fallback to sklearn if matrix is singular
            reg = LinearRegression()
            reg.fit(X, y)
            params = np.concatenate([[reg.intercept_], reg.coef_])

        alpha = params[0]
        betas = params[1:]

        # Calculate residuals (idiosyncratic returns)
        predicted = X_with_const @ params
        residuals = y - predicted

        # Calculate R-squared
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        # Residual volatility (idiosyncratic vol)
        residual_vol = np.std(residuals)

        return FactorExposure(
            asset_id=asset_return.name,
            factor_names=self.factor_names,
            betas=betas,
            alpha=alpha,
            r_squared=r_squared,
            residual_vol=residual_vol
        )

    def decompose_risk(self, asset_id: str) -> RiskDecomposition:
        """
        Decompose asset risk into systematic and idiosyncratic components.

        Variance decomposition:
        Var(R_i) = β'Σβ + σ²(ε_i)
        where β'Σβ is systematic variance and σ²(ε_i) is idiosyncratic variance

        Args:
            asset_id: Asset identifier

        Returns:
            RiskDecomposition object
        """
        if asset_id not in self.asset_exposures:
            raise ValueError(f"Asset {asset_id} not in model")

        exposure = self.asset_exposures[asset_id]

        # Systematic variance: β'Σβ (matrix multiplication)
        systematic_var = exposure.betas @ self.covariance_matrix @ exposure.betas.T

        # Idiosyncratic variance
        idiosyncratic_var = exposure.residual_vol ** 2

        # Total variance
        total_var = systematic_var + idiosyncratic_var

        # Factor contributions (marginal contribution of each factor)
        factor_contributions = {}
        for i, factor_name in enumerate(self.factor_names):
            # Contribution = β_i * Cov(F_i, Σβ)
            factor_cov = self.covariance_matrix[i, :] @ exposure.betas
            contribution = exposure.betas[i] * factor_cov
            factor_contributions[factor_name] = contribution

        return RiskDecomposition(
            total_variance=total_var,
            systematic_variance=systematic_var,
            idiosyncratic_variance=idiosyncratic_var,
            factor_contributions=factor_contributions
        )

    def get_idiosyncratic_positions(self,
                                   threshold: float = 0.5) -> List[str]:
        """
        Identify positions with high idiosyncratic risk (low systematic exposure).

        These are positions where we should have specific information/edge.

        Args:
            threshold: Minimum idiosyncratic percentage (0-1)

        Returns:
            List of asset IDs with high idiosyncratic risk
        """
        idiosyncratic_assets = []

        for asset_id in self.asset_exposures:
            decomp = self.decompose_risk(asset_id)
            if decomp.idiosyncratic_percentage >= threshold:
                idiosyncratic_assets.append(asset_id)

        return idiosyncratic_assets

    def get_factor_exposure_matrix(self) -> pd.DataFrame:
        """
        Get factor exposure matrix (β matrix).

        Rows: Assets
        Columns: Factors
        Values: Factor loadings

        Returns:
            DataFrame of factor exposures
        """
        exposures = {}

        for asset_id, exposure in self.asset_exposures.items():
            exposures[asset_id] = dict(zip(exposure.factor_names, exposure.betas))

        return pd.DataFrame(exposures).T

    def portfolio_risk_attribution(self,
                                   weights: Dict[str, float]) -> Dict:
        """
        Attribute portfolio risk to factors using matrix operations.

        Portfolio variance: w'Vw
        where V = βΣβ' + D (factor cov + idiosyncratic)

        Args:
            weights: Dictionary of {asset_id: weight}

        Returns:
            Dictionary with risk attribution
        """
        # Get asset IDs and weights vector
        asset_ids = list(weights.keys())
        w = np.array([weights[aid] for aid in asset_ids])

        # Build beta matrix (n_assets x n_factors)
        beta_matrix = np.array([
            self.asset_exposures[aid].betas for aid in asset_ids
        ])

        # Portfolio factor exposures: β_p = w'β
        portfolio_betas = w @ beta_matrix

        # Systematic variance: β_p' Σ β_p
        systematic_var = portfolio_betas @ self.covariance_matrix @ portfolio_betas.T

        # Idiosyncratic variance (uncorrelated, so just weighted sum)
        idiosyncratic_vars = np.array([
            self.asset_exposures[aid].residual_vol ** 2 for aid in asset_ids
        ])
        idiosyncratic_var = np.sum((w ** 2) * idiosyncratic_vars)

        # Total portfolio variance
        total_var = systematic_var + idiosyncratic_var

        # Factor contributions
        factor_contributions = {}
        for i, factor_name in enumerate(self.factor_names):
            # Marginal contribution of factor i
            factor_cov = self.covariance_matrix[i, :] @ portfolio_betas
            contribution = portfolio_betas[i] * factor_cov
            factor_contributions[factor_name] = contribution

        return {
            'portfolio_volatility': np.sqrt(total_var),
            'systematic_volatility': np.sqrt(systematic_var),
            'idiosyncratic_volatility': np.sqrt(idiosyncratic_var),
            'systematic_percentage': systematic_var / total_var if total_var > 0 else 0,
            'idiosyncratic_percentage': idiosyncratic_var / total_var if total_var > 0 else 0,
            'factor_contributions': factor_contributions,
            'portfolio_factor_exposures': dict(zip(self.factor_names, portfolio_betas))
        }


class IdiosyncraticRiskAnalyzer:
    """
    High-level analyzer for identifying and isolating idiosyncratic risks.

    Use this to find positions where you have specific information/edge
    vs. positions with mostly systematic (market) exposure.
    """

    def __init__(self, factor_model: FactorModel):
        """Initialize with fitted factor model."""
        self.model = factor_model

    def rank_by_information_ratio(self) -> pd.DataFrame:
        """
        Rank assets by information ratio (alpha / idiosyncratic vol).

        High IR suggests ability to generate alpha independent of systematic factors.

        Returns:
            DataFrame with rankings
        """
        results = []

        for asset_id, exposure in self.model.asset_exposures.items():
            # Information ratio
            ir = exposure.alpha / exposure.residual_vol if exposure.residual_vol > 0 else 0

            # Risk decomposition
            decomp = self.model.decompose_risk(asset_id)

            results.append({
                'asset_id': asset_id,
                'alpha': exposure.alpha,
                'idiosyncratic_vol': exposure.residual_vol,
                'information_ratio': ir,
                'idiosyncratic_percentage': decomp.idiosyncratic_percentage,
                'r_squared': exposure.r_squared
            })

        df = pd.DataFrame(results)
        df = df.sort_values('information_ratio', ascending=False)

        return df

    def find_pure_plays(self,
                       factor_name: str,
                       min_exposure: float = 0.5,
                       max_other_exposure: float = 0.3) -> pd.DataFrame:
        """
        Find 'pure play' exposures to a specific factor.

        These are assets with:
        - High exposure to target factor
        - Low exposure to other factors

        Args:
            factor_name: Target factor
            min_exposure: Minimum beta to target factor
            max_other_exposure: Maximum beta to any other factor

        Returns:
            DataFrame of pure play candidates
        """
        results = []

        for asset_id, exposure in self.model.asset_exposures.items():
            if factor_name not in exposure.factor_names:
                continue

            factor_idx = exposure.factor_names.index(factor_name)
            target_beta = exposure.betas[factor_idx]

            # Check other exposures
            other_betas = np.delete(exposure.betas, factor_idx)
            max_other = np.max(np.abs(other_betas)) if len(other_betas) > 0 else 0

            if target_beta >= min_exposure and max_other <= max_other_exposure:
                results.append({
                    'asset_id': asset_id,
                    'target_exposure': target_beta,
                    'max_other_exposure': max_other,
                    'alpha': exposure.alpha,
                    'r_squared': exposure.r_squared
                })

        df = pd.DataFrame(results)
        if not df.empty:
            df = df.sort_values('target_exposure', ascending=False)

        return df

    def construct_factor_portfolio(self,
                                  target_exposures: Dict[str, float],
                                  max_assets: int = 10) -> Dict[str, float]:
        """
        Construct portfolio with specific factor exposures using optimization.

        Solves: min ||β_p - β_target||²
        where β_p = Σ w_i * β_i

        Args:
            target_exposures: Dict of {factor_name: target_beta}
            max_assets: Maximum number of assets

        Returns:
            Dictionary of {asset_id: weight}
        """
        # Get exposure matrix
        exposure_df = self.model.get_factor_exposure_matrix()

        # Target vector
        target_vector = np.array([
            target_exposures.get(f, 0.0) for f in self.model.factor_names
        ])

        # Beta matrix (transposed)
        beta_matrix = exposure_df.values  # (n_assets, n_factors)

        # Simple heuristic: select assets with highest alignment to target
        # More sophisticated approach would use quadratic programming

        alignments = beta_matrix @ target_vector
        top_indices = np.argsort(alignments)[-max_assets:]

        # Equal weight for now (could optimize)
        weights = {}
        for idx in top_indices:
            asset_id = exposure_df.index[idx]
            weights[asset_id] = 1.0 / len(top_indices)

        return weights


if __name__ == "__main__":
    print("=" * 70)
    print("Idiosyncratic Risk Analysis Example")
    print("=" * 70)

    # Generate sample data
    np.random.seed(42)
    n_periods = 252
    n_assets = 20
    n_factors = 3

    # Generate factor returns
    factor_names = ['Market', 'Size', 'Value']
    factor_returns = pd.DataFrame(
        np.random.randn(n_periods, n_factors) * 0.01,
        columns=factor_names
    )

    # Generate asset returns with varying factor exposures
    asset_returns = {}

    for i in range(n_assets):
        # Random betas
        betas = np.random.randn(n_factors) * 0.5 + [1.0, 0.0, 0.0]  # Market bias

        # Asset return = factors + idiosyncratic
        systematic = (factor_returns.values @ betas)
        idiosyncratic = np.random.randn(n_periods) * 0.005  # Specific risk
        alpha = np.random.randn() * 0.0001

        asset_returns[f'Asset_{i+1}'] = systematic + idiosyncratic + alpha

    asset_returns = pd.DataFrame(asset_returns)

    print(f"\nGenerated Data:")
    print(f"  Assets: {n_assets}")
    print(f"  Periods: {n_periods}")
    print(f"  Factors: {n_factors}")

    # Fit factor model
    print(f"\n{'Fitting Factor Model':-^70}")
    model = FactorModel(factor_names=factor_names)
    model.fit(asset_returns, factor_returns)

    # Analyze first asset
    print(f"\n{'Risk Decomposition Example':-^70}")
    asset_id = 'Asset_1'
    exposure = model.asset_exposures[asset_id]

    print(f"\n{asset_id} Factor Exposures:")
    for factor, beta in zip(exposure.factor_names, exposure.betas):
        print(f"  {factor:15s}: {beta:7.3f}")
    print(f"  {'Alpha':15s}: {exposure.alpha:7.5f}")
    print(f"  {'R-squared':15s}: {exposure.r_squared:7.2%}")

    # Risk decomposition
    decomp = model.decompose_risk(asset_id)
    print(f"\nRisk Decomposition:")
    print(f"  Total Volatility:         {np.sqrt(decomp.total_variance):.2%}")
    print(f"  Systematic Volatility:    {np.sqrt(decomp.systematic_variance):.2%}")
    print(f"  Idiosyncratic Volatility: {np.sqrt(decomp.idiosyncratic_variance):.2%}")
    print(f"  Systematic %:             {decomp.systematic_percentage:.1%}")
    print(f"  Idiosyncratic %:          {decomp.idiosyncratic_percentage:.1%}")

    print(f"\nFactor Contributions:")
    for factor, contrib in decomp.factor_contributions.items():
        print(f"  {factor:15s}: {contrib:.6f}")

    # Identify idiosyncratic positions
    print(f"\n{'Idiosyncratic Positions':-^70}")
    analyzer = IdiosyncraticRiskAnalyzer(model)

    idio_assets = model.get_idiosyncratic_positions(threshold=0.3)
    print(f"\nAssets with >30% idiosyncratic risk: {len(idio_assets)}")
    for asset_id in idio_assets[:5]:
        decomp = model.decompose_risk(asset_id)
        print(f"  {asset_id}: {decomp.idiosyncratic_percentage:.1%} idiosyncratic")

    # Information ratio ranking
    print(f"\n{'Information Ratio Rankings':-^70}")
    ir_ranking = analyzer.rank_by_information_ratio()
    print(ir_ranking.head(10).to_string(index=False))

    # Portfolio risk attribution
    print(f"\n{'Portfolio Risk Attribution':-^70}")
    weights = {f'Asset_{i+1}': 1.0/10 for i in range(10)}
    portfolio_risk = model.portfolio_risk_attribution(weights)

    print(f"\nPortfolio Metrics:")
    print(f"  Total Volatility:         {portfolio_risk['portfolio_volatility']:.2%}")
    print(f"  Systematic Volatility:    {portfolio_risk['systematic_volatility']:.2%}")
    print(f"  Idiosyncratic Volatility: {portfolio_risk['idiosyncratic_volatility']:.2%}")
    print(f"  Systematic %:             {portfolio_risk['systematic_percentage']:.1%}")
    print(f"  Idiosyncratic %:          {portfolio_risk['idiosyncratic_percentage']:.1%}")

    print(f"\nPortfolio Factor Exposures:")
    for factor, exposure in portfolio_risk['portfolio_factor_exposures'].items():
        print(f"  {factor:15s}: {exposure:7.3f}")
