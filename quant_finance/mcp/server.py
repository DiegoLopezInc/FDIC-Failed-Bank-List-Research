"""
MCP Server for Financial Analysis Tools

Exposes quantitative finance tools via Model Context Protocol:
- Risk decomposition and factor analysis
- Portfolio optimization
- Drawdown calculations
- Economic data retrieval
- Performance metrics

Tools available via MCP:
1. decompose_risk - Analyze systematic vs idiosyncratic risk
2. calculate_drawdown - Compute drawdown metrics
3. optimize_portfolio - Portfolio optimization
4. fetch_economic_data - Get FRED data
5. evaluate_strategy - Performance evaluation
"""

import json
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from dataclasses import asdict

# MCP Protocol (simplified implementation)
# In production, would use official MCP SDK


class MCPTool:
    """Represents an MCP tool."""

    def __init__(self, name: str, description: str, parameters: Dict, handler: callable):
        """
        Initialize MCP tool.

        Args:
            name: Tool name
            description: Tool description
            parameters: JSON schema for parameters
            handler: Function to handle tool execution
        """
        self.name = name
        self.description = description
        self.parameters = parameters
        self.handler = handler

    def to_dict(self) -> Dict:
        """Convert to MCP tool format."""
        return {
            'name': self.name,
            'description': self.description,
            'parameters': self.parameters
        }

    def execute(self, arguments: Dict) -> Dict:
        """Execute tool with given arguments."""
        try:
            result = self.handler(**arguments)
            return {
                'success': True,
                'result': result
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }


class FinanceMCPServer:
    """
    MCP Server exposing financial analysis tools.

    Provides standardized interface for:
    - Risk analysis
    - Portfolio management
    - Economic data
    - Performance evaluation
    """

    def __init__(self, fred_client=None, portfolio=None):
        """
        Initialize MCP server.

        Args:
            fred_client: FRED API client
            portfolio: Portfolio instance
        """
        self.fred_client = fred_client
        self.portfolio = portfolio
        self.tools: Dict[str, MCPTool] = {}

        # Register tools
        self._register_tools()

    def _register_tools(self):
        """Register all available tools."""

        # Tool 1: Risk Decomposition
        self.tools['decompose_risk'] = MCPTool(
            name='decompose_risk',
            description='Decompose asset risk into systematic and idiosyncratic components using factor models',
            parameters={
                'type': 'object',
                'properties': {
                    'asset_returns': {
                        'type': 'object',
                        'description': 'Asset returns as {date: return} dict'
                    },
                    'factor_returns': {
                        'type': 'object',
                        'description': 'Optional factor returns as {factor: {date: return}}',
                        'optional': True
                    },
                    'use_pca': {
                        'type': 'boolean',
                        'description': 'Whether to extract factors using PCA',
                        'default': True
                    },
                    'n_factors': {
                        'type': 'integer',
                        'description': 'Number of factors to extract',
                        'default': 3
                    }
                },
                'required': ['asset_returns']
            },
            handler=self._decompose_risk
        )

        # Tool 2: Drawdown Analysis
        self.tools['calculate_drawdown'] = MCPTool(
            name='calculate_drawdown',
            description='Calculate drawdown probabilities and metrics using stochastic calculus formulas',
            parameters={
                'type': 'object',
                'properties': {
                    'mu': {
                        'type': 'number',
                        'description': 'Expected daily PnL (drift)'
                    },
                    'sigma': {
                        'type': 'number',
                        'description': 'Daily volatility'
                    },
                    'threshold': {
                        'type': 'number',
                        'description': 'Drawdown threshold to analyze'
                    },
                    'horizon': {
                        'type': 'integer',
                        'description': 'Time horizon in days (optional)',
                        'optional': True
                    }
                },
                'required': ['mu', 'sigma', 'threshold']
            },
            handler=self._calculate_drawdown
        )

        # Tool 3: Portfolio Optimization
        self.tools['optimize_portfolio'] = MCPTool(
            name='optimize_portfolio',
            description='Optimize portfolio weights given returns and constraints',
            parameters={
                'type': 'object',
                'properties': {
                    'asset_returns': {
                        'type': 'object',
                        'description': 'Historical returns for each asset'
                    },
                    'objective': {
                        'type': 'string',
                        'enum': ['max_sharpe', 'min_variance', 'max_return'],
                        'description': 'Optimization objective',
                        'default': 'max_sharpe'
                    },
                    'constraints': {
                        'type': 'object',
                        'description': 'Portfolio constraints (min_weight, max_weight, etc.)',
                        'optional': True
                    }
                },
                'required': ['asset_returns']
            },
            handler=self._optimize_portfolio
        )

        # Tool 4: Fetch Economic Data
        self.tools['fetch_economic_data'] = MCPTool(
            name='fetch_economic_data',
            description='Fetch economic indicators from FRED API',
            parameters={
                'type': 'object',
                'properties': {
                    'series_ids': {
                        'type': 'array',
                        'items': {'type': 'string'},
                        'description': 'FRED series IDs to fetch'
                    },
                    'start_date': {
                        'type': 'string',
                        'description': 'Start date (YYYY-MM-DD)',
                        'optional': True
                    },
                    'end_date': {
                        'type': 'string',
                        'description': 'End date (YYYY-MM-DD)',
                        'optional': True
                    }
                },
                'required': ['series_ids']
            },
            handler=self._fetch_economic_data
        )

        # Tool 5: Evaluate Strategy
        self.tools['evaluate_strategy'] = MCPTool(
            name='evaluate_strategy',
            description='Evaluate trading strategy performance with comprehensive metrics',
            parameters={
                'type': 'object',
                'properties': {
                    'returns': {
                        'type': 'object',
                        'description': 'Strategy returns as {date: return} dict'
                    },
                    'benchmark_returns': {
                        'type': 'object',
                        'description': 'Optional benchmark returns',
                        'optional': True
                    }
                },
                'required': ['returns']
            },
            handler=self._evaluate_strategy
        )

        # Tool 6: Identify Idiosyncratic Positions
        self.tools['find_idiosyncratic_positions'] = MCPTool(
            name='find_idiosyncratic_positions',
            description='Identify positions with high idiosyncratic risk (low systematic exposure) where specific information/edge is valuable',
            parameters={
                'type': 'object',
                'properties': {
                    'asset_returns': {
                        'type': 'object',
                        'description': 'Historical returns for multiple assets'
                    },
                    'threshold': {
                        'type': 'number',
                        'description': 'Minimum idiosyncratic percentage (0-1)',
                        'default': 0.5
                    }
                },
                'required': ['asset_returns']
            },
            handler=self._find_idiosyncratic_positions
        )

    def _decompose_risk(self, **kwargs) -> Dict:
        """Handler for risk decomposition tool."""
        from quant_finance.core.risk_decomposition import FactorModel, IdiosyncraticRiskAnalyzer

        # Convert input to DataFrame
        asset_returns = pd.DataFrame(kwargs['asset_returns'])

        # Initialize model
        model = FactorModel()

        # Fit model
        if kwargs.get('factor_returns'):
            factor_returns = pd.DataFrame(kwargs['factor_returns'])
            model.fit(asset_returns, factor_returns)
        else:
            model.fit(
                asset_returns,
                use_pca=kwargs.get('use_pca', True),
                n_components=kwargs.get('n_factors', 3)
            )

        # Get results for each asset
        results = {}
        for asset_id in asset_returns.columns:
            decomp = model.decompose_risk(asset_id)
            exposure = model.asset_exposures[asset_id]

            results[asset_id] = {
                'systematic_volatility': np.sqrt(decomp.systematic_variance),
                'idiosyncratic_volatility': np.sqrt(decomp.idiosyncratic_variance),
                'systematic_percentage': decomp.systematic_percentage,
                'idiosyncratic_percentage': decomp.idiosyncratic_percentage,
                'factor_exposures': dict(zip(exposure.factor_names, exposure.betas.tolist())),
                'alpha': exposure.alpha,
                'r_squared': exposure.r_squared
            }

        return results

    def _calculate_drawdown(self, **kwargs) -> Dict:
        """Handler for drawdown calculation tool."""
        from quant_finance.core.drawdown import DrawdownAnalyzer, StrategyParams

        # Create params
        params = StrategyParams(mu=kwargs['mu'], sigma=kwargs['sigma'])
        analyzer = DrawdownAnalyzer(params)

        # Analyze drawdown
        threshold = kwargs['threshold']
        horizon = kwargs.get('horizon')

        results = analyzer.analyze_strategy(threshold, T_horizon=horizon)

        # Convert to serializable format
        return {
            'sharpe_ratio': results['strategy_params']['sharpe_ratio'],
            'drawdown_threshold_vol_units': results['drawdown_threshold']['vol_units'],
            'probability_hit_infinite': results['probabilities']['hitting_infinite'],
            'probability_hit_finite': results['probabilities'].get('hitting_finite'),
            'expected_recovery_time': results['timing']['expected_recovery_time'],
            'recovery_time_std': results['timing']['recovery_time_std'],
            'expected_drawdown': results['statistics']['expected_drawdown']
        }

    def _optimize_portfolio(self, **kwargs) -> Dict:
        """Handler for portfolio optimization tool."""
        # Simplified optimization (in production, use scipy.optimize or cvxpy)

        asset_returns = pd.DataFrame(kwargs['asset_returns'])
        n_assets = len(asset_returns.columns)

        # Equal weight for now (placeholder)
        weights = {asset: 1.0/n_assets for asset in asset_returns.columns}

        # Calculate portfolio metrics
        portfolio_returns = (asset_returns * pd.Series(weights)).sum(axis=1)

        return {
            'weights': weights,
            'expected_return': portfolio_returns.mean(),
            'volatility': portfolio_returns.std(),
            'sharpe_ratio': portfolio_returns.mean() / portfolio_returns.std()
                            if portfolio_returns.std() > 0 else 0
        }

    def _fetch_economic_data(self, **kwargs) -> Dict:
        """Handler for economic data fetch tool."""
        if self.fred_client is None:
            return {'error': 'FRED client not configured'}

        series_ids = kwargs['series_ids']
        start_date = kwargs.get('start_date')
        end_date = kwargs.get('end_date')

        data = self.fred_client.get_multiple_series(
            series_ids,
            start_date=start_date,
            end_date=end_date
        )

        # Convert to serializable format
        return {
            series_id: data[series_id].to_dict()
            for series_id in data.columns
        }

    def _evaluate_strategy(self, **kwargs) -> Dict:
        """Handler for strategy evaluation tool."""
        returns = pd.Series(kwargs['returns'])

        # Calculate metrics
        total_return = (1 + returns).prod() - 1
        volatility = returns.std()
        sharpe = returns.mean() / volatility if volatility > 0 else 0

        # Drawdown
        cum_returns = (1 + returns).cumprod()
        running_max = cum_returns.expanding().max()
        drawdown = (cum_returns - running_max) / running_max
        max_dd = drawdown.min()

        # Win rate
        win_rate = (returns > 0).sum() / len(returns)

        results = {
            'total_return': total_return,
            'annualized_return': (1 + total_return) ** (252 / len(returns)) - 1,
            'volatility': volatility,
            'annualized_volatility': volatility * np.sqrt(252),
            'sharpe_ratio': sharpe,
            'annualized_sharpe': sharpe * np.sqrt(252),
            'max_drawdown': abs(max_dd),
            'win_rate': win_rate
        }

        # Benchmark comparison if provided
        if kwargs.get('benchmark_returns'):
            benchmark = pd.Series(kwargs['benchmark_returns'])
            # Align series
            aligned_ret, aligned_bench = returns.align(benchmark, join='inner')

            # Beta
            covariance = np.cov(aligned_ret, aligned_bench)[0, 1]
            benchmark_variance = np.var(aligned_bench)
            beta = covariance / benchmark_variance if benchmark_variance > 0 else 0

            # Alpha
            benchmark_mean = aligned_bench.mean() * 252
            alpha = results['annualized_return'] - beta * benchmark_mean

            results['beta'] = beta
            results['alpha'] = alpha

        return results

    def _find_idiosyncratic_positions(self, **kwargs) -> Dict:
        """Handler for finding idiosyncratic positions tool."""
        from quant_finance.core.risk_decomposition import FactorModel

        asset_returns = pd.DataFrame(kwargs['asset_returns'])
        threshold = kwargs.get('threshold', 0.5)

        # Fit factor model
        model = FactorModel()
        model.fit(asset_returns, use_pca=True, n_components=3)

        # Get idiosyncratic positions
        idio_assets = model.get_idiosyncratic_positions(threshold=threshold)

        # Get details for each
        results = {}
        for asset_id in idio_assets:
            decomp = model.decompose_risk(asset_id)
            exposure = model.asset_exposures[asset_id]

            results[asset_id] = {
                'idiosyncratic_percentage': decomp.idiosyncratic_percentage,
                'idiosyncratic_volatility': np.sqrt(decomp.idiosyncratic_variance),
                'alpha': exposure.alpha,
                'information_ratio': exposure.alpha / exposure.residual_vol
                                    if exposure.residual_vol > 0 else 0
            }

        return {
            'idiosyncratic_assets': list(results.keys()),
            'count': len(results),
            'details': results
        }

    def list_tools(self) -> List[Dict]:
        """List all available tools."""
        return [tool.to_dict() for tool in self.tools.values()]

    def execute_tool(self, tool_name: str, arguments: Dict) -> Dict:
        """
        Execute a tool.

        Args:
            tool_name: Name of tool to execute
            arguments: Tool arguments

        Returns:
            Tool result
        """
        if tool_name not in self.tools:
            return {
                'success': False,
                'error': f'Tool {tool_name} not found'
            }

        return self.tools[tool_name].execute(arguments)

    def to_mcp_config(self) -> Dict:
        """
        Export MCP server configuration.

        Returns:
            MCP configuration dictionary
        """
        return {
            'name': 'quant_finance',
            'version': '1.0.0',
            'description': 'Quantitative finance analysis tools',
            'tools': self.list_tools()
        }


if __name__ == "__main__":
    print("=" * 70)
    print("MCP Server for Financial Analysis Example")
    print("=" * 70)

    # Initialize server
    server = FinanceMCPServer()

    # List available tools
    print("\nAvailable Tools:")
    for tool_dict in server.list_tools():
        print(f"\n  {tool_dict['name']}:")
        print(f"    {tool_dict['description']}")

    # Example: Calculate drawdown
    print(f"\n{'Example: Drawdown Calculation':-^70}")

    result = server.execute_tool('calculate_drawdown', {
        'mu': 0.001,  # 0.1% daily
        'sigma': 0.01,  # 1% daily vol
        'threshold': 1500,  # $1500 drawdown on $10k portfolio
        'horizon': 252  # 1 year
    })

    if result['success']:
        print("\nDrawdown Analysis Results:")
        for key, value in result['result'].items():
            if isinstance(value, float):
                print(f"  {key:30s}: {value:.4f}")
            else:
                print(f"  {key:30s}: {value}")

    # Example: Risk decomposition
    print(f"\n{'Example: Risk Decomposition':-^70}")

    # Generate sample data
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=100, freq='D')
    asset_data = {
        'Asset_A': np.random.randn(100) * 0.01,
        'Asset_B': np.random.randn(100) * 0.01,
        'Asset_C': np.random.randn(100) * 0.01
    }
    asset_returns_dict = {
        asset: dict(zip([d.strftime('%Y-%m-%d') for d in dates], returns))
        for asset, returns in asset_data.items()
    }

    result = server.execute_tool('decompose_risk', {
        'asset_returns': asset_returns_dict,
        'use_pca': True,
        'n_factors': 2
    })

    if result['success']:
        print("\nRisk Decomposition Results:")
        for asset, metrics in result['result'].items():
            print(f"\n  {asset}:")
            print(f"    Systematic %:     {metrics['systematic_percentage']:.1%}")
            print(f"    Idiosyncratic %:  {metrics['idiosyncratic_percentage']:.1%}")
            print(f"    R-squared:        {metrics['r_squared']:.3f}")

    # Export MCP config
    print(f"\n{'MCP Configuration':-^70}")
    config = server.to_mcp_config()
    print(f"\nServer: {config['name']} v{config['version']}")
    print(f"Tools: {len(config['tools'])}")

    print("\n" + "=" * 70)
    print("MCP Server demonstration complete!")
    print("=" * 70)
