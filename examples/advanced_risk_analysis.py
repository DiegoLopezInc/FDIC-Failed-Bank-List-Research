"""
Advanced Risk Analysis Integration Example

Demonstrates:
1. Idiosyncratic risk decomposition using linear algebra
2. Factor model construction and analysis
3. MCP server for tool integration
4. Comprehensive logging system
5. Reward functions for model fine-tuning

This example shows how to isolate positions with exposure to specific
ideas/factors while minimizing systematic (market) risk.
"""

import sys
import os
sys.path.insert(0, os.path.abspath('..'))

import numpy as np
import pandas as pd
from datetime import datetime

# Import new advanced modules
from quant_finance.core import (
    # Risk decomposition
    FactorModel,
    IdiosyncraticRiskAnalyzer,
    # Logging
    AgentLogger,
    get_logger,
    # Rewards
    MultiObjectiveRewardFunction,
    SharpeReward,
    DrawdownReward,
    EfficiencyReward,
    ReasoningQualityReward,
    RewardTracker,
    # Portfolio
    Portfolio
)

from quant_finance.mcp import FinanceMCPServer


def print_section(title):
    """Print formatted section header."""
    print(f"\n{'='*80}")
    print(f"{title:^80}")
    print(f"{'='*80}\n")


def generate_sample_data(n_assets=20, n_periods=252):
    """
    Generate sample market data with factor structure.

    Returns:
        Tuple of (asset_returns, factor_returns)
    """
    np.random.seed(42)

    # Define factors
    factor_names = ['Market', 'Size', 'Value', 'Momentum']
    n_factors = len(factor_names)

    # Generate factor returns
    factor_returns = pd.DataFrame(
        np.random.randn(n_periods, n_factors) * 0.01,
        columns=factor_names,
        index=pd.date_range('2023-01-01', periods=n_periods)
    )

    # Generate asset returns with varying factor exposures
    asset_returns = {}

    for i in range(n_assets):
        # Random factor exposures (betas)
        betas = np.random.randn(n_factors) * 0.5
        betas[0] += 1.0  # Market beta bias

        # Systematic component
        systematic = (factor_returns.values @ betas)

        # Idiosyncratic component (asset-specific risk)
        idiosyncratic_vol = np.random.uniform(0.003, 0.015)
        idiosyncratic = np.random.randn(n_periods) * idiosyncratic_vol

        # Alpha
        alpha = np.random.randn() * 0.0002

        # Total return
        asset_returns[f'Stock_{i+1}'] = systematic + idiosyncratic + alpha

    asset_returns = pd.DataFrame(asset_returns, index=factor_returns.index)

    return asset_returns, factor_returns


def demo_risk_decomposition():
    """Demonstrate factor model and risk decomposition."""
    print_section("1. IDIOSYNCRATIC RISK DECOMPOSITION")

    # Generate data
    asset_returns, factor_returns = generate_sample_data(n_assets=15, n_periods=252)

    print(f"Data Generated:")
    print(f"  Assets: {len(asset_returns.columns)}")
    print(f"  Periods: {len(asset_returns)}")
    print(f"  Factors: {len(factor_returns.columns)}")

    # Fit factor model
    print(f"\n{'Fitting Factor Model':-^80}")
    model = FactorModel(factor_names=list(factor_returns.columns))
    model.fit(asset_returns, factor_returns)

    # Analyze specific asset
    asset_id = 'Stock_1'
    exposure = model.asset_exposures[asset_id]

    print(f"\n{asset_id} Factor Exposures:")
    for factor, beta in zip(exposure.factor_names, exposure.betas):
        print(f"  {factor:15s}: {beta:7.3f}")
    print(f"  {'Alpha':15s}: {exposure.alpha:7.5f}")
    print(f"  {'R-squared':15s}: {exposure.r_squared:7.2%}")

    # Risk decomposition
    decomp = model.decompose_risk(asset_id)

    print(f"\nRisk Decomposition:")
    print(f"  Total Volatility:         {np.sqrt(decomp.total_variance)*100:.2f}%")
    print(f"  Systematic Volatility:    {np.sqrt(decomp.systematic_variance)*100:.2f}%")
    print(f"  Idiosyncratic Volatility: {np.sqrt(decomp.idiosyncratic_variance)*100:.2f}%")
    print(f"  Systematic %:             {decomp.systematic_percentage:.1%}")
    print(f"  Idiosyncratic %:          {decomp.idiosyncratic_percentage:.1%}")

    print(f"\nFactor Contributions to Variance:")
    for factor, contrib in decomp.factor_contributions.items():
        print(f"  {factor:15s}: {contrib:.6f}")

    # Find idiosyncratic positions (where we need specific info)
    print(f"\n{'Identifying Idiosyncratic Positions':-^80}")

    analyzer = IdiosyncraticRiskAnalyzer(model)
    idio_assets = model.get_idiosyncratic_positions(threshold=0.4)

    print(f"\nAssets with >40% idiosyncratic risk:")
    print(f"  Total: {len(idio_assets)} out of {len(asset_returns.columns)}")
    print(f"\nTop 5 idiosyncratic positions:")
    for asset_id in idio_assets[:5]:
        decomp = model.decompose_risk(asset_id)
        print(f"  {asset_id:12s}: {decomp.idiosyncratic_percentage:6.1%} idiosyncratic")

    # Information ratio ranking
    print(f"\n{'Information Ratio Rankings':-^80}")
    ir_ranking = analyzer.rank_by_information_ratio()

    print("\nTop 5 by Information Ratio (alpha/idiosyncratic_vol):")
    print(ir_ranking.head(5).to_string(index=False, float_format='%.4f'))

    # Portfolio risk attribution
    print(f"\n{'Portfolio Risk Attribution':-^80}")

    # Create portfolio with idiosyncratic positions
    weights = {asset: 1.0/len(idio_assets[:5]) for asset in idio_assets[:5]}
    portfolio_risk = model.portfolio_risk_attribution(weights)

    print(f"\nPortfolio (top 5 idiosyncratic stocks):")
    print(f"  Total Volatility:         {portfolio_risk['portfolio_volatility']*100:.2f}%")
    print(f"  Systematic Volatility:    {portfolio_risk['systematic_volatility']*100:.2f}%")
    print(f"  Idiosyncratic Volatility: {portfolio_risk['idiosyncratic_volatility']*100:.2f}%")
    print(f"  Systematic %:             {portfolio_risk['systematic_percentage']:.1%}")
    print(f"  Idiosyncratic %:          {portfolio_risk['idiosyncratic_percentage']:.1%}")

    print(f"\nPortfolio Factor Exposures:")
    for factor, exposure in portfolio_risk['portfolio_factor_exposures'].items():
        print(f"  {factor:15s}: {exposure:7.3f}")

    return model, asset_returns


def demo_logging_system():
    """Demonstrate comprehensive logging system."""
    print_section("2. COMPREHENSIVE LOGGING SYSTEM")

    # Initialize logger
    logger = AgentLogger(log_dir="logs/advanced_demo", enable_console=False)

    # Start agent session
    session_id = logger.start_session(
        agent_type="risk_analysis_agent",
        query="Identify high-alpha idiosyncratic positions",
        metadata={'user_id': 'demo_user', 'strategy': 'factor_neutral'}
    )

    print(f"Started session: {session_id}")

    # Simulate agent operations
    print(f"\nSimulating agent operations...")

    # Log data fetch
    logger.log_data_fetch(
        session_id=session_id,
        source="market_data",
        query={'symbols': ['AAPL', 'GOOGL', 'MSFT'], 'period': '1Y'},
        rows_fetched=252,
        cached=False,
        latency_ms=1250.0
    )

    # Log LLM calls
    logger.log_llm_call(
        session_id=session_id,
        model="gemini-1.5-pro",
        prompt_tokens=850,
        completion_tokens=350,
        cost_usd=0.00425,
        latency_ms=3200.0,
        metadata={'purpose': 'factor_analysis'}
    )

    logger.log_llm_call(
        session_id=session_id,
        model="gemini-1.5-pro",
        prompt_tokens=600,
        completion_tokens=200,
        cost_usd=0.0020,
        latency_ms=2100.0,
        metadata={'purpose': 'position_recommendation'}
    )

    # Log node executions
    logger.log_node_execution(
        session_id=session_id,
        node_id="factor_model_fit",
        node_type="computation",
        duration_ms=450.0,
        success=True,
        metadata={'n_assets': 15, 'n_factors': 4}
    )

    logger.log_node_execution(
        session_id=session_id,
        node_id="risk_decomposition",
        node_type="analysis",
        duration_ms=180.0,
        success=True,
        metadata={'decomposition_method': 'matrix_multiplication'}
    )

    # End session
    logger.end_session(
        session_id=session_id,
        final_state={
            'identified_positions': 5,
            'avg_idiosyncratic_pct': 0.65,
            'portfolio_sharpe': 1.8
        },
        success=True
    )

    # Get session details
    session = logger.get_session(session_id)

    print(f"\nSession Summary:")
    print(f"  Duration: {session.duration_seconds:.2f} seconds")
    print(f"  LLM Calls: {session.llm_calls}")
    print(f"  Total Tokens: {session.total_tokens}")
    print(f"  Total Cost: ${session.cost_usd:.4f}")
    print(f"  Data Fetches: {session.data_fetches}")
    print(f"  Computations: {session.computations}")
    print(f"  Errors: {session.errors}")

    # Get overall statistics
    stats = logger.get_statistics()

    print(f"\nOverall Statistics:")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key:30s}: {value:.4f}")
        else:
            print(f"  {key:30s}: {value}")

    # Export for fine-tuning
    print(f"\n{'Exporting for Fine-tuning':-^80}")
    n_exported = logger.export_for_finetuning(
        "logs/advanced_demo/finetuning_data.jsonl",
        min_tokens=100
    )
    print(f"Exported {n_exported} examples for model fine-tuning")

    return logger


def demo_reward_functions(asset_returns):
    """Demonstrate reward functions for optimization."""
    print_section("3. REWARD FUNCTIONS FOR FINE-TUNING")

    # Create multi-objective reward function
    rewards = MultiObjectiveRewardFunction({
        'sharpe': (SharpeReward(), 0.35),
        'drawdown': (DrawdownReward(), 0.30),
        'efficiency': (EfficiencyReward(), 0.20),
        'reasoning': (ReasoningQualityReward(), 0.15)
    })

    # Initialize tracker
    tracker = RewardTracker()

    print("Simulating 10 agent episodes with reward calculation...\n")

    # Simulate multiple episodes
    for i in range(10):
        # Simulate strategy returns
        strategy_returns = asset_returns.iloc[:, i % len(asset_returns.columns)]

        # Calculate equity curve
        equity = (1 + strategy_returns).cumprod() * 10000

        # Compute episode reward
        episode = rewards.compute(
            episode_id=f"episode_{i:03d}",
            returns=strategy_returns.values,
            equity_curve=equity.values,
            execution_time_ms=np.random.uniform(2500, 6000),
            llm_calls=np.random.randint(2, 5),
            total_tokens=np.random.randint(1200, 2800),
            reasoning_steps=[f"Step {j}" for j in range(np.random.randint(4, 8))]
        )

        tracker.add_episode(episode)

        print(f"Episode {i+1:2d}: "
              f"Total Reward: {episode.total_reward:6.3f}, "
              f"Weighted: {episode.weighted_reward:.3f}, "
              f"Success: {'✓' if episode.success else '✗'}")

    # Get tracker statistics
    print(f"\n{'Reward Statistics':-^80}")
    stats = tracker.get_statistics()

    print(f"\nOverall Performance:")
    print(f"  Total Episodes:       {stats['total_episodes']}")
    print(f"  Success Rate:         {stats['success_rate']:.1%}")
    print(f"  Avg Total Reward:     {stats['avg_total_reward']:.3f}")
    print(f"  Avg Weighted Reward:  {stats['avg_weighted_reward']:.3f}")

    print(f"\nReward Trends (by type):")
    for key, value in stats.items():
        if '_trend' in key:
            reward_type = key.replace('_trend', '')
            print(f"  {reward_type:15s}: {value:+.2%} {'↑' if value > 0 else '↓'}")

    # Export reward data
    tracker.export_for_training("logs/advanced_demo/reward_training_data.json")
    print(f"\nReward data exported for model training")

    return tracker


def demo_mcp_server(model, asset_returns):
    """Demonstrate MCP server integration."""
    print_section("4. MCP SERVER FOR TOOL INTEGRATION")

    # Initialize MCP server
    server = FinanceMCPServer()

    # List available tools
    print("Available MCP Tools:")
    for tool in server.list_tools():
        print(f"\n  {tool['name']}:")
        print(f"    {tool['description']}")

    # Example 1: Decompose risk via MCP
    print(f"\n{'Example 1: Risk Decomposition via MCP':-^80}")

    # Prepare data for MCP
    asset_data_dict = {
        col: dict(zip(
            [d.strftime('%Y-%m-%d') for d in asset_returns.index],
            asset_returns[col].values
        ))
        for col in asset_returns.columns[:5]  # First 5 assets
    }

    result = server.execute_tool('decompose_risk', {
        'asset_returns': asset_data_dict,
        'use_pca': True,
        'n_factors': 3
    })

    if result['success']:
        print("\nRisk Decomposition Results:")
        for asset, metrics in list(result['result'].items())[:3]:
            print(f"\n  {asset}:")
            print(f"    Systematic:     {metrics['systematic_percentage']:6.1%}")
            print(f"    Idiosyncratic:  {metrics['idiosyncratic_percentage']:6.1%}")
            print(f"    Alpha:          {metrics['alpha']:.6f}")

    # Example 2: Find idiosyncratic positions via MCP
    print(f"\n{'Example 2: Find Idiosyncratic Positions via MCP':-^80}")

    result = server.execute_tool('find_idiosyncratic_positions', {
        'asset_returns': asset_data_dict,
        'threshold': 0.45
    })

    if result['success']:
        print(f"\nFound {result['result']['count']} idiosyncratic positions:")
        for asset in result['result']['idiosyncratic_assets']:
            details = result['result']['details'][asset]
            print(f"  {asset:12s}: "
                  f"{details['idiosyncratic_percentage']:6.1%} idiosyncratic, "
                  f"IR: {details['information_ratio']:.3f}")

    # Example 3: Strategy evaluation via MCP
    print(f"\n{'Example 3: Strategy Evaluation via MCP':-^80}")

    # Use first asset as example strategy
    strategy_returns_dict = dict(zip(
        [d.strftime('%Y-%m-%d') for d in asset_returns.index],
        asset_returns.iloc[:, 0].values
    ))

    result = server.execute_tool('evaluate_strategy', {
        'returns': strategy_returns_dict
    })

    if result['success']:
        print(f"\nStrategy Performance:")
        for key, value in result['result'].items():
            if isinstance(value, float):
                if 'ratio' in key.lower():
                    print(f"  {key:25s}: {value:.3f}")
                elif 'return' in key.lower() or 'drawdown' in key.lower():
                    print(f"  {key:25s}: {value:.2%}")
                else:
                    print(f"  {key:25s}: {value:.4f}")

    return server


def main():
    """Run comprehensive advanced risk analysis demonstration."""
    print(f"\n{'#'*80}")
    print(f"{'Advanced Risk Analysis Integration':^80}")
    print(f"{'Idiosyncratic Risk, Logging, Rewards, MCP':^80}")
    print(f"{'#'*80}")

    print(f"\nFeatures Demonstrated:")
    print(f"  ✓ Factor models and matrix-based risk decomposition")
    print(f"  ✓ Identification of idiosyncratic positions")
    print(f"  ✓ Comprehensive agent logging system")
    print(f"  ✓ Reward functions for model fine-tuning")
    print(f"  ✓ MCP server for tool integration")

    # Run demonstrations
    model, asset_returns = demo_risk_decomposition()
    logger = demo_logging_system()
    tracker = demo_reward_functions(asset_returns)
    server = demo_mcp_server(model, asset_returns)

    # Summary
    print_section("DEMONSTRATION COMPLETE")

    print("Key Insights:")
    print(f"\n1. Risk Decomposition:")
    print(f"   - Identified positions with high idiosyncratic risk")
    print(f"   - These require specific information/edge to trade")
    print(f"   - Used matrix multiplication for efficient computation")

    print(f"\n2. Logging System:")
    print(f"   - Tracked all agent operations and costs")
    print(f"   - Exported {logger.stats['total_sessions']} session(s) for analysis")
    print(f"   - Ready for fine-tuning data collection")

    print(f"\n3. Reward Functions:")
    print(f"   - Evaluated {tracker.episodes[-1].episode_id if tracker.episodes else 'N/A'}")
    print(f"   - Multi-objective optimization ready")
    print(f"   - Training data exported for RLHF")

    print(f"\n4. MCP Server:")
    print(f"   - Exposed {len(server.list_tools())} financial analysis tools")
    print(f"   - Standardized interface for LLM integration")
    print(f"   - Ready for production deployment")

    print(f"\n{'Next Steps':->80}")
    print(f"  1. Deploy MCP server for agent access")
    print(f"  2. Collect more interaction data for fine-tuning")
    print(f"  3. Optimize reward functions based on outcomes")
    print(f"  4. Build strategies targeting idiosyncratic opportunities")

    print(f"\n{'='*80}\n")


if __name__ == "__main__":
    main()
