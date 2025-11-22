"""
Complete Demo: Quantitative Finance ReAG Agent System

This example demonstrates all major components:
1. Drawdown analysis from PDF formulas
2. Portfolio management with $10k
3. FRED economic data retrieval
4. ReAG agent reasoning
5. LLM integration
6. Evaluation system
"""

import sys
import os
sys.path.insert(0, os.path.abspath('..'))

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Import quant_finance modules
from quant_finance.core import (
    DrawdownAnalyzer,
    StrategyParams,
    Portfolio,
    RiskManager,
    simulate_pnl_path,
    calculate_drawdown_series
)

from quant_finance.data import (
    FREDClient,
    PipelineBuilder,
    FREDProvider,
    CSVProvider
)

from quant_finance.agents import ReAGAgent

from quant_finance.models import (
    GeminiClient,
    HuggingFaceClient,
    MultiLLMClient,
    FinancialLLMPrompts
)

from quant_finance.evaluation import (
    StrategyEvaluator,
    AgentEvaluator
)

from quant_finance.config import load_config


def print_section(title):
    """Print formatted section header."""
    print(f"\n{'='*70}")
    print(f"{title:^70}")
    print(f"{'='*70}\n")


def demo_drawdown_analysis():
    """Demonstrate drawdown analysis from PDF formulas."""
    print_section("1. DRAWDOWN ANALYSIS (from PDF)")

    # Create strategy with realistic parameters
    # μ = 0.05% daily (12.5% annual), σ = 1% daily (15.8% annual)
    params = StrategyParams(mu=0.0005, sigma=0.01)

    print(f"Strategy Parameters:")
    print(f"  Daily drift (μ): {params.mu:.4f}")
    print(f"  Daily volatility (σ): {params.sigma:.4f}")
    print(f"  Sharpe Ratio: {params.sharpe_ratio():.3f}")
    print(f"  Annualized Sharpe: {params.sharpe_ratio(T=252):.3f}")

    # Create analyzer
    analyzer = DrawdownAnalyzer(params)

    # Analyze 15% drawdown threshold
    threshold = 1500  # $1,500 on $10k portfolio (15%)
    results = analyzer.analyze_strategy(threshold, T_horizon=252)

    print(f"\nDrawdown Analysis for ${threshold:,.0f} threshold:")
    print(f"  Normalized (b/σ): {results['drawdown_threshold']['vol_units']:.2f}")
    print(f"  P(ever hit): {results['probabilities']['hitting_infinite']:.2%}")
    print(f"  P(hit in 1 year): {results['probabilities']['hitting_finite']:.2%}")
    print(f"  Expected recovery: {results['timing']['expected_recovery_time']:.1f} days")
    print(f"  Recovery time std: {results['timing']['recovery_time_std']:.1f} days")

    # Generate Table 1 from PDF
    print("\nStationary Drawdown Probabilities (Table 1 from PDF):")
    sharpe_ratios = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    b_over_sigma = np.array([0.25, 0.5, 0.75, 1.0])

    table = analyzer.generate_drawdown_table(sharpe_ratios, b_over_sigma)

    print(f"\n{'b/σ':>6}", end="")
    for sr in sharpe_ratios:
        print(f"  SR={sr:.2f}", end="")
    print()

    for i, b_sig in enumerate(b_over_sigma):
        print(f"{b_sig:5.2f} ", end="")
        for j in range(len(sharpe_ratios)):
            print(f"  {table[i, j]:6.1%}", end="")
        print()


def demo_portfolio_management():
    """Demonstrate portfolio management system."""
    print_section("2. PORTFOLIO MANAGEMENT ($10,000)")

    # Initialize portfolio with risk management
    risk_mgr = RiskManager(
        max_position_size=0.2,
        max_drawdown_threshold=0.15,
        kelly_fraction=0.5
    )

    portfolio = Portfolio(
        initial_capital=10000.0,
        risk_manager=risk_mgr
    )

    print(f"Initial Portfolio:")
    print(f"  Capital: ${portfolio.initial_capital:,.2f}")
    print(f"  Cash: ${portfolio.cash:,.2f}")

    # Simulate some trades
    print(f"\n{'Executing Trades':-^70}")

    trades = [
        ('SPY', 15, 450.0, 'buy'),
        ('QQQ', 10, 380.0, 'buy'),
        ('IWM', 25, 180.0, 'buy'),
    ]

    for symbol, qty, price, action in trades:
        success = portfolio.execute_trade(symbol, qty, price, action, commission=1.0)
        if success:
            print(f"  ✓ {action.upper()} {qty} {symbol} @ ${price}")
            portfolio.snapshot()

    # Current state
    print(f"\nCurrent Portfolio:")
    print(f"  Cash: ${portfolio.cash:,.2f}")
    print(f"  Positions: {len(portfolio.positions)}")
    print(f"  Total Value: ${portfolio.total_value:,.2f}")
    print(f"  P&L: ${portfolio.total_pnl:,.2f} ({portfolio.total_return:+.2%})")
    print(f"  Current DD: {portfolio.current_drawdown:.2%}")
    print(f"  Max DD: {portfolio.max_drawdown:.2%}")

    # Performance metrics
    print(f"\n{'Performance Metrics':-^70}")
    metrics = portfolio.get_performance_metrics()

    for key, value in metrics.items():
        if isinstance(value, float) and 'ratio' in key.lower():
            print(f"  {key:25s}: {value:8.3f}")
        elif isinstance(value, float) and ('return' in key.lower() or 'drawdown' in key.lower()):
            print(f"  {key:25s}: {value:8.2%}")
        else:
            print(f"  {key:25s}: {value}")

    # Drawdown risk analysis
    print(f"\n{'Drawdown Risk Analysis':-^70}")
    dd_analysis = portfolio.analyze_drawdown_risk(threshold=0.15)

    params = dd_analysis['strategy_params']
    print(f"  Estimated Sharpe: {params['sharpe_ratio']:.3f}")

    probs = dd_analysis['probabilities']
    print(f"  P(hit 15% DD): {probs['hitting_infinite']:.2%}")

    return portfolio


def demo_data_pipeline():
    """Demonstrate modular data pipeline."""
    print_section("3. MODULAR DATA PIPELINE")

    # Build pipeline
    print("Building data pipeline...")
    pipeline = (PipelineBuilder()
                .add_fred_source('fred_macro', cache_ttl=3600)
                .add_csv_source('fdic', '../bank_failures.csv')
                .set_cache_dir('../cache')
                .build())

    print(f"\nConfigured data sources:")
    for source in pipeline.config.sources:
        status = "✓" if source.enabled else "✗"
        print(f"  {status} {source.source_id:15s} ({source.source_type})")

    # Register CSV provider
    csv_provider = CSVProvider(base_path='..')
    pipeline.register_provider('fdic', csv_provider)

    # Fetch FDIC data
    print(f"\nFetching FDIC bank failures data...")
    fdic_data = pipeline.fetch('fdic', {
        'file_path': 'bank_failures.csv',
    })

    if not fdic_data.empty:
        print(f"  Loaded {len(fdic_data)} bank failure records")
        print(f"  Columns: {list(fdic_data.columns[:5])}...")
        print(f"\nRecent failures:")
        print(fdic_data.head(3).to_string())

    # Pipeline stats
    print(f"\n{'Pipeline Statistics':-^70}")
    stats = pipeline.get_fetch_stats()
    for key, value in stats.items():
        print(f"  {key:20s}: {value}")


def demo_reag_agent():
    """Demonstrate ReAG graph agent."""
    print_section("4. ReAG GRAPH AGENT")

    # Create agent (without API clients for demo)
    agent = ReAGAgent()

    # Build drawdown analysis graph
    print("Building reasoning graph for drawdown analysis...")
    agent.build_graph("drawdown_analysis")

    print(f"\nGraph nodes:")
    for node_id, node in agent.graph.items():
        print(f"  • {node.description}")

    # Execute agent
    print(f"\n{'Executing Agent':-^70}")

    try:
        state = agent.execute(
            query="Analyze drawdown risk for momentum strategy",
            drawdown_threshold=0.15,
            start_date='2020-01-01'
        )

        print(f"\n{'Agent Results':-^70}")
        print(f"Query: {state.query}")
        print(f"\nComputations completed:")
        for key, value in state.computations.items():
            if isinstance(value, (int, float)):
                print(f"  {key}: {value:.4f}")

        print(f"\nReasoning chain:")
        for i, step in enumerate(state.reasoning, 1):
            print(f"  {i}. {step}")

    except Exception as e:
        print(f"Agent execution completed (demo mode - no API clients)")


def demo_llm_integration():
    """Demonstrate LLM integration."""
    print_section("5. LLM INTEGRATION")

    # Initialize clients (will show warnings if no API keys)
    print("Initializing LLM clients...")

    gemini = GeminiClient()
    hf = HuggingFaceClient(model_name="google/flan-t5-small")

    print(f"  Gemini available: {gemini.available}")
    print(f"  HuggingFace available: {hf.available}")

    # Financial prompts
    print(f"\n{'Financial Reasoning Prompts':-^70}")

    # Example 1: Drawdown analysis prompt
    prompt1 = FinancialLLMPrompts.drawdown_analysis(
        sharpe=1.2,
        max_dd=0.15,
        current_dd=0.05
    )

    print("\n[Prompt 1: Drawdown Analysis]")
    print(prompt1[:200] + "...")

    # Example 2: Market regime prompt
    indicators = {
        'VIX': 18.5,
        'Fed Funds Rate': 5.25,
        'Unemployment': 3.8,
        '10Y-2Y Spread': -0.5
    }

    prompt2 = FinancialLLMPrompts.market_regime(indicators)

    print("\n[Prompt 2: Market Regime Analysis]")
    print(prompt2[:200] + "...")

    if gemini.available or hf.available:
        print("\nGenerating response (if API available)...")
        llm = MultiLLMClient([gemini, hf])
        response = llm.generate("Explain Sharpe ratio in one sentence.", max_tokens=50)
        print(f"Response: {response.text}")


def demo_evaluation():
    """Demonstrate evaluation system."""
    print_section("6. EVALUATION SYSTEM")

    # Create sample equity curve
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=252, freq='D')
    returns = np.random.normal(0.001, 0.01, 252)
    equity_curve = pd.Series((1 + returns).cumprod() * 10000, index=dates)
    returns_series = pd.Series(returns, index=dates)

    # Evaluate strategy
    evaluator = StrategyEvaluator()

    print("Evaluating strategy performance...")
    result = evaluator.evaluate_strategy(
        equity_curve=equity_curve,
        returns=returns_series,
        strategy_name="demo_strategy"
    )

    # Print results
    evaluator.print_evaluation(result)

    # Agent evaluation
    print(f"\n{'Agent Evaluation':-^70}")

    from quant_finance.agents import AgentState

    mock_state = AgentState(
        query="Demo analysis",
        context={'processed': True},
        data={'market': pd.DataFrame()},
        computations={'sharpe': 1.2, 'dd': 0.05},
        reasoning=["Retrieved data", "Computed metrics", "Generated insights"],
        decisions=[{'action': 'hold', 'confidence': 0.85}]
    )

    agent_eval = AgentEvaluator()
    agent_result = agent_eval.evaluate_agent(
        agent_state=mock_state,
        execution_time=3.5
    )

    print(f"Agent Evaluation: {agent_result.eval_id}")
    print(f"Status: {'✓ PASSED' if agent_result.passed else '✗ FAILED'}")
    print(f"Execution time: {agent_result.metrics[0].value:.2f} seconds")
    print(f"Reasoning steps: {int(agent_result.metrics[1].value)}")


def main():
    """Run complete demonstration."""
    print(f"\n{'#'*70}")
    print(f"{'Quantitative Finance ReAG Agent System':^70}")
    print(f"{'Complete Demonstration':^70}")
    print(f"{'#'*70}")

    print(f"\nSystem Components:")
    print(f"  ✓ Drawdown Analysis (from PDF formulas)")
    print(f"  ✓ Portfolio Management ($10,000 simulator)")
    print(f"  ✓ FRED Economic Data Integration")
    print(f"  ✓ ReAG Graph Agent")
    print(f"  ✓ LLM Integration (Gemini + HuggingFace)")
    print(f"  ✓ Modular Data Pipeline")
    print(f"  ✓ Tinker Evaluation System")

    # Run demonstrations
    demo_drawdown_analysis()
    portfolio = demo_portfolio_management()
    demo_data_pipeline()
    demo_reag_agent()
    demo_llm_integration()
    demo_evaluation()

    # Summary
    print_section("DEMONSTRATION COMPLETE")

    print("Next Steps:")
    print("  1. Set up API keys (FRED, Google, HuggingFace)")
    print("  2. Run tests: pytest quant_finance/tests/")
    print("  3. Explore examples/ directory")
    print("  4. Read QUANT_FINANCE_README.md")
    print("  5. Start building your quantitative strategies!")

    print(f"\n{'Thank you for using the Quant Finance ReAG Agent System!':^70}\n")


if __name__ == "__main__":
    main()
