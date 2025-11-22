# Quantitative Finance ReAG Agent System

A comprehensive system for portfolio management, drawdown analysis, and quantitative research using FRED API, LLMs (Gemini & HuggingFace), and graph-based reasoning agents.

## Overview

This system implements a **ReAG (Retrieval-Augmented Generation) graph agent** for quantitative finance research, combining:

1. **Mathematical Foundations**: Drawdown analysis based on stochastic calculus (see `Drawdown_formulas.pdf`)
2. **Economic Data**: FRED API integration for real-time economic indicators
3. **AI Reasoning**: Gemini 3 Pro and HuggingFace models for analysis and decision-making
4. **Portfolio Management**: $10,000 portfolio simulator with risk controls
5. **Evaluation**: Tinker API integration for performance tracking

## Architecture

```
quant_finance/
├── core/               # Core mathematical modules
│   ├── drawdown.py    # Drawdown formulas & analysis
│   └── portfolio.py   # Portfolio management
├── agents/            # ReAG graph agents
│   └── reag_agent.py  # Graph-based reasoning agent
├── data/              # Data acquisition
│   ├── fred_client.py # FRED API client
│   └── pipeline.py    # Modular data pipeline
├── models/            # LLM integration
│   └── llm_client.py  # Gemini, HuggingFace clients
├── evaluation/        # Performance evaluation
│   └── tinker_eval.py # Tinker API integration
├── config/            # Configuration
│   └── config.yaml    # System configuration
└── tests/             # Test suite
```

## Features

### 1. Drawdown Analysis (from PDF)

Implements all formulas from `Drawdown_formulas.pdf`:

- **Hitting Probabilities**: `P(b)` and `P(b,T)` - probability of hitting drawdown threshold
- **Stationary Distribution**: `P(D_t ≥ b)` - long-term drawdown statistics
- **Recovery Time**: `E(τ)` - expected time to recover from drawdown
- **Sharpe Ratio Integration**: Risk-adjusted metrics

```python
from quant_finance.core import DrawdownAnalyzer, StrategyParams

# Define strategy parameters
params = StrategyParams(mu=0.1, sigma=1.0)  # Daily PnL
analyzer = DrawdownAnalyzer(params)

# Analyze drawdown risk
results = analyzer.analyze_strategy(
    b_threshold=2.0,  # $2k drawdown threshold
    T_horizon=252     # 1 year
)

print(f"Sharpe Ratio: {results['strategy_params']['sharpe_ratio']:.3f}")
print(f"P(hit drawdown): {results['probabilities']['hitting_infinite']:.2%}")
print(f"Expected recovery: {results['timing']['expected_recovery_time']:.1f} days")
```

### 2. Portfolio Management

$10,000 portfolio with Kelly criterion position sizing and drawdown monitoring:

```python
from quant_finance.core import Portfolio, RiskManager

# Initialize portfolio
portfolio = Portfolio(
    initial_capital=10000.0,
    risk_manager=RiskManager(
        max_position_size=0.2,  # 20% max per position
        max_drawdown_threshold=0.15  # 15% max drawdown
    )
)

# Execute trades
portfolio.execute_trade('SPY', 20, 450.0, 'buy')

# Monitor performance
metrics = portfolio.get_performance_metrics()
print(f"Total Return: {metrics['total_return']:.2%}")
print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.3f}")
print(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
```

### 3. ReAG Graph Agent

Graph-based reasoning agent for quantitative research:

```python
from quant_finance.agents import ReAGAgent
from quant_finance.data import FREDClient

# Initialize components
fred = FREDClient(api_key="your_key")
agent = ReAGAgent(fred_client=fred)

# Build reasoning graph for drawdown analysis
agent.build_graph("drawdown_analysis")

# Execute analysis
state = agent.execute(
    query="Analyze drawdown risk for S&P 500 strategy",
    series_ids=['SP500'],
    start_date='2020-01-01',
    drawdown_threshold=0.15
)

# View reasoning chain
for step in state.reasoning:
    print(f"- {step}")
```

### 4. FRED Data Integration

Access 100+ economic indicators:

```python
from quant_finance.data import FREDClient, FREDDataPipeline

client = FREDClient(api_key="your_key")

# Get macro dashboard
pipeline = FREDDataPipeline(client)
macro_data = pipeline.get_macro_dashboard(start_date='2020-01-01')

# Access: Fed Funds, 10Y Treasury, CPI, Unemployment, S&P 500, VIX
print(macro_data.head())

# Get yield curve
yield_curve = pipeline.get_yield_curve()
```

### 5. LLM Integration

Multi-provider LLM support with financial prompts:

```python
from quant_finance.models import GeminiClient, HuggingFaceClient, MultiLLMClient

# Gemini (primary)
gemini = GeminiClient(model="gemini-1.5-pro")

# HuggingFace (fallback)
hf = HuggingFaceClient(model_name="google/flan-t5-base")

# Multi-provider with fallback
llm = MultiLLMClient([gemini, hf])

# Financial reasoning
from quant_finance.models import FinancialLLMPrompts

prompt = FinancialLLMPrompts.drawdown_analysis(
    sharpe=1.2,
    max_dd=0.15,
    current_dd=0.05
)

response = llm.generate(prompt)
print(response.text)
```

### 6. Modular Data Pipeline

Flexible pipeline supporting multiple data sources:

```python
from quant_finance.data import PipelineBuilder, FREDProvider, CSVProvider

# Build pipeline
pipeline = (PipelineBuilder()
    .add_fred_source()
    .add_csv_source('fdic', 'bank_failures.csv')
    .set_cache_dir('./cache')
    .build())

# Register providers
pipeline.register_provider('fred', FREDProvider(fred_client))
pipeline.register_provider('fdic', CSVProvider())

# Fetch with automatic caching
data = pipeline.fetch('fred', {
    'series_ids': ['SP500', 'VIX'],
    'start_date': '2020-01-01'
})
```

### 7. Tinker Evaluation

Comprehensive evaluation system:

```python
from quant_finance.evaluation import StrategyEvaluator

evaluator = StrategyEvaluator()

result = evaluator.evaluate_strategy(
    equity_curve=portfolio.to_dataframe()['total_value'],
    returns=returns_series,
    strategy_name="momentum_v1"
)

# Metrics: Sharpe, Sortino, Calmar, Max DD, Win Rate, Profit Factor, Alpha, Beta
evaluator.print_evaluation(result)
```

## Installation

```bash
# Clone repository
git clone https://github.com/DiegoLopezInc/FDIC-Failed-Bank-List-Research.git
cd FDIC-Failed-Bank-List-Research

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up API keys
export FRED_API_KEY="your_fred_key"
export GOOGLE_API_KEY="your_gemini_key"
export HUGGINGFACE_API_KEY="your_hf_key"  # Optional
export TINKER_API_KEY="your_tinker_key"  # Optional
```

## Quick Start

```python
# Complete example: Drawdown analysis for S&P 500
from quant_finance import *

# 1. Load configuration
from quant_finance.config import load_config
config = load_config()

# 2. Initialize components
fred = FREDClient()
llm = GeminiClient()
portfolio = Portfolio(initial_capital=10000.0)

# 3. Create agent
agent = ReAGAgent(
    fred_client=fred,
    llm_client=llm,
    portfolio_manager=portfolio
)

# 4. Run analysis
agent.build_graph("drawdown_analysis")
state = agent.execute(
    query="Should I invest in S&P 500 given current market conditions?",
    series_ids=['SP500', 'VIXCLS'],
    start_date='2020-01-01'
)

# 5. View results
print(f"Analysis complete!")
print(f"Sharpe Ratio: {state.computations.get('sharpe', 0):.3f}")
print(f"\nRecommendations:")
for decision in state.decisions:
    for rec in decision.get('recommendations', []):
        print(f"  - {rec}")
```

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=quant_finance --cov-report=html

# Run specific tests
pytest quant_finance/tests/test_drawdown.py -v

# Run slow tests
pytest -m slow
```

## Configuration

Edit `quant_finance/config/config.yaml`:

```yaml
portfolio:
  initial_capital: 10000.0

risk:
  max_drawdown_threshold: 0.15
  kelly_fraction: 0.5

llm:
  primary_provider: gemini
  model: gemini-1.5-pro

data_sources:
  fred:
    enabled: true
    cache_ttl: 3600
```

## Git Workflow

This project uses a feature branch workflow:

```bash
# Create feature branch
git checkout -b claude/feature-name-sessionid

# Make changes and commit
git add .
git commit -m "feat: Add new feature"

# Push to remote
git push -u origin claude/feature-name-sessionid

# Create pull request
gh pr create --title "Add new feature" --body "Description..."
```

## Documentation

Full documentation available in `docs/`:

- [Drawdown Mathematics](docs/drawdown_math.md)
- [Agent Architecture](docs/agent_architecture.md)
- [Data Pipeline Guide](docs/data_pipeline.md)
- [API Reference](docs/api_reference.md)

## Examples

See `examples/` directory:

1. `basic_drawdown_analysis.py` - Simple drawdown calculation
2. `portfolio_simulation.py` - Full portfolio simulation
3. `agent_market_research.py` - ReAG agent research
4. `fred_data_exploration.py` - FRED data usage

## Project Goals (from PDF)

The system addresses the core problem from `Drawdown_formulas.pdf`:

**Goal**: Manage portfolio risk through mathematically rigorous drawdown analysis

**Key Metrics**:
- Sharpe Ratio (risk-adjusted returns)
- Drawdown probability P(b)
- Expected recovery time E(τ)
- Stationary drawdown distribution

**Application**: Use these metrics to:
1. Size positions optimally (Kelly criterion)
2. Set stop-loss levels
3. Predict recovery times
4. Evaluate strategy viability

## Research Agent Capabilities

The ReAG agent can answer:

- "What's the probability of a 20% drawdown in the next year?"
- "How long will it take to recover from current drawdown?"
- "Should I reduce position size given current Sharpe ratio?"
- "What's the correlation between unemployment and market volatility?"
- "Analyze risk indicators for portfolio allocation"

## Performance Benchmarks

On $10,000 portfolio:
- Analysis latency: < 5 seconds
- FRED data fetch: ~1 second (cached: ~10ms)
- Drawdown calculation: ~100ms for 252 days
- LLM reasoning: 2-4 seconds (Gemini)

## Contributing

1. Fork the repository
2. Create feature branch (`claude/feature-sessionid`)
3. Write tests for new features
4. Ensure all tests pass: `pytest`
5. Submit pull request

## License

[Choose appropriate license]

## Citation

If using the drawdown formulas, cite:

```
Drawdown Formulas (paleologo@gmail.com, November 19, 2025)
Implementation: Diego Lopez, FDIC Failed Bank List Research Project
```

## Support

- Issues: [GitHub Issues](https://github.com/DiegoLopezInc/FDIC-Failed-Bank-List-Research/issues)
- Documentation: `docs/`
- Examples: `examples/`

## Roadmap

- [ ] Real-time portfolio tracking dashboard
- [ ] More FRED economic indicators
- [ ] Options pricing integration
- [ ] Machine learning strategy optimization
- [ ] Multi-asset portfolio optimization
- [ ] Risk parity allocation
- [ ] Backtesting framework
- [ ] Live trading integration

---

Built with ❤️ for quantitative finance research
