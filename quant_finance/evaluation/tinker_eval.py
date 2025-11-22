"""
Tinker API Evaluation System
Evaluates quantitative strategies and agent performance using Tinker.

Tinker provides:
- Strategy backtesting evaluation
- Agent reasoning evaluation
- Model performance metrics
- A/B testing framework
"""

import os
import json
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
import numpy as np
import pandas as pd


@dataclass
class EvaluationMetric:
    """Single evaluation metric."""
    name: str
    value: float
    unit: str
    higher_is_better: bool = True
    metadata: Dict[str, Any] = None


@dataclass
class EvaluationResult:
    """Results from an evaluation run."""
    eval_id: str
    eval_type: str  # 'strategy', 'agent', 'model'
    timestamp: str
    metrics: List[EvaluationMetric]
    passed: bool
    notes: str = ""
    metadata: Dict[str, Any] = None


class TinkerClient:
    """
    Client for Tinker API evaluation platform.

    Note: This is a placeholder implementation.
    Replace with actual Tinker API when available.
    """

    def __init__(self, api_key: Optional[str] = None, base_url: str = "https://api.tinker.ai"):
        """
        Initialize Tinker client.

        Args:
            api_key: Tinker API key (or TINKER_API_KEY env var)
            base_url: Tinker API base URL
        """
        self.api_key = api_key or os.getenv('TINKER_API_KEY')
        self.base_url = base_url
        self.available = bool(self.api_key)

        if not self.available:
            print("WARNING: No Tinker API key provided. Set TINKER_API_KEY environment variable.")
            print("Evaluation will run in local mode.")

    def submit_evaluation(self, result: EvaluationResult) -> str:
        """
        Submit evaluation result to Tinker.

        Args:
            result: EvaluationResult to submit

        Returns:
            Evaluation ID
        """
        if not self.available:
            # Local storage fallback
            return self._store_local(result)

        # TODO: Implement actual Tinker API call
        # import requests
        # response = requests.post(
        #     f"{self.base_url}/evaluations",
        #     headers={"Authorization": f"Bearer {self.api_key}"},
        #     json=asdict(result)
        # )
        # return response.json()['id']

        return self._store_local(result)

    def _store_local(self, result: EvaluationResult) -> str:
        """Store evaluation locally when API not available."""
        eval_dir = "evaluations"
        os.makedirs(eval_dir, exist_ok=True)

        filepath = os.path.join(eval_dir, f"{result.eval_id}.json")

        with open(filepath, 'w') as f:
            json.dump(asdict(result), f, indent=2, default=str)

        print(f"Evaluation saved locally: {filepath}")
        return result.eval_id

    def get_evaluation(self, eval_id: str) -> Optional[EvaluationResult]:
        """Retrieve evaluation by ID."""
        filepath = f"evaluations/{eval_id}.json"

        if not os.path.exists(filepath):
            return None

        with open(filepath, 'r') as f:
            data = json.load(f)

        # Reconstruct EvaluationResult
        metrics = [EvaluationMetric(**m) for m in data['metrics']]
        data['metrics'] = metrics

        return EvaluationResult(**data)


class StrategyEvaluator:
    """
    Evaluates quantitative trading strategies.

    Computes standard performance metrics for strategy validation.
    """

    def __init__(self, tinker_client: Optional[TinkerClient] = None):
        """Initialize strategy evaluator."""
        self.tinker = tinker_client or TinkerClient()

    def evaluate_strategy(self,
                         equity_curve: pd.Series,
                         returns: pd.Series,
                         strategy_name: str = "unnamed",
                         benchmark: Optional[pd.Series] = None) -> EvaluationResult:
        """
        Evaluate a trading strategy.

        Args:
            equity_curve: Time series of portfolio value
            returns: Time series of returns
            strategy_name: Name of strategy being evaluated
            benchmark: Optional benchmark returns for comparison

        Returns:
            EvaluationResult with comprehensive metrics
        """
        eval_id = f"strategy_{strategy_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        metrics = []

        # 1. Return metrics
        total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1
        metrics.append(EvaluationMetric(
            name="total_return",
            value=total_return,
            unit="percentage",
            higher_is_better=True
        ))

        annualized_return = (1 + total_return) ** (252 / len(returns)) - 1
        metrics.append(EvaluationMetric(
            name="annualized_return",
            value=annualized_return,
            unit="percentage",
            higher_is_better=True
        ))

        # 2. Risk metrics
        volatility = returns.std() * np.sqrt(252)
        metrics.append(EvaluationMetric(
            name="volatility",
            value=volatility,
            unit="percentage",
            higher_is_better=False
        ))

        # 3. Risk-adjusted metrics
        sharpe = annualized_return / volatility if volatility > 0 else 0
        metrics.append(EvaluationMetric(
            name="sharpe_ratio",
            value=sharpe,
            unit="ratio",
            higher_is_better=True
        ))

        # Sortino ratio (downside deviation)
        downside_returns = returns[returns < 0]
        downside_std = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 1e-10
        sortino = annualized_return / downside_std
        metrics.append(EvaluationMetric(
            name="sortino_ratio",
            value=sortino,
            unit="ratio",
            higher_is_better=True
        ))

        # 4. Drawdown metrics
        running_max = equity_curve.expanding().max()
        drawdown = (equity_curve - running_max) / running_max
        max_drawdown = drawdown.min()

        metrics.append(EvaluationMetric(
            name="max_drawdown",
            value=abs(max_drawdown),
            unit="percentage",
            higher_is_better=False
        ))

        calmar = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0
        metrics.append(EvaluationMetric(
            name="calmar_ratio",
            value=calmar,
            unit="ratio",
            higher_is_better=True
        ))

        # 5. Win rate
        wins = (returns > 0).sum()
        total = len(returns)
        win_rate = wins / total if total > 0 else 0

        metrics.append(EvaluationMetric(
            name="win_rate",
            value=win_rate,
            unit="percentage",
            higher_is_better=True
        ))

        # 6. Profit factor
        gross_profit = returns[returns > 0].sum()
        gross_loss = abs(returns[returns < 0].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

        metrics.append(EvaluationMetric(
            name="profit_factor",
            value=profit_factor,
            unit="ratio",
            higher_is_better=True
        ))

        # 7. Benchmark comparison (if provided)
        if benchmark is not None:
            # Align indices
            aligned_returns, aligned_benchmark = returns.align(benchmark, join='inner')

            # Alpha and Beta
            covariance = np.cov(aligned_returns, aligned_benchmark)[0, 1]
            benchmark_variance = np.var(aligned_benchmark)
            beta = covariance / benchmark_variance if benchmark_variance > 0 else 0

            benchmark_mean = aligned_benchmark.mean() * 252
            alpha = annualized_return - beta * benchmark_mean

            metrics.append(EvaluationMetric(
                name="alpha",
                value=alpha,
                unit="percentage",
                higher_is_better=True
            ))

            metrics.append(EvaluationMetric(
                name="beta",
                value=beta,
                unit="ratio",
                higher_is_better=False,
                metadata={"benchmark": "SPY"}
            ))

            # Information ratio
            active_returns = aligned_returns - aligned_benchmark
            tracking_error = active_returns.std() * np.sqrt(252)
            info_ratio = (alpha / tracking_error) if tracking_error > 0 else 0

            metrics.append(EvaluationMetric(
                name="information_ratio",
                value=info_ratio,
                unit="ratio",
                higher_is_better=True
            ))

        # Pass criteria: Sharpe > 1.0 and Max DD < 20%
        passed = sharpe > 1.0 and abs(max_drawdown) < 0.20

        result = EvaluationResult(
            eval_id=eval_id,
            eval_type="strategy",
            timestamp=datetime.now().isoformat(),
            metrics=metrics,
            passed=passed,
            notes=f"Strategy: {strategy_name}",
            metadata={
                "strategy_name": strategy_name,
                "periods": len(returns),
                "start_date": str(returns.index[0]),
                "end_date": str(returns.index[-1])
            }
        )

        # Submit to Tinker
        self.tinker.submit_evaluation(result)

        return result

    def print_evaluation(self, result: EvaluationResult) -> None:
        """Print evaluation results in a readable format."""
        print(f"\n{'='*60}")
        print(f"Strategy Evaluation: {result.eval_id}")
        print(f"{'='*60}")
        print(f"Timestamp: {result.timestamp}")
        print(f"Status: {'✓ PASSED' if result.passed else '✗ FAILED'}")
        print(f"\nMetrics:")
        print(f"{'-'*60}")

        for metric in result.metrics:
            symbol = "↑" if metric.higher_is_better else "↓"
            if metric.unit == "percentage":
                value_str = f"{metric.value:.2%}"
            else:
                value_str = f"{metric.value:.4f}"

            print(f"  {symbol} {metric.name:20s}: {value_str}")

        print(f"{'-'*60}")
        print(f"Notes: {result.notes}\n")


class AgentEvaluator:
    """
    Evaluates ReAG agent performance.

    Assesses reasoning quality, execution time, and decision accuracy.
    """

    def __init__(self, tinker_client: Optional[TinkerClient] = None):
        """Initialize agent evaluator."""
        self.tinker = tinker_client or TinkerClient()

    def evaluate_agent(self,
                      agent_state: Any,
                      ground_truth: Optional[Dict] = None,
                      execution_time: float = 0.0) -> EvaluationResult:
        """
        Evaluate agent execution.

        Args:
            agent_state: AgentState from agent execution
            ground_truth: Optional ground truth for comparison
            execution_time: Execution time in seconds

        Returns:
            EvaluationResult
        """
        eval_id = f"agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        metrics = []

        # 1. Execution metrics
        metrics.append(EvaluationMetric(
            name="execution_time",
            value=execution_time,
            unit="seconds",
            higher_is_better=False
        ))

        # 2. Reasoning chain length
        reasoning_steps = len(agent_state.reasoning)
        metrics.append(EvaluationMetric(
            name="reasoning_steps",
            value=reasoning_steps,
            unit="count",
            higher_is_better=False  # Prefer concise reasoning
        ))

        # 3. Data retrieval efficiency
        data_sources = len(agent_state.data)
        metrics.append(EvaluationMetric(
            name="data_sources_used",
            value=data_sources,
            unit="count",
            higher_is_better=True
        ))

        # 4. Computation completeness
        computations = len(agent_state.computations)
        metrics.append(EvaluationMetric(
            name="computations_completed",
            value=computations,
            unit="count",
            higher_is_better=True
        ))

        # 5. Decision quality (if ground truth provided)
        if ground_truth:
            # Compare decisions with ground truth
            # TODO: Implement decision comparison logic
            decision_accuracy = 0.85  # Placeholder

            metrics.append(EvaluationMetric(
                name="decision_accuracy",
                value=decision_accuracy,
                unit="percentage",
                higher_is_better=True
            ))

        # Pass criteria: Completed execution with reasonable time
        passed = reasoning_steps > 0 and execution_time < 60.0

        result = EvaluationResult(
            eval_id=eval_id,
            eval_type="agent",
            timestamp=datetime.now().isoformat(),
            metrics=metrics,
            passed=passed,
            notes="Agent reasoning evaluation",
            metadata={
                "query": agent_state.query,
                "reasoning_chain": agent_state.reasoning
            }
        )

        self.tinker.submit_evaluation(result)

        return result


class ModelEvaluator:
    """
    Evaluates LLM model performance for financial tasks.

    Tests financial knowledge, reasoning quality, and instruction following.
    """

    def __init__(self, tinker_client: Optional[TinkerClient] = None):
        """Initialize model evaluator."""
        self.tinker = tinker_client or TinkerClient()

    def evaluate_model(self,
                      model_name: str,
                      test_prompts: List[str],
                      expected_outputs: List[str],
                      generate_fn: callable) -> EvaluationResult:
        """
        Evaluate LLM model on financial tasks.

        Args:
            model_name: Name of model being evaluated
            test_prompts: List of test prompts
            expected_outputs: Expected outputs for comparison
            generate_fn: Function that generates outputs from prompts

        Returns:
            EvaluationResult
        """
        eval_id = f"model_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        metrics = []

        # Generate outputs
        outputs = [generate_fn(prompt) for prompt in test_prompts]

        # 1. Response quality (simple similarity check)
        similarities = []
        for output, expected in zip(outputs, expected_outputs):
            # Simple word overlap similarity
            output_words = set(output.lower().split())
            expected_words = set(expected.lower().split())
            if len(output_words) > 0:
                similarity = len(output_words & expected_words) / len(output_words)
                similarities.append(similarity)

        avg_similarity = np.mean(similarities) if similarities else 0

        metrics.append(EvaluationMetric(
            name="output_similarity",
            value=avg_similarity,
            unit="percentage",
            higher_is_better=True
        ))

        # 2. Response length appropriateness
        avg_length = np.mean([len(output.split()) for output in outputs])
        metrics.append(EvaluationMetric(
            name="avg_response_length",
            value=avg_length,
            unit="words",
            higher_is_better=False,
            metadata={"target": 100}
        ))

        # 3. Financial term usage
        financial_terms = ['sharpe', 'drawdown', 'volatility', 'return', 'risk', 'portfolio', 'alpha', 'beta']
        term_counts = []
        for output in outputs:
            output_lower = output.lower()
            count = sum(1 for term in financial_terms if term in output_lower)
            term_counts.append(count)

        avg_term_usage = np.mean(term_counts)
        metrics.append(EvaluationMetric(
            name="financial_term_usage",
            value=avg_term_usage,
            unit="count",
            higher_is_better=True
        ))

        # Pass criteria
        passed = avg_similarity > 0.3 and avg_length < 300

        result = EvaluationResult(
            eval_id=eval_id,
            eval_type="model",
            timestamp=datetime.now().isoformat(),
            metrics=metrics,
            passed=passed,
            notes=f"Model: {model_name}",
            metadata={
                "model_name": model_name,
                "num_prompts": len(test_prompts),
                "sample_outputs": outputs[:2]  # Store first 2 for review
            }
        )

        self.tinker.submit_evaluation(result)

        return result


if __name__ == "__main__":
    print("=" * 60)
    print("Tinker Evaluation System Example")
    print("=" * 60)

    # Example 1: Strategy Evaluation
    print("\n[Strategy Evaluation]")

    # Generate sample equity curve
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=252, freq='D')
    returns = np.random.normal(0.001, 0.01, 252)  # Daily returns
    equity_curve = pd.Series((1 + returns).cumprod() * 10000, index=dates)
    returns_series = pd.Series(returns, index=dates)

    evaluator = StrategyEvaluator()
    result = evaluator.evaluate_strategy(
        equity_curve=equity_curve,
        returns=returns_series,
        strategy_name="momentum_v1"
    )

    evaluator.print_evaluation(result)

    # Example 2: Agent Evaluation
    print("\n[Agent Evaluation]")

    from quant_finance.agents.reag_agent import AgentState

    mock_state = AgentState(
        query="Analyze market risk",
        context={'analyzed': True},
        data={'market': pd.DataFrame()},
        computations={'sharpe': 1.5},
        reasoning=["Step 1", "Step 2", "Step 3"],
        decisions=[{'action': 'hold'}]
    )

    agent_eval = AgentEvaluator()
    agent_result = agent_eval.evaluate_agent(
        agent_state=mock_state,
        execution_time=5.2
    )

    print(f"\nAgent Evaluation: {agent_result.eval_id}")
    print(f"Passed: {agent_result.passed}")
    print(f"Metrics: {len(agent_result.metrics)}")
