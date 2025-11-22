"""
Reward Function Framework for LLM Fine-Tuning

Implements reward functions for:
- RLHF (Reinforcement Learning from Human Feedback)
- Preference learning
- Outcome-based optimization
- Agent performance evaluation

Rewards optimize for:
- Prediction accuracy
- Decision quality
- Risk-adjusted returns
- Computational efficiency
- Reasoning quality
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Callable, Any
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod


class RewardType(Enum):
    """Types of reward signals."""
    ACCURACY = "accuracy"  # Prediction accuracy
    RETURN = "return"  # Financial return
    SHARPE = "sharpe"  # Risk-adjusted return
    DRAWDOWN = "drawdown"  # Drawdown performance
    EFFICIENCY = "efficiency"  # Computational efficiency
    REASONING = "reasoning"  # Reasoning quality
    PREFERENCE = "preference"  # Human preference


@dataclass
class RewardSignal:
    """Single reward signal."""
    reward_type: RewardType
    value: float  # Reward value (-inf to +inf)
    normalized_value: float  # Normalized to [0, 1] or [-1, 1]
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: Optional[str] = None

    @property
    def is_positive(self) -> bool:
        """Whether reward is positive."""
        return self.value > 0


@dataclass
class EpisodeReward:
    """Rewards for an entire episode (agent execution)."""
    episode_id: str
    signals: List[RewardSignal]
    total_reward: float
    weighted_reward: float
    success: bool
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_reward_by_type(self, reward_type: RewardType) -> Optional[RewardSignal]:
        """Get reward signal by type."""
        for signal in self.signals:
            if signal.reward_type == reward_type:
                return signal
        return None


class BaseRewardFunction(ABC):
    """Base class for reward functions."""

    def __init__(self, weight: float = 1.0, normalize: bool = True):
        """
        Initialize reward function.

        Args:
            weight: Weight for this reward in multi-objective setting
            normalize: Whether to normalize reward
        """
        self.weight = weight
        self.normalize = normalize

    @abstractmethod
    def compute(self, **kwargs) -> RewardSignal:
        """Compute reward signal."""
        pass

    def _normalize(self, value: float, min_val: float, max_val: float) -> float:
        """Normalize value to [0, 1]."""
        if max_val == min_val:
            return 0.5
        return (value - min_val) / (max_val - min_val)


class AccuracyReward(BaseRewardFunction):
    """
    Reward based on prediction accuracy.

    Measures how accurately the agent predicts outcomes.
    """

    def compute(self,
                predictions: np.ndarray,
                actuals: np.ndarray,
                **kwargs) -> RewardSignal:
        """
        Compute accuracy reward.

        Args:
            predictions: Predicted values
            actuals: Actual values

        Returns:
            RewardSignal
        """
        # Mean absolute percentage error
        mape = np.mean(np.abs((actuals - predictions) / actuals))

        # Convert to reward (lower MAPE = higher reward)
        accuracy = 1 - min(mape, 1.0)

        return RewardSignal(
            reward_type=RewardType.ACCURACY,
            value=accuracy,
            normalized_value=accuracy,
            metadata={
                'mape': mape,
                'rmse': np.sqrt(np.mean((actuals - predictions) ** 2)),
                'n_samples': len(predictions)
            }
        )


class SharpeReward(BaseRewardFunction):
    """
    Reward based on Sharpe ratio.

    Optimizes for risk-adjusted returns.
    """

    def compute(self,
                returns: np.ndarray,
                risk_free_rate: float = 0.0,
                **kwargs) -> RewardSignal:
        """
        Compute Sharpe ratio reward.

        Args:
            returns: Array of returns
            risk_free_rate: Risk-free rate

        Returns:
            RewardSignal
        """
        if len(returns) < 2:
            return RewardSignal(
                reward_type=RewardType.SHARPE,
                value=0.0,
                normalized_value=0.0
            )

        mean_return = np.mean(returns) - risk_free_rate
        std_return = np.std(returns)

        sharpe = mean_return / std_return if std_return > 0 else 0.0

        # Normalize Sharpe (typical range: -2 to 4)
        normalized = self._normalize(sharpe, -2.0, 4.0)

        return RewardSignal(
            reward_type=RewardType.SHARPE,
            value=sharpe,
            normalized_value=normalized,
            metadata={
                'mean_return': mean_return,
                'std_return': std_return,
                'annualized_sharpe': sharpe * np.sqrt(252)
            }
        )


class DrawdownReward(BaseRewardFunction):
    """
    Reward based on drawdown performance.

    Penalizes large drawdowns.
    """

    def compute(self,
                equity_curve: np.ndarray,
                max_acceptable_dd: float = 0.20,
                **kwargs) -> RewardSignal:
        """
        Compute drawdown reward.

        Args:
            equity_curve: Portfolio equity curve
            max_acceptable_dd: Maximum acceptable drawdown

        Returns:
            RewardSignal
        """
        # Calculate drawdown series
        running_max = np.maximum.accumulate(equity_curve)
        drawdown = (running_max - equity_curve) / running_max

        max_dd = np.max(drawdown)

        # Reward: exponentially penalize drawdowns exceeding threshold
        if max_dd <= max_acceptable_dd:
            reward = 1.0 - (max_dd / max_acceptable_dd)
        else:
            # Exponential penalty for excessive drawdown
            excess = max_dd - max_acceptable_dd
            reward = -excess * 5.0  # Strong penalty

        normalized = self._normalize(reward, -1.0, 1.0)

        return RewardSignal(
            reward_type=RewardType.DRAWDOWN,
            value=reward,
            normalized_value=normalized,
            metadata={
                'max_drawdown': max_dd,
                'avg_drawdown': np.mean(drawdown),
                'drawdown_duration': len(drawdown[drawdown > 0]),
                'threshold': max_acceptable_dd
            }
        )


class EfficiencyReward(BaseRewardFunction):
    """
    Reward based on computational efficiency.

    Optimizes for:
    - Low latency
    - Few LLM calls
    - Minimal token usage
    """

    def compute(self,
                execution_time_ms: float,
                llm_calls: int,
                total_tokens: int,
                target_time_ms: float = 5000.0,
                target_tokens: int = 2000,
                **kwargs) -> RewardSignal:
        """
        Compute efficiency reward.

        Args:
            execution_time_ms: Execution time in milliseconds
            llm_calls: Number of LLM calls
            total_tokens: Total tokens used
            target_time_ms: Target execution time
            target_tokens: Target token usage

        Returns:
            RewardSignal
        """
        # Time efficiency (exponential decay)
        time_efficiency = np.exp(-execution_time_ms / target_time_ms)

        # Token efficiency
        token_efficiency = np.exp(-total_tokens / target_tokens)

        # Call efficiency (prefer fewer calls)
        call_penalty = llm_calls * 0.1  # 10% penalty per call

        # Combined efficiency
        efficiency = (time_efficiency + token_efficiency) / 2 - call_penalty

        normalized = max(0, min(1, efficiency))

        return RewardSignal(
            reward_type=RewardType.EFFICIENCY,
            value=efficiency,
            normalized_value=normalized,
            metadata={
                'execution_time_ms': execution_time_ms,
                'llm_calls': llm_calls,
                'total_tokens': total_tokens,
                'time_efficiency': time_efficiency,
                'token_efficiency': token_efficiency
            }
        )


class ReasoningQualityReward(BaseRewardFunction):
    """
    Reward based on reasoning quality.

    Evaluates:
    - Logical consistency
    - Completeness
    - Relevance
    """

    def compute(self,
                reasoning_steps: List[str],
                ground_truth_steps: Optional[List[str]] = None,
                min_steps: int = 3,
                max_steps: int = 10,
                **kwargs) -> RewardSignal:
        """
        Compute reasoning quality reward.

        Args:
            reasoning_steps: List of reasoning steps
            ground_truth_steps: Optional ground truth steps
            min_steps: Minimum number of steps
            max_steps: Maximum number of steps

        Returns:
            RewardSignal
        """
        n_steps = len(reasoning_steps)

        # Completeness: penalize too few or too many steps
        if n_steps < min_steps:
            completeness = n_steps / min_steps
        elif n_steps > max_steps:
            completeness = max_steps / n_steps
        else:
            completeness = 1.0

        # Consistency: check for contradictions (simple heuristic)
        consistency = 1.0  # Would need NLP analysis for real implementation

        # Relevance (if ground truth provided)
        relevance = 1.0
        if ground_truth_steps:
            # Simple overlap metric
            overlap = len(set(reasoning_steps) & set(ground_truth_steps))
            relevance = overlap / len(ground_truth_steps)

        # Combined reward
        reward = (completeness + consistency + relevance) / 3

        return RewardSignal(
            reward_type=RewardType.REASONING,
            value=reward,
            normalized_value=reward,
            metadata={
                'n_steps': n_steps,
                'completeness': completeness,
                'consistency': consistency,
                'relevance': relevance
            }
        )


class PreferenceReward(BaseRewardFunction):
    """
    Reward based on human preferences.

    For RLHF-style training.
    """

    def compute(self,
                response_a: str,
                response_b: str,
                preference: str,  # 'a', 'b', or 'neutral'
                confidence: float = 1.0,
                **kwargs) -> RewardSignal:
        """
        Compute preference reward.

        Args:
            response_a: First response
            response_b: Second response
            preference: Which was preferred ('a', 'b', or 'neutral')
            confidence: Confidence in preference (0-1)

        Returns:
            RewardSignal
        """
        if preference == 'a':
            reward = confidence
        elif preference == 'b':
            reward = -confidence
        else:  # neutral
            reward = 0.0

        normalized = (reward + 1) / 2  # Map to [0, 1]

        return RewardSignal(
            reward_type=RewardType.PREFERENCE,
            value=reward,
            normalized_value=normalized,
            metadata={
                'preference': preference,
                'confidence': confidence
            }
        )


class MultiObjectiveRewardFunction:
    """
    Combines multiple reward functions with weights.

    Optimizes for multiple objectives simultaneously.
    """

    def __init__(self, reward_functions: Dict[str, Tuple[BaseRewardFunction, float]]):
        """
        Initialize multi-objective reward function.

        Args:
            reward_functions: Dict of {name: (reward_func, weight)}
        """
        self.reward_functions = reward_functions

        # Normalize weights
        total_weight = sum(weight for _, weight in reward_functions.values())
        self.normalized_weights = {
            name: weight / total_weight
            for name, (_, weight) in reward_functions.items()
        }

    def compute(self, **kwargs) -> EpisodeReward:
        """
        Compute multi-objective reward.

        Args:
            **kwargs: Arguments for individual reward functions

        Returns:
            EpisodeReward
        """
        signals = []
        total_reward = 0.0
        weighted_reward = 0.0

        for name, (reward_func, weight) in self.reward_functions.items():
            try:
                signal = reward_func.compute(**kwargs)
                signals.append(signal)

                total_reward += signal.value
                weighted_reward += signal.normalized_value * self.normalized_weights[name]

            except Exception as e:
                print(f"Warning: Error computing {name} reward: {e}")

        # Determine success (all rewards positive)
        success = all(s.value > 0 for s in signals)

        return EpisodeReward(
            episode_id=kwargs.get('episode_id', 'unknown'),
            signals=signals,
            total_reward=total_reward,
            weighted_reward=weighted_reward,
            success=success,
            metadata=kwargs.get('metadata', {})
        )


class RewardTracker:
    """
    Tracks rewards across episodes for analysis and optimization.
    """

    def __init__(self):
        """Initialize reward tracker."""
        self.episodes: List[EpisodeReward] = []
        self.reward_history: Dict[RewardType, List[float]] = {}

    def add_episode(self, episode: EpisodeReward):
        """Add episode reward."""
        self.episodes.append(episode)

        # Update history by reward type
        for signal in episode.signals:
            if signal.reward_type not in self.reward_history:
                self.reward_history[signal.reward_type] = []
            self.reward_history[signal.reward_type].append(signal.normalized_value)

    def get_statistics(self) -> Dict:
        """Get reward statistics."""
        if not self.episodes:
            return {}

        stats = {
            'total_episodes': len(self.episodes),
            'success_rate': sum(e.success for e in self.episodes) / len(self.episodes),
            'avg_total_reward': np.mean([e.total_reward for e in self.episodes]),
            'avg_weighted_reward': np.mean([e.weighted_reward for e in self.episodes]),
        }

        # Stats by reward type
        for reward_type, history in self.reward_history.items():
            stats[f'{reward_type.value}_mean'] = np.mean(history)
            stats[f'{reward_type.value}_std'] = np.std(history)
            stats[f'{reward_type.value}_trend'] = self._calculate_trend(history)

        return stats

    def _calculate_trend(self, values: List[float], window: int = 10) -> float:
        """Calculate trend (positive = improving, negative = worsening)."""
        if len(values) < window * 2:
            return 0.0

        recent = np.mean(values[-window:])
        previous = np.mean(values[-window*2:-window])

        return (recent - previous) / previous if previous != 0 else 0.0

    def export_for_training(self, output_file: str):
        """
        Export reward data for training.

        Args:
            output_file: Output file path
        """
        import json

        data = []
        for episode in self.episodes:
            episode_data = {
                'episode_id': episode.episode_id,
                'total_reward': episode.total_reward,
                'weighted_reward': episode.weighted_reward,
                'success': episode.success,
                'rewards': {
                    s.reward_type.value: {
                        'value': s.value,
                        'normalized': s.normalized_value,
                        'metadata': s.metadata
                    }
                    for s in episode.signals
                },
                'metadata': episode.metadata
            }
            data.append(episode_data)

        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2, default=str)

        print(f"Exported {len(data)} episodes to {output_file}")


if __name__ == "__main__":
    print("=" * 70)
    print("Reward Function Framework Example")
    print("=" * 70)

    # Example 1: Sharpe Ratio Reward
    print("\n[Sharpe Ratio Reward]")
    returns = np.random.randn(252) * 0.01 + 0.0005  # Daily returns
    sharpe_reward = SharpeReward()
    signal = sharpe_reward.compute(returns=returns)

    print(f"Sharpe Ratio: {signal.value:.3f}")
    print(f"Normalized Reward: {signal.normalized_value:.3f}")
    print(f"Metadata: {signal.metadata}")

    # Example 2: Drawdown Reward
    print("\n[Drawdown Reward]")
    equity = (1 + returns).cumprod() * 10000
    dd_reward = DrawdownReward()
    signal = dd_reward.compute(equity_curve=equity, max_acceptable_dd=0.15)

    print(f"Drawdown Reward: {signal.value:.3f}")
    print(f"Normalized: {signal.normalized_value:.3f}")
    print(f"Max DD: {signal.metadata['max_drawdown']:.2%}")

    # Example 3: Multi-Objective Reward
    print("\n[Multi-Objective Reward]")

    multi_reward = MultiObjectiveRewardFunction({
        'sharpe': (SharpeReward(), 0.4),
        'drawdown': (DrawdownReward(), 0.3),
        'efficiency': (EfficiencyReward(), 0.2),
        'reasoning': (ReasoningQualityReward(), 0.1)
    })

    episode = multi_reward.compute(
        episode_id="test_001",
        returns=returns,
        equity_curve=equity,
        execution_time_ms=3500,
        llm_calls=2,
        total_tokens=1500,
        reasoning_steps=["Step 1", "Step 2", "Step 3", "Step 4"]
    )

    print(f"\nEpisode: {episode.episode_id}")
    print(f"Success: {episode.success}")
    print(f"Total Reward: {episode.total_reward:.3f}")
    print(f"Weighted Reward: {episode.weighted_reward:.3f}")

    print(f"\nIndividual Rewards:")
    for signal in episode.signals:
        print(f"  {signal.reward_type.value:15s}: {signal.normalized_value:.3f}")

    # Example 4: Reward Tracker
    print("\n[Reward Tracker]")
    tracker = RewardTracker()

    # Simulate multiple episodes
    for i in range(10):
        returns_sim = np.random.randn(252) * 0.01 + 0.0005
        equity_sim = (1 + returns_sim).cumprod() * 10000

        episode_sim = multi_reward.compute(
            episode_id=f"episode_{i:03d}",
            returns=returns_sim,
            equity_curve=equity_sim,
            execution_time_ms=np.random.uniform(2000, 5000),
            llm_calls=np.random.randint(1, 4),
            total_tokens=np.random.randint(1000, 3000),
            reasoning_steps=["Step"] * np.random.randint(3, 8)
        )

        tracker.add_episode(episode_sim)

    # Get statistics
    stats = tracker.get_statistics()
    print(f"\nTracker Statistics ({stats['total_episodes']} episodes):")
    print(f"  Success Rate: {stats['success_rate']:.1%}")
    print(f"  Avg Weighted Reward: {stats['avg_weighted_reward']:.3f}")

    # Export for training
    tracker.export_for_training("logs/reward_data.json")

    print("\n" + "=" * 70)
    print("Reward framework demonstration complete!")
    print("=" * 70)
