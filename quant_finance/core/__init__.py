"""Core quantitative finance modules."""

from .drawdown import (
    DrawdownAnalyzer,
    StrategyParams,
    simulate_pnl_path,
    calculate_drawdown_series
)

from .portfolio import (
    Portfolio,
    Position,
    Trade,
    RiskManager,
    PortfolioState,
    PositionType
)

from .risk_decomposition import (
    FactorModel,
    IdiosyncraticRiskAnalyzer,
    FactorExposure,
    RiskDecomposition
)

from .logging_system import (
    AgentLogger,
    get_logger,
    log_agent_execution,
    LogEvent,
    AgentSession,
    EventType,
    LogLevel
)

from .reward_functions import (
    MultiObjectiveRewardFunction,
    RewardTracker,
    AccuracyReward,
    SharpeReward,
    DrawdownReward,
    EfficiencyReward,
    ReasoningQualityReward,
    PreferenceReward,
    RewardSignal,
    EpisodeReward,
    RewardType
)

__all__ = [
    # Drawdown analysis
    'DrawdownAnalyzer',
    'StrategyParams',
    'simulate_pnl_path',
    'calculate_drawdown_series',
    # Portfolio management
    'Portfolio',
    'Position',
    'Trade',
    'RiskManager',
    'PortfolioState',
    'PositionType',
    # Risk decomposition
    'FactorModel',
    'IdiosyncraticRiskAnalyzer',
    'FactorExposure',
    'RiskDecomposition',
    # Logging system
    'AgentLogger',
    'get_logger',
    'log_agent_execution',
    'LogEvent',
    'AgentSession',
    'EventType',
    'LogLevel',
    # Reward functions
    'MultiObjectiveRewardFunction',
    'RewardTracker',
    'AccuracyReward',
    'SharpeReward',
    'DrawdownReward',
    'EfficiencyReward',
    'ReasoningQualityReward',
    'PreferenceReward',
    'RewardSignal',
    'EpisodeReward',
    'RewardType',
]
