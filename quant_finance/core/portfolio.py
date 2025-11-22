"""
Portfolio Management System
Manages a quantitative portfolio with drawdown monitoring and risk controls.

Designed for a $10,000 initial portfolio with modular strategy execution.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from quant_finance.core.drawdown import DrawdownAnalyzer, StrategyParams, calculate_drawdown_series


class PositionType(Enum):
    """Type of position."""
    LONG = "long"
    SHORT = "short"
    CASH = "cash"


@dataclass
class Position:
    """Represents a portfolio position."""
    symbol: str
    quantity: float
    entry_price: float
    entry_date: datetime
    position_type: PositionType
    metadata: Dict = field(default_factory=dict)

    @property
    def market_value(self) -> float:
        """Current market value (requires current price)."""
        return self.quantity * self.entry_price

    def pnl(self, current_price: float) -> float:
        """Calculate unrealized PnL."""
        if self.position_type == PositionType.LONG:
            return self.quantity * (current_price - self.entry_price)
        elif self.position_type == PositionType.SHORT:
            return self.quantity * (self.entry_price - current_price)
        return 0.0


@dataclass
class Trade:
    """Represents a trade execution."""
    timestamp: datetime
    symbol: str
    quantity: float
    price: float
    trade_type: str  # 'buy', 'sell'
    commission: float = 0.0
    metadata: Dict = field(default_factory=dict)


@dataclass
class PortfolioState:
    """Snapshot of portfolio state at a point in time."""
    timestamp: datetime
    cash: float
    positions: Dict[str, Position]
    total_value: float
    pnl: float
    drawdown: float
    sharpe_ratio: float


class RiskManager:
    """
    Risk management system with drawdown monitoring.

    Implements position sizing and risk limits based on drawdown analysis.
    """

    def __init__(self,
                 max_position_size: float = 0.2,  # 20% max per position
                 max_drawdown_threshold: float = 0.15,  # 15% max drawdown
                 kelly_fraction: float = 0.5):  # Half-Kelly for safety
        """
        Initialize risk manager.

        Args:
            max_position_size: Maximum position size as fraction of portfolio
            max_drawdown_threshold: Maximum acceptable drawdown
            kelly_fraction: Fraction of Kelly criterion to use
        """
        self.max_position_size = max_position_size
        self.max_drawdown_threshold = max_drawdown_threshold
        self.kelly_fraction = kelly_fraction

    def calculate_position_size(self,
                                portfolio_value: float,
                                win_rate: float,
                                win_loss_ratio: float,
                                current_drawdown: float = 0.0) -> float:
        """
        Calculate optimal position size using Kelly criterion with risk adjustments.

        Args:
            portfolio_value: Current portfolio value
            win_rate: Historical win rate (0 to 1)
            win_loss_ratio: Average win / average loss
            current_drawdown: Current drawdown level

        Returns:
            Position size in dollars
        """
        # Kelly criterion: f* = (p*b - q) / b
        # where p = win rate, q = 1-p, b = win/loss ratio
        if win_loss_ratio <= 0:
            return 0.0

        p = win_rate
        q = 1 - p
        b = win_loss_ratio

        kelly_f = (p * b - q) / b
        kelly_f = max(0, kelly_f)  # No negative sizing

        # Apply fractional Kelly for safety
        kelly_f *= self.kelly_fraction

        # Adjust for current drawdown (reduce size in drawdown)
        if current_drawdown > 0:
            drawdown_adjustment = 1 - (current_drawdown / self.max_drawdown_threshold)
            drawdown_adjustment = max(0.1, drawdown_adjustment)  # Minimum 10% size
            kelly_f *= drawdown_adjustment

        # Apply maximum position size limit
        kelly_f = min(kelly_f, self.max_position_size)

        return portfolio_value * kelly_f

    def check_drawdown_limit(self, current_drawdown: float) -> bool:
        """
        Check if current drawdown exceeds threshold.

        Args:
            current_drawdown: Current drawdown level

        Returns:
            True if within limits, False if exceeded
        """
        return current_drawdown < self.max_drawdown_threshold

    def calculate_stop_loss(self,
                           entry_price: float,
                           volatility: float,
                           atr_multiple: float = 2.0) -> float:
        """
        Calculate stop loss level based on volatility.

        Args:
            entry_price: Entry price of position
            volatility: Asset volatility (e.g., ATR)
            atr_multiple: Multiple of ATR for stop

        Returns:
            Stop loss price
        """
        return entry_price - (volatility * atr_multiple)


class Portfolio:
    """
    Portfolio management system for quantitative strategies.

    Manages $10,000 initial capital with risk controls and drawdown monitoring.
    """

    def __init__(self,
                 initial_capital: float = 10000.0,
                 risk_manager: Optional[RiskManager] = None):
        """
        Initialize portfolio.

        Args:
            initial_capital: Starting capital (default $10,000)
            risk_manager: Risk management system
        """
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.equity_curve: List[PortfolioState] = []
        self.risk_manager = risk_manager or RiskManager()

        # Performance tracking
        self.peak_value = initial_capital
        self.current_drawdown = 0.0
        self.max_drawdown = 0.0

        # Strategy parameters (updated from live trading)
        self.strategy_params: Optional[StrategyParams] = None
        self.drawdown_analyzer: Optional[DrawdownAnalyzer] = None

    @property
    def total_value(self) -> float:
        """Calculate total portfolio value."""
        positions_value = sum(pos.market_value for pos in self.positions.values())
        return self.cash + positions_value

    @property
    def total_pnl(self) -> float:
        """Calculate total PnL."""
        return self.total_value - self.initial_capital

    @property
    def total_return(self) -> float:
        """Calculate total return percentage."""
        return (self.total_value / self.initial_capital) - 1

    def update_drawdown(self) -> None:
        """Update drawdown metrics."""
        current_value = self.total_value

        # Update peak
        if current_value > self.peak_value:
            self.peak_value = current_value
            self.current_drawdown = 0.0
        else:
            # Calculate current drawdown
            self.current_drawdown = (self.peak_value - current_value) / self.peak_value

        # Update max drawdown
        self.max_drawdown = max(self.max_drawdown, self.current_drawdown)

    def execute_trade(self,
                     symbol: str,
                     quantity: float,
                     price: float,
                     trade_type: str,
                     commission: float = 0.0) -> bool:
        """
        Execute a trade.

        Args:
            symbol: Asset symbol
            quantity: Number of shares/units
            price: Execution price
            trade_type: 'buy' or 'sell'
            commission: Trading commission

        Returns:
            True if trade executed successfully
        """
        cost = quantity * price + commission

        if trade_type == 'buy':
            # Check if enough cash
            if cost > self.cash:
                print(f"Insufficient cash: need ${cost:.2f}, have ${self.cash:.2f}")
                return False

            # Create or update position
            if symbol in self.positions:
                # Average up position
                pos = self.positions[symbol]
                total_quantity = pos.quantity + quantity
                avg_price = (pos.entry_price * pos.quantity + price * quantity) / total_quantity
                pos.quantity = total_quantity
                pos.entry_price = avg_price
            else:
                # New position
                self.positions[symbol] = Position(
                    symbol=symbol,
                    quantity=quantity,
                    entry_price=price,
                    entry_date=datetime.now(),
                    position_type=PositionType.LONG
                )

            self.cash -= cost

        elif trade_type == 'sell':
            # Check if position exists
            if symbol not in self.positions:
                print(f"No position in {symbol} to sell")
                return False

            pos = self.positions[symbol]

            # Check if enough quantity
            if quantity > pos.quantity:
                print(f"Insufficient quantity: trying to sell {quantity}, have {pos.quantity}")
                return False

            # Update position
            if quantity == pos.quantity:
                # Close position
                del self.positions[symbol]
            else:
                # Reduce position
                pos.quantity -= quantity

            proceeds = quantity * price - commission
            self.cash += proceeds

        # Record trade
        trade = Trade(
            timestamp=datetime.now(),
            symbol=symbol,
            quantity=quantity,
            price=price,
            trade_type=trade_type,
            commission=commission
        )
        self.trades.append(trade)

        # Update drawdown
        self.update_drawdown()

        return True

    def calculate_strategy_params(self) -> StrategyParams:
        """
        Calculate strategy parameters from equity curve.

        Returns:
            StrategyParams with estimated μ and σ
        """
        if len(self.equity_curve) < 2:
            return StrategyParams(mu=0.001, sigma=0.01)

        # Extract equity values
        equity = np.array([state.total_value for state in self.equity_curve])

        # Calculate returns
        returns = np.diff(equity) / equity[:-1]

        if len(returns) == 0:
            return StrategyParams(mu=0.001, sigma=0.01)

        mu = np.mean(returns)
        sigma = np.std(returns)

        # Ensure positive drift for drawdown analysis
        mu = max(mu, 0.0001)
        sigma = max(sigma, 0.0001)

        self.strategy_params = StrategyParams(mu=mu, sigma=sigma)
        return self.strategy_params

    def analyze_drawdown_risk(self, threshold: float = 0.2) -> Dict:
        """
        Analyze drawdown risk using current strategy parameters.

        Args:
            threshold: Drawdown threshold to analyze

        Returns:
            Dictionary with drawdown analysis results
        """
        params = self.calculate_strategy_params()
        analyzer = DrawdownAnalyzer(params)
        self.drawdown_analyzer = analyzer

        return analyzer.analyze_strategy(threshold)

    def snapshot(self) -> PortfolioState:
        """
        Create snapshot of current portfolio state.

        Returns:
            PortfolioState object
        """
        params = self.calculate_strategy_params()

        state = PortfolioState(
            timestamp=datetime.now(),
            cash=self.cash,
            positions=self.positions.copy(),
            total_value=self.total_value,
            pnl=self.total_pnl,
            drawdown=self.current_drawdown,
            sharpe_ratio=params.sharpe_ratio()
        )

        self.equity_curve.append(state)
        return state

    def get_performance_metrics(self) -> Dict:
        """
        Calculate comprehensive performance metrics.

        Returns:
            Dictionary with performance metrics
        """
        if len(self.equity_curve) < 2:
            return {
                'total_return': self.total_return,
                'total_pnl': self.total_pnl,
                'current_drawdown': self.current_drawdown,
                'max_drawdown': self.max_drawdown,
            }

        # Extract equity curve
        equity = np.array([state.total_value for state in self.equity_curve])
        timestamps = [state.timestamp for state in self.equity_curve]

        # Calculate returns
        returns = np.diff(equity) / equity[:-1]

        # Calculate metrics
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252) if len(returns) > 0 else 0
        sortino = self._calculate_sortino(returns)
        calmar = self.total_return / self.max_drawdown if self.max_drawdown > 0 else 0

        # Win rate
        wins = np.sum(returns > 0)
        total_trades = len(returns)
        win_rate = wins / total_trades if total_trades > 0 else 0

        return {
            'total_return': self.total_return,
            'total_pnl': self.total_pnl,
            'current_value': self.total_value,
            'current_drawdown': self.current_drawdown,
            'max_drawdown': self.max_drawdown,
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'calmar_ratio': calmar,
            'win_rate': win_rate,
            'total_trades': len(self.trades),
            'positions_count': len(self.positions),
        }

    def _calculate_sortino(self, returns: np.ndarray) -> float:
        """Calculate Sortino ratio (downside deviation)."""
        if len(returns) == 0:
            return 0.0

        mean_return = np.mean(returns)
        downside_returns = returns[returns < 0]

        if len(downside_returns) == 0:
            return float('inf') if mean_return > 0 else 0.0

        downside_std = np.std(downside_returns)

        if downside_std == 0:
            return 0.0

        return mean_return / downside_std * np.sqrt(252)

    def to_dataframe(self) -> pd.DataFrame:
        """
        Export equity curve to DataFrame.

        Returns:
            DataFrame with portfolio history
        """
        if not self.equity_curve:
            return pd.DataFrame()

        data = []
        for state in self.equity_curve:
            data.append({
                'timestamp': state.timestamp,
                'total_value': state.total_value,
                'cash': state.cash,
                'pnl': state.pnl,
                'drawdown': state.drawdown,
                'sharpe_ratio': state.sharpe_ratio,
                'positions_count': len(state.positions)
            })

        return pd.DataFrame(data)


if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("Portfolio Management System Example")
    print("=" * 60)

    # Initialize portfolio with $10,000
    portfolio = Portfolio(initial_capital=10000.0)

    print(f"\nInitial Portfolio:")
    print(f"  Cash: ${portfolio.cash:,.2f}")
    print(f"  Total Value: ${portfolio.total_value:,.2f}")

    # Execute some trades
    print(f"\n{'='*60}")
    print("Executing Trades...")
    print(f"{'='*60}")

    # Buy SPY
    portfolio.execute_trade('SPY', 20, 450.0, 'buy', commission=1.0)
    print(f"Bought 20 SPY @ $450")
    portfolio.snapshot()

    # Buy QQQ
    portfolio.execute_trade('QQQ', 10, 380.0, 'sell', commission=1.0)
    print(f"Bought 10 QQQ @ $380")
    portfolio.snapshot()

    print(f"\nCurrent Portfolio:")
    print(f"  Cash: ${portfolio.cash:,.2f}")
    print(f"  Positions: {len(portfolio.positions)}")
    print(f"  Total Value: ${portfolio.total_value:,.2f}")
    print(f"  PnL: ${portfolio.total_pnl:,.2f}")
    print(f"  Return: {portfolio.total_return:.2%}")

    # Performance metrics
    print(f"\n{'='*60}")
    print("Performance Metrics")
    print(f"{'='*60}")
    metrics = portfolio.get_performance_metrics()
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")

    # Drawdown analysis
    print(f"\n{'='*60}")
    print("Drawdown Risk Analysis")
    print(f"{'='*60}")
    dd_analysis = portfolio.analyze_drawdown_risk(threshold=0.15)
    print(f"  Strategy Sharpe: {dd_analysis['strategy_params']['sharpe_ratio']:.3f}")
    print(f"  P(hit 15% DD): {dd_analysis['probabilities']['hitting_infinite']:.2%}")
