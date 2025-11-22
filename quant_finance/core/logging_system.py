"""
Comprehensive Logging System for Agent Usage Tracking

Tracks:
- Agent executions and reasoning steps
- LLM API calls and token usage
- Data retrievals and sources
- Computational operations
- Errors and warnings
- Performance metrics

Enables:
- Usage analytics
- Cost tracking
- Performance optimization
- Model fine-tuning data collection
- Debugging and auditing
"""

import logging
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, asdict, field
from enum import Enum
import hashlib
import threading
from collections import defaultdict


class LogLevel(Enum):
    """Log levels for different event types."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class EventType(Enum):
    """Types of events to log."""
    AGENT_START = "agent_start"
    AGENT_END = "agent_end"
    AGENT_NODE = "agent_node"
    LLM_CALL = "llm_call"
    DATA_FETCH = "data_fetch"
    COMPUTATION = "computation"
    ERROR = "error"
    DECISION = "decision"
    EVALUATION = "evaluation"


@dataclass
class LogEvent:
    """Single log event."""
    timestamp: str
    event_type: EventType
    level: LogLevel
    message: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    session_id: Optional[str] = None
    agent_id: Optional[str] = None
    node_id: Optional[str] = None
    duration_ms: Optional[float] = None

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        d = asdict(self)
        d['event_type'] = self.event_type.value
        d['level'] = self.level.value
        return d


@dataclass
class AgentSession:
    """Tracking for an agent execution session."""
    session_id: str
    agent_type: str
    query: str
    start_time: str
    end_time: Optional[str] = None
    events: List[LogEvent] = field(default_factory=list)
    llm_calls: int = 0
    total_tokens: int = 0
    data_fetches: int = 0
    computations: int = 0
    errors: int = 0
    final_state: Optional[Dict] = None
    cost_usd: float = 0.0

    @property
    def duration_seconds(self) -> Optional[float]:
        """Calculate session duration."""
        if self.end_time is None:
            return None
        start = datetime.fromisoformat(self.start_time)
        end = datetime.fromisoformat(self.end_time)
        return (end - start).total_seconds()


class AgentLogger:
    """
    Centralized logging system for agent activities.

    Provides structured logging with:
    - Multiple output formats (JSON, CSV, database)
    - Session tracking
    - Performance metrics
    - Cost tracking
    - Thread-safe operations
    """

    def __init__(self,
                 log_dir: str = "logs",
                 enable_console: bool = True,
                 enable_file: bool = True,
                 enable_json: bool = True):
        """
        Initialize logger.

        Args:
            log_dir: Directory for log files
            enable_console: Enable console logging
            enable_file: Enable file logging
            enable_json: Enable structured JSON logs
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.enable_console = enable_console
        self.enable_file = enable_file
        self.enable_json = enable_json

        # Thread-safe session tracking
        self._lock = threading.Lock()
        self.sessions: Dict[str, AgentSession] = {}
        self.current_session: Optional[str] = None

        # Usage statistics
        self.stats = {
            'total_sessions': 0,
            'total_llm_calls': 0,
            'total_tokens': 0,
            'total_cost_usd': 0.0,
            'total_data_fetches': 0,
            'total_errors': 0,
        }

        # Initialize Python logger
        self._init_python_logger()

    def _init_python_logger(self):
        """Initialize Python logging."""
        self.logger = logging.getLogger('quant_finance')
        self.logger.setLevel(logging.DEBUG)

        # Console handler
        if self.enable_console:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            console_format = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            console_handler.setFormatter(console_format)
            self.logger.addHandler(console_handler)

        # File handler
        if self.enable_file:
            file_handler = logging.FileHandler(
                self.log_dir / 'quant_finance.log'
            )
            file_handler.setLevel(logging.DEBUG)
            file_format = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            file_handler.setFormatter(file_format)
            self.logger.addHandler(file_handler)

    def start_session(self,
                     agent_type: str,
                     query: str,
                     metadata: Optional[Dict] = None) -> str:
        """
        Start new agent session.

        Args:
            agent_type: Type of agent
            query: User query
            metadata: Additional metadata

        Returns:
            Session ID
        """
        with self._lock:
            # Generate session ID
            session_id = self._generate_session_id(agent_type, query)

            # Create session
            session = AgentSession(
                session_id=session_id,
                agent_type=agent_type,
                query=query,
                start_time=datetime.now().isoformat()
            )

            self.sessions[session_id] = session
            self.current_session = session_id
            self.stats['total_sessions'] += 1

            # Log event
            event = LogEvent(
                timestamp=datetime.now().isoformat(),
                event_type=EventType.AGENT_START,
                level=LogLevel.INFO,
                message=f"Started {agent_type} session",
                metadata=metadata or {},
                session_id=session_id
            )

            self._log_event(event, session_id)

            self.logger.info(f"Session {session_id} started: {agent_type}")

            return session_id

    def end_session(self,
                   session_id: str,
                   final_state: Optional[Dict] = None,
                   success: bool = True):
        """
        End agent session.

        Args:
            session_id: Session identifier
            final_state: Final state of agent
            success: Whether session completed successfully
        """
        with self._lock:
            if session_id not in self.sessions:
                self.logger.warning(f"Session {session_id} not found")
                return

            session = self.sessions[session_id]
            session.end_time = datetime.now().isoformat()
            session.final_state = final_state

            # Log event
            event = LogEvent(
                timestamp=datetime.now().isoformat(),
                event_type=EventType.AGENT_END,
                level=LogLevel.INFO if success else LogLevel.WARNING,
                message=f"Ended {session.agent_type} session",
                metadata={
                    'success': success,
                    'duration_seconds': session.duration_seconds,
                    'llm_calls': session.llm_calls,
                    'total_tokens': session.total_tokens
                },
                session_id=session_id
            )

            self._log_event(event, session_id)

            # Save session to JSON
            if self.enable_json:
                self._save_session_json(session)

            self.logger.info(
                f"Session {session_id} ended: "
                f"{session.duration_seconds:.2f}s, "
                f"{session.llm_calls} LLM calls, "
                f"{session.total_tokens} tokens"
            )

            # Clear current session if it's this one
            if self.current_session == session_id:
                self.current_session = None

    def log_llm_call(self,
                    session_id: str,
                    model: str,
                    prompt_tokens: int,
                    completion_tokens: int,
                    cost_usd: float = 0.0,
                    latency_ms: float = 0.0,
                    metadata: Optional[Dict] = None):
        """
        Log LLM API call.

        Args:
            session_id: Session identifier
            model: Model name
            prompt_tokens: Input tokens
            completion_tokens: Output tokens
            cost_usd: Cost in USD
            latency_ms: Latency in milliseconds
            metadata: Additional metadata
        """
        with self._lock:
            if session_id not in self.sessions:
                return

            session = self.sessions[session_id]
            total_tokens = prompt_tokens + completion_tokens

            session.llm_calls += 1
            session.total_tokens += total_tokens
            session.cost_usd += cost_usd

            # Update global stats
            self.stats['total_llm_calls'] += 1
            self.stats['total_tokens'] += total_tokens
            self.stats['total_cost_usd'] += cost_usd

            # Log event
            event = LogEvent(
                timestamp=datetime.now().isoformat(),
                event_type=EventType.LLM_CALL,
                level=LogLevel.DEBUG,
                message=f"LLM call to {model}",
                metadata={
                    'model': model,
                    'prompt_tokens': prompt_tokens,
                    'completion_tokens': completion_tokens,
                    'total_tokens': total_tokens,
                    'cost_usd': cost_usd,
                    'latency_ms': latency_ms,
                    **(metadata or {})
                },
                session_id=session_id,
                duration_ms=latency_ms
            )

            self._log_event(event, session_id)

    def log_data_fetch(self,
                      session_id: str,
                      source: str,
                      query: Dict,
                      rows_fetched: int,
                      cached: bool = False,
                      latency_ms: float = 0.0):
        """
        Log data retrieval.

        Args:
            session_id: Session identifier
            source: Data source
            query: Query parameters
            rows_fetched: Number of rows fetched
            cached: Whether data was from cache
            latency_ms: Latency in milliseconds
        """
        with self._lock:
            if session_id not in self.sessions:
                return

            session = self.sessions[session_id]
            session.data_fetches += 1

            self.stats['total_data_fetches'] += 1

            # Log event
            event = LogEvent(
                timestamp=datetime.now().isoformat(),
                event_type=EventType.DATA_FETCH,
                level=LogLevel.DEBUG,
                message=f"Data fetch from {source}",
                metadata={
                    'source': source,
                    'query': query,
                    'rows_fetched': rows_fetched,
                    'cached': cached,
                    'latency_ms': latency_ms
                },
                session_id=session_id,
                duration_ms=latency_ms
            )

            self._log_event(event, session_id)

    def log_node_execution(self,
                          session_id: str,
                          node_id: str,
                          node_type: str,
                          duration_ms: float,
                          success: bool = True,
                          metadata: Optional[Dict] = None):
        """
        Log agent node execution.

        Args:
            session_id: Session identifier
            node_id: Node identifier
            node_type: Type of node
            duration_ms: Execution time
            success: Whether execution succeeded
            metadata: Additional metadata
        """
        with self._lock:
            if session_id not in self.sessions:
                return

            session = self.sessions[session_id]
            session.computations += 1

            # Log event
            event = LogEvent(
                timestamp=datetime.now().isoformat(),
                event_type=EventType.AGENT_NODE,
                level=LogLevel.INFO if success else LogLevel.WARNING,
                message=f"Node {node_id} ({node_type}) execution",
                metadata={
                    'node_type': node_type,
                    'success': success,
                    **(metadata or {})
                },
                session_id=session_id,
                node_id=node_id,
                duration_ms=duration_ms
            )

            self._log_event(event, session_id)

    def log_error(self,
                 session_id: str,
                 error_type: str,
                 error_message: str,
                 stack_trace: Optional[str] = None):
        """
        Log error.

        Args:
            session_id: Session identifier
            error_type: Type of error
            error_message: Error message
            stack_trace: Optional stack trace
        """
        with self._lock:
            if session_id in self.sessions:
                session = self.sessions[session_id]
                session.errors += 1

            self.stats['total_errors'] += 1

            # Log event
            event = LogEvent(
                timestamp=datetime.now().isoformat(),
                event_type=EventType.ERROR,
                level=LogLevel.ERROR,
                message=error_message,
                metadata={
                    'error_type': error_type,
                    'stack_trace': stack_trace
                },
                session_id=session_id
            )

            self._log_event(event, session_id)

            self.logger.error(f"Error in session {session_id}: {error_message}")

    def _log_event(self, event: LogEvent, session_id: str):
        """Log event to session."""
        if session_id in self.sessions:
            self.sessions[session_id].events.append(event)

    def _generate_session_id(self, agent_type: str, query: str) -> str:
        """Generate unique session ID."""
        timestamp = datetime.now().isoformat()
        data = f"{agent_type}_{query}_{timestamp}"
        hash_obj = hashlib.md5(data.encode())
        return f"{agent_type}_{hash_obj.hexdigest()[:8]}"

    def _save_session_json(self, session: AgentSession):
        """Save session to JSON file."""
        filename = f"session_{session.session_id}.json"
        filepath = self.log_dir / filename

        data = {
            'session_id': session.session_id,
            'agent_type': session.agent_type,
            'query': session.query,
            'start_time': session.start_time,
            'end_time': session.end_time,
            'duration_seconds': session.duration_seconds,
            'statistics': {
                'llm_calls': session.llm_calls,
                'total_tokens': session.total_tokens,
                'data_fetches': session.data_fetches,
                'computations': session.computations,
                'errors': session.errors,
                'cost_usd': session.cost_usd
            },
            'events': [event.to_dict() for event in session.events],
            'final_state': session.final_state
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def get_session(self, session_id: str) -> Optional[AgentSession]:
        """Get session by ID."""
        return self.sessions.get(session_id)

    def get_statistics(self) -> Dict:
        """Get overall usage statistics."""
        return {
            **self.stats,
            'average_tokens_per_call': (
                self.stats['total_tokens'] / self.stats['total_llm_calls']
                if self.stats['total_llm_calls'] > 0 else 0
            ),
            'average_cost_per_call': (
                self.stats['total_cost_usd'] / self.stats['total_llm_calls']
                if self.stats['total_llm_calls'] > 0 else 0
            )
        }

    def export_for_finetuning(self,
                             output_file: str,
                             min_tokens: int = 100) -> int:
        """
        Export logged interactions for LLM fine-tuning.

        Extracts:
        - User queries
        - Agent reasoning
        - LLM responses
        - Outcomes

        Args:
            output_file: Output JSONL file
            min_tokens: Minimum tokens per example

        Returns:
            Number of examples exported
        """
        examples = []

        for session in self.sessions.values():
            if session.total_tokens < min_tokens:
                continue

            # Extract LLM interactions
            llm_events = [
                e for e in session.events
                if e.event_type == EventType.LLM_CALL
            ]

            if not llm_events:
                continue

            # Build training example
            example = {
                'query': session.query,
                'agent_type': session.agent_type,
                'duration_seconds': session.duration_seconds,
                'success': session.errors == 0,
                'total_tokens': session.total_tokens,
                'llm_calls': len(llm_events),
                'final_state': session.final_state
            }

            examples.append(example)

        # Save to JSONL
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            for example in examples:
                f.write(json.dumps(example, default=str) + '\n')

        print(f"Exported {len(examples)} examples to {output_file}")
        return len(examples)


# Global logger instance
_global_logger: Optional[AgentLogger] = None


def get_logger() -> AgentLogger:
    """Get global logger instance."""
    global _global_logger
    if _global_logger is None:
        _global_logger = AgentLogger()
    return _global_logger


def log_agent_execution(func: Callable) -> Callable:
    """
    Decorator to automatically log agent execution.

    Usage:
        @log_agent_execution
        def my_agent_function(...):
            ...
    """
    def wrapper(*args, **kwargs):
        logger = get_logger()

        # Extract agent info
        agent_type = func.__name__
        query = kwargs.get('query', 'No query provided')

        # Start session
        session_id = logger.start_session(agent_type, query)

        start_time = time.time()
        success = True
        error = None

        try:
            result = func(*args, **kwargs, session_id=session_id)
            return result

        except Exception as e:
            success = False
            error = e
            logger.log_error(
                session_id,
                type(e).__name__,
                str(e)
            )
            raise

        finally:
            # End session
            duration_ms = (time.time() - start_time) * 1000

            logger.end_session(
                session_id,
                final_state={'success': success, 'error': str(error) if error else None},
                success=success
            )

    return wrapper


if __name__ == "__main__":
    print("=" * 70)
    print("Agent Logging System Example")
    print("=" * 70)

    # Create logger
    logger = AgentLogger(log_dir="logs/example")

    # Simulate agent session
    session_id = logger.start_session(
        agent_type="drawdown_analysis",
        query="Analyze S&P 500 drawdown risk"
    )

    # Simulate LLM calls
    logger.log_llm_call(
        session_id=session_id,
        model="gemini-1.5-pro",
        prompt_tokens=500,
        completion_tokens=200,
        cost_usd=0.0015,
        latency_ms=2500.0
    )

    # Simulate data fetch
    logger.log_data_fetch(
        session_id=session_id,
        source="FRED",
        query={'series_ids': ['SP500'], 'start_date': '2020-01-01'},
        rows_fetched=252,
        cached=False,
        latency_ms=1200.0
    )

    # Simulate node executions
    logger.log_node_execution(
        session_id=session_id,
        node_id="compute_params",
        node_type="computation",
        duration_ms=150.0,
        success=True
    )

    # End session
    logger.end_session(
        session_id=session_id,
        final_state={'sharpe': 1.2, 'max_dd': 0.15},
        success=True
    )

    # Get statistics
    print(f"\n{'Statistics':-^70}")
    stats = logger.get_statistics()
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key:30s}: {value:.4f}")
        else:
            print(f"  {key:30s}: {value}")

    # Export for fine-tuning
    print(f"\n{'Export for Fine-tuning':-^70}")
    n_examples = logger.export_for_finetuning("logs/example/finetuning_data.jsonl")
    print(f"Exported {n_examples} examples")

    print("\n" + "=" * 70)
    print("Logging demonstration complete!")
    print("=" * 70)
