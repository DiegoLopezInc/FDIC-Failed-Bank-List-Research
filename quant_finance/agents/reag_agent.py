"""
ReAG (Retrieval-Augmented Generation) Graph Agent
A graph-based reasoning agent for quantitative finance research.

Architecture:
1. Graph nodes represent reasoning steps (retrieve, analyze, compute, decide)
2. Edges represent data flow and dependencies
3. LLMs provide reasoning at each node
4. FRED API provides economic data retrieval
5. Drawdown analysis provides risk metrics
"""

from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
import json
from datetime import datetime
import numpy as np
import pandas as pd


class NodeType(Enum):
    """Types of nodes in the reasoning graph."""
    RETRIEVE = "retrieve"  # Data retrieval (FRED, market data)
    ANALYZE = "analyze"  # Statistical analysis
    COMPUTE = "compute"  # Mathematical computation
    REASON = "reason"  # LLM-based reasoning
    DECIDE = "decide"  # Decision making
    VALIDATE = "validate"  # Validation and testing


@dataclass
class AgentState:
    """State of the agent during reasoning."""
    query: str  # Original research question
    context: Dict[str, Any] = field(default_factory=dict)  # Accumulated context
    data: Dict[str, pd.DataFrame] = field(default_factory=dict)  # Retrieved data
    computations: Dict[str, Any] = field(default_factory=dict)  # Computed metrics
    reasoning: List[str] = field(default_factory=list)  # Reasoning chain
    decisions: List[Dict] = field(default_factory=list)  # Decisions made
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class GraphNode:
    """Node in the reasoning graph."""
    node_id: str
    node_type: NodeType
    description: str
    function: Callable
    dependencies: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ReAGAgent:
    """
    Retrieval-Augmented Generation Graph Agent for quantitative research.

    Executes a graph of reasoning steps to answer quantitative finance questions.
    """

    def __init__(self,
                 fred_client=None,
                 llm_client=None,
                 portfolio_manager=None):
        """
        Initialize ReAG agent.

        Args:
            fred_client: FRED API client for economic data
            llm_client: LLM client (Gemini, HuggingFace, etc.)
            portfolio_manager: Portfolio management system
        """
        self.fred_client = fred_client
        self.llm_client = llm_client
        self.portfolio_manager = portfolio_manager
        self.graph: Dict[str, GraphNode] = {}
        self.execution_order: List[str] = []

    def add_node(self, node: GraphNode) -> None:
        """Add a node to the reasoning graph."""
        self.graph[node.node_id] = node

    def build_graph(self, task_type: str) -> None:
        """
        Build reasoning graph for specific task type.

        Args:
            task_type: Type of quantitative research task
        """
        if task_type == "drawdown_analysis":
            self._build_drawdown_analysis_graph()
        elif task_type == "portfolio_optimization":
            self._build_portfolio_optimization_graph()
        elif task_type == "risk_assessment":
            self._build_risk_assessment_graph()
        elif task_type == "market_research":
            self._build_market_research_graph()
        else:
            raise ValueError(f"Unknown task type: {task_type}")

    def _build_drawdown_analysis_graph(self) -> None:
        """Build graph for drawdown analysis tasks."""
        # Node 1: Retrieve market data
        self.add_node(GraphNode(
            node_id="retrieve_market_data",
            node_type=NodeType.RETRIEVE,
            description="Retrieve market and economic data from FRED",
            function=self._retrieve_market_data,
            dependencies=[]
        ))

        # Node 2: Compute strategy parameters
        self.add_node(GraphNode(
            node_id="compute_strategy_params",
            node_type=NodeType.COMPUTE,
            description="Compute mu, sigma, Sharpe ratio from data",
            function=self._compute_strategy_params,
            dependencies=["retrieve_market_data"]
        ))

        # Node 3: Analyze drawdown probabilities
        self.add_node(GraphNode(
            node_id="analyze_drawdown",
            node_type=NodeType.ANALYZE,
            description="Calculate drawdown probabilities and metrics",
            function=self._analyze_drawdown_metrics,
            dependencies=["compute_strategy_params"]
        ))

        # Node 4: LLM reasoning
        self.add_node(GraphNode(
            node_id="reason_about_risk",
            node_type=NodeType.REASON,
            description="LLM-based interpretation of drawdown metrics",
            function=self._reason_about_risk,
            dependencies=["analyze_drawdown"]
        ))

        # Node 5: Generate recommendations
        self.add_node(GraphNode(
            node_id="generate_recommendations",
            node_type=NodeType.DECIDE,
            description="Generate actionable recommendations",
            function=self._generate_recommendations,
            dependencies=["reason_about_risk"]
        ))

    def _build_portfolio_optimization_graph(self) -> None:
        """Build graph for portfolio optimization tasks."""
        # Node 1: Retrieve asset data
        self.add_node(GraphNode(
            node_id="retrieve_asset_data",
            node_type=NodeType.RETRIEVE,
            description="Retrieve data for portfolio assets",
            function=self._retrieve_asset_data,
            dependencies=[]
        ))

        # Node 2: Compute covariance matrix
        self.add_node(GraphNode(
            node_id="compute_covariance",
            node_type=NodeType.COMPUTE,
            description="Compute asset return covariance matrix",
            function=self._compute_covariance,
            dependencies=["retrieve_asset_data"]
        ))

        # Node 3: Optimize portfolio
        self.add_node(GraphNode(
            node_id="optimize_portfolio",
            node_type=NodeType.COMPUTE,
            description="Solve portfolio optimization problem",
            function=self._optimize_portfolio,
            dependencies=["compute_covariance"]
        ))

        # Node 4: Validate with drawdown analysis
        self.add_node(GraphNode(
            node_id="validate_drawdown",
            node_type=NodeType.VALIDATE,
            description="Validate portfolio with drawdown metrics",
            function=self._validate_portfolio_drawdown,
            dependencies=["optimize_portfolio"]
        ))

        # Node 5: LLM reasoning about allocation
        self.add_node(GraphNode(
            node_id="reason_about_allocation",
            node_type=NodeType.REASON,
            description="LLM interpretation of optimal allocation",
            function=self._reason_about_allocation,
            dependencies=["validate_drawdown"]
        ))

    def _build_risk_assessment_graph(self) -> None:
        """Build graph for risk assessment tasks."""
        # Retrieve multiple data sources
        self.add_node(GraphNode(
            node_id="retrieve_macro_data",
            node_type=NodeType.RETRIEVE,
            description="Retrieve macroeconomic indicators",
            function=self._retrieve_macro_data,
            dependencies=[]
        ))

        self.add_node(GraphNode(
            node_id="retrieve_market_data",
            node_type=NodeType.RETRIEVE,
            description="Retrieve market data",
            function=self._retrieve_market_data,
            dependencies=[]
        ))

        # Analyze regime
        self.add_node(GraphNode(
            node_id="detect_regime",
            node_type=NodeType.ANALYZE,
            description="Detect market regime (bull/bear/recession)",
            function=self._detect_market_regime,
            dependencies=["retrieve_macro_data", "retrieve_market_data"]
        ))

        # Compute risk metrics
        self.add_node(GraphNode(
            node_id="compute_risk_metrics",
            node_type=NodeType.COMPUTE,
            description="Compute comprehensive risk metrics",
            function=self._compute_risk_metrics,
            dependencies=["detect_regime"]
        ))

        # LLM reasoning
        self.add_node(GraphNode(
            node_id="reason_about_regime",
            node_type=NodeType.REASON,
            description="LLM analysis of current market regime",
            function=self._reason_about_regime,
            dependencies=["compute_risk_metrics"]
        ))

    def _build_market_research_graph(self) -> None:
        """Build graph for general market research tasks."""
        # Generic research workflow
        self.add_node(GraphNode(
            node_id="understand_query",
            node_type=NodeType.REASON,
            description="LLM understanding of research query",
            function=self._understand_query,
            dependencies=[]
        ))

        self.add_node(GraphNode(
            node_id="retrieve_relevant_data",
            node_type=NodeType.RETRIEVE,
            description="Retrieve data based on query understanding",
            function=self._retrieve_relevant_data,
            dependencies=["understand_query"]
        ))

        self.add_node(GraphNode(
            node_id="analyze_data",
            node_type=NodeType.ANALYZE,
            description="Statistical analysis of retrieved data",
            function=self._analyze_retrieved_data,
            dependencies=["retrieve_relevant_data"]
        ))

        self.add_node(GraphNode(
            node_id="synthesize_findings",
            node_type=NodeType.REASON,
            description="LLM synthesis of analytical findings",
            function=self._synthesize_findings,
            dependencies=["analyze_data"]
        ))

    def _topological_sort(self) -> List[str]:
        """
        Perform topological sort of graph nodes.

        Returns:
            Ordered list of node IDs for execution
        """
        visited = set()
        stack = []

        def dfs(node_id: str):
            if node_id in visited:
                return
            visited.add(node_id)

            node = self.graph[node_id]
            for dep in node.dependencies:
                if dep in self.graph:
                    dfs(dep)

            stack.append(node_id)

        for node_id in self.graph:
            dfs(node_id)

        return stack

    def execute(self, query: str, **kwargs) -> AgentState:
        """
        Execute the reasoning graph for a given query.

        Args:
            query: Research question or task
            **kwargs: Additional parameters for execution

        Returns:
            AgentState with results and reasoning chain
        """
        # Initialize state
        state = AgentState(query=query)
        state.context.update(kwargs)

        # Determine execution order
        self.execution_order = self._topological_sort()

        print(f"\n{'='*60}")
        print(f"ReAG Agent Execution")
        print(f"{'='*60}")
        print(f"Query: {query}")
        print(f"Execution order: {' -> '.join(self.execution_order)}")
        print(f"{'='*60}\n")

        # Execute nodes in order
        for node_id in self.execution_order:
            node = self.graph[node_id]
            print(f"[{node.node_type.value.upper()}] {node.description}...")

            try:
                # Execute node function with current state
                result = node.function(state, **kwargs)

                # Update state with results
                if result is not None:
                    if isinstance(result, dict):
                        state.context.update(result)

                state.reasoning.append(f"{node.description}: Success")
                print(f"  ✓ Complete\n")

            except Exception as e:
                error_msg = f"{node.description}: Error - {str(e)}"
                state.reasoning.append(error_msg)
                print(f"  ✗ Error: {str(e)}\n")
                raise

        print(f"{'='*60}")
        print("Execution complete!")
        print(f"{'='*60}\n")

        return state

    # ========================================================================
    # Node Implementation Functions
    # ========================================================================

    def _retrieve_market_data(self, state: AgentState, **kwargs) -> Dict:
        """Retrieve market data from FRED."""
        if self.fred_client is None:
            return {"market_data": pd.DataFrame()}

        series_ids = kwargs.get('series_ids', ['SP500', 'VIXCLS'])
        start_date = kwargs.get('start_date', '2020-01-01')

        data = self.fred_client.get_multiple_series(series_ids, start_date=start_date)
        state.data['market'] = data

        return {"market_data_retrieved": True, "series_count": len(series_ids)}

    def _retrieve_macro_data(self, state: AgentState, **kwargs) -> Dict:
        """Retrieve macroeconomic data from FRED."""
        if self.fred_client is None:
            return {"macro_data": pd.DataFrame()}

        macro_series = ['DFF', 'UNRATE', 'CPIAUCSL', 'GDP']
        start_date = kwargs.get('start_date', '2020-01-01')

        data = self.fred_client.get_multiple_series(macro_series, start_date=start_date)
        state.data['macro'] = data

        return {"macro_data_retrieved": True}

    def _compute_strategy_params(self, state: AgentState, **kwargs) -> Dict:
        """Compute strategy parameters from market data."""
        if 'market' not in state.data or state.data['market'].empty:
            return {"mu": 0, "sigma": 1, "sharpe": 0}

        # Use first column (e.g., S&P 500)
        prices = state.data['market'].iloc[:, 0].dropna()

        # Compute returns
        returns = np.log(prices / prices.shift(1)).dropna()

        # Compute parameters
        mu = returns.mean()  # Mean return
        sigma = returns.std()  # Volatility
        sharpe = mu / sigma if sigma > 0 else 0

        state.computations['mu'] = mu
        state.computations['sigma'] = sigma
        state.computations['sharpe'] = sharpe

        return {"mu": mu, "sigma": sigma, "sharpe": sharpe}

    def _analyze_drawdown_metrics(self, state: AgentState, **kwargs) -> Dict:
        """Analyze drawdown metrics using computed parameters."""
        from quant_finance.core.drawdown import DrawdownAnalyzer, StrategyParams

        mu = state.computations.get('mu', 0.001)
        sigma = state.computations.get('sigma', 0.01)

        if mu <= 0:
            mu = 0.001  # Ensure positive drift

        params = StrategyParams(mu=mu, sigma=sigma)
        analyzer = DrawdownAnalyzer(params)

        # Analyze specific drawdown threshold
        threshold = kwargs.get('drawdown_threshold', 0.1)  # 10% drawdown
        results = analyzer.analyze_strategy(threshold)

        state.computations['drawdown_analysis'] = results

        return {"drawdown_analysis_complete": True}

    def _reason_about_risk(self, state: AgentState, **kwargs) -> Dict:
        """LLM-based reasoning about risk metrics."""
        if self.llm_client is None:
            # Fallback: rule-based reasoning
            sharpe = state.computations.get('sharpe', 0)

            if sharpe > 1.0:
                interpretation = "Strong risk-adjusted returns. Low drawdown probability."
            elif sharpe > 0.5:
                interpretation = "Moderate risk-adjusted returns. Moderate drawdown risk."
            else:
                interpretation = "Weak risk-adjusted returns. High drawdown probability."

            state.reasoning.append(interpretation)
            return {"risk_interpretation": interpretation}

        # Use LLM for reasoning
        prompt = self._build_risk_reasoning_prompt(state)
        response = self.llm_client.generate(prompt)
        state.reasoning.append(response)

        return {"risk_interpretation": response}

    def _generate_recommendations(self, state: AgentState, **kwargs) -> Dict:
        """Generate actionable recommendations."""
        sharpe = state.computations.get('sharpe', 0)

        recommendations = []

        if sharpe < 0.5:
            recommendations.append("Consider reducing position size due to low Sharpe ratio")
        if sharpe > 1.0:
            recommendations.append("Strategy shows strong risk-adjusted returns")

        dd_analysis = state.computations.get('drawdown_analysis', {})
        if dd_analysis:
            prob = dd_analysis.get('probabilities', {}).get('hitting_infinite', 0)
            if prob > 0.2:
                recommendations.append(f"High probability ({prob:.1%}) of hitting drawdown threshold")

        state.decisions.append({
            "recommendations": recommendations,
            "timestamp": datetime.now().isoformat()
        })

        return {"recommendations": recommendations}

    def _retrieve_asset_data(self, state: AgentState, **kwargs) -> Dict:
        """Retrieve data for portfolio assets."""
        # Placeholder - implement based on asset universe
        return {"assets_retrieved": True}

    def _compute_covariance(self, state: AgentState, **kwargs) -> Dict:
        """Compute covariance matrix."""
        # Placeholder
        return {"covariance_computed": True}

    def _optimize_portfolio(self, state: AgentState, **kwargs) -> Dict:
        """Optimize portfolio allocation."""
        # Placeholder
        return {"portfolio_optimized": True}

    def _validate_portfolio_drawdown(self, state: AgentState, **kwargs) -> Dict:
        """Validate portfolio with drawdown analysis."""
        # Placeholder
        return {"validation_complete": True}

    def _reason_about_allocation(self, state: AgentState, **kwargs) -> Dict:
        """LLM reasoning about portfolio allocation."""
        # Placeholder
        return {"allocation_reasoning": "Complete"}

    def _detect_market_regime(self, state: AgentState, **kwargs) -> Dict:
        """Detect current market regime."""
        # Placeholder - implement regime detection logic
        return {"regime": "normal"}

    def _compute_risk_metrics(self, state: AgentState, **kwargs) -> Dict:
        """Compute comprehensive risk metrics."""
        # Placeholder
        return {"risk_metrics_computed": True}

    def _reason_about_regime(self, state: AgentState, **kwargs) -> Dict:
        """LLM reasoning about market regime."""
        # Placeholder
        return {"regime_analysis": "Complete"}

    def _understand_query(self, state: AgentState, **kwargs) -> Dict:
        """LLM understanding of research query."""
        # Placeholder
        return {"query_understood": True}

    def _retrieve_relevant_data(self, state: AgentState, **kwargs) -> Dict:
        """Retrieve relevant data based on query."""
        # Placeholder
        return {"relevant_data_retrieved": True}

    def _analyze_retrieved_data(self, state: AgentState, **kwargs) -> Dict:
        """Analyze retrieved data."""
        # Placeholder
        return {"data_analyzed": True}

    def _synthesize_findings(self, state: AgentState, **kwargs) -> Dict:
        """Synthesize findings with LLM."""
        # Placeholder
        return {"findings_synthesized": True}

    def _build_risk_reasoning_prompt(self, state: AgentState) -> str:
        """Build prompt for LLM risk reasoning."""
        sharpe = state.computations.get('sharpe', 0)
        dd_analysis = state.computations.get('drawdown_analysis', {})

        prompt = f"""
        Analyze the following trading strategy risk metrics:

        Sharpe Ratio: {sharpe:.3f}
        Drawdown Analysis: {json.dumps(dd_analysis, indent=2, default=str)}

        Provide a concise interpretation of the risk profile and key insights.
        """

        return prompt


if __name__ == "__main__":
    # Example usage
    print("ReAG Agent Example")
    print("=" * 60)

    agent = ReAGAgent()

    # Build drawdown analysis graph
    agent.build_graph("drawdown_analysis")

    # Execute (without actual clients for demonstration)
    try:
        state = agent.execute(
            query="Analyze drawdown risk for S&P 500 strategy",
            drawdown_threshold=0.15,
            start_date='2020-01-01'
        )

        print("\nFinal State:")
        print(f"Computations: {state.computations}")
        print(f"Decisions: {state.decisions}")
        print(f"Reasoning chain: {state.reasoning}")

    except Exception as e:
        print(f"Execution stopped: {e}")
