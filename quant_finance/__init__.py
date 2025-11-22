"""
Quantitative Finance ReAG Agent System
A comprehensive system for portfolio management, drawdown analysis, and quantitative research
using FRED API, LLMs, and graph-based reasoning agents.
"""

__version__ = "0.1.0"
__author__ = "Diego Lopez"

from . import core
from . import agents
from . import data
from . import models
from . import evaluation

__all__ = ['core', 'agents', 'data', 'models', 'evaluation']
