"""tracebench -- a regression harness for tool-calling agents."""

__version__ = "0.1.0"

from .agent import Agent, tool_loop
from .gate import Baseline, GateConfig, compare
from .judge import Judge
from .models import Check, RunResult, Trace, ToolCall
from .runner import RunConfig, Runner
from .suite import load_suite, parse_suite

__all__ = [
    "__version__",
    "Agent",
    "tool_loop",
    "Baseline",
    "GateConfig",
    "compare",
    "Judge",
    "Check",
    "RunResult",
    "Trace",
    "ToolCall",
    "RunConfig",
    "Runner",
    "load_suite",
    "parse_suite",
]
