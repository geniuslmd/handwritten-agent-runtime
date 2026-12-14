"""handwritten-agent-runtime: a minimal agent runtime, standard library only.

"Hand-written" means: no agent framework and no third-party
dependencies. The loop, tool registry, MCP client, checkpoints, eval
harness and model adapters are implemented directly in this package
against the model APIs (HTTP + JSON) and the MCP wire protocol.

The public API is re-exported here::

    from handwritten_agent_runtime import Agent, ToolRegistry, ScriptedModel

``runtime`` holds the loop, ``models`` the model adapters, ``tools`` the
three bundled tools, ``grounding`` the answer checks, ``mcp_client`` the
MCP bridge, ``patterns`` multi-agent helpers and ``harness`` the eval
harness (not re-exported; use ``handwritten_agent_runtime.harness``).
"""

from .checkpoint import CHECKPOINT_VERSION, CheckpointError, load_checkpoint
from .context import ContextPolicy, TokenBudgetContextPolicy, estimate_tokens
from .grounding import (
    GENERIC,
    GroundingConfig,
    NameKind,
    QuantityKind,
    Vocabulary,
    check_coverage,
    check_grounding,
)
from .mcp_client import McpError, McpStdioClient, register_mcp_tools
from .messages import Message, Model, ModelResponse, ToolCall
from .models import (
    OllamaModel,
    RecordingModel,
    ReplayModel,
    ScriptedModel,
    TransientModelError,
)
from .patterns import DelegationError, make_delegate_tool
from .registry import Tool, ToolRegistry
from .runtime import (
    Agent,
    ApprovalCallback,
    RunOptions,
    RunResult,
    Usage,
    is_transient_model_error,
)
from .tools import build_registry
from .trace import RunEvent, TraceEvent, format_trace, trace_to_json

__version__ = "0.1.0"

__all__ = [
    "CHECKPOINT_VERSION",
    "GENERIC",
    "Agent",
    "ApprovalCallback",
    "CheckpointError",
    "ContextPolicy",
    "DelegationError",
    "GroundingConfig",
    "McpError",
    "McpStdioClient",
    "Message",
    "Model",
    "ModelResponse",
    "NameKind",
    "OllamaModel",
    "QuantityKind",
    "RecordingModel",
    "ReplayModel",
    "RunEvent",
    "RunOptions",
    "RunResult",
    "ScriptedModel",
    "TokenBudgetContextPolicy",
    "Tool",
    "ToolCall",
    "ToolRegistry",
    "TraceEvent",
    "TransientModelError",
    "Usage",
    "Vocabulary",
    "__version__",
    "build_registry",
    "check_coverage",
    "check_grounding",
    "estimate_tokens",
    "format_trace",
    "is_transient_model_error",
    "load_checkpoint",
    "make_delegate_tool",
    "register_mcp_tools",
    "trace_to_json",
]
