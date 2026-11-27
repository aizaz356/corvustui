"""CorvusTUI - agentic terminal interface and modular MCP execution engine."""

__version__ = "1.0.0"

from .config import Config, load_config  # noqa: E402,F401
from .errors import (  # noqa: E402,F401
    ConfigError,
    CorvusError,
    ProviderError,
    SessionError,
    ToolError,
)

__all__ = [
    "__version__",
    "Config",
    "load_config",
    "CorvusError",
    "ConfigError",
    "ProviderError",
    "SessionError",
    "ToolError",
]
