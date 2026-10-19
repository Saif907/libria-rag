"""
Object-Oriented Tool Registry for LangGraph Agents.

Manages registration, discovery, lifecycle, and tier-based access
filtering of all agent tools. The registry is the single source of
truth for which tools exist — the EffortConfig.allowed_tools whitelist
determines which of those tools a given tier can actually invoke.
"""

import logging
from typing import Dict, List, Optional

from langchain_core.tools import BaseTool

from app.agent.schemas import EffortConfig
from app.agent.tools.books import (
    BookKeywordSearchTool,
    BookSearchTool,
    ExpandChunkContextTool,
)

logger = logging.getLogger(__name__)


class AgentToolRegistry:
    """Registry for managing tools available to LangGraph agent nodes.

    Supports:
      - Dynamic registration of any BaseTool subclass.
      - Tier-aware filtering via get_tools_for_tier().
      - Existence validation for the ToolAccessPolicy layer.
    """

    def __init__(self, tools: Optional[List[BaseTool]] = None) -> None:
        self._tools: Dict[str, BaseTool] = {}
        if tools:
            for tool in tools:
                self.register(tool)


    def register(self, tool: BaseTool) -> None:
        """Registers a BaseTool instance into the registry."""
        if not isinstance(tool, BaseTool):
            raise TypeError(f"Expected BaseTool instance, got {type(tool).__name__}")
        self._tools[tool.name] = tool
        logger.debug("Registered tool: %s (%s)", tool.name, type(tool).__name__)


    def get_tool(self, name: str) -> Optional[BaseTool]:
        """Retrieves a specific tool by name."""
        return self._tools.get(name)


    def get_all_tools(self) -> List[BaseTool]:
        """Returns the list of all registered tools for agent binding."""
        return list(self._tools.values())


    def get_tools_for_tier(self, config: EffortConfig) -> List[BaseTool]:
        """Returns only the tools whitelisted by the given effort config.

        This is used when binding tools to a LangGraph ToolNode — each
        tier gets a restricted subset of the full registry based on
        EffortConfig.allowed_tools.

        Args:
            config: The frozen EffortConfig for the active tier.

        Returns:
            List of BaseTool instances permitted for this tier.
        """
        return [
            tool
            for name, tool in self._tools.items()
            if name in config.allowed_tools
        ]


    def validate_tool_exists(self, tool_name: str) -> bool:
        """Checks if a tool is registered in the registry.

        Used by the ToolAccessPolicy enforcement layer to verify
        that a planned tool call references a real tool before
        checking tier-level permissions.

        Args:
            tool_name: The tool name to validate.

        Returns:
            True if the tool exists in the registry.
        """
        return tool_name in self._tools


    def get_registered_tool_names(self) -> List[str]:
        """Returns sorted list of all registered tool names.

        Useful for diagnostics, logging, and prompt construction
        (telling the planner which tools are available).
        """
        return sorted(self._tools.keys())


    @classmethod
    def create_default(cls) -> "AgentToolRegistry":
        """Factory method providing standard tools out of the box:

        1. search_books — Hybrid Semantic + Voyage Reranking
        2. keyword_search_books — Direct Lexical / BM25
        3. get_chunk_neighbors — Progressive Context Expansion
        """
        registry = cls()
        registry.register(BookSearchTool())
        registry.register(BookKeywordSearchTool())
        registry.register(ExpandChunkContextTool())
        logger.info(
            "Default tool registry created | tools=%s",
            registry.get_registered_tool_names(),
        )
        return registry


# Singleton instance providing default agent tools
tool_registry: AgentToolRegistry = AgentToolRegistry.create_default()

