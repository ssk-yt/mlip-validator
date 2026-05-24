"""Core deterministic logic (L1 primitives + minimal L4).

No LLM in the loop here — these are pure functions. The agentic layer (L3/L4)
lives in the MCP server's instructions and the calling Claude, not in this package.
"""
