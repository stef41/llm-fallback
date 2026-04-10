"""llm-fallback: Automatic failover between LLM providers."""

from llm_fallback.chain import FallbackChain, Provider, FallbackResponse, AllProvidersFailed

__version__ = "0.1.0"
__all__ = ["FallbackChain", "Provider", "FallbackResponse", "AllProvidersFailed"]
