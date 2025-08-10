"""
LLM Utils - Unified LLM wrapper for easy integration with any LLM provider

This package provides a unified interface for interacting with various LLM providers
using LiteLLM as the backend. It supports LLM Studio, OpenAI, and other OpenAI-compatible APIs.

Basic usage:
    from llm_utils import LLMWrapper
    
    # Initialize with LLM Studio (default)
    llm = LLMWrapper()
    
    # Or specify custom endpoint
    llm = LLMWrapper(endpoint="http://192.168.10.41:1234/v1")
    
    # Simple chat completion
    response = llm.chat_completion("Hello, how are you?")
    print(response.choices[0].message.content)
"""

from .core import LLMWrapper
from .types import Message, MessageRole, ChatRequest, ChatResponse, LLMConfig
from .exceptions import LLMError, ConfigurationError, APIError

__version__ = "1.0.0"
__all__ = [
    "LLMWrapper",
    "Message",
    "MessageRole", 
    "ChatRequest",
    "ChatResponse",
    "LLMConfig",
    "LLMError",
    "ConfigurationError",
    "APIError"
]