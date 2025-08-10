from abc import ABC, abstractmethod
from typing import Dict, Any, AsyncIterator, Iterator
from ..types import ChatRequest, ChatResponse, CompletionRequest


class BaseProvider(ABC):
    """Base class for LLM providers"""
    
    def __init__(self, config):
        self.config = config
    
    @abstractmethod
    async def chat_completion(self, request: ChatRequest) -> ChatResponse:
        """Generate chat completion"""
        pass
    
    @abstractmethod
    def chat_completion_stream(self, request: ChatRequest) -> Iterator[Dict[str, Any]]:
        """Generate chat completion with streaming"""
        pass
    
    @abstractmethod
    async def chat_completion_async_stream(self, request: ChatRequest) -> AsyncIterator[Dict[str, Any]]:
        """Generate chat completion with async streaming"""
        pass
    
    @abstractmethod
    async def text_completion(self, request: CompletionRequest) -> Dict[str, Any]:
        """Generate text completion"""
        pass
    
    @abstractmethod
    def text_completion_stream(self, request: CompletionRequest) -> Iterator[Dict[str, Any]]:
        """Generate text completion with streaming"""
        pass
    
    @abstractmethod
    async def text_completion_async_stream(self, request: CompletionRequest) -> AsyncIterator[Dict[str, Any]]:
        """Generate text completion with async streaming"""
        pass