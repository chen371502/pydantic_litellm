import asyncio
import time
from typing import Dict, Any, Optional, List, AsyncIterator, Iterator, Union
from .types import ChatRequest, ChatResponse, CompletionRequest, Message, MessageRole, LLMConfig
from .config import config_manager
from .providers.llm_studio import LLMStudioProvider
from .exceptions import LLMError, ConfigurationError, APIError


class LLMWrapper:
    """Main LLM wrapper class providing unified interface for different LLM providers"""
    
    def __init__(
        self,
        endpoint: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: Optional[int] = None,
        max_retries: Optional[int] = None,
        **kwargs
    ):
        """
        Initialize LLM wrapper
        
        Args:
            endpoint: LLM endpoint URL (defaults to LLM Studio: http://192.168.10.41:1234/v1)
            model: Model name (defaults to 'local-model')
            api_key: API key (defaults to 'not-needed' for LLM Studio)
            timeout: Request timeout in seconds
            max_retries: Maximum number of retries on failure
            **kwargs: Additional configuration parameters
        """
        # Load configuration
        self.config = config_manager.load_config(
            base_url=endpoint,
            model=model,
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
            **kwargs
        )
        
        # Validate configuration
        config_manager.validate_config(self.config)
        
        # Initialize provider
        self.provider = LLMStudioProvider(self.config)
    
    def _retry_with_backoff(self, func, *args, **kwargs):
        """Execute function with exponential backoff retry"""
        last_exception = None
        
        for attempt in range(self.config.max_retries + 1):
            try:
                return func(*args, **kwargs)
            except APIError as e:
                last_exception = e
                if attempt == self.config.max_retries:
                    raise e
                
                # Calculate backoff delay
                backoff = self.config.retry_delay * (2 ** attempt)
                time.sleep(backoff)
            except Exception as e:
                raise e
        
        raise last_exception
    
    async def _retry_with_backoff_async(self, func, *args, **kwargs):
        """Execute async function with exponential backoff retry"""
        last_exception = None
        
        for attempt in range(self.config.max_retries + 1):
            try:
                return await func(*args, **kwargs)
            except APIError as e:
                last_exception = e
                if attempt == self.config.max_retries:
                    raise e
                
                # Calculate backoff delay
                backoff = self.config.retry_delay * (2 ** attempt)
                await asyncio.sleep(backoff)
            except Exception as e:
                raise e
        
        raise last_exception
    
    def chat_completion(
        self,
        messages: Union[str, List[Dict[str, str]], List[Message]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> ChatResponse:
        """
        Generate chat completion
        
        Args:
            messages: Messages list or single message string
            model: Override model name
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters
        
        Returns:
            ChatResponse: Response object
        """
        # Convert messages to proper format
        if isinstance(messages, str):
            messages = [Message(role=MessageRole.USER, content=messages)]
        elif isinstance(messages, list) and len(messages) > 0 and isinstance(messages[0], dict):
            messages = [Message(role=msg['role'], content=msg['content']) for msg in messages]
        
        request = ChatRequest(
            messages=messages,
            model=model or self.config.model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        
        import asyncio
        return self._retry_with_backoff(
            lambda: asyncio.run(self.provider.chat_completion(request))
        )
    
    async def chat_completion_async(
        self,
        messages: Union[str, List[Dict[str, str]], List[Message]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> ChatResponse:
        """Async version of chat completion"""
        # Convert messages to proper format
        if isinstance(messages, str):
            messages = [Message(role=MessageRole.USER, content=messages)]
        elif isinstance(messages, list) and len(messages) > 0 and isinstance(messages[0], dict):
            messages = [Message(role=msg['role'], content=msg['content']) for msg in messages]
        
        request = ChatRequest(
            messages=messages,
            model=model or self.config.model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        
        return await self._retry_with_backoff_async(
            self.provider.chat_completion,
            request
        )
    
    def chat_completion_stream(
        self,
        messages: Union[str, List[Dict[str, str]], List[Message]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Iterator[Dict[str, Any]]:
        """Generate chat completion with streaming"""
        # Convert messages to proper format
        if isinstance(messages, str):
            messages = [Message(role=MessageRole.USER, content=messages)]
        elif isinstance(messages, list) and len(messages) > 0 and isinstance(messages[0], dict):
            messages = [Message(role=msg['role'], content=msg['content']) for msg in messages]
        
        request = ChatRequest(
            messages=messages,
            model=model or self.config.model,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            **kwargs
        )
        
        return self.provider.chat_completion_stream(request)
    
    async def chat_completion_async_stream(
        self,
        messages: Union[str, List[Dict[str, str]], List[Message]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> AsyncIterator[Dict[str, Any]]:
        """Async streaming chat completion"""
        # Convert messages to proper format
        if isinstance(messages, str):
            messages = [Message(role=MessageRole.USER, content=messages)]
        elif isinstance(messages, list) and len(messages) > 0 and isinstance(messages[0], dict):
            messages = [Message(role=msg['role'], content=msg['content']) for msg in messages]
        
        request = ChatRequest(
            messages=messages,
            model=model or self.config.model,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            **kwargs
        )
        
        return self.provider.chat_completion_async_stream(request)
    
    def text_completion(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Generate text completion"""
        request = CompletionRequest(
            prompt=prompt,
            model=model or self.config.model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        
        import asyncio
        return self._retry_with_backoff(
            lambda: asyncio.run(self.provider.text_completion(request))
        )
    
    async def text_completion_async(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Async text completion"""
        request = CompletionRequest(
            prompt=prompt,
            model=model or self.config.model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        
        return await self._retry_with_backoff_async(
            self.provider.text_completion,
            request
        )
    
    def text_completion_stream(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Iterator[Dict[str, Any]]:
        """Generate text completion with streaming"""
        request = CompletionRequest(
            prompt=prompt,
            model=model or self.config.model,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            **kwargs
        )
        
        return self.provider.text_completion_stream(request)
    
    async def text_completion_async_stream(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> AsyncIterator[Dict[str, Any]]:
        """Async streaming text completion"""
        request = CompletionRequest(
            prompt=prompt,
            model=model or self.config.model,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            **kwargs
        )
        
        return self.provider.text_completion_async_stream(request)
    
    def get_config(self) -> LLMConfig:
        """Get current configuration"""
        return self.config
    
    def update_config(self, **kwargs) -> None:
        """Update configuration"""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        
        # Reinitialize provider with new config
        self.provider = LLMStudioProvider(self.config)