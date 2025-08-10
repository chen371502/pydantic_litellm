import asyncio
from typing import Dict, Any, AsyncIterator, Iterator
import litellm
from litellm import completion
from ..types import ChatRequest, ChatResponse, CompletionRequest
from ..exceptions import APIError, RateLimitError, AuthenticationError, ModelNotFoundError
from .base import BaseProvider


class LLMStudioProvider(BaseProvider):
    """Provider for LLM Studio (OpenAI compatible)"""
    
    def __init__(self, config):
        super().__init__(config)
        self._setup_litellm()
        self._setup_clients()
    
    def _setup_litellm(self):
        """Setup litellm configuration"""
        # Configure litellm for LLM Studio
        litellm.api_key = self.config.api_key
        litellm.api_base = self.config.base_url
        
        # Disable verbose logging
        litellm.set_verbose = False
    
    def _setup_clients(self):
        """Setup OpenAI clients for different endpoints"""
        from litellm import OpenAI, AsyncOpenAI
        
        # Client for chat completions (/chat/completions)
        self.chat_client = OpenAI(
            api_key=self.config.api_key or "not-needed",
            base_url=self.config.base_url
        )
        self.async_chat_client = AsyncOpenAI(
            api_key=self.config.api_key or "not-needed",
            base_url=self.config.base_url
        )
        
        # Client for text completions (/completions)
        self.text_client = OpenAI(
            api_key=self.config.api_key or "not-needed",
            base_url=self.config.base_url
        )
        self.async_text_client = AsyncOpenAI(
            api_key=self.config.api_key or "not-needed",
            base_url=self.config.base_url
        )
    
    def _handle_error(self, error: Exception) -> None:
        """Handle and convert litellm errors to our exceptions"""
        error_message = str(error).lower()
        
        if "rate limit" in error_message or "429" in error_message:
            raise RateLimitError(f"Rate limit exceeded: {error}")
        elif "authentication" in error_message or "401" in error_message:
            raise AuthenticationError(f"Authentication failed: {error}")
        elif "not found" in error_message or "404" in error_message:
            raise ModelNotFoundError(f"Model not found: {error}")
        elif "invalid" in error_message or "400" in error_message:
            raise APIError(f"Invalid request: {error}")
        else:
            raise APIError(f"API error: {error}")
    
    async def chat_completion(self, request: ChatRequest) -> ChatResponse:
        """Generate chat completion using /chat/completions endpoint"""
        try:
            messages = [{"role": msg.role.value, "content": msg.content} for msg in request.messages]
            
            response = await self.async_chat_client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                top_p=request.top_p,
                frequency_penalty=request.frequency_penalty,
                presence_penalty=request.presence_penalty,
                stop=request.stop,
                stream=False
            )
            
            return ChatResponse(
                id=response.id,
                object=response.object,
                created=response.created,
                model=response.model,
                choices=[choice.dict() for choice in response.choices],
                usage=response.usage.dict() if hasattr(response, 'usage') else {}
            )
            
        except Exception as e:
            self._handle_error(e)
    
    def chat_completion_stream(self, request: ChatRequest) -> Iterator[Dict[str, Any]]:
        """Generate chat completion with streaming using /chat/completions endpoint"""
        try:
            messages = [{"role": msg.role.value, "content": msg.content} for msg in request.messages]
            
            response = self.chat_client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                top_p=request.top_p,
                frequency_penalty=request.frequency_penalty,
                presence_penalty=request.presence_penalty,
                stop=request.stop,
                stream=True
            )
            
            for chunk in response:
                yield chunk.dict() if hasattr(chunk, 'dict') else chunk
                
        except Exception as e:
            self._handle_error(e)
    
    async def chat_completion_async_stream(self, request: ChatRequest) -> AsyncIterator[Dict[str, Any]]:
        """Generate chat completion with async streaming using /chat/completions endpoint"""
        try:
            messages = [{"role": msg.role.value, "content": msg.content} for msg in request.messages]
            
            response = await self.async_chat_client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                top_p=request.top_p,
                frequency_penalty=request.frequency_penalty,
                presence_penalty=request.presence_penalty,
                stop=request.stop,
                stream=True
            )
            
            async for chunk in response:
                yield chunk.dict() if hasattr(chunk, 'dict') else chunk
                
        except Exception as e:
            self._handle_error(e)
    
    async def text_completion(self, request: CompletionRequest) -> Dict[str, Any]:
        """Generate text completion using /completions endpoint"""
        try:
            response = await self.async_text_client.completions.create(
                model=self.config.model,
                prompt=request.prompt,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                top_p=request.top_p,
                frequency_penalty=request.frequency_penalty,
                presence_penalty=request.presence_penalty,
                stop=request.stop,
                stream=False
            )
            
            # Convert to litellm-compatible format
            return {
                "id": response.id,
                "object": "text_completion",
                "created": response.created,
                "model": response.model,
                "choices": [
                    {
                        "text": choice.text,
                        "index": choice.index,
                        "logprobs": choice.logprobs,
                        "finish_reason": choice.finish_reason
                    }
                    for choice in response.choices
                ],
                "usage": response.usage.dict() if hasattr(response, 'usage') else {}
            }
            
        except Exception as e:
            self._handle_error(e)
    
    def text_completion_stream(self, request: CompletionRequest) -> Iterator[Dict[str, Any]]:
        """Generate text completion with streaming using /completions endpoint"""
        try:
            response = self.text_client.completions.create(
                model=self.config.model,
                prompt=request.prompt,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                top_p=request.top_p,
                frequency_penalty=request.frequency_penalty,
                presence_penalty=request.presence_penalty,
                stop=request.stop,
                stream=True
            )
            
            for chunk in response:
                # Convert to litellm-compatible format
                yield {
                    "id": chunk.id,
                    "object": chunk.object,
                    "created": chunk.created,
                    "model": chunk.model,
                    "choices": [
                        {
                            "text": choice.text,
                            "index": choice.index,
                            "logprobs": choice.logprobs,
                            "finish_reason": choice.finish_reason
                        }
                        for choice in chunk.choices
                    ]
                }
                
        except Exception as e:
            self._handle_error(e)
    
    async def text_completion_async_stream(self, request: CompletionRequest) -> AsyncIterator[Dict[str, Any]]:
        """Generate text completion with async streaming using /completions endpoint"""
        try:
            response = await self.async_text_client.completions.create(
                model=self.config.model,
                prompt=request.prompt,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                top_p=request.top_p,
                frequency_penalty=request.frequency_penalty,
                presence_penalty=request.presence_penalty,
                stop=request.stop,
                stream=True
            )
            
            async for chunk in response:
                # Convert to litellm-compatible format
                yield {
                    "id": chunk.id,
                    "object": chunk.object,
                    "created": chunk.created,
                    "model": chunk.model,
                    "choices": [
                        {
                            "text": choice.text,
                            "index": choice.index,
                            "logprobs": choice.logprobs,
                            "finish_reason": choice.finish_reason
                        }
                        for choice in chunk.choices
                    ]
                }
                
        except Exception as e:
            self._handle_error(e)