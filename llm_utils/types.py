from typing import Dict, List, Optional, Any, Union
from pydantic import BaseModel
from enum import Enum


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class Message(BaseModel):
    role: MessageRole
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]
    model: str = "default"
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    stream: bool = False
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: Optional[List[str]] = None


class ChatResponse(BaseModel):
    id: str
    object: str
    created: int
    model: str
    choices: List[Dict[str, Any]]
    usage: Dict[str, Any]


class CompletionRequest(BaseModel):
    prompt: str
    model: str = "default"
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    stream: bool = False
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: Optional[List[str]] = None


class LLMConfig(BaseModel):
    api_key: str = "not-needed"
    base_url: str = "http://192.168.10.41:1234/v1"
    model: str = "local-model"
    timeout: int = 30
    max_retries: int = 3
    retry_delay: float = 1.0