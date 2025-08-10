import os
from typing import Optional, Dict, Any
from .types import LLMConfig
from .exceptions import ConfigurationError


class ConfigManager:
    """Configuration manager for LLM settings"""
    
    def __init__(self):
        self._config = None
    
    def load_config(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[int] = None,
        max_retries: Optional[int] = None,
        retry_delay: Optional[float] = None,
        **kwargs
    ) -> LLMConfig:
        """Load configuration from parameters or environment variables"""
        
        config_data = {
            'api_key': api_key or os.getenv('LLM_API_KEY', 'not-needed'),
            'base_url': base_url or os.getenv('LLM_BASE_URL', 'http://192.168.10.41:1234/v1'),
            'model': model or os.getenv('LLM_MODEL', 'qwen/qwen3-coder-30b'),
            'timeout': timeout or int(os.getenv('LLM_TIMEOUT', '30')),
            'max_retries': max_retries or int(os.getenv('LLM_MAX_RETRIES', '3')),
            'retry_delay': retry_delay or float(os.getenv('LLM_RETRY_DELAY', '1.0'))
        }
        
        # Override with any additional kwargs
        config_data.update(kwargs)
        
        try:
            self._config = LLMConfig(**config_data)
            return self._config
        except Exception as e:
            raise ConfigurationError(f"Failed to load configuration: {str(e)}")
    
    def get_config(self) -> Optional[LLMConfig]:
        """Get current configuration"""
        return self._config
    
    def validate_config(self, config: LLMConfig) -> bool:
        """Validate configuration"""
        if not config.base_url:
            raise ConfigurationError("base_url is required")
        
        if not config.base_url.startswith(('http://', 'https://')):
            raise ConfigurationError("base_url must be a valid HTTP URL")
        
        if config.timeout <= 0:
            raise ConfigurationError("timeout must be positive")
        
        if config.max_retries < 0:
            raise ConfigurationError("max_retries must be non-negative")
        
        if config.retry_delay < 0:
            raise ConfigurationError("retry_delay must be non-negative")
        
        return True


# Global config manager instance
config_manager = ConfigManager()