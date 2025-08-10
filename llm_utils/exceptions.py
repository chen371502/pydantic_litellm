class LLMError(Exception):
    """Base exception for LLM related errors"""
    pass


class ConfigurationError(LLMError):
    """Raised when there's a configuration error"""
    pass


class APIError(LLMError):
    """Raised when there's an API related error"""
    pass


class RateLimitError(APIError):
    """Raised when rate limit is exceeded"""
    pass


class AuthenticationError(APIError):
    """Raised when authentication fails"""
    pass


class ModelNotFoundError(APIError):
    """Raised when model is not found"""
    pass


class InvalidRequestError(APIError):
    """Raised when request is invalid"""
    pass