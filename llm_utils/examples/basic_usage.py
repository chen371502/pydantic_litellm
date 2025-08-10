"""
Basic usage examples for LLM Wrapper
"""

import asyncio
from llm_utils import LLMWrapper, Message, MessageRole


def simple_chat_example():
    """Simple chat completion example"""
    print("=== Simple Chat Example ===")
    
    # Initialize LLM wrapper with LLM Studio
    llm = LLMWrapper(endpoint="http://192.168.10.41:1234/v1")
    
    # Single message chat
    response = llm.chat_completion("你好，请介绍一下自己")
    print(f"Response: {response.choices[0]['message']['content']}")
    print()


def multi_turn_chat_example():
    """Multi-turn chat completion example"""
    print("=== Multi-turn Chat Example ===")
    
    llm = LLMWrapper(endpoint="http://192.168.10.41:1234/v1")
    
    # Multi-turn conversation
    messages = [
        {"role": "system", "content": "你是一个有用的AI助手"},
        {"role": "user", "content": "你好，我叫张三"},
        {"role": "assistant", "content": "你好张三！很高兴认识你。我是一个AI助手，有什么可以帮助你的吗？"},
        {"role": "user", "content": "请问我刚才说了什么名字？"}
    ]
    
    response = llm.chat_completion(messages)
    print(f"Response: {response.choices[0]['message']['content']}")
    print()


def streaming_chat_example():
    """Streaming chat completion example"""
    print("=== Streaming Chat Example ===")
    
    llm = LLMWrapper(endpoint="http://192.168.10.41:1234/v1")
    
    # Streaming response
    print("Streaming response:", end=" ")
    for chunk in llm.chat_completion_stream(
        "请写一个关于人工智能的简短介绍",
        temperature=0.8
    ):
        if chunk.get('choices') and chunk['choices'][0].get('delta', {}).get('content'):
            print(chunk['choices'][0]['delta']['content'], end="", flush=True)
    print("\n")


def text_completion_example():
    """Text completion example"""
    print("=== Text Completion Example ===")
    
    llm = LLMWrapper(endpoint="http://192.168.10.41:1234/v1")
    
    # Text completion
    response = llm.text_completion(
        "人工智能是一种",
        max_tokens=100,
        temperature=0.7
    )
    print(f"Completion: {response['choices'][0]['text']}")
    print()


async def async_chat_example():
    """Async chat completion example"""
    print("=== Async Chat Example ===")
    
    llm = LLMWrapper(endpoint="http://192.168.10.41:1234/v1")
    
    # Async chat
    response = await llm.chat_completion_async("异步调用示例：给我讲个笑话")
    print(f"Async Response: {response.choices[0]['message']['content']}")
    print()


async def async_streaming_example():
    """Async streaming chat completion example"""
    print("=== Async Streaming Example ===")
    
    llm = LLMWrapper(endpoint="http://192.168.10.41:1234/v1")
    
    # Async streaming
    print("Async streaming response:", end=" ")
    async_stream = await llm.chat_completion_async_stream("异步流式输出示例")
    async for chunk in async_stream:
        if chunk.get('choices') and chunk['choices'][0].get('delta', {}).get('content'):
            print(chunk['choices'][0]['delta']['content'], end="", flush=True)
    print("\n")


def configuration_example():
    """Configuration example"""
    print("=== Configuration Example ===")
    
    # Custom configuration
    llm = LLMWrapper(
        endpoint="http://192.168.10.41:1234",
        model="local-model",
        timeout=60,
        max_retries=5
    )
    
    print(f"Config: {llm.get_config()}")
    print()


def run_examples():
    """Run all examples"""
    print("LLM Wrapper Usage Examples")
    print("=" * 50)
    
    try:
        # Run sync examples
        simple_chat_example()
        multi_turn_chat_example()
        streaming_chat_example()
        text_completion_example()
        configuration_example()
        
        # Run async examples
        asyncio.run(async_chat_example())
        asyncio.run(async_streaming_example())
        
    except Exception as e:
        print(f"Error running examples: {e}")
        print("Make sure LLM Studio is running at http://192.168.10.41:1234")


if __name__ == "__main__":
    run_examples()