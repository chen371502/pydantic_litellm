"""
LLM Studio specific examples
"""

import asyncio
from llm_utils import LLMWrapper, Message, MessageRole


def llm_studio_basic():
    """Basic LLM Studio usage"""
    print("=== LLM Studio Basic Usage ===")
    
    # 使用默认的LLM Studio配置
    llm = LLMWrapper()
    
    # 测试连接
    try:
        response = llm.chat_completion("你好，请确认你已经连接到LLM Studio")
        print("✅ 成功连接到LLM Studio")
        print(f"响应: {response.choices[0]['message']['content']}")
    except Exception as e:
        print(f"❌ 连接失败: {e}")
        print("请确保LLM Studio在 http://192.168.10.41:1234/v1 运行")
    print()


def llm_studio_custom_config():
    """LLM Studio with custom configuration"""
    print("=== LLM Studio Custom Configuration ===")
    
    # 自定义配置
    llm = LLMWrapper(
        endpoint="http://192.168.10.41:1234/v1",
        model="local-model",
        timeout=30,
        max_retries=3
    )
    
    response = llm.chat_completion(
        "请简要介绍LLM Studio是什么",
        temperature=0.5
    )
    print(f"响应: {response.choices[0]['message']['content']}")
    print()


def llm_studio_streaming():
    """LLM Studio streaming example"""
    print("=== LLM Studio Streaming ===")
    
    llm = LLMWrapper(
        endpoint="http://192.168.10.41:1234/v1"
    )
    
    # 流式对话
    messages = [
        {"role": "system", "content": "你是一个专业的AI助手，专门帮助用户使用LLM Studio"},
        {"role": "user", "content": "请详细介绍LLM Studio的功能和优势"}
    ]
    
    print("流式响应:")
    for chunk in llm.chat_completion_stream(messages, temperature=0.7):
        if chunk.get('choices') and chunk['choices'][0].get('delta', {}).get('content'):
            print(chunk['choices'][0]['delta']['content'], end="", flush=True)
    print("\n")


def llm_studio_code_generation():
    """LLM Studio code generation example"""
    print("=== LLM Studio Code Generation ===")
    
    llm = LLMWrapper(endpoint="http://192.168.10.41:1234/v1")
    
    # 代码生成
    prompt = """
    请生成一个Python函数，用于计算斐波那契数列的第n项。
    要求：
    1. 使用递归方法
    2. 包含输入验证
    3. 添加适当的文档字符串
    4. 包含示例用法
    """
    
    response = llm.chat_completion(
        prompt,
        temperature=0.3,
        max_tokens=500
    )
    
    print("生成的代码:")
    print("-" * 40)
    print(response.choices[0]['message']['content'])
    print("-" * 40)
    print()


def llm_studio_text_completion():
    """LLM Studio text completion example"""
    print("=== LLM Studio Text Completion ===")
    
    llm = LLMWrapper(endpoint="http://192.168.10.41:1234/v1")
    
    # 文本补全
    prompt = "Python是一种"
    
    response = llm.text_completion(
        prompt,
        max_tokens=200,
        temperature=0.8
    )
    
    print(f"补全结果: {prompt}{response['choices'][0]['text']}")
    print()


async def llm_studio_async_examples():
    """LLM Studio async examples"""
    print("=== LLM Studio Async Examples ===")
    
    llm = LLMWrapper(endpoint="http://192.168.10.41:1234/v1")
    
    # 异步对话
    tasks = [
        llm.chat_completion_async("什么是机器学习？"),
        llm.chat_completion_async("什么是深度学习？"),
        llm.chat_completion_async("什么是神经网络？")
    ]
    
    responses = await asyncio.gather(*tasks)
    
    for i, response in enumerate(responses, 1):
        print(f"问题{i}: {response.choices[0]['message']['content']}")
        print()


def llm_studio_error_handling():
    """LLM Studio error handling example"""
    print("=== LLM Studio Error Handling ===")
    
    # 测试错误处理
    try:
        # 使用无效的endpoint
        llm = LLMWrapper(endpoint="http://invalid-endpoint:1234")
        response = llm.chat_completion("测试错误处理")
    except Exception as e:
        print(f"捕获到错误 (预期): {type(e).__name__}: {e}")
    
    # 使用有效endpoint
    llm = LLMWrapper(endpoint="http://192.168.10.41:1234/v1")
    try:
        response = llm.chat_completion("测试正常连接")
        print("✅ 正常连接成功")
    except Exception as e:
        print(f"❌ 连接失败: {e}")
    print()


def run_llm_studio_examples():
    """Run all LLM Studio examples"""
    print("LLM Studio Integration Examples")
    print("=" * 50)
    
    try:
        llm_studio_basic()
        llm_studio_custom_config()
        llm_studio_streaming()
        llm_studio_code_generation()
        llm_studio_text_completion()
        llm_studio_error_handling()
        
        # Run async examples
        asyncio.run(llm_studio_async_examples())
        
    except Exception as e:
        print(f"Error running LLM Studio examples: {e}")
        print("请确保:")
        print("1. LLM Studio正在运行")
        print("2. 地址是 http://192.168.10.41:1234/v1")
        print("3. 网络连接正常")


if __name__ == "__main__":
    run_llm_studio_examples()