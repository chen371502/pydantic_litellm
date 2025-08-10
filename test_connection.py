"""
简化版连接测试，用于调试LLM连接
"""

import requests
import json
from llm_utils import LLMWrapper

def test_direct_connection():
    """直接测试LLM Studio连接"""
    print("=== 直接连接测试 ===")
    
    try:
        # 测试模型列表
        response = requests.get("http://192.168.10.41:1234/v1/models", timeout=10)
        print(f"状态码: {response.status_code}")
        
        if response.status_code == 200:
            models = response.json()
            print(f"可用模型: {models}")
        else:
            print(f"错误响应: {response.text}")
            
    except Exception as e:
        print(f"连接错误: {e}")

def test_litellm_connection():
    """测试LiteLLM连接"""
    print("\n=== LiteLLM连接测试 ===")
    
    try:
        import litellm
        
        # 设置LiteLLM
        litellm.api_key = "not-needed"
        litellm.api_base = "http://192.168.10.41:1234/v1"
        
        # 测试简单调用
        response = litellm.completion(
            model="openai/qwen3/qwen3-coder-30b",
            messages=[{"role": "user", "content": "你好"}],
            timeout=10
        )
        
        print("✅ LiteLLM连接成功")
        print(f"响应: {response.choices[0].message.content[:100]}...")
        
    except Exception as e:
        print(f"❌ LiteLLM连接失败: {e}")

def test_llm_wrapper():
    """测试LLM包装器"""
    print("\n=== LLM包装器测试 ===")
    
    try:
        llm = LLMWrapper(endpoint="http://192.168.10.41:1234/v1")
        print("✅ LLM包装器初始化成功")
        
        # 测试配置
        config = llm.get_config()
        print(f"配置: {config}")
        
        # 测试简单聊天
        response = llm.chat_completion("你好，请回复'你好世界'")
        print("✅ 聊天测试成功")
        print(f"响应: {response.choices[0]['message']['content']}")
        
    except Exception as e:
        print(f"❌ LLM包装器测试失败: {type(e).__name__}: {e}")

if __name__ == "__main__":
    test_direct_connection()
    test_litellm_connection()
    test_llm_wrapper()