# LLM Utils - 统一的LLM包装器

一个基于LiteLLM的Python包装器，提供统一的接口来访问任何LLM provider，特别是针对LLM Studio环境进行了优化。

## 功能特性

- 🚀 **统一接口**: 使用相同的代码调用任何LLM provider
- 🔧 **LLM Studio支持**: 针对LLM Studio (http://192.168.10.41:1234/v1) 优化
- ⚡ **流式响应**: 支持同步和异步流式输出
- 🔄 **自动重试**: 指数退避重试机制
- 🔒 **错误处理**: 完善的错误处理和异常分类
- ⚙️ **灵活配置**: 支持配置文件、环境变量和参数配置
- 🎯 **类型安全**: 完整的类型注解和Pydantic模型

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 基本使用

#### 1. LLM Studio (默认)
```python
from llm_utils import LLMWrapper

# 使用默认的LLM Studio配置
llm = LLMWrapper()

# 简单对话
response = llm.chat_completion("你好，请介绍一下自己")
print(response.choices[0]['message']['content'])
```

#### 2. 自定义配置
```python
from llm_utils import LLMWrapper

# 自定义配置
llm = LLMWrapper(
    endpoint="http://192.168.10.41:1234/v1",
    model="local-model",
    timeout=30,
    max_retries=3
)
```

#### 3. 多轮对话
```python
messages = [
    {"role": "system", "content": "你是一个有用的AI助手"},
    {"role": "user", "content": "你好"},
    {"role": "assistant", "content": "你好！有什么可以帮助你的？"},
    {"role": "user", "content": "请讲个笑话"}
]

response = llm.chat_completion(messages)
```

#### 4. 流式响应
```python
# 同步流式
for chunk in llm.chat_completion_stream("请写一首诗", temperature=0.8):
    if chunk.get('choices') and chunk['choices'][0].get('delta', {}).get('content'):
        print(chunk['choices'][0]['delta']['content'], end="", flush=True)

# 异步流式
async for chunk in llm.chat_completion_async_stream("异步流式输出"):
    if chunk.get('choices') and chunk['choices'][0].get('delta', {}).get('content'):
        print(chunk['choices'][0]['delta']['content'], end="", flush=True)
```

#### 5. 文本补全
```python
# 文本补全
response = llm.text_completion("Python是一种", max_tokens=100)
print(response['choices'][0]['text'])

# 流式文本补全
for chunk in llm.text_completion_stream("人工智能", max_tokens=50):
    print(chunk['choices'][0]['text'], end="", flush=True)
```

## 高级用法

### 环境变量配置

```bash
export LLM_BASE_URL="http://192.168.10.41:1234/v1"
export LLM_MODEL="local-model"
export LLM_API_KEY="not-needed"
export LLM_TIMEOUT="30"
export LLM_MAX_RETRIES="3"
```

### 错误处理

```python
from llm_utils import LLMWrapper, APIError, RateLimitError

try:
    llm = LLMWrapper()
    response = llm.chat_completion("测试消息")
except RateLimitError as e:
    print(f"请求频率限制: {e}")
except APIError as e:
    print(f"API错误: {e}")
except Exception as e:
    print(f"其他错误: {e}")
```

### 异步并发

```python
import asyncio
from llm_utils import LLMWrapper

async def concurrent_requests():
    llm = LLMWrapper()
    
    tasks = [
        llm.chat_completion_async("什么是机器学习？"),
        llm.chat_completion_async("什么是深度学习？"),
        llm.chat_completion_async("什么是神经网络？")
    ]
    
    responses = await asyncio.gather(*tasks)
    for response in responses:
        print(response.choices[0]['message']['content'])

# 运行异步函数
asyncio.run(concurrent_requests())
```

## API参考

### LLMWrapper类

#### 构造函数参数
- `endpoint`: LLM endpoint URL (默认: http://192.168.10.41:1234/v1)
- `model`: 模型名称 (默认: local-model)
- `api_key`: API密钥 (默认: not-needed)
- `timeout`: 请求超时时间 (秒)
- `max_retries`: 最大重试次数
- `retry_delay`: 重试间隔时间 (秒)

#### 主要方法

**聊天补全:**
- `chat_completion(messages, **kwargs)` - 同步聊天补全
- `chat_completion_async(messages, **kwargs)` - 异步聊天补全
- `chat_completion_stream(messages, **kwargs)` - 同步流式聊天
- `chat_completion_async_stream(messages, **kwargs)` - 异步流式聊天

**文本补全:**
- `text_completion(prompt, **kwargs)` - 同步文本补全
- `text_completion_async(prompt, **kwargs)` - 异步文本补全
- `text_completion_stream(prompt, **kwargs)` - 同步流式文本补全
- `text_completion_async_stream(prompt, **kwargs)` - 异步流式文本补全

## 示例

运行提供的示例：

```bash
# 基本用法示例
python examples/basic_usage.py

# LLM Studio专用示例
python examples/llm_studio_example.py
```

## 故障排除

### 连接问题

1. **确保LLM Studio运行**: 确认LLM Studio正在运行并监听正确的端口
2. **检查网络连接**: 确保可以访问 http://192.168.10.41:1234/v1
3. **验证endpoint**: 使用curl测试连接
   ```bash
   curl http://192.168.10.41:1234/v1/models
   ```

### 常见错误

- `ConnectionError`: 检查LLM Studio是否运行
- `ModelNotFoundError`: 确认模型名称是否正确
- `TimeoutError`: 增加timeout参数值
- `RateLimitError`: 降低请求频率

## 贡献

欢迎提交Issue和Pull Request来改进这个包装器。

## 许可证

MIT License