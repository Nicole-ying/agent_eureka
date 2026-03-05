"""
简化版 LLM 工具函数
提供 query_llm 和 safe_parse_json 功能
"""

import json
import re
import os
from typing import Any, Dict

import config


def query_llm(prompt: str, temperature: float = None, max_tokens: int = None) -> str:
    """
    调用LLM生成响应
    
    Args:
        prompt: 提示词
        temperature: 温度参数（可选，默认使用config中的值）
        max_tokens: 最大token数（可选，默认使用config中的值）
    
    Returns:
        LLM的响应文本
    """
    if temperature is None:
        temperature = config.LLM_TEMPERATURE
    if max_tokens is None:
        max_tokens = config.LLM_MAX_TOKENS
    
    if config.LLM_PROVIDER == "ollama":
        return _query_ollama(prompt, temperature, max_tokens)
    else:
        raise ValueError(f"Unsupported LLM provider: {config.LLM_PROVIDER}")


def _query_ollama(prompt: str, temperature: float, max_tokens: int) -> str:
    """
    使用Ollama API调用本地LLM
    
    Args:
        prompt: 提示词
        temperature: 温度参数
        max_tokens: 最大token数
    
    Returns:
        LLM响应文本
    """
    import requests
    import time

    # 若配置指定了 Ollama 的 GPU 相关环境变量，则在本进程内设置
    if getattr(config, "OLLAMA_CUDA_VISIBLE_DEVICES", None):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(config.OLLAMA_CUDA_VISIBLE_DEVICES)
    if getattr(config, "OLLAMA_LLM_LIBRARY", None):
        os.environ["OLLAMA_LLM_LIBRARY"] = str(config.OLLAMA_LLM_LIBRARY)

    url = f"{config.OLLAMA_BASE_URL}/api/generate"
    
    payload = {
        "model": config.OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
    }
    
    print(f"🤖 调用LLM: {config.OLLAMA_MODEL}")
    print(f"   Prompt长度: {len(prompt)} 字符")
    
    start_time = time.time()
    
    try:
        response = requests.post(url, json=payload, timeout=120)  # 降低到2分钟
        response.raise_for_status()
        result = response.json()
        
        elapsed = time.time() - start_time
        response_text = result.get("response", "")
        print(f"✅ LLM响应成功 (耗时: {elapsed:.1f}秒, 长度: {len(response_text)} 字符)")
        
        return response_text
    except requests.exceptions.Timeout:
        elapsed = time.time() - start_time
        print(f"❌ Ollama API 超时 ({elapsed:.1f}秒)")
        print(f"   提示: 模型 '{config.OLLAMA_MODEL}' 可能响应太慢或prompt太长")
        return ""
    except requests.exceptions.ConnectionError as e:
        print(f"❌ 无法连接到Ollama服务: {config.OLLAMA_BASE_URL}")
        print(f"   请确保 Ollama 正在运行: ollama serve")
        return ""
    except requests.exceptions.HTTPError as e:
        print(f"❌ Ollama API 返回错误: {e}")
        if "404" in str(e):
            print(f"   模型 '{config.OLLAMA_MODEL}' 不存在")
            print(f"   可用模型: ollama list")
        return ""
    except requests.exceptions.RequestException as e:
        print(f"❌ Ollama API 调用失败: {e}")
        return ""
    except Exception as e:
        print(f"❌ 解析响应失败: {e}")
        return ""


def safe_parse_json(text: str) -> Any:
    """
    安全地解析JSON文本
    
    处理常见的JSON格式问题：
    - 移除markdown代码块标记
    - 移除deepseek-r1的<think>标签
    - 修复三引号字符串
    - 提取JSON对象/数组（支持嵌套）
    - 容错处理
    
    Args:
        text: 包含JSON的文本
    
    Returns:
        解析后的Python对象，失败返回{}
    """
    if not text or not isinstance(text, str):
        print(f"⚠️  safe_parse_json: 输入为空或非字符串")
        return {}
    
    print(f"🔍 JSON解析开始 (原始长度: {len(text)} 字符)")
    
    # 0. 如果存在 <Action> 标签，只提取 <Action> 标签内的内容
    action_match = re.search(r'<Action>(.*?)</Action>', text, flags=re.DOTALL | re.IGNORECASE)
    if action_match:
        print("🔍 发现 <Action> 标签，将仅解析该标签内部内容")
        text = action_match.group(1)
    else:
        # 如果没有 <Action>，尝试移除 <Thought> 标签，以免里面干扰
        text = re.sub(r'<Thought>.*?</Thought>', '', text, flags=re.DOTALL | re.IGNORECASE)
        print("🔍 未发现 <Action> 标签，已移除 <Thought> 块(若有)作为降级处理")

    # 1. 移除markdown代码块标记
    text = re.sub(r'```json\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'```\s*', '', text)
    text = text.strip()
    
    # 2. 移除deepseek-r1的<think>标签和其他可能的标签
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<output>.*?</output>', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = text.strip()
    
    # 3. 移除JSON外的Python代码块（LLM常在JSON后面添加示例代码）
    # 只保留第一个完整的JSON对象
    if '{' in text:
        start = text.find('{')
        # 找到匹配的}
        count = 0
        end = start
        for i in range(start, len(text)):
            if text[i] == '{':
                count += 1
            elif text[i] == '}':
                count -= 1
                if count == 0:
                    end = i + 1
                    break
        if end > start:
            text = text[start:end]
    
    # 4. 修复Python三引号问题 (JSON不支持三引号)
    # 将 """...""" 转换为 "..."，并转义其中的换行符和引号
    def replace_triple_quotes(match):
        content = match.group(1)
        # 转义内部的双引号
        content = content.replace('\\', '\\\\')  # 先转义反斜杠
        content = content.replace('"', '\\"')     # 转义双引号
        content = content.replace('\n', '\\n')    # 转义换行
        content = content.replace('\r', '\\r')    # 转义回车
        content = content.replace('\t', '\\t')    # 转义制表符
        return f'"{content}"'
    
    # 匹配三引号字符串（只匹配在JSON字符串值中的三引号）
    # 警告：如果LLM在compute_reward值中使用了三引号，可能会包含过多内容
    original_text = text
    text = re.sub(r'"""(.*?)"""', replace_triple_quotes, text, flags=re.DOTALL)
    if text != original_text:
        print(f"⚠️  检测到三引号！已转换为普通字符串")
        print(f"📝 转换后长度: {len(text)} (原始: {len(original_text)})")
    
    # 5. 尝试直接解析
    print(f"🔍 尝试直接解析 (处理后长度: {len(text)} 字符)")
    print(f"📝 处理后内容 (前150字符): {text[:150]}")
    try:
        result = json.loads(text)
        print(f"✅ JSON解析成功: {list(result.keys()) if isinstance(result, dict) else type(result).__name__}")
        return result
    except json.JSONDecodeError as e:
        print(f"⚠️  直接解析失败: {e}")
        pass
    
    # 6. 使用更智能的方式提取JSON对象 {...}
    print(f"🔍 尝试提取平衡的JSON对象...")
    start_idx = text.find('{')
    if start_idx != -1:
        # 从第一个{开始，找到匹配的}
        json_str = _extract_balanced_json(text[start_idx:], '{', '}')
        if json_str:
            print(f"📝 提取的JSON (前150字符): {json_str[:150]}")
            try:
                result = json.loads(json_str)
                print(f"✅ 提取后解析成功!")
                return result
            except json.JSONDecodeError as e:
                print(f"⚠️  提取后仍解析失败: {e}")
    
    # 7. 尝试提取JSON数组 [...]
    start_idx = text.find('[')
    if start_idx != -1:
        json_str = _extract_balanced_json(text[start_idx:], '[', ']')
        if json_str:
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass
    
    # 8. 所有尝试都失败，返回空字典
    print(f"❌ JSON解析完全失败，返回空字典 {{}}")
    return {}


def _extract_balanced_json(text: str, open_char: str, close_char: str) -> str:
    """
    提取平衡的JSON结构
    
    Args:
        text: 文本（从open_char开始）
        open_char: 开始字符 ('{' 或 '[')
        close_char: 结束字符 ('}' 或 ']')
    
    Returns:
        提取的JSON字符串，失败返回空字符串
    """
    if not text or text[0] != open_char:
        return ""
    
    depth = 0
    in_string = False
    escape = False
    
    for i, char in enumerate(text):
        if escape:
            escape = False
            continue
            
        if char == '\\':
            escape = True
            continue
            
        if char == '"' and not escape:
            in_string = not in_string
            continue
            
        if not in_string:
            if char == open_char:
                depth += 1
            elif char == close_char:
                depth -= 1
                if depth == 0:
                    return text[:i+1]
    
    return ""


def extract_code_block(text: str, language: str = "python") -> str:
    """
    从文本中提取代码块
    
    Args:
        text: 包含代码块的文本
        language: 代码语言（默认python）
    
    Returns:
        提取的代码，如果没有找到返回原文本
    """
    # 尝试提取指定语言的代码块
    pattern = rf'```{language}\s*\n(.*?)\n```'
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    
    # 尝试提取任意代码块
    pattern = r'```.*?\n(.*?)\n```'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    
    # 没有代码块，返回原文本
    return text.strip()
