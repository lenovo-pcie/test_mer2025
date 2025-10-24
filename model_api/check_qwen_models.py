#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查 Qwen 服务器上可用的模型列表
"""

import requests
import json
import os

def check_available_models(api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"):
    """
    检查 Qwen 服务器上可用的模型
    
    Args:
        api_key (str): DashScope API 密钥
        base_url (str): API 基础 URL
    
    Returns:
        dict: 包含模型信息的字典
    """
    # 设置请求头
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    # 构造获取模型列表的 URL
    models_url = f"{base_url}/models"
    
    try:
        # 发送 GET 请求获取模型列表
        response = requests.get(models_url, headers=headers)
        
        if response.status_code == 200:
            models_data = response.json()
            return models_data
        else:
            print(f"❌ 请求失败，状态码: {response.status_code}")
            print(f"错误信息: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ 请求过程中发生错误: {e}")
        return None

def check_chat_models(api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"):
    """
    检查可用于聊天补全的模型
    
    Args:
        api_key (str): DashScope API 密钥
        base_url (str): 聊天补全 API URL
    
    Returns:
        dict: 包含模型信息的字典
    """
    # 设置请求头
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    # 构造测试请求来确定支持的模型
    test_payload = {
        "model": "qwen-turbo",  # 测试一个常见的模型
        "messages": [{"role": "user", "content": "你好"}],
        "max_tokens": 10
    }
    
    try:
        # 发送 POST 请求测试模型
        response = requests.post(base_url, headers=headers, data=json.dumps(test_payload))
        
        # 尝试从响应中提取模型信息
        if response.status_code in [200, 400, 401, 404]:  # 即使是错误响应也可能包含模型信息
            return {
                "status_code": response.status_code,
                "response": response.text,
                "headers": dict(response.headers)
            }
        else:
            print(f"❌ 请求失败，状态码: {response.status_code}")
            print(f"错误信息: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ 请求过程中发生错误: {e}")
        return None

def save_to_file(content, filename):
    """将内容保存到文件"""
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"✅ 结果已保存到文件: {filename}")
    except Exception as e:
        print(f"❌ 保存文件时出错: {e}")

def main():
    """主函数"""
    print("🔍 检查 Qwen 服务器可用模型")
    
    # 从环境变量获取 API 密钥
    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        # api_key = input("请输入您的 DashScope API 密钥: ")
        api_key = "sk-91a995ad8299461db18e49f3360be2ea"
    
    if not api_key:
        print("❌ 未提供 API 密钥")
        return
    
    # 准备保存结果的字符串
    result_content = "Qwen 服务器可用模型列表\n"
    result_content += "=" * 50 + "\n"
    
    print("\n📡 正在检查模型列表...")
    result_content += "\n📡 模型列表检查结果:\n"
    
    # 检查所有可用模型
    models_info = check_available_models(api_key)
    
    if models_info:
        print("\n✅ 成功获取模型列表:")
        models_json = json.dumps(models_info, indent=2, ensure_ascii=False)
        print(models_json)
        result_content += models_json + "\n"
    else:
        error_msg = "❌ 无法获取模型列表\n"
        print(error_msg)
        result_content += error_msg
    
    print("\n💬 正在检查聊天补全模型...")
    result_content += "\n💬 聊天补全模型检查结果:\n"
    
    # 检查聊天补全模型
    chat_models_info = check_chat_models(api_key)
    
    if chat_models_info:
        success_msg = "\n✅ 聊天补全模型检查结果:\n"
        print(success_msg)
        result_content += success_msg
        
        status_msg = f"状态码: {chat_models_info['status_code']}\n"
        print(status_msg)
        result_content += status_msg
        
        headers_msg = "响应头信息:\n"
        print(headers_msg)
        result_content += headers_msg
        
        for key, value in chat_models_info['headers'].items():
            header_msg = f"  {key}: {value}\n"
            print(header_msg)
            result_content += header_msg
            
        response_msg = f"响应内容: {chat_models_info['response'][:500]}{'...' if len(chat_models_info['response']) > 500 else ''}\n"
        print(response_msg)
        result_content += response_msg
    else:
        error_msg = "❌ 无法检查聊天补全模型\n"
        print(error_msg)
        result_content += error_msg
    
    # 保存结果到文件
    save_to_file(result_content, "models_list.txt")

if __name__ == "__main__":
    main()