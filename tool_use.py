import os
import json
import subprocess
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(override=True)

WORKDIR = Path.cwd()
client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))
MODEL = os.getenv("MODEL")

SYSTEM = f"""
You are a coding agent at {WORKDIR}. Use tools to solve tasks. Act, don't explain.
"""

def safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve() # 拼接操作不自动保证安全
    if not path.is_relative_to(WORKDIR): 
        raise ValueError(f"Path escapes workspace: {p}") # 终止程式
    return path

def run_bash(command: str) -> str: 
    # 两种退出方式：危险指令和超时
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked." 
    try: 
        r = subprocess.run(
            command, 
            shell=True,
            cwd=WORKDIR, 
            capture_output=True, 
            text=True, 
            timeout=120
        )
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"

def run_read(path: str, limit: int=None) -> str:
    try:
        text = safe_path(path).read_text() # 读取Path对象内容
        lines = text.splitlines() # 将内容按行分割成列表
        if limit and limit < len(lines): 
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)[:50000]
    except Exception as e:
        return f"Error: {e}"

def run_write(path: str, content: str) -> str:
    try: 
        path = safe_path(path)
        path.parent.mkdir(parents=True, exist_ok=True) # 确保父文件夹存在
        path.write_text(content) # 将内容写进Path对象，前提是父文件夹已经建立
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"

def run_edit(path: str, old_text: str, new_text: str) -> str: 
    try: 
        path = safe_path(path)
        content = path.read_text() # 读取Path对象内容
        if old_text not in content:
            return f"Error: Text not found in {path}"
        path.write_text(content.replace(old_text, new_text, 1)) # 替换以编辑
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"

CONCURRENCY_SAFE = {"read_file"}
CONCURRENCY_UNSAFE = {"write_file", "edit_file"}

TOOL_HANDLERS = {
    "bash":         lambda **kw: run_bash(kw["command"]), 
    "read_file":    lambda **kw: run_read(kw["path"], kw.get("limit")), # .get()提供默认值，避免KeyError
    "write_file":   lambda **kw: run_write(kw["path"], kw["content"]), 
    "edit_file":    lambda **kw: run_edit(kw["path"], kw["old_text"], kw["new_text"]),
}

TOOLS = [
    {
        "type": "function", 
        "function": {
            "name": "bash", # 工具名称
            "description": "Run a shell command.", # 工具描述
            "parameters": { 
                "type": "object", 
                "properties": { # 变量列表
                    "command": {"type": "string"} # 变量名
                }
            }, 
            "required": ["command"] # 必需变量名
        }
    }, 
    {
        "type": "function", 
        "function": {
            "name": "read_file", 
            "description": "Read file contents.", 
            "parameters": {
                "type": "object", 
                "properties": {
                    "path": {"type": "string"}, 
                    "limit": {"type": "integer"}
                }
            }, 
            "required": ["path"]
        }
    }, 
    {
        "type": "fucntion", 
        "fucntion": {
            "name": "write_file", 
            "description": "Write content to file.", 
            "parameters": {
                "type": "object", 
                "properties": {
                    "path": {"type": "string"}, 
                    "content": {"type": "string"}
                }
            }, 
            "required": ["path", "content"]
        }
    }, 
    {
        "type": "fucntion", 
        "fucntion": {
            "name": "edit_file", 
            "description": "Edit file by replacing old text with new text.", 
            "parameters": {
                "type": "object", 
                "properties": {
                    "path": {"type": "string"}, 
                    "old_text": {"type": "string"}, 
                    "new_text": {"type": "string"}
                }
            }, 
            "required": ["path", "old_text", "new_text"]
        }
    }
]

def normalize_messages(messages: list) -> list:
    normalized = [{"role": "system", "content": SYSTEM}]
    for msg in messages:
        clean = {
            "role": msg.get("role"), 
            "content": msg.get("content"), 
            "tool_calls": msg.get("tool_calls")
        }
        normalized.append(clean)
    return normalized

def agent_loop(messages: list): 
    while True: 
        # 发送消息并获取响应
        resp = client.chat.completions.create(
            model=MODEL,
            messages=normalize_messages(messages),
            tools=TOOLS,
            max_tokens=8000
        )
        msg = resp.choices[0].message

        # 记录assistant调用工具的消息（"role": "assistant"）
        assistant_msg = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": call.id, 
                    "type": call.type,
                    "function": {
                        "name": call.function.name, 
                        "arguments": call.function.arguments
                    }
                } for call in msg.tool_calls
            ]
        messages.append(assistant_msg)

        # 如果assistant没有工具调用，结束本轮循环
        if resp.choices[0].finish_reason != "tool_calls": 
            return msg.content
        
        # 记录工具调用结果的消息（"role": "tool"）
        for call in msg.tool_calls:
            handler = TOOL_HANDLERS.get(call.function.name)
            if not handler:
                output = f"Unknown tool: {call.function.name}"
            else:
                args = json.loads(call.function.arguments)
                output = handler(**args)
            
            print(f"> {call.function.name}:")
            print(str(output)[:200])

            messages.append({
                "role": "tool", 
                "tool_call_id": call.id, 
                "content": output
            })

if __name__ == "__main__":
    history = []
    while True:
        try: 
            query = input("\033[36ms02 >> \33[0m") # 输入提示符，带颜色
        except (EOFError, KeyboardInterrupt): # 捕获Ctrl+D和Ctrl+C以优雅地退出
            break
        if query.strip().lower() in ("q", "exit", ""): # 输入"q"、"exit"或空字符串退出循环
            break
        
        history.append({"role": "user", "content": query})
        response = agent_loop(history)
        if response:
            print(response)
        print()
