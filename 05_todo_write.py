import os
import ast
import json
import glob
import subprocess

# from dataclasses import dataclass, field

from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(override=True)

WORKDIR = Path.cwd()
client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))
MODEL = os.getenv("MODEL")
CURRENT_TODOS: list[dict] = []
# PLAN_REMINER_INTERVAL = 3

SYSTEM = f"""
You are a coding agent at {WORKDIR}. Use tools to solve tasks. Act, don't explain.
Use the todo_write tool for multi-step work.
Update status as you go.
"""

# --- TOOLS SECTION (DEF/SCHEMA/HANDLER) ---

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

def run_glob(pattern: str) -> str:
    try:
        results = []
        for match in glob.glob(pattern, root_dir=WORKDIR):
            if (WORKDIR / match).resolve().is_relative_to(WORKDIR):
                results.append(match)
        return "\n".join(results) if results else "(no matches)"
    except Exception as e:
        return f"Error: {e}"

def _normalize_todos(todos): # 各个返回的字段必须统一数目
    if isinstance(todos, str):
        try: 
            todos = json.loads(todos)
        except json.JSONDecodeError:
            try: 
                todos = ast.literal_eval(todos)
            except (SyntaxError, ValueError): 
                return None, "Error: todos must be a list or JSON array string."
    
    if not isinstance(todos, list): 
        return None, "Error: todos must be a list."
    
    for i, t in enumerate(todos):
        if not isinstance(t, dict):
            return None, f"Error: todos[{i}] must be an object."
        if "content" not in t or "status" not in t:
            return None, f"Error: todos[{i}] missing 'content' or 'status' key."
        if t["status"] not in ("pending", "in_progress", "completed"):
            return None, f"Error: todos[{i}] has invalid status '{t['status']}'"
    
    return todos, None

def run_todo_write(todos: list) -> str:
    global CURRENT_TODOS # 传递到下一轮对话
    todos, error = _normalize_todos(todos)
    if error:
        return error
    CURRENT_TODOS = todos
    lines = ["\n\033[33m## Current Tasks\033[0m"]
    for t in CURRENT_TODOS:
        icon = {
            "pending": " ", 
            "in_progress": "\033[36m▸\033[0m", 
            "completed": "\033[32m✓\033[0m"
        }[t['status']] # 更新 to-do 任务，作为下一轮 tool call 的 context
        lines.append(f"     [{icon}]{t['content']}")
    print("\n".join(lines)) # 换行在 print 执行，lines 进行 append 即可
    return f"Updated {len(CURRENT_TODOS)} tasks"


TOOL_HANDLERS = {
    "bash":         lambda **kw: run_bash(kw["command"]), 
    "read_file":    lambda **kw: run_read(kw["path"], kw.get("limit")), # .get()提供默认值，避免KeyError
    "write_file":   lambda **kw: run_write(kw["path"], kw["content"]), 
    "edit_file":    lambda **kw: run_edit(kw["path"], kw["old_text"], kw["new_text"]),
    "glob":         lambda **kw: run_glob(kw["pattern"]), 
    "todo_write":         lambda **kw: run_todo_write(kw["todos"])
}

TOOLS = [ # tool schema 目的是为 tool 提供 args
    {
        "type": "function", 
        "function": { # "function"类型对应"function"字段
            "name": "todo_write", 
            "description": "Create and manage a task list for your current coding session.", 
            "parameters": {
                "type": "object", 
                "properties": {
                    "todos": {
                        "type": "array", # 对应 run_todo_write() 规定的 list 字段类型 
                        "items": { # openai 规定：array -> items, function -> function
                            "type": "object", # 对应 dict 字段类型
                            "properties": {
                                "content": {"type": "string"}, 
                                "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}
                            }, 
                            "required": ["content", "status"] # properties 
                        }
                    }
                }, 
                "required": ["todos"] # properties
            }
        }
    },
    {
        "type": "function", 
        "function": {
            "name": "bash", # 工具名称
            "description": "Run a shell command.", # 工具描述
            "parameters": { 
                "type": "object", 
                "properties": { # 变量列表
                    "command": {"type": "string"} # 变量名
                }, 
                "required": ["command"] # 必需变量名
            }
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
                }, 
                "required": ["path"]
            }
        }
    }, 
    {
        "type": "function", 
        "function": {
            "name": "write_file", 
            "description": "Write content to file.", 
            "parameters": {
                "type": "object", 
                "properties": {
                    "path": {"type": "string"}, 
                    "content": {"type": "string"}
                },
                "required": ["path", "content"]
            }
        }
    }, 
    {
        "type": "function", 
        "function": {
            "name": "edit_file", 
            "description": "Edit file by replacing old text with new text.", 
            "parameters": {
                "type": "object", 
                "properties": {
                    "path": {"type": "string"}, 
                    "old_text": {"type": "string"}, 
                    "new_text": {"type": "string"}
                },
                "required": ["path", "old_text", "new_text"]
            }
        }
    }, 
    {
        "type": "function", 
        "function": {
            "name": "glob", 
            "description": "Find files matching a glob pattern.", 
            "parameters": {
                "type": "object", 
                "properties": {
                    "pattern": {"type": "string"}
                }, 
                "required": ['pattern']
            }
        }
    }
]



# --- HOOKS (HOOKS/REGISTER_HOOKS) ---

HOOKS = {
    "UserPromptSubmit": [], 
    "PreToolUse": [], 
    "PostToolUse": [], 
    "Stop": []
}

def register_hook(event: str, callback): 
    HOOKS[event].append(callback)

def trigger_hooks(event: str, *args): 
    for callback in HOOKS[event]: # callback hooks 是一个 list of hooks
        result = callback(*args)
        if result is not None: 
            return result
    return None

def context_inject_hook(query: str): 
    """UserPromptSubmit: log working directory"""
    print(f"\033[90m[HOOK] UserPromptSubmit: working in {WORKDIR}\033[0m")
    return None

DENY_LIST = ["rm -rf /", "sudo", "shutdown", "reboot", "mkfs", "dd if="]

def permission_hook(call): 
    """PreToolUse: deny list check."""
    if call.function.name == "bash": 
        try: 
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            try: 
                args = ast.literal_eval(call.function.arguments)
            except (SyntaxError, ValueError): 
                args = {}
        
        for p in DENY_LIST:
            if p in args.get("command", ""):
                print(f"\n\033[31m⛔ Blocked: '{p}'\033[0m")
                return "Permission denied"
    return None

def log_hook(call): 
    """PreToolUse: log tool calls."""
    print(f"\033[90m[HOOK] {call.function.name}\033[0m")
    return None

def summary_hook(messages: list):
    """Stop: print tool call count."""
    tool_count = sum( # 记录任何全部历史对话中 tool_call 的次数并在终端展示数据
        1 for m in messages if m.get("role") == "tool"
    )
    print(f"\033[90m[HOOKS] Stop: session used {tool_count} tool calls\033[0m")
    return None


register_hook("UserPromptSubmit", context_inject_hook)
register_hook("PreToolUse", permission_hook)
register_hook("PreToolUse", log_hook)
register_hook("Stop", summary_hook)
        

# --- AGENT_LOOP ---

def _normalize_messages(messages: list) -> list:
    normalized = [{"role": "system", "content": SYSTEM}]
    for msg in messages:
        clean = {
            "role": msg.get("role"), 
            "content": msg.get("content")
        }
        if "tool_calls" in msg:
            clean["tool_calls"] = msg["tool_calls"] # 直接复用旧有历史记录
        if "tool_call_id" in msg:
            clean["tool_call_id"] = msg["tool_call_id"] # 直接复用旧有历史记录

        normalized.append(clean)
    return normalized

rounds_since_todo = 0

def agent_loop(messages: list): 
    global rounds_since_todo

    while True:
        # nag reminder - 超过阈值更新 todos  
        if rounds_since_todo >= 3 and messages:
            messages.append(
                {
                    "role": "user", 
                    "content": "<reminder> Update your todos. </reminder>"
                }
            )
            rounds_since_todo = 0
        
        # 发送消息并获取响应
        resp = client.chat.completions.create(
            model=MODEL,
            messages=_normalize_messages(messages), # SYSTEM 已经在 _normalize_messages() 中
            tools=TOOLS,
            max_tokens=8000
        )
        msg = resp.choices[0].message # 核心变量

        assistant_msg = {
            "role": "assistant", 
            "content": msg.content or ""
        }

        if msg.tool_calls: # 手动拼装工具调用相关的历史记录
            assistant_msg["tool_calls"] = [ # 包括 tool_call 的组件，非结果
                {
                    "id": call.id, 
                    "type": call.type, 
                    "function": {
                        "name": call.function.name, 
                        "arguments": call.function.arguments or "{}"
                    }
                }
                for call in msg.tool_calls
            ]

        messages.append(assistant_msg)
        
        # Stop Hook
        if resp.choices[0].finish_reason != "tool_calls": 
            trigger_hooks("Stop", messages)
            return None
        
        rounds_since_todo += 1

        # 记录调用工具和 hooks 的记录
        for call in msg.tool_calls:
            if not msg.tool_calls: # msg.tool_calls, msg.content, msg.role
                continue
            
            # PreToolUse Hook
            blocked_signal = trigger_hooks("PreToolUse", call)
            if blocked_signal:
                # 记录 PreToolUse Hook
                messages.append(
                    {
                        "role": "tool", 
                        "tool_call_id": call.id, 
                        "content": str(blocked_signal)
                    }
                )
                continue
            
            handler = TOOL_HANDLERS.get(call.function.name)

            try: 
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                try: 
                    args = ast.literal_eval(call.function.arguments)
                except (SyntaxError, ValueError): 
                    args = {}

            output = handler(**args) if handler else f"Unknown: {call.function.name}"

            # PostToolUse Hook
            trigger_hooks("PostToolUse", call, output) # PostToolUse 并不固定，可以传递任意变量

            # nag reminer - 调用 todo_write 更新 todos
            if call.function.name == "todo_write": 
                rounds_since_todo = 0

            # 将 tool_call 和 hooks 的记录添加进历史对话中
            messages.append( # 包括 tool call 的结果
                {
                    "role": "tool", 
                    "tool_call_id": call.id, 
                    "content": str(output) 
                }
            )


if __name__ == "__main__":
    print("s05: TodoWrite - plan before execute, nag if you forget")
    print("Type a question, press Enter. Type q to quit.\n")

    history = []
    while True:
        try: 
            query = input("\033[36mS05 >> \33[0m") # 输入提示符，带颜色
        except (EOFError, KeyboardInterrupt): # 捕获Ctrl+D和Ctrl+C以优雅地退出
            break
        if query.strip().lower() in ("q", "exit", ""): # 输入"q"、"exit"或空字符串退出循环
            break
        trigger_hooks("UserPromptSubmit", query)
        
        history.append({"role": "user", "content": query})
        agent_loop(history)
        print(history[-1]["content"])
        print()
