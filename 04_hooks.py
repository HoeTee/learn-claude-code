import os
import json
import subprocess

# from dataclasses import dataclass, field

from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(override=True)

WORKDIR = Path.cwd()
client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))
MODEL = os.getenv("MODEL")
# PLAN_REMINER_INTERVAL = 3

SYSTEM = f"""
You are a coding agent at {WORKDIR}. Use tools to solve tasks. Act, don't explain.

Use the todo tool for multi-step work.
Keep exactly one step in_progress when a task has multiple steps.
Refresh the plan as work advances. Prefer tools over prose. 
"""

# -- TodoManager: structured state the LLM writes to --
class TodoManager:
    def __init__(self): 
        self.items = []
    
    def update(self, items: list) -> str:
        if len(items) > 20:
            raise ValueError("Max 20 todos allowed.")
        validated = []
        in_progress_count = 0
        for i, item in enumerate(items):
            text = str(item.get("text", "")).strip()
            status = item.get("status", "pending").lower()
            item_id = str(item.get("id", str(i + 1)))
            if not text: 
                raise ValueError(f"Item {item_id}: text required")
            if status not in ("pending", "in_progress", "completed"):
                raise ValueError(f"Item {item_id}: invalid status {status}")
            if status == "in_progress":
                in_progress_count += 1
            validated.append({"id": item_id, "text": text, "status": status})
        if in_progress_count > 1:
            raise ValueError("Only one item can be in_progress.")
        self.items = validated
        return self.render()
    
    def render(self) -> str: 
        if not self.items: 
            return "No todos."
        lines = []
        for item in self.items: 
            mapping = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}
            marker = mapping.get(item["status"])
            lines.append(f"{marker} #{item['id']}: {item['text']}")
        done = sum(1 for item in self.items if item['status'] == "completed")
        lines.append(f"\n({done} /{len(self.items)} completed)")
        return "\n".join(lines)


TODO = TodoManager()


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
        return out[:50000] if out else "(bash running...)"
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


TOOL_HANDLERS = {
    "bash":         lambda **kw: run_bash(kw["command"]), 
    "read_file":    lambda **kw: run_read(kw["path"], kw.get("limit")), # .get()提供默认值，避免KeyError
    "write_file":   lambda **kw: run_write(kw["path"], kw["content"]), 
    "edit_file":    lambda **kw: run_edit(kw["path"], kw["old_text"], kw["new_text"]),
    "todo":         lambda **kw: TODO.update(kw["items"])
}

TOOLS = [
    {
        "type": "function", 
        "function": { # "function"类型对应"function"字段
            "name": "todo", 
            "description": "Update a task list. Track progress on multi-step tasks.", 
            "parameters": {
                "type": "object", 
                "properties": {
                    "items": {
                        "type": "array", 
                        "items": { # "array"类型对应"items"字段
                            "type": "object", 
                            "properties": {
                                "id": {"type": "string", "description": "Unique task ID, such as '1' or '2'."}, 
                                "text": {"type": "string", "description": "Short task description."}, 
                                "status": {"type": "string", "enum": ["pending", "in_progress", "completed"], "description": "Current task status. Use in_progress for exactly one active task."}
                            }, 
                            "required": ["id", "text", "status"]
                        }
                    }
                }, 
                "required": ["items"]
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
        "type": "function", 
        "function": {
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
                }
            }, 
            "required": ["path", "old_text", "new_text"]
        }
    }
]

# 闸门一（拒绝列表）
DENY_LIST = [
    "rm -rf", "sudo", "shutdown", "reboot", "mkfs", "dd if=", "> /dev/sda"
]

def check_deny_list(command: str) -> str | None: 
    for pattern in DENY_LIST:
        if pattern in command:
            return f"Blocked: '{pattern}' is on the deny list."
    return None

# 闸门二（规则匹配）
PERMISSION_RULES = [
    {
        "tools": ["write_file", "edit_file"],
        "check": lambda args: not (WORKDIR / args["path"]).is_relative_to(WORKDIR), # bool 检查是否命中
        "message": "Writing outside workspace"
    }, 
    {
        "tools": ["bash"], 
        "check": lambda args: any(kw in args.get("command") for kw in ["rm", "> /etc/", "chmod 777"]), # bool 检查是否命中
        "message": "Potentially descructive command"
    }
]

def check_rules(tool_name: str, args: dict) -> str | None: 
    for rule in PERMISSION_RULES:
        if tool_name in rule["tools"] and rule["check"](args): 
            return rule["message"]

# 闸门三（规则命中后，等用户输入）
def ask_user(tool_name: str, args: dict, reason: str) -> str: 
    print(f"\n⚠ {reason}")
    print(f"    Tool: {tool_name}({args})")
    choice = input("    Allow? [y/N] ").strip().lower()
    return "deny" if choice not in ("y", "yes") else "allow"

# permission 检查
def check_permission(call) -> bool: 
    name = call.function.name
    args = json.loads(call.function.arguments)
    if name == "bash": 
        reason = check_deny_list(args.get("command", ""))
        if reason: 
            print(f"\n⛔ {reason}")
    
    reason = check_rules(name, args)
    if reason: 
        decision = ask_user(name, args, reason)
        if decision == "deny": 
            return False
    
    return True

def normalize_messages(messages: list) -> list:
    normalized = [{"role": "system", "content": SYSTEM}]
    for msg in messages:
        clean = {
            "role": msg.get("role"), 
            "content": msg.get("content"), 
            "tool_calls": msg.get("tool_calls")
        }

        if msg["role"] == "assistant" and msg["tool_calls"]: 
            clean["tool_calls"] = msg["tool_calls"]
        if msg["role"] == "tool": 
            clean["tool_call_id"] = msg["tool_call_id"]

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
        
        # 如果assistant没有工具调用，结束本轮循环
        if resp.choices[0].finish_reason != "tool_calls": 
            return None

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
            ] # list of tool calls
            messages.append(assistant_msg)

            # 记录工具调用结果的消息（"role": "tool"）
            for call in msg.tool_calls:

                if not check_permission(call): 
                    messages.append({
                        "role": "tool", 
                        "tool_call_id": call.id,
                        "content": "Permission denied."
                    })
                    continue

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
            query = input("\033[36mS03_permissions >> \33[0m") # 输入提示符，带颜色
        except (EOFError, KeyboardInterrupt): # 捕获Ctrl+D和Ctrl+C以优雅地退出
            break
        if query.strip().lower() in ("q", "exit", ""): # 输入"q"、"exit"或空字符串退出循环
            break
        
        history.append({"role": "user", "content": query})
        agent_loop(history) 
        response = history[-1].get("content") # 获取最新消息的内容
        if response:
            print(response)
        print()
