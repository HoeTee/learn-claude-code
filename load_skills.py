import os
import re
import json
import yaml
import subprocess
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(override=True)

WORKDIR = Path.cwd()
client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))
MODEL = os.getenv("MODEL")
SKILLS_DIR = WORKDIR / "skills"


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


# -- SkillLoader: scan skills/<name>/SKILL.md with YAML frontmatter --
class SkillLoader: 
    def __init__(self, skills_dir: Path): 
        self.skills_dir = skills_dir
        self.skills = {}
        self._load_all()

    def _load_all(self): 
        if not self.skills_dir.exists(): 
            return 
        for f in sorted(self.skills_dir.rglob("SKILL.md")): 
            text = f.read_text()
            meta, body = self.parse_frontmatter(text)
            name = meta.get("name", f.parent.name)
            self.skills[name] = {"meta": meta, "body": body, "path": str(f)}
    
    def parse_frontmatter(self, text: str) -> tuple: 
        match = re.match(f"^---\n(.*?)\n---\n(.*)", text, re.DOTALL) # re.DOTALL让.匹配换行符
        if not match: 
            return {}, text
        try: # 对 meta 这里做得是异常检查，适用 try/except 
            meta = yaml.safe_load(match.group(1)) or {}
        except yaml.YAMLError: 
            meta = {}

        body = match.group(2).strip()
        if not body: # 对 body 做得是值检查
            body = ""
        
        return meta, body

    def get_descriptions(self) -> str: 
        """
        Layer 1: short descriptions for the system prompt.
        """
        if not self.skills: 
            return "(no skills available)"
        lines = []
        for name, skill in self.skills.items(): # self.skills是一个字典，适用.items()方法遍历键值对
            desc = skill["meta"].get("description", "no description") # self.skill.meta也是一个字典
            tags = skill["meta"].get("tags", "")
            line = f"  - {name}: {desc}"
            if tags: 
                line += f" [{tags}]" # tags作为列表被注入
            lines.append(line)
        return "\n".join(lines) # 将列表中的line连接成一个字符串，每行之间用换行符分隔

    def get_content(self, name: str) -> str: 
        """
        Layer 2: full skill body returned in tool_result
        """
        skill = self.skills.get(name) # skill这样定义与get_description的做法相统一
        if not skill:
            return f"Error: Unknown skill \"{name}\". Available: {','.join(self.skills.keys())}"
        return f"<skill name=\"{name}\">\n{skill['body']}\n</skill>"


# -- define TODO and SKILL_LOADER --
TODO = TodoManager()
SKILL_LOADER = SkillLoader(SKILLS_DIR)


# Layer 1: skill metadata injected into system prompt
PARENTAGENT_SYSTEM = f"""
You are a coding agent at {WORKDIR}. 
Use the task tool to delegate exploration or subtasks.
Use load_skill to access specialized knowledge or execute scripts before tackling unfamiliar topics.

Skills available: 
{SKILL_LOADER.get_descriptions()}
"""

SUBAGENT_SYSTEM = f"""
You are a coding agent at {WORKDIR}. 
Complete the given task, then summarize your findings.
Use load_skill to access specialized knowledge or execute scripts before tackling unfamiliar topics.

Skills available: 
{SKILL_LOADER.get_descriptions()}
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


SUBAGENT_TOOL_HANDLERS = {
    "bash":         lambda **kw: run_bash(kw["command"]), 
    "read_file":    lambda **kw: run_read(kw["path"], kw.get("limit")), # .get()提供默认值，避免KeyError
    "write_file":   lambda **kw: run_write(kw["path"], kw["content"]), 
    "edit_file":    lambda **kw: run_edit(kw["path"], kw["old_text"], kw["new_text"]),
    "todo":         lambda **kw: TODO.update(kw["items"]), 
    "load_skill":   lambda **kw: SKILL_LOADER.get_content(kw["name"])
}

CHILD_TOOLS = [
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
            "name": "load_skill", 
            "description": "Load specialized knowledge by name.", 
            "parameters": {
                "type": "object", 
                "properties": {
                    "name": {"type": "string", "description": "Skill name to load"}
                }, 
                "required": ["name"]
            }
        }
    }
]

def normalize_messages(messages: list) -> list:
    normalized = []
    for msg in messages:
        clean = {
            "role": msg.get("role"), 
            "content": msg.get("content")
        }
        reasoning_content = msg.get("reasoning_content") # 这里的msg是一个dict，不适用于前面用到的getattr()
        if reasoning_content: 
            clean["reasoning_content"] = reasoning_content # kimi-k2.6包含的推理内容字段
        
        if msg.get("tool_calls") and msg.get("tool_calls") is not None: 
            clean["tool_calls"] = msg.get("tool_calls")
        if msg.get("tool_call_id") and msg.get("tool_call_id") is not None:
            clean["tool_call_id"] = msg.get("tool_call_id")
        normalized.append(clean)
        
    return normalized


def run_subagent(prompt) -> str: 
    MAX_TURNS = 30
    messages = [
        {"role": "system", "content": SUBAGENT_SYSTEM}, 
        {"role": "user", "content": prompt} 
    ]
    for _ in range(MAX_TURNS): # 限制一 轮数
        resp =  client.chat.completions.create(
            model=MODEL, 
            messages=normalize_messages(messages), 
            tools=CHILD_TOOLS,
            max_tokens=8000
        )
        msg = resp.choices[0].message

        assistant_msg = {
            "role": "assistant", 
            "content": msg.content
        }
        reasoning_content = getattr(msg, "reasoning_content", None)
        if reasoning_content: 
            assistant_msg["reasoning_content"] = reasoning_content # kimi-k2.6包含的推理内容字段

        if msg.tool_calls:
            assistant_msg["tool_calls"] = [ # 将chat.completions.create返回的工具调用格式化成统一格式，方便后续处理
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

        if resp.choices[0].finish_reason != "tool_calls": # 限制二 finish_reason
            break

        for call in resp.choices[0].message.tool_calls:
            handler = SUBAGENT_TOOL_HANDLERS.get(call.function.name)
            if not handler:
                raise ValueError(f"Unknown tool: {call.function.name}")
            args = json.loads(call.function.arguments)
            output = handler(**args)
            messages.append({ # tool call 结果
                "role": "tool", 
                "tool_call_id": call.id, 
                "content": output
            })

    return msg.content

PARENTAGENT_TOOL_HANDLERS = {
    **SUBAGENT_TOOL_HANDLERS, # ** 用来展开 dict 
    "sub_task":    lambda **kw: run_subagent(kw["prompt"])
}

PARENT_TOOLS = CHILD_TOOLS + [
    {
        "type": "function", 
        "function": {
            "name": "sub_task", 
            "description": "Spawn a subagent with fresh context. It shares the filesystem but not conversation history.", 
            "parameters": {
                "type": "object", 
                "properties": {
                    "prompt": {"type": "string", "description": "Instructions for the subagent to complete."}, 
                    "description": {"type": "string", "description": "Short description of the task"}
                }, 
                "required": ["prompt"]
            }
        }
    }
]

def agent_loop(history: list): 
    messages = [
        {"role": "system", "content": PARENTAGENT_SYSTEM}, 
        *history # * 用来展开 list
    ]
    while True: 
        # 发送消息并获取响应
        resp = client.chat.completions.create(
            model=MODEL,
            messages=normalize_messages(messages),
            tools=PARENT_TOOLS,
            max_tokens=8000
        )
        msg = resp.choices[0].message

        # 记录assistant调用工具的消息（"role": "assistant"）
        assistant_msg = {
            "role": "assistant", 
            "content": msg.content
        }
        reasoning_content = getattr(msg, "reasoning_content", None)
        if reasoning_content: 
            assistant_msg["reasoning_content"] = reasoning_content # kimi-k2.6包含的推理内容字段

        if msg.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": call.id, 
                    "type": call.type,
                    "function": {
                        "name": call.function.name, 
                        "arguments": call.function.arguments
                    }
                } 
                for call in msg.tool_calls
            ] # list of tool calls
        messages.append(assistant_msg)

        # 记录工具调用结果的消息（"role": "tool"）
        if msg.tool_calls:
            for call in msg.tool_calls:
                if call.function.name == "sub_task":
                    args = json.loads(call.function.arguments)
                    prompt = args["prompt"]
                    description = args.get("description", "No description")
                    print(f"\n--- Subtask: {description} ---\n")
                    output = run_subagent(prompt)
                    print(f"\n--- Subtask Completed: {description} ---\n")
                else: 
                    handler = PARENTAGENT_TOOL_HANDLERS.get(call.function.name)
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
        
        # 如果assistant没有工具调用，结束本轮循环
        if resp.choices[0].finish_reason != "tool_calls": 
            history[:] = messages[1:] # 更新的 history 里没有 system message
            return msg.content # 返回assistant消息的内容


if __name__ == "__main__":
    history = []
    while True:
        try: 
            query = input("\033[36mS02 >> \33[0m") # 输入提示符，带颜色
        except (EOFError, KeyboardInterrupt): # 捕获Ctrl+D和Ctrl+C以优雅地退出
            break
        if query.strip().lower() in ("q", "exit", ""): # 输入"q"、"exit"或空字符串退出循环
            break
        
        history.append({"role": "user", "content": query})
        final_answer = agent_loop(history) 
        if final_answer:
            print(final_answer)

