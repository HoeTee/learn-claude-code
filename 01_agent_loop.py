from openai import OpenAI
from dotenv import load_dotenv
import os
import json
import subprocess
from dataclasses import dataclass

load_dotenv()
API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
MODEL = os.getenv("MODEL")
client = OpenAI(
    api_key=API_KEY, 
    base_url=BASE_URL
).chat.completions

SYSTEM = (
    f"You a coding agent at {os.getcwd()}."
    "Use bash to inspect and change the workspace. Act first, then report clearly."
)

TOOLS = [
    {
        "type": "function",
        "fucntion": {
            "name": "bash",
            "description": "Run a shell command in the current workspace",
            "parameters": {
                "type": "object", 
                "properties": {
                    "command": {
                        "type": "string"
                    }
                }
            }, 
            "required": ["command"]
        }
    },
]

class LoopState:
    messages: list
    turn_count: int = 1
    transition_reason: str | None = None

def run_bash(command: str) -> str: 
    """
    Block dangerous commands and return stdout and stderr of the subprocess output.
    """
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(item in command for item in dangerous): 
        return "Error: Dangerous command blocked."
    try: 
        result = subprocess.run(
            command, 
            shell=True, 
            cwd=os.getcwd(), 
            capture_output=True, 
            text=True, 
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"
    except (FileNotFoundError, OSError) as e: 
        return f"Error: {e}"
    output = (result.stdout + result.stderr).strip()
    return output[:50000] if output else "(no output)"

def execute_tool_calls(response) -> list[dict]: 
    results = []
    tool_calls = response.tool_calls
    for tool_call in tool_calls:
        if tool_call.type != "function": 
            continue
        if tool_call.function.name != "bash": 
            continue
        args = json.loads(tool_call.function.arguments)
        command = args["command"]
        print(f"\033[33m$ {command}\033[0m")
        output = run_bash(command) # 弹出错误如果属于危险命令
        print(output[:200])
        results.append(
            {
                "type": "tool_result", 
                "tool_use_id": tool_call.id, 
                "content": output
            }
        )
    return results

def extract_text(response) -> str: 
    text = response.content
    return text

def run_one_turn(state: LoopState) -> None:
    response = client.create(
        model=MODEL,
        system=SYSTEM, 
        messages=state.messages, 
        tools=TOOLS, 
        max_tokens=8000
    )
    # state加上assistant消息
    state.messages.append({"role": "assistant", "content": extract_text(response)})

    if response.finish_reason != "tool_calls": # It must not be a tool call
        state.transition_reason = None
        return False
    
    # state加上tool结果消息
    results = execute_tool_calls(response) # There must be results.
    if not results:
        state.transition_reason = None
        return False
    
    state.messages.append({"role": "user", "content": results})
    state.turn_count += 1
    state.transition_reason = "tool_result"

    return True # Then the loop continues.

def agent_loop(state: LoopState):
    while run_one_turn(state): # False forces loop to exit.
        pass # Intentation block

if __name__ == "__main__": 
    



