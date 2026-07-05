import argparse
import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv(override=True)

DEFAULT_PROMPT = (
    "Use tools to answer. In this one assistant response, get the weather for "
    "Beijing, Shanghai, and Hangzhou. Do not explain before calling tools."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for one city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, for example Beijing.",
                    }
                },
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }
]


def call_model(
    parallel_tool_calls: bool,
    messages: list[dict[str, Any]],
    model: str,
    temperature: float | None,
) -> Any:
    client = OpenAI(api_key=os.getenv("API_KEY"), base_url=os.getenv("BASE_URL"))
    kwargs: dict[str, Any] = {}
    if temperature is not None:
        kwargs["temperature"] = temperature

    return client.chat.completions.create(
        model=model,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        parallel_tool_calls=parallel_tool_calls,
        **kwargs,
    )


def assistant_message_to_dict(message: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "role": "assistant",
        "content": message.content or "",
    }
    if message.tool_calls:
        item["tool_calls"] = [
            {
                "id": call.id,
                "type": call.type,
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
            for call in message.tool_calls
        ]
    return item


def run_weather_tool(arguments: str) -> str:
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        parsed = {"city": arguments}
    city = parsed.get("city", "unknown")
    return json.dumps(
        {
            "city": city,
            "weather": "fake sunny",
            "note": "deterministic test result; not live weather",
        },
        ensure_ascii=False,
    )


def dump_result(label: str, response: Any, round_number: int) -> list[Any]:
    choice = response.choices[0]
    message = choice.message
    tool_calls = message.tool_calls or []

    print(f"\n--- round {round_number} ---")
    print(f"finish_reason: {choice.finish_reason}")
    print(f"message.content: {message.content!r}")
    print(f"tool_calls count: {len(tool_calls)}")
    if label == "False" and len(tool_calls) > 1:
        print(
            "warning: got multiple tool calls even though parallel_tool_calls=False; "
            "this provider/model may be ignoring the parameter."
        )

    for index, call in enumerate(tool_calls, start=1):
        arguments = call.function.arguments
        try:
            arguments = json.dumps(json.loads(arguments), ensure_ascii=False)
        except json.JSONDecodeError:
            pass
        print(f"{index}. id={call.id}")
        print(f"   type={call.type}")
        print(f"   function.name={call.function.name}")
        print(f"   function.arguments={arguments}")
    return tool_calls


def run_conversation(
    parallel_tool_calls: bool,
    prompt: str,
    model: str,
    temperature: float | None,
    max_rounds: int,
) -> None:
    label = str(parallel_tool_calls)
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are testing tool-call behavior. When the user asks for "
                "multiple cities, call get_weather separately for each city."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    print(f"\n=== parallel_tool_calls={label} ===")
    for round_number in range(1, max_rounds + 1):
        response = call_model(parallel_tool_calls, messages, model, temperature)
        choice = response.choices[0]
        message = choice.message
        tool_calls = dump_result(label, response, round_number)
        if not tool_calls:
            return

        messages.append(assistant_message_to_dict(message))
        for call in tool_calls:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": run_weather_tool(call.function.arguments),
                }
            )

    print(f"stopped after max_rounds={max_rounds}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Chat Completions choices[0].message.tool_calls when "
            "parallel_tool_calls is True vs False."
        )
    )
    parser.add_argument("--model", default=os.getenv("MODEL"), help="Model name. Defaults to MODEL in .env.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt used for both requests.")
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional temperature. Omitted by default for provider compatibility.",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=5,
        help="Maximum assistant/tool rounds to run for each parallel_tool_calls setting.",
    )
    args = parser.parse_args()

    if not os.getenv("API_KEY"):
        raise SystemExit("Missing API_KEY in environment or .env")
    if not args.model:
        raise SystemExit("Missing --model or MODEL in .env")

    print(f"model: {args.model}")
    print(f"base_url: {os.getenv('BASE_URL') or '(default OpenAI API)'}")
    print(f"prompt: {args.prompt}")

    for value in (True, False):
        try:
            run_conversation(value, args.prompt, args.model, args.temperature, args.max_rounds)
        except Exception as exc:
            print(f"\n=== parallel_tool_calls={value} ===")
            print(f"request failed: {type(exc).__name__}: {exc}")
            continue


if __name__ == "__main__":
    main()
