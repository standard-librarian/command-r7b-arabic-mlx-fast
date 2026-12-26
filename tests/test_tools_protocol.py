"""Unit tests for native Cohere2 tool-calling formatter & output parser."""

from __future__ import annotations

import json

from command_r7b_fast.tools_protocol import format_cohere2_messages, parse_cohere2_output


def test_format_cohere2_without_tools_preserves_prefix() -> None:
    msgs = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
    ]
    prefix, prompt = format_cohere2_messages(msgs, tools=None)
    assert prefix == "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>Be brief.<|END_OF_TURN_TOKEN|>"
    assert prompt.startswith(prefix)
    assert prompt.endswith("<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_RESPONSE|>")


def test_format_cohere2_with_tools_and_tool_roundtrip() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "terminal",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string", "description": "Shell command"}},
                    "required": ["command"],
                },
            },
        }
    ]
    msgs = [
        {"role": "system", "content": "Use diet_cli.py status."},
        {"role": "user", "content": "شوفلي الدايت"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "terminal", "arguments": '{"command": "diet_cli.py status"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_abc", "content": '{"kcal": 0, "rem": {"kcal": 1700}}'},
    ]
    prefix, prompt = format_cohere2_messages(msgs, tools=tools)
    assert '"name": "terminal"' in prefix
    assert "Use diet_cli.py status." in prefix
    assert prompt.startswith(prefix)
    assert "<|START_ACTION|>" in prompt
    assert '"tool_call_id": "0"' in prompt
    assert "<|START_TOOL_RESULT|>" in prompt
    assert prompt.endswith("<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>")


def test_parse_cohere2_action_and_thinking() -> None:
    raw = (
        "<|START_THINKING|>Need to check diet status.<|END_THINKING|>"
        '<|START_ACTION|>[{"tool_name": "terminal", "parameters": {"command": "python3 diet_cli.py status"}}]<|END_ACTION|>'
    )
    parsed = parse_cohere2_output(raw)
    assert parsed.thinking == "Need to check diet status."
    assert parsed.content == ""
    assert len(parsed.tool_calls) == 1
    tc = parsed.tool_calls[0]
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "terminal"
    assert json.loads(tc["function"]["arguments"]) == {"command": "python3 diet_cli.py status"}


def test_parse_cohere2_response_strips_citations_and_tags() -> None:
    raw = "<|START_RESPONSE|>إنت لسه عندك <co>1700 كالوري</co: 0:[0]> النهاردة.<|END_RESPONSE|>"
    parsed = parse_cohere2_output(raw)
    assert parsed.tool_calls == []
    assert parsed.content == "إنت لسه عندك 1700 كالوري النهاردة."


def test_parse_cohere2_lenient_wrapped_and_missing_brace() -> None:
    raw = '[\n    {"tool_call": {"tool_name": "terminal", "parameters": {"command": "python3 diet_cli.py status"}}\n]'
    parsed = parse_cohere2_output(raw)
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0]["function"]["name"] == "terminal"
    assert json.loads(parsed.tool_calls[0]["function"]["arguments"]) == {"command": "python3 diet_cli.py status"}

