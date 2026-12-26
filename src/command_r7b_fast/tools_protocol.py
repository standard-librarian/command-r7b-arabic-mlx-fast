"""Native Cohere2 (Command R7B Arabic) tool-calling prompt formatter & output parser."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

_SPECIAL_TAGS_RE = re.compile(
    r"<\|(?:START_OF_TURN_TOKEN|END_OF_TURN_TOKEN|SYSTEM_TOKEN|USER_TOKEN|CHATBOT_TOKEN|"
    r"START_THINKING|END_THINKING|START_ACTION|END_ACTION|START_TOOL_RESULT|END_TOOL_RESULT|"
    r"START_RESPONSE|END_RESPONSE)\|>"
)
_CO_OPEN_RE = re.compile(r"<co>")
_CO_CLOSE_RE = re.compile(r"</co(?::[^>]*)?>")


@dataclass
class ParsedCohereOutput:
    content: str
    thinking: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in ("text", "input_text", None):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "".join(parts)
    return str(content)


def _compact_tool_def(tool: dict[str, Any]) -> dict[str, Any]:
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    params = fn.get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) and isinstance(params.get("properties"), dict) else {}
    required = set(params.get("required") or []) if isinstance(params, dict) else set()
    cohere_params: dict[str, Any] = {}
    for pname, pspec in props.items():
        if not isinstance(pspec, dict):
            continue
        entry: dict[str, Any] = {
            "type": pspec.get("type", "string"),
            "description": str(pspec.get("description", ""))[:240],
            "required": pname in required,
        }
        if "enum" in pspec:
            entry["enum"] = pspec["enum"]
        cohere_params[pname] = entry
    return {
        "name": str(fn.get("name", "")),
        "description": str(fn.get("description", ""))[:500],
        "parameters": cohere_params,
        "responses": None,
    }


def _build_tools_system_block(developer_preamble: str, tools: list[dict[str, Any]]) -> str:
    tool_lines = ",\n".join(
        "    " + json.dumps(_compact_tool_def(t), ensure_ascii=False)
        for t in tools
    )
    parts = [
        "# System Preamble\n",
        "You have been trained to have advanced reasoning and tool-use capabilities and you should make best use of these skills to serve user's requests.\n\n",
        "## Tool Use\n",
        "Think about how you can make best use of the provided tools to help with the task and come up with a high level plan that you will execute first.\n\n",
        "0. Start by writing <|START_THINKING|> followed by a detailed step by step plan of how you will solve the problem. For each step explain your thinking fully and give details of required tool calls (if needed). Unless specified otherwise, you write your plan in natural language. When you finish, close it out with <|END_THINKING|>.\n"
        "    You can optionally choose to skip this step when the user request is so straightforward to address that only a trivial plan would be needed.\n"
        "    NOTE: You MUST skip this step when you are directly responding to the user's request without using any tools.\n\n",
        "Then carry out your plan by repeatedly executing the following steps.\n",
        "1. Action: write <|START_ACTION|> followed by a list of JSON-formatted tool calls, with each one containing \"tool_name\" and \"parameters\" fields.\n"
        "    When there are multiple tool calls which are completely independent of each other (i.e. they can be executed in parallel), you should list them out all together in one step. When you finish, close it out with <|END_ACTION|>.\n",
        "2. Observation: you will then receive results of those tool calls in JSON format in the very next turn, wrapped around by <|START_TOOL_RESULT|> and <|END_TOOL_RESULT|>. Carefully observe those results and think about what to do next. Note that these results will be provided to you in a separate turn. NEVER hallucinate results.\n"
        "    Every tool call produces a list of results (when a tool call produces no result or a single result, it'll still get wrapped inside a list). Each result is clearly linked to its originating tool call via its \"tool_call_id\".\n",
        "3. Reflection: start the next turn by writing <|START_THINKING|> followed by what you've figured out so far, any changes you need to make to your plan, and what you will do next. When you finish, close it out with <|END_THINKING|>.\n"
        "    NOTE: You MUST skip this step when you are done with tool-use actions and are ready to respond to the user.\n\n",
        "4. Response: then break out of the loop and write <|START_RESPONSE|> followed by a piece of text which serves as a response to the user's last request. Use all previous tool calls and results to help you when formulating your response. When you finish, close it out with <|END_RESPONSE|>.\n\n",
        "## Available Tools\n",
        "Here is the list of tools that you have available to you.\n",
        "You can ONLY use the tools listed here. When a tool is not listed below, it is NOT available and you should NEVER attempt to use it.\n",
        "```json\n[\n",
        tool_lines,
        "\n]\n```\n",
    ]
    if developer_preamble.strip():
        parts.append("\n\n# Developer Preamble\n")
        parts.append("The following instructions take precedence over instructions in the default preamble and user prompt.\n")
        parts.append(developer_preamble.strip())
    return f"<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>{''.join(parts)}<|END_OF_TURN_TOKEN|>"


def format_cohere2_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """
    Format OpenAI chat messages (+ optional tools) into Cohere2 turn tokens.

    Returns ``(system_prefix, full_prompt)`` so the engine can prefix-cache ``system_prefix``.
    """
    has_tools = bool(tools)
    system_chunks: list[str] = []
    rest_messages: list[dict[str, Any]] = []
    for idx, m in enumerate(messages):
        if m.get("role") == "system" and idx == 0:
            system_chunks.append(_flatten_content(m.get("content")))
        else:
            rest_messages.append(m)
    developer_preamble = "\n".join(c for c in system_chunks if c)

    if not has_tools:
        prefix = (
            f"<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>{developer_preamble}<|END_OF_TURN_TOKEN|>"
            if developer_preamble
            else ""
        )
        parts = [prefix] if prefix else []
        role_map = {
            "system": "<|SYSTEM_TOKEN|>",
            "user": "<|USER_TOKEN|>",
            "assistant": "<|CHATBOT_TOKEN|>",
        }
        for m in rest_messages:
            role = m.get("role", "user")
            content = _flatten_content(m.get("content"))
            if role == "assistant":
                parts.append(f"<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_RESPONSE|>{content}<|END_RESPONSE|><|END_OF_TURN_TOKEN|>")
            else:
                parts.append(f"<|START_OF_TURN_TOKEN|>{role_map.get(role, '<|USER_TOKEN|>')}{content}<|END_OF_TURN_TOKEN|>")
        parts.append("<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_RESPONSE|>")
        return prefix, "".join(parts)

    prefix = _build_tools_system_block(developer_preamble, tools or [])
    parts = [prefix]

    # Map OpenAI tool_call_id -> sequential Cohere integer id ("0", "1", ...)
    call_id_map: dict[str, str] = {}
    tool_idx = 0

    i = 0
    while i < len(rest_messages):
        m = rest_messages[i]
        role = str(m.get("role", "user")).lower()
        if role == "system":
            parts.append(f"<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>{_flatten_content(m.get('content'))}<|END_OF_TURN_TOKEN|>")
            i += 1
        elif role == "user":
            parts.append(f"<|START_OF_TURN_TOKEN|><|USER_TOKEN|>{_flatten_content(m.get('content'))}<|END_OF_TURN_TOKEN|>")
            i += 1
        elif role in ("assistant", "chatbot"):
            tcs = m.get("tool_calls") or []
            if tcs:
                action_items = []
                for tc in tcs:
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                        except Exception:
                            parsed_args = {"raw": raw_args}
                    elif isinstance(raw_args, dict):
                        parsed_args = raw_args
                    else:
                        parsed_args = {}
                    cid = str(tool_idx)
                    if tc.get("id"):
                        call_id_map[str(tc["id"])] = cid
                    tool_idx += 1
                    action_items.append({
                        "tool_call_id": cid,
                        "tool_name": fn.get("name", ""),
                        "parameters": parsed_args,
                    })
                plan = _flatten_content(m.get("content")).strip() or "I will run the needed tool."
                actions_json = json.dumps(action_items, ensure_ascii=False)
                parts.append(
                    f"<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"
                    f"<|START_THINKING|>{plan}<|END_THINKING|>"
                    f"<|START_ACTION|>{actions_json}<|END_ACTION|><|END_OF_TURN_TOKEN|>"
                )
            else:
                content = _flatten_content(m.get("content"))
                parts.append(
                    f"<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"
                    f"<|START_RESPONSE|>{content}<|END_RESPONSE|><|END_OF_TURN_TOKEN|>"
                )
            i += 1
        elif role == "tool":
            # Group consecutive tool result messages into one Cohere2 TOOL_RESULT turn
            result_items = []
            while i < len(rest_messages) and str(rest_messages[i].get("role", "")).lower() == "tool":
                tm = rest_messages[i]
                orig_id = str(tm.get("tool_call_id", ""))
                mapped_id = call_id_map.get(orig_id, orig_id or "0")
                result_items.append({
                    "tool_call_id": mapped_id,
                    "results": {"0": {"text": _flatten_content(tm.get("content"))}},
                    "is_error": None,
                })
                i += 1
            res_json = json.dumps(result_items, ensure_ascii=False)
            parts.append(
                f"<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>"
                f"<|START_TOOL_RESULT|>{res_json}<|END_TOOL_RESULT|><|END_OF_TURN_TOKEN|>"
            )
        else:
            parts.append(f"<|START_OF_TURN_TOKEN|><|USER_TOKEN|>{_flatten_content(m.get('content'))}<|END_OF_TURN_TOKEN|>")
            i += 1

    parts.append("<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>")
    return prefix, "".join(parts)


def _strip_citations_and_tags(text: str) -> str:
    text = _CO_OPEN_RE.sub("", text)
    text = _CO_CLOSE_RE.sub("", text)
    text = _SPECIAL_TAGS_RE.sub("", text)
    return text.strip()


def _try_load_json_lenient(blob: str) -> Any:
    try:
        return json.loads(blob)
    except Exception:
        pass
    m = re.search(r"(\[.*\]|\{.*\})", blob, re.DOTALL)
    candidate = m.group(1) if m else blob
    try:
        return json.loads(candidate)
    except Exception:
        pass
    # Repair missing closing '}' before ']' (occasional 7B quant typo)
    repaired = candidate
    open_b, close_b = repaired.count("{"), repaired.count("}")
    if open_b > close_b and open_b - close_b <= 2:
        missing = "}" * (open_b - close_b)
        if repaired.rstrip().endswith("]"):
            idx = repaired.rfind("]")
            repaired = repaired[:idx] + missing + repaired[idx:]
        else:
            repaired = repaired + missing
    try:
        return json.loads(repaired)
    except Exception:
        return None


def _parse_action_json(blob: str) -> list[dict[str, Any]]:
    blob = blob.strip()
    if not blob:
        return []
    if blob.startswith("```"):
        blob = re.sub(r"^```(?:json)?\s*", "", blob)
        blob = re.sub(r"\s*```$", "", blob).strip()

    parsed = _try_load_json_lenient(blob)
    if parsed is None:
        return []

    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return []

    tool_calls: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        # Unwrap optional {"tool_call": {...}} or {"function": {...}} wrapper
        inner = item.get("tool_call") if isinstance(item.get("tool_call"), dict) else item
        if isinstance(inner.get("function"), dict) and "tool_name" not in inner and "name" not in inner:
            inner = inner["function"]
        name = inner.get("tool_name") or inner.get("name")
        if not name or not isinstance(name, str):
            continue
        params = inner.get("parameters")
        if params is None:
            params = inner.get("arguments", {})
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except Exception:
                params = {"raw": params}
        if not isinstance(params, dict):
            params = {}
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(params, ensure_ascii=False),
            },
        })
    return tool_calls


def parse_cohere2_output(raw_text: str) -> ParsedCohereOutput:
    """Parse raw Cohere2 generation text (with special tokens intact) into OpenAI message fields."""
    thinking: str | None = None
    m_think = re.search(r"<\|START_THINKING\|>(.*?)(?:<\|END_THINKING\|>|$)", raw_text, re.DOTALL)
    if m_think:
        t = _strip_citations_and_tags(m_think.group(1))
        if t:
            thinking = t

    tool_calls: list[dict[str, Any]] = []
    for m_act in re.finditer(r"<\|START_ACTION\|>(.*?)(?:<\|END_ACTION\|>|$)", raw_text, re.DOTALL):
        tool_calls.extend(_parse_action_json(m_act.group(1)))

    # Fallback: if model emitted a bare JSON action list without <|START_ACTION|> tags
    if not tool_calls and '"tool_name"' in raw_text:
        cleaned_no_think = re.sub(r"<\|START_THINKING\|>.*?(?:<\|END_THINKING\|>|$)", "", raw_text, flags=re.DOTALL)
        tool_calls = _parse_action_json(_strip_citations_and_tags(cleaned_no_think))

    m_resp = re.search(r"<\|START_RESPONSE\|>(.*?)(?:<\|END_RESPONSE\|>|<\|END_OF_TURN_TOKEN\|>|$)", raw_text, re.DOTALL)
    if m_resp and not tool_calls:
        content = _strip_citations_and_tags(m_resp.group(1))
    elif tool_calls:
        content = ""
    else:
        cleaned = re.sub(r"<\|START_THINKING\|>.*?(?:<\|END_THINKING\|>|$)", "", raw_text, flags=re.DOTALL)
        content = _strip_citations_and_tags(cleaned)

    return ParsedCohereOutput(content=content, thinking=thinking, tool_calls=tool_calls)
