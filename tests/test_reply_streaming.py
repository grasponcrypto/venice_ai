"""Reply streaming (issue #90): text deltas flow into the chat-log delta API.

Covers two layers without a live Home Assistant or Venice AI:

1. The AST-extracted ``conversation`` helpers that decide whether a chat log
   can stream and how to append a final assistant message across HA versions.
2. ``VeniceConversationService.chat_stream_deltas``, exercised through the
   shared fake client so we can assert the exact delta-dict shape Assist needs.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from .conftest import FakeChunk, load_component_module

api = load_component_module("venice_api")

_COMPONENT = Path(__file__).resolve().parents[1] / "custom_components" / "venice_ai"
_HELPERS = {
    "_chat_log_supports_delta_stream",
    "_append_assistant_content",
}


class _Content:
    def __init__(self, content=None, **kwargs):
        self.content = content
        for key, value in kwargs.items():
            setattr(self, key, value)


class AssistantContent(_Content):
    def __init__(self, agent_id=None, content=None, tool_calls=None):
        super().__init__(content=content, agent_id=agent_id, tool_calls=tool_calls)


class _ChatLog:
    def __init__(self, content=None):
        self.content = content if content is not None else []


def _load():
    source = (_COMPONENT / "conversation.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in _HELPERS
    ]
    missing = _HELPERS - {node.name for node in selected}
    if missing:
        raise AssertionError(f"missing helpers: {missing}")
    future = ast.parse("from __future__ import annotations").body[0]
    module = ast.Module(body=[future, *selected], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, Any] = {
        "__builtins__": __builtins__,
        "ChatLog": _ChatLog,
        "AssistantContent": AssistantContent,
    }
    exec(compile(module, "conversation.py", "exec"), namespace)
    return namespace


NS = _load()
supports_delta_stream = NS["_chat_log_supports_delta_stream"]
append_assistant_content = NS["_append_assistant_content"]


# ── conversation helper tests ─────────────────────────────────────────────────


def test_chat_log_without_delta_api_is_not_streamable() -> None:
    assert supports_delta_stream(_ChatLog()) is False


def test_chat_log_with_delta_api_is_streamable() -> None:
    class WithDelta(_ChatLog):
        async def async_add_delta_content_stream(self, agent_id, stream):
            if False:  # pragma: no cover - keep the body valid async code
                yield None

    assert supports_delta_stream(WithDelta()) is True


def test_append_assistant_content_prefers_without_tools() -> None:
    calls = []

    class Modern(_ChatLog):
        def async_add_assistant_content_without_tools(self, content):
            calls.append(content)

    chat_log = Modern()
    msg = AssistantContent(agent_id="venice_ai", content="hi")
    append_assistant_content(chat_log, msg)

    assert calls == [msg]
    assert chat_log.content == []


def test_append_assistant_content_falls_back_to_list_append() -> None:
    chat_log = _ChatLog()
    msg = AssistantContent(agent_id="venice_ai", content="hi")
    append_assistant_content(chat_log, msg)

    assert chat_log.content == [msg]


# ── service delta-stream tests ────────────────────────────────────────────────


def _params():
    return api.ChatParameters(model="m")


@pytest.mark.asyncio
async def test_stream_deltas_yield_role_on_first_chunk_then_content(make_client) -> None:
    client = make_client(
        chunks=[
            FakeChunk([{"delta": {"content": "Hello"}}]),
            FakeChunk([{"delta": {"content": ", "}}]),
            FakeChunk([{"delta": {"content": "world"}, "finish_reason": "stop"}]),
        ]
    )
    service = api.VeniceConversationService(client)
    result = api.StreamingChatResult()

    deltas = [
        delta async for delta in service.chat_stream_deltas([], _params(), result)
    ]

    assert deltas == [
        {"role": "assistant", "content": "Hello"},
        {"content": ", "},
        {"content": "world"},
    ]
    assert result.content == "Hello, world"
    assert result.finish_reason == "stop"
    assert result.tool_calls == []


@pytest.mark.asyncio
async def test_stream_deltas_do_not_yield_tool_calls_but_accumulate_them(
    make_client,
) -> None:
    client = make_client(
        chunks=[
            FakeChunk(
                [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "HassTurnOn",
                                        "arguments": "{",
                                    },
                                }
                            ]
                        }
                    }
                ]
            ),
            FakeChunk(
                [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": '"name": "Kitchen"}'},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            ),
        ]
    )
    service = api.VeniceConversationService(client)
    result = api.StreamingChatResult()

    deltas = [
        delta async for delta in service.chat_stream_deltas([], _params(), result)
    ]

    # No text was emitted, so the chat-log delta API would append nothing.
    assert deltas == []
    assert result.content == ""
    assert result.finish_reason == "tool_calls"
    assert result.tool_calls == [
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "HassTurnOn",
                "arguments": '{"name": "Kitchen"}',
            },
        }
    ]


@pytest.mark.asyncio
async def test_stream_deltas_empty_stream_yields_nothing(make_client) -> None:
    client = make_client(chunks=[])
    service = api.VeniceConversationService(client)
    result = api.StreamingChatResult()

    deltas = [
        delta async for delta in service.chat_stream_deltas([], _params(), result)
    ]

    assert deltas == []
    assert result.content == ""
    assert result.tool_calls == []
