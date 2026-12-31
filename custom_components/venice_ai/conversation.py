"""Conversation support for Venice AI using ConversationEntity pattern."""

from __future__ import annotations

import datetime
import json
import logging
import time
from typing import Any

from homeassistant.components.conversation import (
    HOME_ASSISTANT_AGENT,
    MATCH_ALL,
    ConversationEntity,
    ConversationEntityFeature,
    ConversationInput,
    ConversationResult,
    ChatLog,
    UserContent,
    AssistantContent,
    SystemContent,
    ToolResultContent,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError, TemplateError
from homeassistant.helpers import intent, llm, device_registry as dr, selector
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.template import Template
from voluptuous_openapi import convert as voluptuous_convert

from .client import RateLimitError, VeniceAIError
from .venice_api import ChatParameters, StreamingChatResult, VeniceConversationService
from .const import (
    CONF_CHAT_MODEL,
    CONF_MAX_TOKENS,
    CONF_MAX_TOOL_ITERATIONS,
    CONF_PROMPT,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    CONF_STRIP_THINKING_RESPONSE,
    CONF_DISABLE_THINKING,
    RECOMMENDED_DISABLE_THINKING,
    CONF_STREAM_RESPONSE,
    RECOMMENDED_STREAM_RESPONSE,
    DEVICE_MODEL,
    DOMAIN,
    MAX_CHAT_LOG_LENGTH,
    RECOMMENDED_CHAT_MODEL,
    RECOMMENDED_MAX_TOKENS,
    RECOMMENDED_MAX_TOOL_ITERATIONS,
    RECOMMENDED_TEMPERATURE,
    RECOMMENDED_TOP_P,
)

_LOGGER = logging.getLogger(__name__)

_INVALID_TOOL_NAME = "__invalid_tool_call__"

# Default system prompt for Venice AI - short personality string only.
# HA's llm.DEFAULT_INSTRUCTIONS_PROMPT handles entity states, date/time, and tool instructions.
DEFAULT_SYSTEM_PROMPT = "You are a helpful smart home assistant. Be concise and friendly."


def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks from model output.

    Handles both the XML-style tags used by some reasoning models and the
    literal ' thinking' / ' end of thinking' markers emitted by Venice AI.
    """
    if not text:
        return text
    # XML-style <think>...</think>
    while True:
        start = text.lower().find("<think>")
        if start == -1:
            break
        end = text.lower().find("</think>", start)
        if end == -1:
            # unmatched open tag - strip to end to be safe
            text = text[:start].strip()
            break
        text = text[:start] + text[end + 8:]
    # Venice-style ' thinking' ... ' end of thinking'
    if " thinking" in text:
        parts = text.split(" end of thinking")
        if len(parts) > 1:
            text = parts[-1].strip()
    return text.strip()


def _convert_schema_to_hashable(obj: Any) -> Any:
    """Recursively convert a voluptuous schema into a representation that
    voluptuous_openapi can handle.
    
    The main issue is that some HA tools have schemas with:
    1. Required/Optional wrappers around Selector objects as keys (unhashable)
    2. Selector objects as values (unhashable)
    
    We convert all selector objects to str, and convert dict keys to strings
    when they're wrapped selectors. We return a regular dict (not frozenset)
    because voluptuous_openapi expects dict-like structures.
    """
    if isinstance(obj, dict):
        result = {}
        for k, v in obj.items():
            # Keys may be Required/Optional wrappers around selectors, which
            # aren't hashable. Convert such keys to their string representation.
            hashable_k = k
            if hasattr(k, "schema") and isinstance(k.schema, selector.Selector):
                # Unwrap Required/Optional and use the inner selector's string repr
                hashable_k = str(k.schema)
            elif isinstance(k, selector.Selector):
                hashable_k = str(k)
            result[hashable_k] = _convert_schema_to_hashable(v)
        return result
    if isinstance(obj, list):
        return [_convert_schema_to_hashable(v) for v in obj]
    if isinstance(obj, selector.Selector):
        _LOGGER.debug(
            "_convert_schema_to_hashable: replacing selector %s with str",
            obj.__class__.__name__,
        )
        return str
    # Handle Required/Optional wrappers that contain selectors
    if hasattr(obj, "schema") and isinstance(obj.schema, selector.Selector):
        return str
    return obj


def _format_venice_schema(raw_schema: dict[str, Any]) -> dict[str, Any]:
    """Convert a schema dict into a Venice-compatible OpenAPI-like schema.

    Recursively traverses the schema, preserving nested dict/list structures
    and selector metadata (e.g., SelectSelector options become JSON Schema
    ``enum`` values) while mapping Python types to JSON Schema types.
    """
    schema: dict[str, Any] = {}
    for key, val in raw_schema.items():
        # Unwrap voluptuous Required/Optional wrappers
        if hasattr(val, "schema"):
            val = val.schema

        if val is str or val is Any:
            schema[key] = {"type": "string"}
        elif val is int:
            schema[key] = {"type": "integer"}
        elif val is float:
            schema[key] = {"type": "number"}
        elif val is bool:
            schema[key] = {"type": "boolean"}
        elif isinstance(val, selector.SelectSelector):
            config = getattr(val, "config", None)
            options = getattr(config, "options", None) if config else None
            if options:
                schema[key] = {"type": "string", "enum": list(options)}
                _LOGGER.debug(
                    "_format_venice_schema: preserved SelectSelector with %d options for key %s",
                    len(options),
                    key,
                )
            else:
                schema[key] = {"type": "string"}
        elif isinstance(val, selector.Selector):
            _LOGGER.debug(
                "_format_venice_schema: converting selector %s to string for key %s",
                val.__class__.__name__,
                key,
            )
            schema[key] = {"type": "string"}
        elif isinstance(val, dict):
            schema[key] = {"type": "object", "properties": _format_venice_schema(val)}
        elif isinstance(val, list):
            schema[key] = {
                "type": "array",
                "items": _format_venice_schema({"__item__": val[0]}).get("__item__", {}),
            }
        else:
            _LOGGER.debug(
                "_format_venice_schema: unsupported type %s for key %s, defaulting to string",
                type(val).__name__,
                key,
            )
            schema[key] = {"type": "string"}
    return schema


def _is_probatio_schema(parameters: Any) -> bool:
    """Return True when parameters is a probatio schema object."""
    module = type(parameters).__module__
    return module == "probatio" or module.startswith("probatio.")


def _ensure_schema_types(sub_schema: dict[str, Any]) -> None:
    """Fill missing JSON Schema types that Venice rejects."""
    properties = sub_schema.get("properties")
    if not isinstance(properties, dict):
        return
    for prop in properties.values():
        if not isinstance(prop, dict):
            continue
        if "type" not in prop:
            if "properties" in prop:
                prop["type"] = "object"
            elif "enum" in prop:
                prop["type"] = "string"
            else:
                prop["type"] = "string"
        _ensure_schema_types(prop)


def _normalize_tool_schema(schema: Any) -> dict[str, Any] | None:
    """Return an object schema, or None when the converter produced nothing usable."""
    if isinstance(schema, list):
        schema = schema[0] if schema else None
    if not isinstance(schema, dict) or not schema:
        return None
    if "properties" in schema or schema.get("type") == "object":
        normalized = dict(schema)
        normalized.setdefault("type", "object")
        normalized.setdefault("properties", {})
        _ensure_schema_types(normalized)
        return normalized
    if all(isinstance(value, dict) for value in schema.values()):
        normalized = {"type": "object", "properties": schema}
        _ensure_schema_types(normalized)
        return normalized
    return None


def _schema_from_voluptuous(
    parameters: Any, custom_serializer: Any
) -> dict[str, Any] | None:
    """Convert a voluptuous schema, including selector keys, without rewriting it first."""
    try:
        if custom_serializer is not None:
            try:
                converted = voluptuous_convert(
                    parameters, custom_serializer=custom_serializer
                )
            except TypeError:
                converted = voluptuous_convert(parameters)
        else:
            converted = voluptuous_convert(parameters)
    except Exception:
        _LOGGER.debug("voluptuous_openapi could not convert tool schema", exc_info=True)
        return None
    return _normalize_tool_schema(converted)


def _schema_from_probatio(
    parameters: Any, custom_serializer: Any
) -> dict[str, Any] | None:
    """Convert a probatio.Schema the way current Home Assistant exposes tools."""
    try:
        import probatio
    except ImportError:
        return None
    attempts: list[dict[str, Any]] = []
    if custom_serializer is not None:
        attempts.append(
            {
                "custom_serializer": custom_serializer,
                "openapi_version": "3.1.0",
            }
        )
    attempts.append({"openapi_version": "3.1.0"})
    attempts.append({})
    last_error: Exception | None = None
    for kwargs in attempts:
        try:
            converted = probatio.to_openapi(parameters, **kwargs)
        except TypeError as err:
            last_error = err
            continue
        except Exception:
            _LOGGER.debug("probatio could not convert tool schema", exc_info=True)
            return None
        return _normalize_tool_schema(converted)
    if last_error is not None:
        _LOGGER.debug("probatio.to_openapi signature mismatch: %s", last_error)
    return None


def _convert_tool_parameters(
    tool: llm.Tool, custom_serializer: Any = None
) -> dict[str, Any] | None:
    """Convert tool parameters to the object schema Venice expects.

    Current Home Assistant tools are ``probatio.Schema`` objects.
    ``voluptuous_openapi.convert`` does not understand those, and rewriting
    the schema before conversion drops selector keys. Try the converter that
    matches the object, and pass the LLM API's selector serializer so entity
    selectors keep their format.
    """
    parameters = getattr(tool, "parameters", None)
    if not parameters:
        return None

    if _is_probatio_schema(parameters):
        schema = _schema_from_probatio(parameters, custom_serializer)
        if schema is not None:
            return schema

    schema = _schema_from_voluptuous(parameters, custom_serializer)
    if schema is not None:
        return schema

    if not _is_probatio_schema(parameters):
        schema = _schema_from_probatio(parameters, custom_serializer)
        if schema is not None:
            return schema

    if isinstance(parameters, dict):
        formatted = _format_venice_schema(parameters)
        if formatted:
            return {"type": "object", "properties": formatted}

    return None


def _tool_result_data(result: Any) -> Any:
    """Return the JSON payload of a tool result (ToolResult on HA >= 2026.10)."""
    return getattr(result, "data", result)


def _make_tool_result_content(
    tool_name: str, call_id: str, result: Any
) -> ToolResultContent:
    """Build ToolResultContent across HA versions.

    - HA >= 2026.10: ToolResultContent(agent_id, tool_call_id, tool_name,
      result=llm.ToolResult(data, error))
    - older HA: ToolResultContent(agent_id, tool_name, tool_call_id, tool_result)
      or ToolResultContent(tool_call_id, tool_result)
    """
    data = _tool_result_data(result)
    tool_result_cls = getattr(llm, "ToolResult", None)
    if tool_result_cls is not None:
        if not isinstance(result, tool_result_cls):
            result = tool_result_cls(
                data=data, error=isinstance(data, dict) and "error" in data
            )
        try:
            return ToolResultContent(
                agent_id=DOMAIN,
                tool_name=tool_name,
                tool_call_id=call_id,
                result=result,
            )
        except TypeError:
            pass
    try:
        return ToolResultContent(
            agent_id=DOMAIN,
            tool_name=tool_name,
            tool_call_id=call_id,
            tool_result=data,
        )
    except TypeError:
        return ToolResultContent(tool_call_id=call_id, tool_result=data)


def _decode_legacy_tool_payload(raw: str) -> tuple[str, list[dict[str, Any]] | None]:
    """Unpack an assistant message that stored tool calls as JSON in content.

    Only a payload with a ``tool_calls`` list is treated as metadata. Ordinary
    JSON replies stay as assistant text.
    """
    stripped = raw.strip()
    if not stripped.startswith("{"):
        return raw, None
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return raw, None
    if not isinstance(payload, dict) or not isinstance(payload.get("tool_calls"), list):
        return raw, None
    text = payload.get("text") or ""
    if not isinstance(text, str):
        text = str(text)
    return text, payload["tool_calls"]


def _venice_tool_calls_from_inputs(tool_inputs: Any) -> list[dict[str, Any]]:
    """Convert Home Assistant tool-call inputs back to the Venice wire format."""
    calls: list[dict[str, Any]] = []
    for tool_input in tool_inputs:
        args = getattr(tool_input, "tool_args", {}) or {}
        if not isinstance(args, str):
            try:
                args = json.dumps(args)
            except TypeError:
                args = "{}"
        calls.append(
            {
                "id": getattr(tool_input, "id", "") or "",
                "type": "function",
                "function": {
                    "name": getattr(tool_input, "tool_name", "") or "",
                    "arguments": args,
                },
            }
        )
    return calls


def _tool_inputs_from_venice_calls(tool_calls: list[dict[str, Any]]) -> list[Any] | None:
    """Build ToolInput objects, or None when this HA version cannot keep the call id."""
    try:
        tool_input_cls = llm.ToolInput
    except AttributeError:
        return None
    inputs: list[Any] = []
    for call in tool_calls:
        func = call.get("function") or {}
        name = func.get("name") or ""
        raw_args = func.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args else {}
            except json.JSONDecodeError:
                args = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        if not isinstance(args, dict):
            args = {}
        call_id = call.get("id") or ""
        try:
            tool_input = tool_input_cls(id=call_id, tool_name=name, tool_args=args)
        except TypeError:
            return None
        if getattr(tool_input, "id", None) != call_id:
            return None
        inputs.append(tool_input)
    return inputs



def _make_assistant_content(
    text: str, tool_calls: list[dict[str, Any]] | None
) -> AssistantContent:
    """Store an assistant turn so the next request can replay tool calls.

    Current Home Assistant keeps tool calls on ``AssistantContent.tool_calls``.
    Older builds only have ``content``, so those still get the JSON payload.
    """
    if not tool_calls:
        return AssistantContent(agent_id=DOMAIN, content=text)
    tool_inputs = _tool_inputs_from_venice_calls(tool_calls)
    if tool_inputs is not None:
        try:
            return AssistantContent(
                agent_id=DOMAIN,
                content=text or None,
                tool_calls=tool_inputs,
            )
        except TypeError:
            _LOGGER.debug(
                "AssistantContent does not accept tool_calls; storing the legacy payload"
            )
    return AssistantContent(
        agent_id=DOMAIN,
        content=json.dumps({"text": text or "", "tool_calls": tool_calls}),
    )


def _user_message_already_present(chat_log: Any, text: str) -> bool:
    """Return True when Home Assistant already logged this user turn.

    ``ConversationEntity.async_process`` appends ``UserContent`` before the
    agent runs. Appending it again sends the same sentence twice.
    """
    content = getattr(chat_log, "content", None) or []
    for message in reversed(content):
        if isinstance(message, UserContent) and getattr(message, "content", None) == text:
            return True
        if isinstance(message, (AssistantContent, ToolResultContent)):
            return False
    return False


def _normalize_tool_call(
    tool_call_data: Any, iteration: int, index: int
) -> tuple[dict[str, Any], str | None]:
    """Normalize a model tool call and report structural validation errors.

    The assistant message and its tool result must use the same call ID. A
    malformed model response may omit that ID or other required fields, so we
    repair the serialized assistant call before adding it to the chat log.
    """
    raw_call = tool_call_data if isinstance(tool_call_data, dict) else {}
    normalized = dict(raw_call)
    errors: list[str] = []

    call_id = raw_call.get("id")
    if not isinstance(call_id, str) or not call_id.strip():
        call_id = f"venice_malformed_tool_call_{iteration}_{index}"
        errors.append("missing call id")
    normalized["id"] = call_id

    if raw_call.get("type", "function") != "function":
        errors.append("invalid call type")
    normalized["type"] = "function"

    raw_function = raw_call.get("function")
    function = dict(raw_function) if isinstance(raw_function, dict) else {}
    if not isinstance(raw_function, dict):
        errors.append("missing function data")

    tool_name = function.get("name")
    if not isinstance(tool_name, str) or not tool_name.strip():
        tool_name = _INVALID_TOOL_NAME
        errors.append("missing function name")
    function["name"] = tool_name

    arguments = function.get("arguments", "{}")
    if not isinstance(arguments, str):
        errors.append("arguments must be a JSON string")
        try:
            arguments = json.dumps(arguments)
        except (TypeError, ValueError):
            arguments = "{}"
    else:
        try:
            json.loads(arguments)
        except json.JSONDecodeError:
            errors.append("arguments are not valid JSON")
    function["arguments"] = arguments
    normalized["function"] = function

    return normalized, "; ".join(errors) or None


def _convert_chat_log_to_venice_messages(
    chat_log: ChatLog,
    system_prompt: str,
    strip_thinking: bool = False,
) -> list[dict[str, Any]]:
    """Convert Home Assistant ChatLog to Venice AI message format.

    The system prompt Home Assistant already stored is sent once. Tool calls
    are read from ``AssistantContent.tool_calls`` when present, and from the
    older JSON content payload otherwise. Thinking tags are stripped from the
    visible text only, after that payload has been decoded.
    """
    messages: list[dict[str, Any]] = []
    seen_system: set[str] = set()

    for msg in chat_log.content:
        if isinstance(msg, UserContent):
            messages.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AssistantContent):
            raw = getattr(msg, "content", None) or ""
            structured = getattr(msg, "tool_calls", None)
            tool_calls = (
                _venice_tool_calls_from_inputs(structured) if structured else None
            )
            if tool_calls:
                text = raw
            else:
                text, tool_calls = _decode_legacy_tool_payload(raw)
            if strip_thinking and text:
                text = _strip_thinking(text)
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": text or ""}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)
        elif isinstance(msg, ToolResultContent):
            if hasattr(msg, "result"):
                payload = _tool_result_data(getattr(msg, "result", None))
            else:
                payload = getattr(msg, "tool_result", None)
            messages.append({
                "role": "tool",
                "tool_call_id": msg.tool_call_id,
                "content": json.dumps(payload),
            })
        elif isinstance(msg, SystemContent):
            content = msg.content or ""
            if not content.strip() or content in seen_system:
                continue
            seen_system.add(content)
            messages.append({"role": "system", "content": content})
        else:
            _LOGGER.warning("Unsupported message type for Venice conversion: %s", type(msg))

    if system_prompt and system_prompt not in seen_system:
        messages.insert(0, {"role": "system", "content": system_prompt})

    return messages


def _trim_chat_log(chat_log: ChatLog) -> None:
    """Trim chat log to prevent unbounded growth during long conversations.

    Preserves the first user message and the most recent messages up to
    MAX_CHAT_LOG_LENGTH. System and tool-result messages are trimmed first.
    """
    content = chat_log.content
    if len(content) <= MAX_CHAT_LOG_LENGTH:
        return

    keep_first = [content[0]]
    tail = content[-(MAX_CHAT_LOG_LENGTH - 1):]
    trimmed = keep_first + tail
    _LOGGER.debug(
        "Trimmed chat log from %d to %d messages", len(content), len(trimmed)
    )
    chat_log.content.clear()
    chat_log.content.extend(trimmed)


def _chat_log_supports_delta_stream(chat_log: ChatLog) -> bool:
    """Return True when the chat log exposes the delta streaming API.

    Older Home Assistant builds lack ``async_add_delta_content_stream``; on
    those the conversation entity falls back to the accumulated path (issue #90).
    """
    return callable(getattr(chat_log, "async_add_delta_content_stream", None))


def _append_assistant_content(chat_log: ChatLog, content: AssistantContent) -> None:
    """Append a final assistant message to the chat log across HA versions.

    Newer chat logs expose ``async_add_assistant_content_without_tools``, the
    modern replacement for mutating ``content`` directly; the oldest builds
    only allow appending straight to the list.
    """
    add_without_tools = getattr(
        chat_log, "async_add_assistant_content_without_tools", None
    )
    if callable(add_without_tools):
        add_without_tools(content)
    else:
        chat_log.content.append(content)


class VeniceAIConversationEntity(ConversationEntity):
    """Venice AI conversation entity.

    Home Assistant owns the chat log passed into ``_async_handle_message``.
    Do not register a config-entry update listener: the options flow reloads
    the entry itself, and a listener alongside that raises ``ValueError``.
    """

    # issue #90: advertise streaming so Assist can display/speak delta deltas
    # as they arrive. Text deltas always stream through the chat-log delta API
    # below; tool-call turns keep the existing accumulate + dispatch path.
    _attr_supports_streaming = True

    def __init__(self, entry: ConfigEntry) -> None:
        """Initialize the entity."""
        self.entry = entry
        self._client = entry.runtime_data.client
        # ARCH-1/ARCH-2: delegate API interaction to the service layer.
        self._service = VeniceConversationService(self._client)
        self._attr_unique_id = f"{entry.entry_id}_conversation"
        self._attr_name = entry.title
        # Advertise CONTROL when a Home Assistant LLM API is configured so the
        # frontend stops showing "this assistant cannot control your home" and
        # the assist pipeline treats this agent as control-capable.
        if entry.options.get(CONF_LLM_HASS_API):
            self._attr_supported_features = ConversationEntityFeature.CONTROL
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
            manufacturer="Venice AI",
            model=DEVICE_MODEL,
            entry_type=dr.DeviceEntryType.SERVICE,
        )
        # MED-2: cache compiled Template objects keyed by their source string so
        # the parse step is skipped on subsequent turns. The string is used as
        # the cache key because Template objects themselves are mutable and may
        # not be hashable. Stored on the entity so it survives across turns.
        self._template_cache: dict[str, Template] = {}
        # LOW-3: last conversation id we responded to; surfaced via
        # extra_state_attributes so automations can detect recent activity.
        self._last_conversation_id: str | None = None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Surface the last conversation and model for the entity card."""
        return {
            "last_conversation_id": self._last_conversation_id,
            "model": self.entry.options.get(CONF_CHAT_MODEL, RECOMMENDED_CHAT_MODEL),
        }

    @property
    def supported_languages(self) -> list[str]:
        """Return list of supported languages."""
        return MATCH_ALL

    @property
    def supported_options(self) -> list[str]:
        """Return list of supported options."""
        return [CONF_PROMPT, CONF_CHAT_MODEL, CONF_MAX_TOKENS, CONF_TEMPERATURE, CONF_TOP_P, CONF_MAX_TOOL_ITERATIONS, CONF_STRIP_THINKING_RESPONSE, CONF_DISABLE_THINKING, CONF_STREAM_RESPONSE]

    async def _async_handle_message(
        self,
        user_input: ConversationInput,
        chat_log: ChatLog,
    ) -> ConversationResult:
        """Process a conversation input.

        This method is called by the base class async_process after HA manages
        the chat session and chat log. We delegate system prompt assembly to
        HA's chat_log.async_provide_llm_data() which properly injects entity
        state, date/time, and tool instructions.
        """
        options = self.entry.options
        model = options.get(CONF_CHAT_MODEL, RECOMMENDED_CHAT_MODEL)
        max_tokens = options.get(CONF_MAX_TOKENS, RECOMMENDED_MAX_TOKENS)
        temperature = options.get(CONF_TEMPERATURE, RECOMMENDED_TEMPERATURE)
        top_p = options.get(CONF_TOP_P, RECOMMENDED_TOP_P)
        strip_thinking = options.get(CONF_STRIP_THINKING_RESPONSE, False)
        user_llm_prompt = options.get(CONF_PROMPT, DEFAULT_SYSTEM_PROMPT)
        llm_api = options.get(CONF_LLM_HASS_API)

        # Let HA build the full system prompt via async_provide_llm_data.
        # This properly assembles: [personality prompt] + [entity state/api_prompt] +
        # [date/time] + [extra_system_prompt from voice assistant config].
        # The entity state is injected into chat_log.content[0] as SystemContent.
        # Tools are populated in chat_log.llm_api.tools.
        try:
            await chat_log.async_provide_llm_data(
                llm_context=user_input.as_llm_context(DOMAIN),
                user_llm_hass_api=llm_api,
                user_llm_prompt=user_llm_prompt,
            )
        except Exception as err:
            _LOGGER.error("Error providing LLM data to chat log: %s", err)
            raise HomeAssistantError(f"Error setting up conversation context: {err}") from err

        # Get tools from the chat_log (HA populates this in async_provide_llm_data)
        tools: list[llm.Tool] = list(chat_log.llm_api.tools) if chat_log.llm_api else []

        # Extract the system prompt that HA assembled (stored in chat_log.content[0])
        system_prompt = ""
        if chat_log.content and isinstance(chat_log.content[0], SystemContent):
            system_prompt = chat_log.content[0].content
            _LOGGER.debug(
                "System prompt assembled by HA: %d chars",
                len(system_prompt),
            )
            # DEBUG: Log first 2000 chars of system prompt to see if entity states are included
            _LOGGER.debug(
                "System prompt content (first 2000 chars): %s",
                system_prompt[:2000],
            )
            # Check for common entity state indicators
            if "sensor" in system_prompt.lower() or "climate" in system_prompt.lower() or "state" in system_prompt.lower():
                _LOGGER.debug("System prompt appears to contain entity state information")
            else:
                _LOGGER.warning(
                    "System prompt does NOT appear to contain entity states. "
                    "Check voice assistant configuration - ensure 'api_prompt' is set."
                )
        else:
            _LOGGER.warning(
                "No SystemContent found in chat_log.content[0]. "
                "chat_log.content has %d items. Entity states may not be injected.",
                len(chat_log.content) if chat_log.content else 0,
            )

        # Convert tools to Venice format. Pass the LLM API serializer so
        # selector fields (entity, area, and so on) keep their schema.
        custom_serializer = (
            getattr(chat_log.llm_api, "custom_serializer", None)
            if chat_log.llm_api is not None
            else None
        )
        venice_tools = []
        for tool in tools:
            tool_dict: dict[str, Any] = {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                },
            }
            parameters_schema = _convert_tool_parameters(tool, custom_serializer)
            if parameters_schema is None and tool.parameters:
                _LOGGER.warning(
                    "Could not format params for tool %s. Sending without params.", tool.name
                )
            else:
                tool_dict["function"]["parameters"] = parameters_schema or {"type": "object", "properties": {}}
            venice_tools.append(tool_dict)

        # NumberSelector stores values as floats; cast to int so range() works.
        max_tool_iterations = int(options.get(CONF_MAX_TOOL_ITERATIONS, RECOMMENDED_MAX_TOOL_ITERATIONS))

        _LOGGER.debug(
            "Conversation turn starting: llm_api=%r, tools_available=%d, model=%s, "
            "max_tool_iterations=%d, stream=%s",
            llm_api,
            len(venice_tools),
            model,
            max_tool_iterations,
            options.get(CONF_STREAM_RESPONSE, RECOMMENDED_STREAM_RESPONSE),
        )
        if venice_tools:
            _LOGGER.debug(
                "Tools being sent to API: %s",
                [t["function"]["name"] for t in venice_tools],
            )

        # Home Assistant already appends this user turn before the agent runs.
        # Only add it when a caller handed us a log that does not contain it.
        if not _user_message_already_present(chat_log, user_input.text):
            chat_log.content.append(UserContent(content=user_input.text))

        assistant_response_content = None
        text_content = ""
        # issue #90: the AssistantContent the delta stream placed in the chat log
        # (None when the reply took the accumulated path and must be appended).
        streamed_assistant_content = None

        try:
            _trim_chat_log(chat_log)
            _turn_start = time.monotonic()
            _total_prompt_tokens = 0
            _total_completion_tokens = 0
            _LOGGER.debug(
                "[PERF] [+0.000s] Turn received at %s - conversation=%s, user_text=%d chars, "
                "model=%s, stream=%s, tools=%d",
                datetime.datetime.now().isoformat(timespec="milliseconds"),
                chat_log.conversation_id,
                len(user_input.text),
                model,
                options.get(CONF_STREAM_RESPONSE, RECOMMENDED_STREAM_RESPONSE),
                len(venice_tools),
            )

            for iteration in range(max_tool_iterations):
                messages = _convert_chat_log_to_venice_messages(
                    chat_log, system_prompt, strip_thinking=strip_thinking
                )

                if not messages:
                    _LOGGER.error("Message list is empty before sending to API.")
                    raise HomeAssistantError("Message list is empty before sending to API.")

                disable_thinking = options.get(CONF_DISABLE_THINKING, RECOMMENDED_DISABLE_THINKING)
                venice_params: dict[str, Any] | None = None
                if disable_thinking:
                    venice_params = {"disable_thinking": True}

                # ARCH-1/ARCH-2 + MED-3: delegate the API interaction to the
                # service layer. When streaming is enabled the service consumes
                # the streaming chat API and reassembles deltas (and tool-call
                # fragments) into a response shaped like the non-streaming one,
                # so the downstream parsing logic is identical for both paths.
                stream_response = options.get(
                    CONF_STREAM_RESPONSE, RECOMMENDED_STREAM_RESPONSE
                )
                chat_params = ChatParameters(
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    tools=venice_tools if venice_tools else None,
                    venice_parameters=venice_params,
                )

                _elapsed_so_far = time.monotonic() - _turn_start
                if iteration == 0:
                    _call_label = "Initial API call"
                else:
                    _call_label = f"API call after tool results (iteration {iteration + 1})"
                _LOGGER.debug(
                    "[PERF] [+%.3fs] %s -> Venice AI: messages=%d, tools=%d, stream=%s",
                    _elapsed_so_far,
                    _call_label,
                    len(messages),
                    len(venice_tools),
                    stream_response,
                )
                _iter_start = time.monotonic()

                if stream_response:
                    # issue #90: when the chat log exposes the delta API and
                    # thinking isn't stripped (streamed content can't be
                    # post-processed), feed text deltas into the chat log in
                    # real time so Assist can speak the reply before the model
                    # finishes. Tool-call turns emit tool_calls with empty text
                    # content, so they stream nothing and fall through to the
                    # existing accumulate + dispatch path unchanged.
                    if (
                        not strip_thinking
                        and _chat_log_supports_delta_stream(chat_log)
                    ):
                        stream_result = StreamingChatResult()
                        delta_stream = self._service.chat_stream_deltas(
                            messages, chat_params, stream_result
                        )
                        streamed_assistant_content = None
                        async for content in chat_log.async_add_delta_content_stream(
                            DOMAIN, delta_stream
                        ):
                            streamed_assistant_content = content
                        response_data = stream_result.as_response()
                    else:
                        streamed_assistant_content = None
                        stream_result = await self._service.chat_stream(
                            messages, chat_params
                        )
                        response_data = stream_result.as_response()
                else:
                    streamed_assistant_content = None
                    stream_result = None
                    response_data = await self._service.chat(messages, chat_params)

                _iter_elapsed = time.monotonic() - _iter_start

                if not isinstance(response_data, dict):
                    _LOGGER.error(
                        "Invalid response type from Venice AI: %s",
                        type(response_data).__name__,
                    )
                    raise HomeAssistantError(
                        f"Received invalid response type: {type(response_data).__name__}"
                    )

                if not response_data.get("choices"):
                    _LOGGER.error("Invalid response from Venice AI: %s", response_data)
                    raise HomeAssistantError("Received invalid response")

                # Log token usage if available in the response
                _elapsed_after = time.monotonic() - _turn_start
                usage = response_data.get("usage", {})
                if usage:
                    prompt_tokens = usage.get("prompt_tokens", 0)
                    completion_tokens = usage.get("completion_tokens", 0)
                    total_tokens = usage.get("total_tokens", 0)
                    _total_prompt_tokens += prompt_tokens
                    _total_completion_tokens += completion_tokens
                    _LOGGER.debug(
                        "[PERF] [+%.3fs] Response from Venice AI (%s): %.3fs, "
                        "tokens prompt=%d completion=%d total=%d%s",
                        _elapsed_after,
                        _call_label,
                        _iter_elapsed,
                        prompt_tokens,
                        completion_tokens,
                        total_tokens,
                        f", first_token=+{stream_result.time_to_first_token:.3f}s"
                        if stream_result and stream_result.time_to_first_token is not None
                        else "",
                    )
                else:
                    _LOGGER.debug(
                        "[PERF] [+%.3fs] Response from Venice AI (%s): %.3fs%s",
                        _elapsed_after,
                        _call_label,
                        _iter_elapsed,
                        f", first_token=+{stream_result.time_to_first_token:.3f}s"
                        if stream_result and stream_result.time_to_first_token is not None
                        else "",
                    )

                choice = response_data["choices"][0]
                if not isinstance(choice, dict):
                    _LOGGER.error(
                        "Invalid choice type in Venice AI response: %s",
                        type(choice).__name__,
                    )
                    raise HomeAssistantError("Received invalid choice format")

                finish_reason = choice.get("finish_reason", "unknown")
                _LOGGER.debug(
                    "[PERF] [+%.3fs] API call #%d finish_reason=%r",
                    time.monotonic() - _turn_start,
                    iteration + 1,
                    finish_reason,
                )

                # Warn explicitly when the model was cut off by the token limit.
                # This is the most common cause of empty or truncated responses.
                if finish_reason == "length":
                    _LOGGER.warning(
                        "[PERF] API call #%d stopped due to max_tokens limit (%d). "
                        "The response was TRUNCATED - increase Max Tokens in the integration options "
                        "if responses are incomplete. Total elapsed: +%.3fs",
                        iteration + 1,
                        max_tokens,
                        time.monotonic() - _turn_start,
                    )

                message = choice.get("message", {})
                if not isinstance(message, dict):
                    _LOGGER.error(
                        "Invalid message type in Venice AI response: %s",
                        type(message).__name__,
                    )
                    raise HomeAssistantError("Received invalid message format")

                raw_text_content = message.get("content", "") or ""
                if strip_thinking:
                    text_content = _strip_thinking(raw_text_content)
                    # Always log before/after so we can diagnose reasoning models
                    # that emit only <think> blocks (which strip to nothing).
                    _LOGGER.debug(
                        "[PERF] [+%.3fs] strip_thinking applied: raw=%d chars -> stripped=%d chars "
                        "| RAW (first 500): %r | STRIPPED (first 500): %r",
                        time.monotonic() - _turn_start,
                        len(raw_text_content),
                        len(text_content),
                        raw_text_content[:500],
                        text_content[:500],
                    )
                else:
                    text_content = raw_text_content
                tool_calls = message.get("tool_calls", [])

                if not tool_calls:
                    _total_elapsed = time.monotonic() - _turn_start
                    visible_content = text_content.strip()

                    if not visible_content:
                        # Empty response - determine why and surface a helpful message.
                        if finish_reason == "length":
                            # Model hit the max_tokens cap before producing any output.
                            _LOGGER.warning(
                                "[PERF] [+%.3fs] finish_reason=length AND empty content - "
                                "response was fully truncated (max_tokens=%d)",
                                _total_elapsed,
                                max_tokens,
                            )
                            assistant_response_content = (
                                "I'm sorry, my response was cut off because it exceeded the maximum "
                                "token limit. Please try a shorter question or increase the Max Tokens "
                                "setting in the Venice AI integration options."
                            )
                        elif strip_thinking:
                            # Most likely the model returned ONLY a <think> block and no
                            # visible text after it - common with reasoning models when
                            # strip_thinking is enabled. Return the raw (un-stripped) text
                            # so the user gets something rather than silence.
                            raw_content = message.get("content", "")
                            if raw_content.strip():
                                _LOGGER.warning(
                                    "[PERF] [+%.3fs] strip_thinking removed ALL content "
                                    "(finish_reason=%r) - returning raw model output so user "
                                    "sees a response. Consider disabling strip_thinking or "
                                    "using a model that emits text outside <think> blocks. "
                                    "Raw content (first 200 chars): %r",
                                    _total_elapsed,
                                    finish_reason,
                                    raw_content[:200],
                                )
                                assistant_response_content = raw_content
                            else:
                                _LOGGER.warning(
                                    "[PERF] [+%.3fs] Model returned empty content "
                                    "(finish_reason=%r, strip_thinking=True) - "
                                    "raw content is also empty",
                                    _total_elapsed,
                                    finish_reason,
                                )
                                assistant_response_content = (
                                    "I didn't receive a response from the model. "
                                    "Please try again."
                                )
                        else:
                            _LOGGER.warning(
                                "[PERF] [+%.3fs] Model returned empty content "
                                "(finish_reason=%r) - returning fallback message",
                                _total_elapsed,
                                finish_reason,
                            )
                            assistant_response_content = (
                                "I didn't receive a response from the model. "
                                "Please try again."
                            )
                    else:
                        _LOGGER.debug(
                            "[PERF] [+%.3fs] No tool calls - final response ready after %d API call(s). "
                            "Total tokens this turn: prompt=%d, completion=%d (%.3fs total)",
                            _total_elapsed,
                            iteration + 1,
                            _total_prompt_tokens,
                            _total_completion_tokens,
                            _total_elapsed,
                        )
                        assistant_response_content = text_content
                    break

                # Repair malformed calls before storing them so the assistant
                # message and its tool result share a call id.
                normalized_tool_calls: list[dict[str, Any]] = []
                malformed_tool_call_errors: list[str | None] = []
                for index, raw_tool_call in enumerate(tool_calls):
                    normalized_call, malformed_error = _normalize_tool_call(
                        raw_tool_call, iteration, index
                    )
                    normalized_tool_calls.append(normalized_call)
                    malformed_tool_call_errors.append(malformed_error)
                tool_calls = normalized_tool_calls

                # Keep repaired tool calls on AssistantContent when this HA
                # version supports that field, so the next request can replay
                # the same call ids. Older builds still get the JSON payload.
                chat_log.content.append(_make_assistant_content(text_content, tool_calls))

                _LOGGER.debug(
                    "[PERF] [+%.3fs] Tool call(s) requested (%d): %s - dispatching now",
                    time.monotonic() - _turn_start,
                    len(tool_calls),
                    [tc.get("function", {}).get("name") for tc in tool_calls],
                )

                for index, tool_call_data in enumerate(tool_calls):
                    call_id = tool_call_data["id"]
                    func_details = tool_call_data["function"]
                    tool_name = func_details["name"]
                    tool_args_str = func_details["arguments"]

                    malformed_error = malformed_tool_call_errors[index]
                    if malformed_error:
                        _LOGGER.warning(
                            "Malformed tool call (%s): %s", malformed_error, tool_call_data
                        )
                        chat_log.content.append(
                            _make_tool_result_content(
                                tool_name,
                                call_id,
                                {"error": f"Malformed tool call: {malformed_error}"},
                            )
                        )
                        continue

                    _LOGGER.debug(
                        "[PERF] [+%.3fs] Calling HA tool: %s, args: %s",
                        time.monotonic() - _turn_start,
                        tool_name,
                        tool_args_str,
                    )

                    try:
                        tool_args = json.loads(tool_args_str)
                    except (json.JSONDecodeError, TypeError):
                        _LOGGER.error(
                            "Failed JSON parse for tool %s args: %s", tool_name, tool_args_str
                        )
                        chat_log.content.append(
                            _make_tool_result_content(
                                tool_name,
                                call_id,
                                {"error": f"Tool {tool_name} arguments are not valid JSON"},
                            )
                        )
                        continue

                    # SEC-2: validate that tool args are a JSON object before
                    # invoking the tool. A non-object (e.g. array, string, or
                    # number) almost certainly indicates a malformed or hostile
                    # model output and must not be passed to HA tools that
                    # expect keyword arguments.
                    if not isinstance(tool_args, dict):
                        _LOGGER.warning(
                            "SEC-2: tool %s returned non-object args (%s); skipping",
                            tool_name,
                            type(tool_args).__name__,
                        )
                        tool_result = {
                            "error": f"Tool {tool_name} arguments must be a JSON object",
                        }
                        chat_log.content.append(
                            _make_tool_result_content(tool_name, call_id, tool_result)
                        )
                        continue

                    # Find matching tool and invoke via the public HA LLM API
                    tool_result = None
                    _tool_start = time.monotonic()
                    for tool in tools:
                        if tool.name == tool_name:
                            try:
                                # ToolInput signature varies across HA versions.
                                # Try the full signature first (older HA); fall
                                # back to the minimal form if kwargs are rejected.
                                try:
                                    tool_input = llm.ToolInput(
                                        tool_name=tool_name,
                                        tool_args=tool_args,
                                        platform=DOMAIN,
                                        context=user_input.context,
                                        user_prompt=user_input.text,
                                        assistant=HOME_ASSISTANT_AGENT,
                                        device_id=user_input.device_id,
                                    )
                                except TypeError:
                                    tool_input = llm.ToolInput(
                                        tool_name=tool_name,
                                        tool_args=tool_args,
                                    )
                                # Some tools (e.g. GetLiveContext) have non-standard
                                # async_call signatures that require extra parameters
                                # like llm_context. Inspect the signature to determine
                                # what parameters are needed.
                                import inspect
                                sig = inspect.signature(tool.async_call)
                                params = list(sig.parameters.keys())
                                _LOGGER.debug(
                                    "Tool %s async_call signature params: %s",
                                    tool_name,
                                    params,
                                )
                                # Build call args based on signature
                                call_kwargs = {}
                                if "llm_context" in params:
                                    call_kwargs["llm_context"] = user_input.as_llm_context(DOMAIN)
                                tool_result = await tool.async_call(self.hass, tool_input, **call_kwargs)
                                _LOGGER.debug(
                                    "[PERF] [+%.3fs] HA tool %s returned in %.3fs: %s",
                                    time.monotonic() - _turn_start,
                                    tool_name,
                                    time.monotonic() - _tool_start,
                                    tool_result,
                                )
                            except Exception as tool_err:
                                _LOGGER.warning("Tool %s failed: %s", tool_name, tool_err)
                                tool_result = {"error": str(tool_err)}
                            break

                    if tool_result is None:
                        _LOGGER.warning("Tool %s not found in HA Assist API tools list", tool_name)
                        tool_result = {
                            "error": (
                                f"Tool '{tool_name}' is not available. "
                                "Current entity states are in your system context - read from there."
                            )
                        }

                    chat_log.content.append(
                        _make_tool_result_content(tool_name, call_id, tool_result)
                    )

                # Trim chat log to prevent unbounded growth after processing all tool calls
                _trim_chat_log(chat_log)
            else:
                _LOGGER.warning(
                    "Reached max tool iterations (%d). Total tokens this turn: "
                    "prompt=%d, completion=%d (%.2fs total)",
                    max_tool_iterations,
                    _total_prompt_tokens,
                    _total_completion_tokens,
                    time.monotonic() - _turn_start,
                )
                assistant_response_content = text_content or ""

            if assistant_response_content is None:
                _LOGGER.error("Assistant response content was None after loop.")
                assistant_response_content = "Sorry, I couldn't get a response."

        except RateLimitError as err:
            # QUAL-1: route rate-limit through the same error path as other
            # recoverable errors so the user-facing message is consistent and
            # the conversation_id is still returned (lets the caller resume).
            _LOGGER.warning("Rate limit hit during conversation: %s", err)
            intent_response = intent.IntentResponse(language=user_input.language)
            intent_response.async_set_error(
                intent.IntentResponseErrorCode.UNKNOWN,
                "Venice AI rate limit exceeded. Please wait a moment and try again.",
            )
            return ConversationResult(
                conversation_id=chat_log.conversation_id,
                response=intent_response,
            )
        except (VeniceAIError, HomeAssistantError, TemplateError) as err:
            _LOGGER.error("Error during conversation processing: %s", err)
            intent_response = intent.IntentResponse(language=user_input.language)
            intent_response.async_set_error(
                intent.IntentResponseErrorCode.UNKNOWN,
                f"Venice AI error: {err}",
            )
            return ConversationResult(
                conversation_id=chat_log.conversation_id,
                response=intent_response,
            )
        except Exception:
            # QUAL-1: never leak internal exception details to end users; the
            # logger.exception call above already captured the traceback.
            _LOGGER.exception("Unexpected error during conversation processing")
            intent_response = intent.IntentResponse(language=user_input.language)
            intent_response.async_set_error(
                intent.IntentResponseErrorCode.UNKNOWN,
                "An unexpected error occurred while contacting Venice AI. See logs for details.",
            )
            return ConversationResult(
                conversation_id=chat_log.conversation_id,
                response=intent_response,
            )

        # Persist the final assistant turn so subsequent calls see the full history.
        # issue #90: the delta stream already placed this message in the chat log,
        # so only append it here when the reply took a non-streamed path.
        if streamed_assistant_content is None:
            _append_assistant_content(
                chat_log,
                AssistantContent(agent_id=DOMAIN, content=assistant_response_content),
            )
        _trim_chat_log(chat_log)

        # Build response. LOW-3: surface the active conversation id in the
        # extra_state_attributes property via _last_conversation_id so the
        # entity card and automations can see recent activity.
        self._last_conversation_id = chat_log.conversation_id
        intent_response = intent.IntentResponse(language=user_input.language)
        _total_turn_elapsed = time.monotonic() - _turn_start
        intent_response.async_set_speech(assistant_response_content)
        _LOGGER.debug(
            "[PERF] [+%.3fs] Response dispatched to user - conversation=%s, "
            "%d messages in log, response=%d chars: %r",
            _total_turn_elapsed,
            chat_log.conversation_id,
            len(chat_log.content),
            len(assistant_response_content),
            assistant_response_content[:200] if assistant_response_content else "<empty>",
        )

        return ConversationResult(
            conversation_id=chat_log.conversation_id,
            response=intent_response,
        )


async def _async_migrate_conversation_entity(
    hass: HomeAssistant, entry: ConfigEntry
) -> None:
    """Keep Assist pointed at this agent after the unique_id change.

    Builds before 0.9 registered the agent as ``unique_id=entry.entry_id``
    and named it "VeniceAI Conversation". Current builds use
    ``{entry_id}_conversation``. Leaving the old row in the entity registry
    makes Home Assistant show "no longer provided" and any Assist pipeline
    that still names that entity fails to load.
    """
    from homeassistant.helpers import entity_registry as er

    registry = er.async_get(hass)
    old_unique_id = entry.entry_id
    new_unique_id = f"{entry.entry_id}_conversation"
    old_entity_id = registry.async_get_entity_id("conversation", DOMAIN, old_unique_id)
    if old_entity_id is None:
        return

    new_entity_id = registry.async_get_entity_id("conversation", DOMAIN, new_unique_id)
    if new_entity_id is None:
        _LOGGER.info(
            "Migrating conversation entity %s to unique_id %s",
            old_entity_id,
            new_unique_id,
        )
        registry.async_update_entity(old_entity_id, new_unique_id=new_unique_id)
        return

    await _async_retarget_assist_pipelines(hass, old_entity_id, new_entity_id)
    _LOGGER.info(
        "Removing orphaned conversation entity %s; live agent is %s",
        old_entity_id,
        new_entity_id,
    )
    registry.async_remove(old_entity_id)


async def _async_retarget_assist_pipelines(
    hass: HomeAssistant, old_entity_id: str, new_entity_id: str
) -> None:
    """Point pipelines that still name the orphaned agent at the live one.

    A failure here must not block setup. The orphan is still removed by the
    caller so the device page stops offering a dead agent.
    """
    try:
        from homeassistant.components.assist_pipeline import (
            async_get_pipelines,
            async_update_pipeline,
        )
        from homeassistant.components.assist_pipeline.pipeline import (
            KEY_ASSIST_PIPELINE,
        )
    except ImportError:
        return

    try:
        pipelines = async_get_pipelines(hass)
    except Exception:
        _LOGGER.debug("Assist pipelines unavailable; skipping retarget", exc_info=True)
        pipelines = []

    for pipeline in pipelines:
        if getattr(pipeline, "conversation_engine", None) != old_entity_id:
            continue
        pipeline_id = getattr(pipeline, "id", None)
        if not pipeline_id:
            continue
        try:
            await async_update_pipeline(
                hass, pipeline_id, conversation_engine=new_entity_id
            )
            _LOGGER.info(
                "Retargeted Assist pipeline %s from %s to %s",
                pipeline_id,
                old_entity_id,
                new_entity_id,
            )
        except Exception:
            _LOGGER.exception(
                "Could not retarget Assist pipeline %s from %s to %s",
                pipeline_id,
                old_entity_id,
                new_entity_id,
            )

    data = hass.data.get(KEY_ASSIST_PIPELINE)
    store = getattr(data, "pipeline_store", None)
    if store is None:
        return
    try:
        preferred = store.async_get_preferred_item()
    except Exception:
        _LOGGER.debug("Preferred Assist pipeline unavailable", exc_info=True)
        return
    if preferred != old_entity_id:
        return
    try:
        store.async_set_preferred_item(new_entity_id)
        _LOGGER.info(
            "Retargeted preferred Assist pipeline from %s to %s",
            old_entity_id,
            new_entity_id,
        )
    except Exception:
        _LOGGER.exception(
            "Could not retarget preferred Assist pipeline from %s to %s",
            old_entity_id,
            new_entity_id,
        )


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Venice AI conversation entity."""
    from . import VeniceAIRuntimeData

    runtime_data: VeniceAIRuntimeData = entry.runtime_data
    if not runtime_data or not runtime_data.client:
        _LOGGER.error(
            "Venice AI client not available in runtime_data for entry %s",
            entry.entry_id,
        )
        return

    try:
        await _async_migrate_conversation_entity(hass, entry)
    except Exception:
        _LOGGER.exception(
            "Conversation entity migration failed for %s; continuing setup",
            entry.entry_id,
        )

    entity = VeniceAIConversationEntity(entry)
    async_add_entities([entity])
