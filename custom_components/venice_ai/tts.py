"""Venice AI TTS platform."""
from __future__ import annotations

import datetime
import logging
import time
from collections.abc import AsyncIterable
from contextlib import aclosing
from typing import Any

from homeassistant.components.tts import (
    ATTR_AUDIO_OUTPUT,
    ATTR_VOICE,
    TTSAudioRequest,
    TTSAudioResponse,
    TextToSpeechEntity,
    TtsAudioType,
    Voice,
)
from homeassistant.exceptions import HomeAssistantError
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .const import (
    CONF_TTS_MODEL,
    CONF_TTS_RESPONSE_FORMAT,
    CONF_TTS_SPEED,
    CONF_TTS_VOICE,
    DEVICE_MODEL,
    DOMAIN,
    RECOMMENDED_TTS_MODEL,
    RECOMMENDED_TTS_RESPONSE_FORMAT,
    RECOMMENDED_TTS_SPEED,
    RECOMMENDED_TTS_VOICE,
    configured_str,
)
from .entity_name import publish_configured_name
from .model_catalog import catalog_fetched, resolve_tts_speech, speech_extension

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Venice AI TTS platform."""
    async_add_entities([VeniceAITTS(config_entry)])


class VeniceAITTS(TextToSpeechEntity):
    """Venice AI TTS entity."""

    _attr_has_entity_name = True

    def __init__(self, config_entry: ConfigEntry) -> None:
        """Initialize TTS entity."""
        self._client = config_entry.runtime_data.client
        self._config_entry = config_entry
        self._attr_unique_id = f"{config_entry.entry_id}_tts"
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, config_entry.entry_id)},
            name=config_entry.title,
            manufacturer="Venice AI",
            model=DEVICE_MODEL,
            entry_type=dr.DeviceEntryType.SERVICE,
        )

    @property
    def name(self) -> str:
        """Return a name that includes the model.

        Home Assistant owns text-to-speech state and stores the last spoken
        time there. The model is not a legal state value.
        """
        return f"TTS ({self._model()})"

    async def async_added_to_hass(self) -> None:
        """Replace a registry name left over from an older TTS model."""
        await super().async_added_to_hass()
        publish_configured_name(self)

    def _model(self) -> str:
        """Return the configured text-to-speech model."""
        return configured_str(
            self._config_entry.options, CONF_TTS_MODEL, RECOMMENDED_TTS_MODEL
        )

    @property
    def extra_state_attributes(self) -> dict[str, str]:
        """Return the configured model and voice."""
        options = self._config_entry.options
        return {
            "model": self._model(),
            "voice": configured_str(options, CONF_TTS_VOICE, RECOMMENDED_TTS_VOICE),
        }

    @property
    def supported_languages(self) -> list[str]:
        """Return list of supported languages."""
        # Venice AI kokoro TTS supports multiple languages via different voice sets
        return ["en", "zh", "fr", "hi", "it", "ja", "pl", "es"]

    @property
    def default_language(self) -> str:
        """Return the default language."""
        return "en"

    @property
    def supported_options(self) -> list[str]:
        """Return list of supported options."""
        return [
            ATTR_VOICE,
            ATTR_AUDIO_OUTPUT,
            CONF_TTS_MODEL,
            CONF_TTS_SPEED,
        ]

    @property
    def default_options(self) -> dict[str, Any]:
        """Return default options mapped from config entry."""
        options = self._config_entry.options
        return {
            ATTR_VOICE: options.get(CONF_TTS_VOICE, RECOMMENDED_TTS_VOICE),
            ATTR_AUDIO_OUTPUT: options.get(CONF_TTS_RESPONSE_FORMAT, RECOMMENDED_TTS_RESPONSE_FORMAT),
            "tts_model": options.get(CONF_TTS_MODEL, RECOMMENDED_TTS_MODEL),
            "tts_speed": options.get(CONF_TTS_SPEED, RECOMMENDED_TTS_SPEED),
        }

    def _resolve_speech(
        self, message: str, options: dict[str, Any] | None
    ) -> tuple[str, str, str, str, float]:
        """Return text, model, voice, format, and speed Venice will accept.

        Assist overrides the voice, and one saved format is shared by every
        TTS model. An incompatible pair is HTTP 400, so substitute before the
        request instead of failing the spoken reply.
        """
        options = options or {}
        config = self._config_entry.options
        runtime = getattr(self._config_entry, "runtime_data", None)
        coordinator = getattr(runtime, "coordinator", None)
        data = getattr(coordinator, "data", None)
        models = data.get("audio_models") if isinstance(data, dict) else None
        saved_model = config.get(CONF_TTS_MODEL, RECOMMENDED_TTS_MODEL)
        saved_speed = config.get(CONF_TTS_SPEED, RECOMMENDED_TTS_SPEED)
        resolved = resolve_tts_speech(
            text=message,
            model=options.get(CONF_TTS_MODEL, saved_model),
            voice=options.get(ATTR_VOICE, ""),
            configured_voice=config.get(CONF_TTS_VOICE, RECOMMENDED_TTS_VOICE),
            response_format=options.get(ATTR_AUDIO_OUTPUT, ""),
            configured_format=config.get(
                CONF_TTS_RESPONSE_FORMAT, RECOMMENDED_TTS_RESPONSE_FORMAT
            ),
            speed=options.get(CONF_TTS_SPEED, saved_speed),
            models=models,
            catalog_ok=catalog_fetched(data, "tts_catalog_ok", models, "tts"),
            fallback_model=RECOMMENDED_TTS_MODEL,
            fallback_voice=RECOMMENDED_TTS_VOICE,
        )
        for note in resolved.notes:
            _LOGGER.warning("Venice TTS request adjusted: %s", note)
        if not resolved.text:
            raise HomeAssistantError("No TTS message to speak")
        return (
            resolved.text,
            resolved.model,
            resolved.voice,
            speech_extension(resolved.response_format),
            resolved.speed,
        )

    async def async_get_tts_audio(
        self, message: str, language: str, options: dict[str, Any] | None = None
    ) -> TtsAudioType:
        """Generate TTS audio."""
        message, model, voice, response_format, speed = self._resolve_speech(
            message, options
        )

        _tts_start = time.monotonic()
        _LOGGER.debug(
            "[PERF-TTS] [+0.000s] TTS request at %s — text=%d chars, voice=%s, model=%s, format=%s, speed=%s",
            datetime.datetime.now().isoformat(timespec="milliseconds"),
            len(message),
            voice, model, response_format, speed,
        )

        _LOGGER.debug(
            "[PERF-TTS] [+%.3fs] Sending to Venice AI speech API (non-streaming)",
            time.monotonic() - _tts_start,
        )
        _api_start = time.monotonic()

        audio_data = await self._client.speech.generate(
            text=message,
            voice=voice,
            model=model,
            audio_output=response_format,
            speed=speed,
        )

        _api_elapsed = time.monotonic() - _api_start
        _total_elapsed = time.monotonic() - _tts_start
        _audio_bytes = len(audio_data) if audio_data else 0
        _bytes_per_sec = _audio_bytes / _api_elapsed if _api_elapsed > 0 else 0.0
        _LOGGER.debug(
            "[PERF-TTS] [+%.3fs] Audio received from Venice AI in %.3fs — %d bytes (%.0f bytes/s)",
            _total_elapsed,
            _api_elapsed,
            _audio_bytes,
            _bytes_per_sec,
        )

        if not audio_data:
            raise HomeAssistantError("TTS generation returned empty audio")

        return (response_format, audio_data)

    def async_get_supported_voices(self, language: str) -> list[Voice] | None:
        """Return available Venice voices for Home Assistant voice selection.

        Only voices belonging to the currently configured TTS model are
        returned.  Returning voices from all models at once would flood the
        pipeline UI with hundreds of entries that don't work with the active
        model.

        Falls back to all known voices if the configured model cannot be
        found in the coordinator cache (e.g. during first startup before the
        coordinator has refreshed).
        """
        coordinator = getattr(self._config_entry.runtime_data, "coordinator", None)
        if coordinator is None or coordinator.data is None:
            return []

        active_model = self._config_entry.options.get(CONF_TTS_MODEL, RECOMMENDED_TTS_MODEL)

        # Find the active model in the coordinator's audio_models list and
        # extract its voices using the same dual-source logic as coordinator.py.
        audio_models: list[dict] = coordinator.data.get("audio_models", [])
        for model in audio_models:
            if not isinstance(model, dict):
                continue
            if model.get("id") != active_model:
                continue
            # Primary source: model_spec.voices
            raw_spec = model.get("model_spec")
            if isinstance(raw_spec, dict):
                spec_voices = raw_spec.get("voices")
                if isinstance(spec_voices, list):
                    voices = [v for v in spec_voices if isinstance(v, str) and v]
                    if voices:
                        return [Voice(v, v) for v in voices]
            # Fallback: legacy voice_models field
            legacy = model.get("voice_models", [])
            if isinstance(legacy, list):
                voices = [v for v in legacy if isinstance(v, str) and v]
                if voices:
                    return [Voice(v, v) for v in voices]

        # Active model not found in cache — fall back to all known voices so
        # the dropdown is never completely empty.
        voices_data: list[str] = coordinator.data.get("voices", [])
        return [Voice(voice_id, voice_id) for voice_id in voices_data]

    async def async_stream_tts_audio(
        self, request: TTSAudioRequest
    ) -> TTSAudioResponse:
        """Stream audio using Venice AI's streaming TTS API."""
        message = "".join([chunk async for chunk in request.message_gen])
        options = dict(request.options or {})

        if not message.strip():
            raise HomeAssistantError(f"No TTS message for {self.entity_id}")

        message, model, voice, response_format, speed = self._resolve_speech(
            message, options
        )

        _tts_start = time.monotonic()
        _LOGGER.debug(
            "[PERF-TTS] [+0.000s] Streaming TTS request at %s — text=%d chars, voice=%s, model=%s, format=%s, speed=%s",
            datetime.datetime.now().isoformat(timespec="milliseconds"),
            len(message),
            voice, model, response_format, speed,
        )

        _LOGGER.debug(
            "[PERF-TTS] [+%.3fs] Opening streaming speech connection to Venice AI",
            time.monotonic() - _tts_start,
        )

        async def _timed_stream() -> AsyncIterable[bytes]:
            """Wrap the Venice streaming generator with per-chunk timing logs.

            ``aclosing`` makes a caller that stops early — Assist moving to
            another reply, or the satellite being interrupted — close the
            speech response now rather than when the garbage collector gets
            to it.
            """
            _first_chunk = True
            _chunk_count = 0
            _total_bytes = 0
            audio = self._client.speech.generate_streaming(
                text=message,
                voice=voice,
                model=model,
                audio_output=response_format,
                speed=speed,
            )
            async with aclosing(audio):
                async for chunk in audio:
                    if _first_chunk:
                        _LOGGER.debug(
                            "[PERF-TTS] [+%.3fs] First streaming audio chunk received — %d bytes",
                            time.monotonic() - _tts_start,
                            len(chunk),
                        )
                        _first_chunk = False
                    _chunk_count += 1
                    _total_bytes += len(chunk)
                    yield chunk
            _LOGGER.debug(
                "[PERF-TTS] [+%.3fs] Streaming TTS complete — %d chunks, %d bytes total",
                time.monotonic() - _tts_start,
                _chunk_count,
                _total_bytes,
            )

        return TTSAudioResponse(response_format, _timed_stream())
