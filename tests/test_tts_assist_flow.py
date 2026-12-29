"""The Assist playback path, driven the way Home Assistant's TTS component is.

Issue #75 asks for a live check that a reply still plays through Assist after
the speech changes in 1.1.1-dev.4. These tests drive the same entries the
pipeline uses, against a mocked HTTP transport: the streaming request the
pipeline makes, the voice list that decides the pipeline's default voice, the
non-streaming fallback, and stopping playback part-way.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
COMPONENT_DIR = ROOT / "custom_components" / "venice_ai"
# A package of its own, so this stub and the module load order cannot collide
# with the ``venice_ai_under_test`` modules the other test files load.
_PKG_NAME = "venice_ai_assist_flow"


def _ensure_module(name: str) -> types.ModuleType:
    """Return a stub module for ``name``, creating the parents it needs."""
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    module = types.ModuleType(name)
    if name.count(".") == 0 or name.endswith((".components", ".helpers")):
        module.__path__ = []  # type: ignore[attr-defined]
    sys.modules[name] = module
    parent_name, _, child = name.rpartition(".")
    if parent_name:
        setattr(_ensure_module(parent_name), child, module)
    return module


def _install_ha_stub() -> None:
    """Stub the Home Assistant names ``tts.py`` imports and is called with."""

    @dataclass(frozen=True)
    class Voice:
        voice_id: str
        name: str

    @dataclass
    class TTSAudioRequest:
        language: str
        options: dict[str, Any]
        message_gen: Any

    @dataclass
    class TTSAudioResponse:
        extension: str
        data_gen: Any

    class TextToSpeechEntity:
        """Only the surface ``tts.py`` uses from the entity base."""

        def __init__(self) -> None:
            self.hass = None
            self.entity_id = "tts.venice_ai_tts"

        async def async_added_to_hass(self) -> None:
            return None

        def async_write_ha_state(self) -> None:
            return None

    tts_mod = _ensure_module("homeassistant.components.tts")
    tts_mod.ATTR_AUDIO_OUTPUT = "audio_output"  # type: ignore[attr-defined]
    tts_mod.ATTR_VOICE = "voice"  # type: ignore[attr-defined]
    tts_mod.TTSAudioRequest = TTSAudioRequest  # type: ignore[attr-defined]
    tts_mod.TTSAudioResponse = TTSAudioResponse  # type: ignore[attr-defined]
    tts_mod.TextToSpeechEntity = TextToSpeechEntity  # type: ignore[attr-defined]
    tts_mod.TtsAudioType = tuple  # type: ignore[attr-defined]
    tts_mod.Voice = Voice  # type: ignore[attr-defined]

    class HomeAssistantError(Exception):
        """Stand-in for ``homeassistant.exceptions.HomeAssistantError``."""

    exceptions_mod = _ensure_module("homeassistant.exceptions")
    exceptions_mod.HomeAssistantError = HomeAssistantError  # type: ignore[attr-defined]
    _ensure_module("homeassistant.config_entries").ConfigEntry = object  # type: ignore[attr-defined]
    _ensure_module("homeassistant.core").HomeAssistant = object  # type: ignore[attr-defined]

    registry = _ensure_module("homeassistant.helpers.device_registry")

    class DeviceInfo:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    class DeviceEntryType:
        SERVICE = "service"

    registry.DeviceInfo = DeviceInfo  # type: ignore[attr-defined]
    registry.DeviceEntryType = DeviceEntryType  # type: ignore[attr-defined]
    platform_mod = _ensure_module("homeassistant.helpers.entity_platform")
    platform_mod.AddEntitiesCallback = object  # type: ignore[attr-defined]


def load_module(name: str) -> types.ModuleType:
    """Load one integration module under this file's synthetic package."""
    if _PKG_NAME not in sys.modules:
        pkg = types.ModuleType(_PKG_NAME)
        pkg.__path__ = [str(COMPONENT_DIR)]  # type: ignore[attr-defined]
        sys.modules[_PKG_NAME] = pkg

    full_name = f"{_PKG_NAME}.{name}"
    if full_name in sys.modules:
        return sys.modules[full_name]

    spec = importlib.util.spec_from_file_location(
        full_name, COMPONENT_DIR / f"{name}.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


_install_ha_stub()
client = load_module("client")
model_catalog = load_module("model_catalog")
tts = load_module("tts")

# The TTS catalog shapes Venice returns, as the coordinator stores them.
KOKORO = {
    "id": "tts-kokoro",
    "model_type": "tts",
    "model_spec": {
        "voices": ["af_heart", "bm_daniel", "bm_george"],
        "supported_formats": ["mp3", "opus", "aac", "flac", "wav", "pcm"],
        "default_format": "mp3",
    },
}
ORPHEUS_WAV_ONLY = {
    "id": "tts-orpheus",
    "model_type": "tts",
    "model_spec": {"voices": ["tara", "leo"], "supported_formats": ["wav"]},
}
ASR = {"id": "nvidia/parakeet-tdt-0.6b-v3", "model_type": "asr", "model_spec": {}}


def _entity(api: Any, *models: dict, **options: Any) -> Any:
    """Build the TTS entity over a live client and a successful catalog fetch."""
    coordinator = types.SimpleNamespace(
        data={
            "audio_models": list(models),
            "voices": ["af_heart", "bm_daniel", "tara"],
            "tts_catalog_ok": True,
        }
    )
    entry = types.SimpleNamespace(
        entry_id="entry-1",
        title="Venice AI",
        options=options,
        runtime_data=types.SimpleNamespace(client=api, coordinator=coordinator),
    )
    entity = tts.VeniceAITTS(entry)
    entity.hass = object()
    entity.entity_id = "tts.venice_ai_tts"
    return entity


def _pipeline_options(entity: Any, **extra: Any) -> dict[str, Any]:
    """Options as Home Assistant hands them to the engine for an Assist reply.

    ``tts.process_options`` starts from ``default_options`` and lays the
    pipeline's own options (the selected voice, and a satellite's preferred
    format) on top.
    """
    options = dict(entity.default_options)
    options.update(extra)
    return options


async def _message_gen(text: str):
    """Yield the reply the way the pipeline streams it: in pieces."""
    for start in range(0, len(text), 7):
        yield text[start : start + 7]


class _TrackingStream(httpx.AsyncByteStream):
    """Streaming audio body that records whether the response was closed."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


@dataclass
class _Exchange:
    """A mocked speech endpoint: records requests, serves ``audio``."""

    bodies: list[dict[str, Any]] = field(default_factory=list)
    audio: list[bytes] = field(default_factory=lambda: [b"ID3a", b"ID3b"])
    status: int = 200
    error: bytes = b'{"error":"Invalid request parameters"}'
    stream: _TrackingStream = field(default_factory=lambda: _TrackingStream([]))

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(
            {"url": str(request.url), "body": json.loads(request.read() or b"{}")}
        )
        if self.status != 200:
            return httpx.Response(
                self.status, content=self.error, headers={"content-type": "application/json"}
            )
        self.stream = _TrackingStream(list(self.audio))
        return httpx.Response(
            200, stream=self.stream, headers={"content-type": "audio/mpeg"}
        )


@pytest.fixture
def exchange() -> _Exchange:
    """Return a fresh mocked speech endpoint."""
    return _Exchange()


@pytest.fixture
async def venice(exchange: _Exchange):
    """Yield a client wired to the mocked speech endpoint."""
    transport = httpx.MockTransport(exchange.handler)
    async with httpx.AsyncClient(transport=transport) as http:
        yield client.AsyncVeniceAIClient("key", http_client=http)


def test_every_default_option_is_one_home_assistant_will_accept() -> None:
    """``tts.process_options`` drops a default key that is not supported."""
    entity = _entity(object(), KOKORO, tts_model="tts-kokoro", tts_voice="bm_daniel")

    assert {"voice", "audio_output"} <= set(entity.supported_options)
    assert set(entity.default_options) <= set(entity.supported_options)
    assert entity.default_language in entity.supported_languages


async def test_assist_reply_streams_with_the_voice_and_format_venice_accepts(
    venice: Any, exchange: _Exchange
) -> None:
    """The pipeline's request reaches Venice with the configured model and voice."""
    entity = _entity(venice, KOKORO, tts_model="tts-kokoro", tts_voice="bm_daniel")
    reply = "Done. The office light is off."

    response = await entity.async_stream_tts_audio(
        tts.TTSAudioRequest("en", _pipeline_options(entity), _message_gen(reply))
    )
    chunks = [chunk async for chunk in response.data_gen]

    assert response.extension == "mp3"
    assert chunks == [b"ID3a", b"ID3b"]
    assert exchange.bodies == [
        {
            "url": "https://api.venice.ai/api/v1/audio/speech",
            "body": {
                "model": "tts-kokoro",
                "input": reply,
                "voice": "bm_daniel",
                "response_format": "mp3",
                "speed": 1.0,
                "streaming": True,
            },
        }
    ]
    assert exchange.stream.closed is True


async def test_pipeline_voice_comes_from_the_voices_the_entity_offers(
    venice: Any, exchange: _Exchange
) -> None:
    """Assist's default voice is the entity's first voice, and it is sent as is."""
    entity = _entity(venice, KOKORO, tts_model="tts-kokoro", tts_voice="bm_daniel")

    voices = entity.async_get_supported_voices("en")
    assert voices is not None
    assert [voice.voice_id for voice in voices] == ["af_heart", "bm_daniel", "bm_george"]

    response = await entity.async_stream_tts_audio(
        tts.TTSAudioRequest(
            "en",
            _pipeline_options(entity, voice=voices[0].voice_id),
            _message_gen("Done."),
        )
    )
    assert [chunk async for chunk in response.data_gen] == [b"ID3a", b"ID3b"]
    assert exchange.bodies[0]["body"]["voice"] == "af_heart"
    assert len(exchange.bodies) == 1


async def test_a_voice_left_over_from_another_model_does_not_fail_the_reply(
    venice: Any, exchange: _Exchange
) -> None:
    """A pipeline voice the active model does not offer is replaced, not sent."""
    entity = _entity(venice, KOKORO, tts_model="tts-kokoro", tts_voice="bm_daniel")

    response = await entity.async_stream_tts_audio(
        tts.TTSAudioRequest(
            "en",
            _pipeline_options(entity, voice="tara"),
            _message_gen("Done."),
        )
    )
    assert [chunk async for chunk in response.data_gen] == [b"ID3a", b"ID3b"]
    assert exchange.bodies[0]["body"]["voice"] == "bm_daniel"
    assert len(exchange.bodies) == 1


async def test_wav_only_model_plays_instead_of_being_sent_the_mp3_setting(
    venice: Any, exchange: _Exchange
) -> None:
    """The saved mp3 format does not reach a WAV-only model."""
    entity = _entity(
        venice,
        ORPHEUS_WAV_ONLY,
        tts_model="tts-orpheus",
        tts_voice="tara",
        tts_response_format="mp3",
    )

    response = await entity.async_stream_tts_audio(
        tts.TTSAudioRequest("en", _pipeline_options(entity), _message_gen("Done."))
    )
    assert [chunk async for chunk in response.data_gen] == [b"ID3a", b"ID3b"]
    assert response.extension == "wav"
    assert exchange.bodies[0]["body"]["response_format"] == "wav"
    assert exchange.bodies[0]["body"]["voice"] == "tara"
    assert len(exchange.bodies) == 1


async def test_a_long_reply_is_cut_to_the_limit_before_it_is_sent(
    venice: Any, exchange: _Exchange
) -> None:
    """A reply past Venice's input limit is shortened instead of being refused."""
    entity = _entity(venice, KOKORO, tts_model="tts-kokoro", tts_voice="bm_daniel")
    limit = model_catalog.SPEECH_INPUT_LIMIT

    response = await entity.async_stream_tts_audio(
        tts.TTSAudioRequest(
            "en",
            _pipeline_options(entity),
            _message_gen("a" * (limit + 500)),
        )
    )
    assert [chunk async for chunk in response.data_gen] == [b"ID3a", b"ID3b"]
    assert len(exchange.bodies) == 1
    assert len(exchange.bodies[0]["body"]["input"]) == limit


async def test_stopping_playback_releases_the_speech_response(
    venice: Any, exchange: _Exchange
) -> None:
    """Assist can stop after the first chunk; the connection must be released."""
    entity = _entity(venice, KOKORO, tts_model="tts-kokoro", tts_voice="bm_daniel")

    response = await entity.async_stream_tts_audio(
        tts.TTSAudioRequest("en", _pipeline_options(entity), _message_gen("Done."))
    )
    assert await anext(response.data_gen) == b"ID3a"
    assert exchange.stream.closed is False

    await response.data_gen.aclose()

    assert exchange.stream.closed is True



async def test_empty_assist_reply_never_reaches_venice(
    venice: Any, exchange: _Exchange
) -> None:
    """A blank reply is refused here rather than as a Venice HTTP 400."""
    entity = _entity(venice, KOKORO, tts_model="tts-kokoro", tts_voice="bm_daniel")

    with pytest.raises(tts.HomeAssistantError):
        await entity.async_stream_tts_audio(
            tts.TTSAudioRequest("en", _pipeline_options(entity), _message_gen("   "))
        )

    assert exchange.bodies == []


async def test_non_streaming_request_returns_the_audio_and_its_extension(
    venice: Any, exchange: _Exchange
) -> None:
    """The ``async_get_tts_audio`` entry, used for media source playback."""
    entity = _entity(venice, KOKORO, tts_model="tts-kokoro", tts_voice="bm_daniel")

    extension, audio = await entity.async_get_tts_audio(
        "Done.", "en", _pipeline_options(entity)
    )

    assert (extension, audio) == ("mp3", b"ID3aID3b")
    assert "streaming" not in exchange.bodies[0]["body"]
    assert len(exchange.bodies) == 1


async def test_empty_audio_back_from_venice_is_reported(
    venice: Any, exchange: _Exchange
) -> None:
    """A 200 with no audio is an error, not a silent reply."""
    exchange.audio = []
    entity = _entity(venice, KOKORO, tts_model="tts-kokoro", tts_voice="bm_daniel")

    with pytest.raises(tts.HomeAssistantError):
        await entity.async_get_tts_audio("Done.", "en", _pipeline_options(entity))


async def test_a_speech_error_reaches_assist_without_a_second_request(
    venice: Any, exchange: _Exchange
) -> None:
    """A readable validation error is raised once, not retried into silence."""
    exchange.status = 400
    entity = _entity(venice, KOKORO, tts_model="tts-kokoro", tts_voice="bm_daniel")

    with pytest.raises(client.VeniceAIError) as caught:
        response = await entity.async_stream_tts_audio(
            tts.TTSAudioRequest("en", _pipeline_options(entity), _message_gen("Done."))
        )
        async for _ in response.data_gen:
            pass

    assert "Invalid request parameters" in str(caught.value)
    assert len(exchange.bodies) == 1


async def test_voices_are_limited_to_the_configured_model(
    venice: Any, exchange: _Exchange
) -> None:
    """Voices of other models would only produce a rejected request."""
    entity = _entity(venice, KOKORO, ORPHEUS_WAV_ONLY, ASR, tts_model="tts-orpheus")

    voices = entity.async_get_supported_voices("en")

    assert voices is not None
    assert [voice.voice_id for voice in voices] == ["tara", "leo"]

