"""Deterministic in-process HTTP transport fixtures for M3 offline tests."""
from __future__ import annotations

from array import array
from dataclasses import dataclass
from io import BytesIO
import math
import wave
from typing import Any


@dataclass(frozen=True)
class MockAudioFixture:
    sample_rate: int = 8000
    channels: int = 1
    frames: int = 400
    frequency_hz: float = 220.0
    amplitude: int = 4000
    status_code: int = 200
    content_type: str = "audio/wav"
    payload_override: bytes | None = None


def synthetic_wav(fixture: MockAudioFixture = MockAudioFixture()) -> bytes:
    if (type(fixture.sample_rate) is not int or fixture.sample_rate <= 0
            or type(fixture.channels) is not int or not 1 <= fixture.channels <= 2
            or type(fixture.frames) is not int or fixture.frames <= 0
            or type(fixture.amplitude) is not int or not 0 <= fixture.amplitude <= 32767):
        raise ValueError("invalid synthetic WAV fixture")
    values = array("h")
    for frame in range(fixture.frames):
        value = round(fixture.amplitude * math.sin(
            2.0 * math.pi * fixture.frequency_hz * frame / fixture.sample_rate))
        values.extend([value] * fixture.channels)
    output = BytesIO()
    with wave.open(output, "wb") as target:
        target.setnchannels(fixture.channels)
        target.setsampwidth(2)
        target.setframerate(fixture.sample_rate)
        target.writeframes(values.tobytes())
    return output.getvalue()


def make_mock_transport(fixture: MockAudioFixture = MockAudioFixture()) -> Any:
    """Return an HTTPX MockTransport; importing this module never imports HTTPX."""
    import httpx

    payload = fixture.payload_override
    if payload is None:
        payload = (synthetic_wav(fixture) if fixture.status_code == 200
                   else b'{"message":"synthetic provider failure"}')

    def handler(request: Any) -> Any:
        if request.method != "POST":
            return httpx.Response(405, json={"message": "method"})
        return httpx.Response(fixture.status_code, content=payload,
                              headers={"content-type": fixture.content_type},
                              request=request)

    return httpx.MockTransport(handler)


__all__ = ["MockAudioFixture", "make_mock_transport", "make_replay_transport", "synthetic_wav"]


def make_replay_transport() -> Any:
    """A cassette must intercept every request; no mock success or network fallback."""
    import httpx

    def forbidden(request: Any) -> Any:
        raise RuntimeError('replay request was not intercepted by the validated cassette')

    return httpx.MockTransport(forbidden)
