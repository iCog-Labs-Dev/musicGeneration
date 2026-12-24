"""Secret-safe VCR.py configuration and cassette custody for Stable Audio."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import base64
import logging
from pathlib import Path
import re
from typing import Any, Iterator, Sequence
from urllib.parse import urlsplit
import os
import tempfile

import yaml

from aimusic.audio.restyle.stable_audio import STABILITY_A2A_URL, STABILITY_HOST
from aimusic.audio.restyle_offline import enter_replay, exit_replay


MAX_CASSETTE_BYTES = 128 * 1024**2
MAX_REQUEST_BYTES = 49_000_000
MAX_RESPONSE_BYTES = 100_000_000
_SECRET_PATTERNS = (
    re.compile(rb"authorization", re.IGNORECASE),
    re.compile(rb"bearer\s+[^\s\"']+", re.IGNORECASE),
    re.compile(rb"\bsk-[A-Za-z0-9_-]{6,}"),
    re.compile(rb"(?:api[_-]?key|token|secret)[\"']?\s*[:=]\s*[\"']?[^\s,}\]]+",
               re.IGNORECASE),
)


def _headers(request: Any) -> dict[str, Any]:
    return {str(key).lower(): value for key, value in dict(request.headers).items()}


def _body_bytes(value: Any) -> bytes:
    if value is None:
        return b""
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8")
    raise ValueError("cassette body must be bytes or text")


def _canonical_multipart(request: Any) -> bytes:
    body = _body_bytes(request.body)
    if len(body) > MAX_REQUEST_BYTES:
        raise ValueError("cassette request body exceeds bound")
    first_line = body.split(b"\r\n", 1)[0]
    if not first_line.startswith(b"--") or len(first_line) > 256:
        raise ValueError("request is not bounded multipart data")
    return body.replace(first_line, b"--AIMUSIC-BOUNDARY")


def _stable_request_matcher(recorded: Any, current: Any) -> None:
    assert recorded.method == current.method == "POST", "Stable Audio method differs"
    assert recorded.uri == current.uri == STABILITY_A2A_URL, "Stable Audio URI differs"
    assert _headers(recorded).get("accept") == _headers(current).get("accept"), "Accept differs"
    assert _canonical_multipart(recorded) == _canonical_multipart(current), \
        "semantic multipart request differs"


def _sanitize_request(request: Any) -> Any:
    parsed = urlsplit(request.uri)
    if (parsed.scheme, parsed.hostname, parsed.path) != (
            "https", STABILITY_HOST, "/v2beta/audio/stable-audio-2/audio-to-audio"):
        raise ValueError("unexpected cassette request destination")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("cassette request URI contains forbidden data")
    body = _canonical_multipart(request)
    if _contains_secret(body):
        raise ValueError("cassette request body contains forbidden sensitive data")
    request.headers = {key: value for key, value in dict(request.headers).items()
                       if str(key).lower() not in {"authorization", "cookie", "x-api-key"}}
    return request


def _sanitize_response(response: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(response, dict) or not isinstance(response.get("body"), dict):
        raise ValueError("invalid VCR response record")
    body = _body_bytes(response["body"].get("string", b""))
    if len(body) > MAX_RESPONSE_BYTES:
        raise ValueError("cassette response body exceeds bound")
    if _contains_secret(body):
        raise ValueError("cassette response contains forbidden sensitive data")
    headers = response.get("headers", {})
    if isinstance(headers, dict):
        response["headers"] = {key: value for key, value in headers.items()
                               if str(key).lower() not in {"set-cookie", "authorization"}}
    return response


# VCR 8.2 logs response bodies before its response sanitizer. Filters must be
# attached to the emitting loggers, not their parent or the application's root.
# Cover the loggers in the pinned dependency, including lazily imported stubs.
_VCR_LOGGERS = (
    "vcr", "vcr.cassette", "vcr.request", "vcr.matchers", "vcr.patch",
    "vcr.stubs", "vcr.stubs.httpx_stubs", "vcr.stubs.aiohttp_stubs",
)
_PRIVATE_VCR_LOGS: ContextVar[bool] = ContextVar("restyle_private_vcr_logs", default=False)


class _PrivateVCRLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not _PRIVATE_VCR_LOGS.get()


_PRIVATE_VCR_LOG_FILTER = _PrivateVCRLogFilter()


@dataclass(frozen=True)
class _PrivateVCR:
    """Narrow cassette API: raw dependency diagnostics are never evidence."""

    _recorder: Any
    record_mode: str

    @contextmanager
    def use_cassette(self, path: Path | str, **kwargs: Any) -> Iterator[Any]:
        token = _PRIVATE_VCR_LOGS.set(True)
        try:
            with self._recorder.use_cassette(str(path), **kwargs) as cassette:
                yield cassette
        finally:
            _PRIVATE_VCR_LOGS.reset(token)


def shared_vcr(*, record_mode: str = "none") -> _PrivateVCR:
    """Return the shared record_mode/use_cassette facade with private logging."""
    if record_mode not in ("none", "once"):
        raise ValueError("unsupported cassette record mode")
    import vcr

    for name in _VCR_LOGGERS:
        logging.getLogger(name).addFilter(_PRIVATE_VCR_LOG_FILTER)
    recorder = vcr.VCR(
        record_mode=record_mode,
        filter_headers=("authorization", "cookie", "x-api-key"),
        filter_query_parameters=("api_key", "key", "token"),
        before_record_request=_sanitize_request,
        before_record_response=_sanitize_response,
        decode_compressed_response=True,
    )
    recorder.register_matcher("stable_audio_semantic", _stable_request_matcher)
    recorder.match_on = ("stable_audio_semantic",)
    return _PrivateVCR(recorder, record_mode)


def _decoded_response_body(body: Any) -> bytes:
    if not isinstance(body, dict) or set(body) - {"string", "base64_string"}:
        raise ValueError("unsupported cassette response body")
    if "base64_string" in body:
        value = body["base64_string"]
        if not isinstance(value, str):
            raise ValueError("invalid base64 cassette body")
        try:
            return base64.b64decode(value, validate=True)
        except ValueError as exc:
            raise ValueError("invalid base64 cassette body") from exc
    return _body_bytes(body.get("string", b""))


def _contains_secret(payload: bytes) -> bool:
    return any(pattern.search(payload) is not None for pattern in _SECRET_PATTERNS)


def validate_cassette(path: Path | str) -> None:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError("cassette must be a regular file")
    if candidate.stat().st_size > MAX_CASSETTE_BYTES:
        raise ValueError("cassette exceeds byte bound")
    raw = candidate.read_bytes()
    if _contains_secret(raw):
        raise ValueError("cassette contains forbidden sensitive data")
    try:
        document = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ValueError("cassette is not valid YAML") from exc
    if not isinstance(document, dict) or set(document) != {"version", "interactions"}:
        raise ValueError("invalid cassette root")
    if document["version"] != 1 or not isinstance(document["interactions"], list):
        raise ValueError("unsupported cassette version")
    if not 1 <= len(document["interactions"]) <= 64:
        raise ValueError("cassette interaction count outside bound")
    for interaction in document["interactions"]:
        if not isinstance(interaction, dict) or set(interaction) != {"request", "response"}:
            raise ValueError("invalid cassette interaction")
        request, response = interaction["request"], interaction["response"]
        if not isinstance(request, dict) or not isinstance(response, dict):
            raise ValueError("invalid cassette request/response")
        if request.get("method") != "POST" or request.get("uri") != STABILITY_A2A_URL:
            raise ValueError("unexpected cassette request")
        headers = request.get("headers")
        body = _body_bytes(request.get("body", ""))
        if not isinstance(headers, dict) or len(body) > MAX_REQUEST_BYTES:
            raise ValueError("invalid cassette request headers/body")
        if any(str(key).lower() in {"authorization", "cookie", "x-api-key"}
               for key in headers):
            raise ValueError("cassette retains a forbidden request header")
        if _contains_secret(body):
            raise ValueError("cassette request contains forbidden sensitive data")
        status = response.get("status")
        response_headers = response.get("headers")
        if (not isinstance(status, dict) or set(status) != {"code", "message"}
                or type(status["code"]) is not int or not 100 <= status["code"] <= 599
                or not isinstance(response_headers, dict)):
            raise ValueError("invalid cassette response status/headers")
        if any(str(key).lower() in {"set-cookie", "authorization"}
               for key in response_headers):
            raise ValueError("cassette retains a forbidden response header")
        response_body = _decoded_response_body(response.get("body"))
        if len(response_body) > MAX_RESPONSE_BYTES or _contains_secret(response_body):
            raise ValueError("cassette response contains forbidden or unbounded data")


def scan_sensitive_paths(paths: Sequence[Path | str]) -> tuple[str, ...]:
    """Return deterministic findings without echoing the sensitive value."""
    findings: list[str] = []
    for supplied in sorted((Path(path) for path in paths), key=lambda value: str(value)):
        candidates = sorted(supplied.rglob("*")) if supplied.is_dir() else [supplied]
        for candidate in candidates:
            if candidate.is_symlink() or not candidate.is_file():
                continue
            if candidate.stat().st_size > MAX_CASSETTE_BYTES:
                findings.append(f"{candidate}:oversized")
                continue
            if _contains_secret(candidate.read_bytes()):
                findings.append(f"{candidate}:sensitive-data")
    return tuple(findings)


@contextmanager
def cassette_context(path: Path | str, *, record: bool = False,
                     authorize_recording: bool = False,
                     repository_root: Path | str | None = None) -> Iterator[Any]:
    """Open replay safely, or record only with explicit external authorization."""
    candidate = Path(path).expanduser().resolve()
    if record:
        if not authorize_recording:
            raise PermissionError("cassette recording requires explicit authorization")
        if repository_root is None:
            raise ValueError("recording requires the repository root custody boundary")
        root = Path(repository_root).resolve()
        if candidate == root or root in candidate.parents:
            raise ValueError("live cassettes must use an external destination")
        candidate.parent.mkdir(parents=True, exist_ok=True)
        recorder = shared_vcr(record_mode="once")
        fd, temporary_name = tempfile.mkstemp(prefix=".restyle-cassette-",
                                               suffix=".yaml", dir=candidate.parent)
        os.close(fd)
        Path(temporary_name).unlink()
        cassette_path = Path(temporary_name)
    else:
        validate_cassette(candidate)
        recorder = shared_vcr(record_mode="none")
        cassette_path = candidate
    token = enter_replay() if not record else None
    try:
        with recorder.use_cassette(str(cassette_path)) as cassette:
            yield cassette
        validate_cassette(cassette_path)
        if record:
            if candidate.exists():
                raise FileExistsError(f"cassette destination already exists: {candidate}")
            os.replace(cassette_path, candidate)
    except BaseException:
        if record:
            cassette_path.unlink(missing_ok=True)
        raise
    finally:
        if token is not None:
            exit_replay(token)


__all__ = ["MAX_CASSETTE_BYTES", "MAX_REQUEST_BYTES", "MAX_RESPONSE_BYTES",
           "cassette_context", "scan_sensitive_paths", "shared_vcr",
           "validate_cassette"]
