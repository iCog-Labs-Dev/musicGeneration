"""Pure frame-exact restyle reconstruction; no provider or filesystem effects."""
from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass, replace
import hashlib
import math
import sys
from typing import Any, Mapping, Sequence

from aimusic.audio.chunking import ChunkPlan, plan_chunks
from aimusic.audio.restyle_model import ProviderRequest, ProviderResponse, canonical_bytes
from aimusic.audio.restyle_source import (
    FLOAT_TO_PCM16, PCM16_TO_FLOAT, PreparedSourceChunk, SourceConversion,
    encode_float32_wav, float32_to_pcm16, pcm16_to_float32, read_native_wav,
)
from aimusic.audio.restyle_wave import (
    MAX_WAV_SIZE, WaveEvidence, encode_pcm16_wav, read_pcm16_wav,
    validate_response_wav,
)


RECONSTRUCTION_SCHEMA = "aimusic.audio.restyle-reconstruction/1"


@dataclass(frozen=True)
class ReturnedChunk:
    """One transformed chunk; a None slot explicitly bypasses transformation."""

    index: int
    request: ProviderRequest
    response: ProviderResponse
    payload: bytes

    def __post_init__(self) -> None:
        if type(self.index) is not int or not 0 <= self.index < 256:
            raise ValueError("invalid returned chunk index")
        if not isinstance(self.payload, bytes):
            raise ValueError("returned chunk payload must be immutable bytes")


@dataclass(frozen=True)
class TrimOperation:
    chunk_index: int
    start_frame: int
    end_frame: int
    reason: str


@dataclass(frozen=True)
class JoinOperation:
    left_index: int
    right_index: int
    start_frame: int
    end_frame: int
    kind: str
    clipped_samples: int = 0


@dataclass(frozen=True)
class ChunkCustody:
    index: int
    transformed: bool
    source_start_frame: int
    source_end_frame: int
    core_start_frame: int
    core_end_frame: int
    source_pcm_sha256: str
    request_sha256: str | None
    attempt_sha256: str | None
    response_sha256: str | None
    input_frames: int
    used_start_frame: int
    used_end_frame: int
    trims: tuple[TrimOperation, ...]


@dataclass(frozen=True)
class ReconstructionRecord:
    schema: str
    plan_sha256: str
    source: WaveEvidence
    channel_policy: str
    tolerance_frames: int
    chunks: tuple[ChunkCustody, ...]
    joins: tuple[JoinOperation, ...]
    output: WaveEvidence
    source_conversions: tuple[SourceConversion, ...] = ()
    output_conversion: str | None = None

    def to_dict(self) -> dict[str, Any]:
        record = asdict(self)
        # Preserve the existing canonical PCM16 record when no conversion occurs.
        if not self.source_conversions:
            del record["source_conversions"]
        if self.output_conversion is None:
            del record["output_conversion"]
        return record

    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.to_dict())

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


@dataclass(frozen=True)
class ReconstructedAudio:
    payload: bytes
    record: ReconstructionRecord


def _validate_plan(plan: ChunkPlan) -> None:
    plan.__post_init__()
    if len(plan.chunks) > 256 or len(plan.boundaries) > 100_000:
        raise ValueError("reconstruction plan exceeds count bounds")
    canonical = plan_chunks(
        plan.boundaries, sample_rate=plan.sample_rate, total_frames=plan.total_frames,
        max_chunk_frames=plan.max_chunk_frames, overlap_bars=plan.overlap_bars,
        seam_on_boundary_lvl=plan.seam_on_boundary_lvl, max_chunks=256)
    if canonical != plan:
        raise ValueError("reconstruction requires the exact canonical structural plan")


def chunk_identity(plan: ChunkPlan, index: int) -> str:
    """Request chunk identity includes its complete plan, not just an ordinal."""
    if type(index) is not int or not 0 <= index < len(plan.chunks):
        raise ValueError("chunk index outside plan")
    return hashlib.sha256(canonical_bytes({
        "plan_sha256": plan.sha256, "chunk": plan.chunks[index].to_dict(),
    })).hexdigest()


def _source_slice(source_wav: bytes, pcm: bytes, source: WaveEvidence, plan: ChunkPlan,
                  index: int, channels: int) -> PreparedSourceChunk:
    chunk = plan.chunks[index]
    width = channels * source.sample_width
    samples = pcm[chunk.source_start_frame * width:chunk.source_end_frame * width]
    if source.sample_width == 4:
        converted, clipped = float32_to_pcm16(samples)
        payload = encode_pcm16_wav(converted, sample_rate=plan.sample_rate, channels=channels)
        conversion = SourceConversion(
            index, FLOAT_TO_PCM16, hashlib.sha256(samples).hexdigest(),
            hashlib.sha256(converted).hexdigest(), hashlib.sha256(payload).hexdigest(), clipped)
        return PreparedSourceChunk(payload, conversion)
    if chunk.source_start_frame == 0 and chunk.source_end_frame == plan.total_frames:
        return PreparedSourceChunk(source_wav, None)
    return PreparedSourceChunk(encode_pcm16_wav(samples, sample_rate=plan.sample_rate,
                                                channels=channels), None)


def prepare_source_chunk(source_wav: bytes, plan: ChunkPlan, index: int, *,
                         channels: int, max_size: int = MAX_WAV_SIZE) -> PreparedSourceChunk:
    """Prepare provider PCM16 bytes and record explicit native FLOAT conversion.

    PCM16 source bytes are never requantized. Native source custody is independent
    of request quantization: reconstruction always bypasses from the original WAV.
    """
    _validate_plan(plan)
    chunk_identity(plan, index)
    source, pcm = read_native_wav(
        source_wav, sample_rate=plan.sample_rate, channels=channels,
        expected_frames=plan.total_frames, max_size=max_size)
    return _source_slice(source_wav, pcm, source, plan, index, channels)


def source_chunk_wav(source_wav: bytes, plan: ChunkPlan, index: int, *,
                     channels: int, max_size: int = MAX_WAV_SIZE) -> bytes:
    """Compatibility byte view of prepare_source_chunk; reconstruction records conversion."""
    return prepare_source_chunk(source_wav, plan, index, channels=channels,
                                max_size=max_size).payload


def _joins(plan: ChunkPlan, returned: Sequence[ReturnedChunk | None]) -> list[JoinOperation]:
    joins: list[JoinOperation] = []
    for left, right in zip(plan.chunks, plan.chunks[1:]):
        start = max(left.source_start_frame, right.source_start_frame)
        end = min(left.source_end_frame, right.source_end_frame)
        transformed = returned[left.index] is not None and returned[right.index] is not None
        if transformed and start < end:
            if not (left.core_start_frame <= start <= right.core_start_frame <= end
                    <= right.core_end_frame):
                raise ValueError("planned overlap extends beyond adjacent chunk cores")
            join = JoinOperation(left.index, right.index, start, end, "equal_power")
        else:
            # A bypass owns every core sample byte; never fade its edge samples.
            seam = right.core_start_frame
            join = JoinOperation(left.index, right.index, seam, seam, "hard_boundary")
        if joins and joins[-1].end_frame > join.start_frame:
            raise ValueError("planned overlaps intersect; ambiguous triple-chunk seam")
        joins.append(join)
    return joins


def _crossfade(left: bytes, right: bytes, channels: int) -> tuple[bytes, int]:
    a = array("h")
    b = array("h")
    a.frombytes(left)
    b.frombytes(right)
    if sys.byteorder != "little":
        a.byteswap()
        b.byteswap()
    if len(a) != len(b) or not a or len(a) % channels:
        raise ValueError("crossfade requires equal complete frame intervals")
    result = array("h")
    count = len(a) // channels
    clipped = 0
    for frame in range(count):
        if count == 1:
            left_gain = right_gain = math.sqrt(0.5)
        elif frame == 0:
            left_gain, right_gain = 1.0, 0.0
        elif frame == count - 1:
            left_gain, right_gain = 0.0, 1.0
        else:
            theta = math.pi * frame / (2 * (count - 1))
            left_gain, right_gain = math.cos(theta), math.sin(theta)
        for channel in range(channels):
            index = frame * channels + channel
            value = round(a[index] * left_gain + b[index] * right_gain)
            limited = min(32767, max(-32768, value))
            clipped += limited != value
            result.append(limited)
    if sys.byteorder != "little":
        result.byteswap()
    return result.tobytes(), clipped


def reconstruct_chunks(source_wav: bytes, plan: ChunkPlan,
                       returned: Sequence[ReturnedChunk | None], *, channels: int,
                       tolerance_frames: int = 0, channel_policy: str = "preserve",
                       max_size: int = MAX_WAV_SIZE,
                       source_evidence: Any = None) -> ReconstructedAudio:
    """Validate, trim tails, then join only adjacent transformed chunk overlaps.

    None means explicit byte-preserving bypass. All coordinates are half-open
    frames. No resampling, channel conversion, padding, or activity-based trim is
    supported. The caller retains private custody until later scoring succeeds.
    """
    _validate_plan(plan)
    returned = tuple(returned)
    if channel_policy != "preserve":
        raise ValueError("undeclared channel conversion; only preserve is supported")
    if type(tolerance_frames) is not int or not 0 <= tolerance_frames <= plan.sample_rate:
        raise ValueError("invalid reconstruction tolerance")
    if len(returned) != len(plan.chunks):
        raise ValueError("returned chunk inventory contradicts plan")
    if any(item is not None and not isinstance(item, ReturnedChunk) for item in returned):
        raise ValueError("invalid returned chunk inventory")
    source, source_pcm = read_native_wav(
        source_wav, sample_rate=plan.sample_rate, channels=channels,
        expected_frames=plan.total_frames, max_size=max_size, require_activity=False)
    if len(source_wav) + sum(len(item.payload) for item in returned if item) > max_size:
        raise ValueError("aggregate reconstruction input exceeds byte bound")
    width = channels * 2
    source_width = channels * source.sample_width
    float_output = source.sample_width == 4 and any(item is None for item in returned)
    output_width = channels * (4 if float_output else 2)
    source_conversions: list[SourceConversion] = []
    inputs: list[bytes] = []
    counts: list[int] = []
    for chunk, item in zip(plan.chunks, returned):
        expected = chunk.source_end_frame - chunk.source_start_frame
        if item is None:
            inputs.append(source_pcm[chunk.source_start_frame * source_width:
                                     chunk.source_end_frame * source_width])
            counts.append(expected)
            continue
        item.__post_init__()
        request = item.request
        prepared = _source_slice(source_wav, source_pcm, source, plan, chunk.index, channels)
        chunk_wav = prepared.payload
        if prepared.conversion is not None:
            source_conversions.append(prepared.conversion)
        if source_evidence is None:
            expected_identity = chunk_identity(plan, chunk.index)
        else:
            from aimusic.audio.restyle_admission import source_chunk_identity
            if source_evidence.source_sha256 != hashlib.sha256(source_wav).hexdigest():
                raise ValueError("reconstruction source evidence changed")
            expected_identity = source_chunk_identity(source_evidence, plan, chunk.index)
        if (item.index != chunk.index or request.chunk_sha256 != expected_identity
                or request.expected_frames != expected or request.sample_rate != plan.sample_rate
                or request.channels != channels or request.source_size != len(chunk_wav)
                or request.source_sha256 != hashlib.sha256(chunk_wav).hexdigest()):
            raise ValueError("returned request contradicts source chunk or plan")
        bound = validate_response_wav(item.payload, request, item.response,
                                      tolerance_frames=tolerance_frames)
        _, pcm = read_pcm16_wav(
            item.payload, sample_rate=plan.sample_rate, channels=channels,
            expected_frames=expected, tolerance_frames=tolerance_frames,
            max_size=request.max_response_size)
        inputs.append(pcm[:expected * width])
        counts.append(bound.wave.frames)
    joins = _joins(plan, returned)
    custody: list[ChunkCustody] = []
    output = bytearray()
    for chunk, item, pcm, count in zip(plan.chunks, returned, inputs, counts):
        index = chunk.index
        previous = joins[index - 1] if index else None
        following = joins[index] if index < len(joins) else None
        used_start = previous.start_frame if previous else 0
        used_end = following.end_frame if following else plan.total_frames
        local_start = used_start - chunk.source_start_frame
        local_end = used_end - chunk.source_start_frame
        expected = chunk.source_end_frame - chunk.source_start_frame
        if not 0 <= local_start < local_end <= expected:
            raise ValueError("reconstruction used range contradicts source chunk")
        input_width = source_width if item is None else width
        if item is not None and not any(pcm[local_start * width:local_end * width]):
            raise ValueError("trimmed provider WAV retained interval is unexpectedly silent")
        trims: list[TrimOperation] = []
        if local_start:
            trims.append(TrimOperation(index, 0, local_start, "unused_context"))
        if local_end < expected:
            trims.append(TrimOperation(index, local_end, expected, "unused_context"))
        if count > expected:
            trims.append(TrimOperation(index, expected, count, "provider_tail"))
        source_bytes = source_pcm[chunk.source_start_frame * source_width:
                                  chunk.source_end_frame * source_width]
        custody.append(ChunkCustody(
            index, item is not None, chunk.source_start_frame, chunk.source_end_frame,
            chunk.core_start_frame, chunk.core_end_frame,
            hashlib.sha256(source_bytes).hexdigest(),
            None if item is None else item.request.sha256,
            None if item is None else item.response.attempt_sha256,
            None if item is None else item.response.sha256,
            count, local_start, local_end, tuple(trims)))
        copy_start = previous.end_frame if previous else 0
        copy_end = following.start_frame if following else plan.total_frames
        copied = pcm[(copy_start - chunk.source_start_frame) * input_width:
                     (copy_end - chunk.source_start_frame) * input_width]
        output.extend(pcm16_to_float32(copied) if float_output and item is not None else copied)
        if following and following.kind == "equal_power":
            right_chunk = plan.chunks[index + 1]
            start, end = following.start_frame, following.end_frame
            mixed, clipped = _crossfade(
                pcm[(start - chunk.source_start_frame) * width:(end - chunk.source_start_frame) * width],
                inputs[index + 1][(start - right_chunk.source_start_frame) * width:
                                  (end - right_chunk.source_start_frame) * width], channels)
            output.extend(pcm16_to_float32(mixed) if float_output else mixed)
            joins[index] = replace(following, clipped_samples=clipped)
    if len(output) != plan.total_frames * output_width:
        raise ValueError("reconstruction did not preserve the exact source horizon")
    if len(plan.chunks) == 1 and returned[0] is None:
        payload = source_wav
    elif len(plan.chunks) == 1 and not custody[0].trims:
        single = returned[0]
        assert single is not None
        payload = single.payload
    elif float_output:
        payload = encode_float32_wav(bytes(output), sample_rate=plan.sample_rate, channels=channels)
    else:
        payload = encode_pcm16_wav(bytes(output), sample_rate=plan.sample_rate, channels=channels)
    evidence, _ = read_native_wav(
        payload, sample_rate=plan.sample_rate, channels=channels,
        expected_frames=plan.total_frames, max_size=max_size,
        require_activity=any(item is not None for item in returned))
    record = ReconstructionRecord(RECONSTRUCTION_SCHEMA, plan.sha256, source,
                                  channel_policy, tolerance_frames, tuple(custody),
                                  tuple(joins), evidence, tuple(source_conversions),
                                  PCM16_TO_FLOAT if float_output and source_conversions else None)
    return ReconstructedAudio(payload, record)


def verify_reconstruction(source_wav: bytes, plan: ChunkPlan,
                          returned: Sequence[ReturnedChunk | None], *, channels: int,
                          payload: bytes, manifest: Mapping[str, Any],
                          tolerance_frames: int = 0,
                          max_size: int = MAX_WAV_SIZE) -> ReconstructionRecord:
    """Reproduce exact local evidence and reject a changed manifest or output byte.

    This focused custody check reruns joins, not scoring or any provider. The
    later standalone run verifier is a separate contract.
    """
    expected = reconstruct_chunks(source_wav, plan, returned, channels=channels,
                                  tolerance_frames=tolerance_frames, max_size=max_size)
    if payload != expected.payload or canonical_bytes(manifest) != expected.record.canonical_bytes():
        raise ValueError("reconstruction bytes or manifest contradict exact custody")
    return expected.record


__all__ = ["ChunkCustody", "JoinOperation", "RECONSTRUCTION_SCHEMA", "ReconstructedAudio",
           "ReconstructionRecord", "ReturnedChunk", "TrimOperation", "chunk_identity",
           "reconstruct_chunks", "source_chunk_wav", "verify_reconstruction"]
