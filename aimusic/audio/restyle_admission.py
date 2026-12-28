"""Bind verified role material and exact original tuning evidence to each chunk.

These functions are pure. They consume trusted source facts, never infer tuning
intent from provider output, and never open a ledger, cache or staging directory.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
from typing import Any, Mapping

from aimusic.audio.chunking import ChunkPlan, plan_chunks
from aimusic.audio.endpoint_admission import (
    EndpointAdmissionDecision, EndpointAdmissionPolicy, EndpointMaterial,
    evaluate_endpoint_admission,
)
from aimusic.audio.midi_events import MidiEvents
from aimusic.audio.render.tuning import required_tuning
from aimusic.audio.restyle_budget_model import digest, sha
from aimusic.core.core_types import Score
from aimusic.audio.restyle_model import ProviderRequest, canonical_bytes
from aimusic.audio.restyle_reconstruction import source_chunk_wav
from aimusic.audio.restyle_wave import MAX_WAV_SIZE, read_pcm16_wav
from aimusic.audio.scoring.tuning import load_tuning_report
from aimusic.audio.scoring.tuning_check import ToneWindow, TuningCheckConfig, TuningReport


@dataclass(frozen=True)
class SourceMaterialEvidence:
    """Per-role source snapshot; windows keep their original full-stem coordinates.

    tuning_requirement is the strongest verified render requirement (produced by
    render.tuning.required_tuning), not a user override. The report's byte binding
    comes from the source scorer/capture stage, not from its measured frequencies.
    """

    role: str
    source_sha256: str
    sample_rate: int
    total_frames: int
    tuning_requirement: str
    frequency_evidence: str = "unmeasured"
    required_windows: tuple[ToneWindow, ...] = ()
    tuning_config: TuningCheckConfig = TuningCheckConfig()
    tuning_report: TuningReport | None = None
    tuning_source_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.role not in ("drums", "bass", "comp", "lead", "pad", "fx"):
            raise ValueError("unsupported source role")
        sha(self.source_sha256)
        if type(self.sample_rate) is not int or not 8000 <= self.sample_rate <= 192000:
            raise ValueError("invalid source sample rate")
        if type(self.total_frames) is not int or not 1 <= self.total_frames <= 2**40:
            raise ValueError("invalid source frame horizon")
        if self.tuning_requirement not in ("direct_12", "channel_pitch", "mts", "mpe", "sysex", "unsupported"):
            raise ValueError("unknown source tuning requirement")
        if self.frequency_evidence not in ("controlled_monophonic_audio", "event_only", "unmeasured"):
            raise ValueError("unknown frequency evidence")
        if not isinstance(self.required_windows, tuple) or len(self.required_windows) > 10000:
            raise ValueError("source windows must be an immutable bounded tuple")
        for window in self.required_windows:
            window.__post_init__()
            if window.stop_sample > self.total_frames:
                raise ValueError("tuning window outside the source horizon")
        if len({window.name for window in self.required_windows}) != len(self.required_windows):
            raise ValueError("duplicate source tuning windows")
        self.tuning_config.__post_init__()
        if self.tuning_source_sha256 is not None:
            sha(self.tuning_source_sha256)
        if (self.tuning_report is None) != (self.tuning_source_sha256 is None):
            raise ValueError("tuning report must bind its exact source bytes")

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "tuning_report": None if self.tuning_report is None else self.tuning_report.to_dict()}

    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.to_dict())

    @property
    def sha256(self) -> str:
        return digest(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SourceMaterialEvidence:
        if set(data) != set(cls.__dataclass_fields__):
            raise ValueError("invalid source material fields")
        values = dict(data)
        values["required_windows"] = tuple(ToneWindow(**row) for row in data["required_windows"])
        values["tuning_config"] = TuningCheckConfig(**data["tuning_config"])
        values["tuning_report"] = None if data["tuning_report"] is None else load_tuning_report(data["tuning_report"])
        return cls(**values)


def source_material_from_midi(
        midi: MidiEvents, metadata: dict[str, Any], *, role: str, source_sha256: str,
        sample_rate: int, total_frames: int, score: Score | None = None,
        track_name: str | None = None, source_track_index: int | None = None,
        frequency_evidence: str = "unmeasured", required_windows: tuple[ToneWindow, ...] = (),
        tuning_config: TuningCheckConfig = TuningCheckConfig(), tuning_report: TuningReport | None = None,
        tuning_source_sha256: str | None = None) -> SourceMaterialEvidence:
    """Derive the strongest requirement; labels cannot erase MIDI tuning events."""
    requirement = required_tuning(midi, metadata, score=score, track_name=track_name,
                                  source_track_index=source_track_index, drums=role == "drums")
    return SourceMaterialEvidence(role, source_sha256, sample_rate, total_frames, requirement,
                                  frequency_evidence, required_windows, tuning_config, tuning_report,
                                  tuning_source_sha256)


def classify_source_material(source: SourceMaterialEvidence) -> EndpointMaterial:
    source.__post_init__()
    if source.tuning_requirement in ("direct_12", "mts", "mpe"):
        return EndpointMaterial(source.tuning_requirement)  # type: ignore[arg-type]
    if source.tuning_requirement != "channel_pitch":
        return EndpointMaterial("unmeasured")
    if source.frequency_evidence == "event_only":
        return EndpointMaterial("event_only")
    if source.frequency_evidence != "controlled_monophonic_audio" or not source.required_windows:
        return EndpointMaterial("unmeasured")
    return EndpointMaterial("controlled_microtonal", source.required_windows, source.sample_rate)


def validate_source_plan(source: SourceMaterialEvidence, plan: ChunkPlan, chunk_index: int) -> None:
    source.__post_init__()
    plan.__post_init__()
    if plan.sample_rate != source.sample_rate or plan.total_frames != source.total_frames:
        raise ValueError("chunk plan contradicts source horizon")
    if type(chunk_index) is not int or not 0 <= chunk_index < len(plan.chunks):
        raise ValueError("invalid source chunk index")
    rebuilt = plan_chunks(plan.boundaries, sample_rate=plan.sample_rate, total_frames=plan.total_frames,
                          max_chunk_frames=plan.max_chunk_frames, overlap_bars=plan.overlap_bars,
                          seam_on_boundary_lvl=plan.seam_on_boundary_lvl, max_chunks=10000)
    if rebuilt != plan:
        raise ValueError("chunk plan is not the canonical complete structural plan")


def source_chunk_identity(source: SourceMaterialEvidence, plan: ChunkPlan, chunk_index: int) -> str:
    validate_source_plan(source, plan, chunk_index)
    return digest({"source_evidence_sha256": source.sha256, "role": source.role,
                   "plan_sha256": plan.sha256, "chunk": plan.chunks[chunk_index].to_dict()})


def validate_source_chunk_wav(source: SourceMaterialEvidence, plan: ChunkPlan,
                              chunk_index: int, request: ProviderRequest,
                              source_wav: bytes, *, full_source_wav: bytes) -> None:
    """Bind submitted bytes to the captured stem and its exact structural slice.

    Request digests alone only prove self-consistency, not source provenance.
    The full capture must match the admitted evidence, and the submitted chunk
    must be the exact canonical slice (including its WAV container). All checks
    are pure and precede material admission, ledger access, and endpoint effects.
    """
    validate_source_plan(source, plan, chunk_index)
    request.__post_init__()
    if not isinstance(full_source_wav, bytes) or not 44 <= len(full_source_wav) <= MAX_WAV_SIZE:
        raise ValueError("source capture must be bounded immutable WAV bytes")
    if hashlib.sha256(full_source_wav).hexdigest() != source.source_sha256:
        raise ValueError("source capture contradicts admitted source digest")
    expected = source_chunk_wav(full_source_wav, plan, chunk_index, channels=request.channels)
    chunk = plan.chunks[chunk_index]
    evidence, _ = read_pcm16_wav(
        source_wav, sample_rate=source.sample_rate, channels=request.channels,
        expected_frames=chunk.source_end_frame - chunk.source_start_frame,
        tolerance_frames=0, max_size=MAX_WAV_SIZE, require_activity=False)
    if evidence.sha256 != request.source_sha256 or evidence.size != request.source_size:
        raise ValueError("source chunk WAV contradicts provider request")
    if source_wav != expected:
        raise ValueError("source chunk WAV is not the exact admitted structural slice")


def evaluate_restyle_admission(policy: EndpointAdmissionPolicy, source: SourceMaterialEvidence,
                               plan: ChunkPlan, chunk_index: int, request: ProviderRequest
                               ) -> EndpointAdmissionDecision:
    """Evaluate every role/chunk, binding full unchanged original tuning evidence.

    This does not replace the separate M2A source fidelity gate. Unsupported
    evidence is denied even if a renderer accepted its MIDI event requirements.
    """
    chunk_identity = source_chunk_identity(source, plan, chunk_index)
    request.__post_init__()
    chunk = plan.chunks[chunk_index]
    if (request.chunk_sha256 != chunk_identity or request.sample_rate != source.sample_rate
            or request.expected_frames != chunk.source_end_frame - chunk.source_start_frame):
        raise ValueError("provider request contradicts exact source chunk")
    material = classify_source_material(source)
    report = source.tuning_report
    decision = evaluate_endpoint_admission(policy, material, report)
    if material.kind == "controlled_microtonal" and decision.admitted:
        assert report is not None
        if source.tuning_source_sha256 != source.source_sha256 or report.config != source.tuning_config:
            decision = EndpointAdmissionDecision(False, "tuning_evidence_failed", "controlled_monophonic_audio",
                                                 ("source bytes or original tuning floors changed",))
        elif not any(not window.percussion and window.start_sample >= chunk.source_start_frame
                     and window.stop_sample <= chunk.source_end_frame for window in source.required_windows):
            decision = EndpointAdmissionDecision(False, "tuning_evidence_incomplete", "controlled_monophonic_audio",
                                                 ("chunk has no complete original pitched window",))
    return replace(decision, request_sha256=request.sha256, source_evidence_sha256=source.sha256)
