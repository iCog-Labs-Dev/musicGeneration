"""Stage-owned, create-only M3 caches. Corruption is never a cache miss.

This module has no provider callback, orchestration, admission, or budget effects.
Callers must establish admission before lookup. All persistence is private; failed
entries contain categorical diagnostics only, never provider bodies or audio.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from aimusic.audio.inputs import plan_inputs, read_bounded
from aimusic.audio.prompts import PromptRecord, project_prompt
from aimusic.audio.publication import pin_output
from aimusic.audio.restyle_model import (
    ProviderError, ProviderRequest, ProviderResult, canonical_bytes,
)
from aimusic.audio.restyle_selection import CandidateEvidence, RoleSelection, SelectionResult
from aimusic.audio.restyle_wave import validate_response_wav
from aimusic.audio import restyle_cache_validation as verifier

if TYPE_CHECKING:
    from aimusic.audio.restyle_scoring import CandidateGraph
    from aimusic.audio.restyle_reconstruction import ReconstructionRecord

MANIFEST = "restyle.cache.json"
IDENTITY_SCHEMA = "aimusic.audio.restyle-cache-identity/1"
STAGE_NAMES = ("prompt", "endpoint", "failed", "candidate", "selection")


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class RestyleCacheIdentity:
    stage: str
    mode: str | None
    bindings: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "bindings", tuple(tuple(row) for row in self.bindings))
        if self.stage not in STAGE_NAMES or self.mode not in (
                (None,) if self.stage == "prompt" else ("mock", "replay", "live")):
            raise ValueError("unsupported restyle cache stage/mode")
        names = tuple(name for name, _ in self.bindings)
        if not 1 <= len(names) <= 32 or names != tuple(sorted(set(names))):
            raise ValueError("cache bindings must be bounded, sorted and unique")
        for name, value in self.bindings:
            if not name.isascii() or not name.replace("_", "").isalnum() or len(name) > 64:
                raise ValueError("unsupported cache binding name")
            verifier.sha(value)

    @property
    def namespace(self) -> str:
        return f"restyle-{self.stage}" + (f"-{self.mode}" if self.mode else "") + "-v1"

    def to_dict(self) -> dict[str, Any]:
        return {"schema": IDENTITY_SCHEMA, "stage": self.stage, "mode": self.mode,
                "bindings": dict(self.bindings)}

    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.to_dict())

    @property
    def key(self) -> str:
        return _digest(self.canonical_bytes())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> RestyleCacheIdentity:
        if set(value) != {"schema", "stage", "mode", "bindings"} or value["schema"] != IDENTITY_SCHEMA:
            raise ValueError("invalid restyle cache identity")
        return cls(value["stage"], value["mode"], tuple(sorted(value["bindings"].items())))


@dataclass(frozen=True)
class CacheFile:
    name: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        if (not isinstance(self.name, str) or not self.name or "/" in self.name
                or "\\" in self.name or self.name in (".", "..")):
            raise ValueError("unsafe cache filename")
        verifier.integer(self.size, 1, verifier.MAX_AUDIO)
        verifier.sha(self.sha256)

    def to_dict(self) -> dict[str, Any]:
        return {"size": self.size, "sha256": self.sha256}


@dataclass(frozen=True)
class RestyleCacheEnvelope:
    identity: RestyleCacheIdentity
    outputs: tuple[CacheFile, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "outputs", tuple(self.outputs))
        names = tuple(item.name for item in self.outputs)
        if names != tuple(sorted(verifier.INVENTORIES[self.identity.stage])):
            raise ValueError("cache envelope requires the exact stage inventory")
        if sum(item.size for item in self.outputs) > verifier.MAX_ENTRY:
            raise ValueError("cache envelope exceeds aggregate byte bound")

    def to_dict(self) -> dict[str, Any]:
        return {"schema": f"aimusic.audio.restyle-{self.identity.stage}-cache/1",
                "namespace": self.identity.namespace, "key": self.identity.key,
                "identity": self.identity.to_dict(), "complete": True,
                "outputs": {item.name: item.to_dict() for item in self.outputs}}

    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.to_dict())


@dataclass(frozen=True)
class RestyleCacheEntry:
    """Immutable captured bytes; pathname rereads cannot replace accepted evidence."""

    envelope: RestyleCacheEnvelope
    payloads: tuple[tuple[str, bytes], ...]
    dependencies: tuple[RestyleCacheEntry, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "payloads", tuple(tuple(row) for row in self.payloads))
        object.__setattr__(self, "dependencies", tuple(self.dependencies))
        names = tuple(name for name, _ in self.payloads)
        if names != tuple(sorted(set(names))):
            raise ValueError("captured cache files must be unique and canonical")
        self.verify()

    @property
    def key(self) -> str:
        return self.envelope.identity.key

    def serialized(self) -> tuple[bytes, Mapping[str, bytes], Sequence[Any]]:
        return (self.envelope.canonical_bytes(), dict(self.payloads),
                tuple(item.serialized() for item in self.dependencies))

    def verify(self) -> None:
        verifier.validate_cache_entry(self.envelope.canonical_bytes(), dict(self.payloads), expected_key=self.key,
                                      dependencies=tuple(item.serialized() for item in self.dependencies))


@dataclass(frozen=True)
class SelectionCachePolicy:
    """A compatible permutation changes only selection, never endpoint/scorer work."""

    metric_order: tuple[str, ...] = ("notes_f1", "rhythm_f", "tuning_cents_p95")
    directions: tuple[str, ...] = ("higher", "higher", "lower")

    def __post_init__(self) -> None:
        object.__setattr__(self, "metric_order", tuple(self.metric_order))
        object.__setattr__(self, "directions", tuple(self.directions))
        verifier.validate_policy(self.canonical_bytes())

    def canonical_bytes(self) -> bytes:
        return canonical_bytes({"schema": "aimusic.audio.restyle-cache-policy/1",
                                "policy": "bounded_fidelity_lexicographic_v1",
                                "metric_order": list(self.metric_order), "directions": list(self.directions)})


def _entry(stage: str, mode: str | None, payloads: Mapping[str, bytes], bindings: Mapping[str, str],
           implementation_sha256: str, runtime_sha256: str,
           dependencies: Sequence[RestyleCacheEntry] = ()) -> RestyleCacheEntry:
    identity = RestyleCacheIdentity(stage, mode, tuple(sorted({
        **bindings, "implementation_sha256": implementation_sha256, "runtime_sha256": runtime_sha256}.items())))
    outputs = tuple(CacheFile(name, len(data), _digest(data)) for name, data in sorted(payloads.items()))
    return RestyleCacheEntry(RestyleCacheEnvelope(identity, outputs), tuple(sorted(payloads.items())), tuple(dependencies))


def prompt_entry(prompt: PromptRecord, *, implementation_sha256: str, runtime_sha256: str) -> RestyleCacheEntry:
    if project_prompt(prompt.facts, variant=prompt.variant, template=prompt.template) != prompt:
        raise ValueError("prompt producer contradicted facts")
    payload = prompt.canonical_bytes()
    return _entry("prompt", None, {"prompt.json": payload}, {"prompt_sha256": _digest(payload)},
                  implementation_sha256, runtime_sha256)


def endpoint_entry(request: ProviderRequest, result: ProviderResult, source: bytes, response: bytes, *,
                   adapter_sha256: str, runtime_sha256: str, mode_evidence_sha256: str,
                   tolerance_frames: int = 0) -> RestyleCacheEntry:
    """Mode evidence is fixture implementation/payload or cassette/live-contract identity."""
    if result.response is None or result.error is not None:
        raise ValueError("failed result cannot enter endpoint-success cache")
    validate_response_wav(response, request, result.response, tolerance_frames=tolerance_frames)
    policy = canonical_bytes({"schema": "aimusic.audio.restyle-wave-policy/1", "tolerance_frames": tolerance_frames})
    payloads = {"request.json": request.canonical_bytes(), "result.json": result.canonical_bytes(),
                "source.wav": source, "response.wav": response, "wave.policy.json": policy}
    return _entry("endpoint", request.mode, payloads,
                  {"request_sha256": request.sha256, "result_sha256": result.sha256,
                   "mode_evidence_sha256": mode_evidence_sha256, "wave_policy_sha256": _digest(policy)},
                  adapter_sha256, runtime_sha256)


def failed_entry(request: ProviderRequest, result: ProviderResult, *, adapter_sha256: str,
                 runtime_sha256: str, mode_evidence_sha256: str) -> RestyleCacheEntry:
    """Discard free-text error bodies before hashing or persistence."""
    error = result.error
    if error is None or result.response is not None:
        raise ValueError("success cannot enter failed-diagnostic cache")
    diagnostic = error.kind if error.status_code is None else f"{error.kind} (HTTP {error.status_code})"
    clean = ProviderError(error.request_sha256, error.attempt_sha256, error.kind,
                          error.retryable, error.status_code, diagnostic)
    sanitized = ProviderResult(result.schema, result.request_sha256, result.attempt, None, clean)
    return _entry("failed", request.mode, {"request.json": request.canonical_bytes(), "result.json": sanitized.canonical_bytes()},
                  {"request_sha256": request.sha256, "result_sha256": sanitized.sha256,
                   "mode_evidence_sha256": mode_evidence_sha256}, adapter_sha256, runtime_sha256)


def candidate_entry(audio: bytes, targets: bytes, report: bytes, source_report: bytes, *,
                    endpoints: Sequence[RestyleCacheEntry], graph: CandidateGraph,
                    reconstruction: ReconstructionRecord,
                    implementation_sha256: str, runtime_sha256: str) -> RestyleCacheEntry:
    """Persist the complete graph and custody record, not caller-asserted hashes.

    Endpoint dependencies follow plan order. Independent verification checks the
    exact dry bytes, every request/response and the reconstructed final output.
    """
    from aimusic.audio.restyle_scoring import assess_candidate, source_material_evidence, selection_evidence
    from aimusic.audio.restyle_config import METRIC_ORDER, METRIC_DIRECTIONS, SELECTION_POLICY, SelectionConfig
    graph.validate()
    if targets != graph.source.targets.canonical_bytes() or source_report != graph.source.report_bytes:
        raise ValueError("candidate changed graph source evidence")
    assessed = assess_candidate(graph, audio, report_bytes=report)
    if not assessed.admitted:
        raise ValueError("candidate report failed its bound graph")
    metric_evidence = selection_evidence(assessed, reserved_usd=0., config=SelectionConfig(
        SELECTION_POLICY, METRIC_ORDER, METRIC_DIRECTIONS))
    if not endpoints:
        raise ValueError("candidate requires validated endpoint evidence")
    for endpoint in endpoints:
        endpoint.verify()
    keys = canonical_bytes({"keys": [item.key for item in endpoints]})
    payloads = {"candidate.wav": audio, "score.targets.json": targets, "score.report.json": report,
                "source.report.json": source_report, "endpoints.json": keys,
                "candidate.graph.json": graph.canonical_bytes(), "source.gate.json": graph.source.canonical_bytes(),
                "source.material.json": source_material_evidence(graph.source, graph.source_path).canonical_bytes(),
                "source.wav": dict(graph.source.inputs)[graph.source_path], "chunk.plan.json": graph.plan.canonical_bytes(),
                "prompts.json": canonical_bytes({"prompts": [prompt.to_dict() for prompt in graph.prompts]}),
                "reconstruction.json": reconstruction.canonical_bytes(),
                "candidate.admission.json": assessed.canonical_bytes(),
                "candidate.metrics.json": canonical_bytes(metric_evidence.to_dict())}
    bindings = {binding: _digest(payloads[name]) for binding, name in verifier.CANDIDATE_BINDINGS.items()}
    return _entry("candidate", endpoints[0].envelope.identity.mode, payloads, bindings,
                  implementation_sha256, runtime_sha256, endpoints)


def selection_entry(candidates: Sequence[RestyleCacheEntry], *, reserved_usd: Mapping[str, float],
                    required_roles: Sequence[str], policy: SelectionCachePolicy = SelectionCachePolicy(),
                    implementation_sha256: str, runtime_sha256: str,
                    completion_reason: str = "search_complete") -> RestyleCacheEntry:
    from aimusic.audio.scoring.fidelity_model import load_report
    if not candidates or len(candidates) > 4096 or set(reserved_usd) != {item.key for item in candidates}:
        raise ValueError("selection candidate/cost inventory contradiction")
    rows = []
    for entry in sorted(candidates, key=lambda item: item.key):
        entry.verify()
        report = load_report(dict(entry.payloads)["score.report.json"])
        if report.request is None or len(report.artifacts) != 1:
            raise ValueError("selection needs one reconstructed role per candidate")
        # Projection was produced through the public assessment conversion and
        # independently rebound to the profile/report on every cache verification.
        evidence = verifier.document(dict(entry.payloads)["candidate.metrics.json"])
        row = CandidateEvidence.from_dict({**evidence, "candidate_sha256": entry.key,
                                           "reserved_usd": reserved_usd[entry.key]})
        rows.append(row)
    roles = tuple(required_roles)
    if not roles or roles != tuple(sorted(set(roles))) or {row.role for row in rows} != set(roles):
        raise ValueError("every required role needs an admitted candidate")

    for role in roles:
        if len({tuple(m.name for m in row.metrics) for row in rows if row.role == role}) != 1:
            raise ValueError("same-role candidates disagree on required metrics")
        profiles = {dict(entry.payloads)["source.gate.json"] for entry in candidates
                    if load_report(dict(entry.payloads)["score.report.json"]).artifacts[0].role == role}
        if len(profiles) != 1:
            raise ValueError("same-role candidates must bind the same source gate/profile")

    def order(row: CandidateEvidence) -> tuple[Any, ...]:
        values = {metric.name: metric.value for metric in row.metrics}
        return (*(values[name] * (-1 if direction == "higher" else 1)
                  for name, direction in zip(policy.metric_order, policy.directions) if name in values), row.reserved_usd, row.candidate_sha256)

    selections = tuple(RoleSelection(role, min((row for row in rows if row.role == role), key=order).candidate_sha256)
                       for role in roles)
    selected = SelectionResult("aimusic.audio.restyle-selection/1", "bounded_fidelity_lexicographic_v1", completion_reason,
                               selections, tuple(row.candidate_sha256 for row in rows)).canonical_bytes()
    inventory = canonical_bytes({"candidates": [row.to_dict() for row in rows], "required_roles": list(roles)})
    payloads = {"selection.json": selected, "policy.json": policy.canonical_bytes(), "candidates.json": inventory}
    return _entry("selection", candidates[0].envelope.identity.mode, payloads,
                  {"selection_sha256": _digest(selected), "policy_sha256": _digest(policy.canonical_bytes()),
                   "candidates_sha256": _digest(inventory)}, implementation_sha256, runtime_sha256, candidates)


def _safe_directory(path: Path) -> Path:
    """Check every lexical component; do not resolve away symlink evidence."""
    absolute = path.absolute()
    for component in (*reversed(absolute.parents), absolute):
        if component.is_symlink():
            raise ValueError("restyle cache directory cannot contain symlinks")
        if component.exists() and not component.is_dir():
            raise ValueError("restyle cache parent is not a directory")
    return absolute


def _capture(path: Path, limit: int) -> bytes:
    plan = plan_inputs(path, limit=limit)[0]
    chunks: list[bytes] = []
    observed = read_bounded(plan, write=chunks.append)
    data = b"".join(chunks)
    if observed != (_digest(data), len(data)):
        raise ValueError("cache capture changed")
    return data


def restore_entry(root: Path, identity: RestyleCacheIdentity, *,
                  dependencies: Sequence[RestyleCacheEntry] = ()) -> RestyleCacheEntry | None:
    """Only an absent key is a miss. An existing invalid entry always raises."""
    root = _safe_directory(Path(root))
    path = _safe_directory(root / identity.namespace / identity.key)
    if not path.exists():
        return None
    directory_stamp = path.stat()
    names = set(verifier.INVENTORIES[identity.stage]) | {MANIFEST}
    if {child.name for child in path.iterdir()} != names:
        raise ValueError("restyle cache inventory differs; remove rejected entry explicitly")
    plans = {name: plan_inputs(path / name, limit=verifier.MAX_AUDIO if name.endswith(".wav") else verifier.MAX_JSON)[0]
             for name in sorted(names)}
    if sum(item.stamp.size if item.stamp else 0 for item in plans.values()) > verifier.MAX_ENTRY + verifier.MAX_JSON:
        raise ValueError("restyle cache exceeds aggregate capture budget")
    payloads = {name: _capture(path / name, plan.limit) for name, plan in plans.items()}
    for plan in plans.values():
        plan.verify()
    manifest = payloads.pop(MANIFEST)
    parsed = verifier.validate_cache_entry(manifest, payloads, expected_key=identity.key,
                                           dependencies=tuple(item.serialized() for item in dependencies))
    if parsed["identity"] != identity.to_dict():
        raise ValueError("restored cache differs from expected identity")
    envelope = RestyleCacheEnvelope(identity, tuple(CacheFile(name, len(data), _digest(data))
                                                    for name, data in sorted(payloads.items())))
    if envelope.canonical_bytes() != manifest:
        raise ValueError("restored manifest differs from producer envelope")
    # Retain the accepted bytes, then compare a second bounded capture. No path
    # is trusted as the future source of published bytes.
    if {child.name for child in path.iterdir()} != names:
        raise ValueError("restyle cache changed during restore")
    for name, data in {**payloads, MANIFEST: manifest}.items():
        if read_bounded(plans[name]) != (_digest(data), len(data)):
            raise ValueError("restyle cache changed during restore")
    _safe_directory(path)
    current = path.stat()
    if (current.st_dev, current.st_ino) != (directory_stamp.st_dev, directory_stamp.st_ino):
        raise ValueError("restyle cache directory identity changed during restore")
    return RestyleCacheEntry(envelope, tuple(sorted(payloads.items())), tuple(dependencies))


def store_entry(root: Path, entry: RestyleCacheEntry) -> Path:
    """Create-only complete files; a valid identical concurrent winner is reusable."""
    entry.verify()
    root = _safe_directory(Path(root))
    identity = entry.envelope.identity
    namespace = _safe_directory(root / identity.namespace)
    namespace.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination = namespace / identity.key
    existing = restore_entry(root, identity, dependencies=entry.dependencies)
    if existing is not None:
        if existing != entry:
            raise ValueError("cache key collision")
        return destination
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=namespace) as temporary:
        staging = Path(temporary)
        all_payloads = {**dict(entry.payloads), MANIFEST: entry.envelope.canonical_bytes()}
        for name, data in all_payloads.items():
            with (staging / name).open("xb") as stream:
                stream.write(data)
        try:
            destination.mkdir(mode=0o700)
        except FileExistsError:
            winner = restore_entry(root, identity, dependencies=entry.dependencies)
            if winner != entry:
                raise ValueError("concurrent restyle cache winner differs")
            return destination
        stamp = destination.stat()
        try:
            with pin_output(destination) as output:
                with output.publication(staging, list(all_payloads), replace=False):
                    if {child.name for child in destination.iterdir()} != set(all_payloads) | output._active:
                        raise ValueError("restyle cache inventory changed during publication")
                    for name, data in all_payloads.items():
                        if _capture(destination / name, len(data)) != data:
                            raise ValueError("restyle cache changed during publication")
                    entry.verify()
                    if {child.name for child in destination.iterdir()} != set(all_payloads) | output._active:
                        raise ValueError("restyle cache inventory changed before commit")
        except BaseException:
            if not destination.is_symlink() and destination.exists():
                current = destination.stat()
                if (current.st_dev, current.st_ino) == (stamp.st_dev, stamp.st_ino):
                    try:
                        destination.rmdir()
                    except OSError:
                        pass  # Never delete a raced competitor or unrelated files.
            raise
    return destination
