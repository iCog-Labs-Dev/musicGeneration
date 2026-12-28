"""Canonical, bounded, offline archives for transparent capability showcases.

Verification requires an independently supplied whole-archive digest and exposes
no member until the complete ZIP, graph, inventory, and WAV metadata agree.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import hashlib
import io
from pathlib import Path
import struct
from typing import Literal
import zipfile

from aimusic.audio.review_bundle import Record, read_relative
from aimusic.audio.showcase_model import BridgeProvenance, Showcase, ShowcaseFile, canonical_bytes
from aimusic.audio.showcase_model_v1 import Showcase as LegacyShowcase
from aimusic.audio.showcase_model_v1 import BridgeProvenance as LegacyBridgeProvenance
from aimusic.audio.showcase_pages import render_legacy_index_v1, render_legacy_readme_v2, render_readme


MANIFEST = 'manifest.json'
SHOWCASE = 'showcase.json'
README = 'README.md'
LEGACY_INDEX_V1 = 'index.html'
MAX_METADATA_BYTES = 512 * 1024


@dataclass(frozen=True)
class ArchiveLimits:
    """Hard ceilings; callers may tighten but cannot enlarge these defaults."""

    max_members: int = 256
    max_archive_bytes: int = 512 * 1024 * 1024
    max_member_bytes: int = 64 * 1024 * 1024
    max_expanded_bytes: int = 500 * 1024 * 1024
    max_wav_frames: int = 30_000_000
    max_total_wav_frames: int = 120_000_000

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or not 0 < value <= getattr(ArchiveLimits, field.name):
                raise ValueError(f'invalid showcase archive budget: {field.name}')


@dataclass(frozen=True)
class ArchiveManifest(Record):
    schema: Literal['aimusic.showcase-archive/1', 'aimusic.showcase-archive/2', 'aimusic.showcase-archive/3']
    showcase_sha256: str
    members: tuple[ShowcaseFile, ...]

    @property
    def projection_member(self) -> str:
        return LEGACY_INDEX_V1 if self.schema == 'aimusic.showcase-archive/1' else README

    def validate(self) -> None:
        ShowcaseFile('digest', self.showcase_sha256, 0)
        names = [member.path for member in self.members]
        _names(names)
        if names != sorted(names) or MANIFEST in names:
            raise ValueError('manifest must list ordered payload members only')


@dataclass(frozen=True)
class SealedArchive:
    data: bytes
    sha256: str


@dataclass(frozen=True)
class VerifiedArchive:
    sha256: str
    showcase: Showcase | LegacyShowcase
    members: tuple[tuple[str, bytes], ...]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _names(names: list[str]) -> None:
    """Validate portable names, case aliases, and file/directory collisions."""
    seen: dict[str, tuple[str, bool]] = {}
    for name in names:
        ShowcaseFile(name, '0' * 64, 0)
        if not name.isascii() or len(name) > 256:
            raise ValueError('nonportable archive member name')
        parts = name.split('/')
        for index in range(1, len(parts) + 1):
            path = '/'.join(parts[:index])
            leaf = index == len(parts)
            key = path.casefold()
            if key in seen and (seen[key] != (path, leaf) or leaf):
                raise ValueError('duplicate, casefold, or file/directory collision')
            seen[key] = (path, leaf)


def _zip(members: Mapping[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_STORED,
                         allowZip64=False) as archive:
        for name, data in sorted(members.items()):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    return buffer.getvalue()


def _budget(sizes: list[int], names: list[str], limits: ArchiveLimits) -> None:
    total = sum(sizes)
    header_bound = sum(76 + 2 * len(name) for name in names) + 22
    if (len(sizes) > limits.max_members
            or any(size > limits.max_member_bytes for size in sizes)
            or total > limits.max_expanded_bytes
            or total + header_bound > limits.max_archive_bytes):
        raise ValueError('showcase archive count or byte budget exceeded')


def _wav(data: bytes, *, allow_peak_timestamp: bool = False) -> tuple[int, int]:
    """Validate a bounded RIFF/WAVE container and return (rate, frames).

    Native FLOAT files may contain libsndfile's deterministic PEAK chunk. No
    free-form metadata chunks are admitted.
    """
    if len(data) < 44 or data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        raise ValueError('invalid WAV container')
    if struct.unpack_from('<I', data, 4)[0] + 8 != len(data):
        raise ValueError('invalid WAV RIFF size')
    position = 12
    fmt: tuple[int, int, int, int] | None = None
    data_size: int | None = None
    seen: set[bytes] = set()
    while position < len(data):
        if position + 8 > len(data):
            raise ValueError('truncated WAV chunk')
        name, size = struct.unpack_from('<4sI', data, position)
        start, stop = position + 8, position + 8 + size
        if stop > len(data) or stop + size % 2 > len(data):
            raise ValueError('WAV chunk exceeds container')
        if name not in (b'fmt ', b'fact', b'PEAK', b'data') or name in seen:
            raise ValueError('unsupported or duplicate WAV chunk')
        seen.add(name)
        if name == b'fmt ':
            if size not in (16, 18):
                raise ValueError('unsupported WAV format chunk')
            encoding, channels, rate, byte_rate, align, bits = struct.unpack_from(
                '<HHIIHH', data, start)
            if ((encoding == 3 and bits != 32)
                    or encoding not in (1, 3) or not 1 <= channels <= 16
                    or not 8000 <= rate <= 384000 or bits not in (16, 24, 32)
                    or align != channels * bits // 8 or byte_rate != rate * align):
                raise ValueError('unsupported WAV encoding')
            if size == 18 and struct.unpack_from('<H', data, start + 16)[0] != 0:
                raise ValueError('unsupported WAV format extension')
            fmt = (rate, align, channels, encoding)
        elif name == b'fact' and size != 4:
            raise ValueError('invalid WAV fact chunk')
        elif name == b'PEAK':
            if fmt is None or size != 8 + 8 * fmt[2]:
                raise ValueError('invalid WAV PEAK chunk')
            version, timestamp = struct.unpack_from('<II', data, start)
            if version != 1 or (timestamp != 0 and not allow_peak_timestamp):
                raise ValueError('noncanonical WAV PEAK metadata')
        elif name == b'data':
            data_size = size
        position = stop + size % 2
    if position != len(data) or fmt is None or data_size is None or data_size % fmt[1]:
        raise ValueError('incomplete WAV container')
    return fmt[0], data_size // fmt[1]


def _read_archive(archive: bytes | Path, limit: int) -> bytes:
    if isinstance(archive, bytes):
        return archive
    path = Path(archive)
    return read_relative(path.parent, path.name, limit=limit)


def _expected_files(showcase: Showcase | LegacyShowcase, projection: str) -> dict[str, ShowcaseFile]:
    expected: dict[str, ShowcaseFile] = {}
    for item in showcase.references():
        reference = ShowcaseFile.from_dict(item.to_dict())
        key = reference.path.casefold()
        if key in (MANIFEST, SHOWCASE, projection.casefold()):
            raise ValueError('showcase reference collides with reserved member')
        if projection == README and key.endswith('.html'):
            raise ValueError('HTML members are forbidden in Markdown archives')
        if key in expected and expected[key] != reference:
            raise ValueError('conflicting showcase file references')
        expected[key] = reference
    return expected


def _verify_payloads(members: dict[str, bytes], manifest: ArchiveManifest) -> Showcase | LegacyShowcase:
    projection = manifest.projection_member
    if SHOWCASE not in members or projection not in members:
        raise ValueError('missing showcase graph or versioned projection')
    if len(members[SHOWCASE]) > MAX_METADATA_BYTES or len(members[projection]) > MAX_METADATA_BYTES:
        raise ValueError('showcase metadata byte budget exceeded')
    current = manifest.schema == 'aimusic.showcase-archive/3'
    showcase = (Showcase.from_bytes(members[SHOWCASE], expected_sha256=manifest.showcase_sha256) if current
                else LegacyShowcase.from_bytes(members[SHOWCASE], expected_sha256=manifest.showcase_sha256))
    if showcase.to_bytes() != members[SHOWCASE]:
        raise ValueError('noncanonical showcase graph')
    if isinstance(showcase, Showcase):
        projected = render_readme(showcase)
    elif manifest.schema == 'aimusic.showcase-archive/2':
        projected = render_legacy_readme_v2(showcase)
    else:
        projected = render_legacy_index_v1(showcase)
    if projected != members[projection]:
        raise ValueError('projection differs from canonical showcase presentation')
    expected = _expected_files(showcase, projection)
    if set(members) != {MANIFEST, SHOWCASE, projection, *(ref.path for ref in expected.values())}:
        raise ValueError('missing or extra showcase members')
    for reference in expected.values():
        data = members[reference.path]
        if len(data) != reference.size or _sha(data) != reference.sha256:
            raise ValueError(f'showcase member digest/size mismatch: {reference.path}')
    if isinstance(showcase, Showcase):
        for render in showcase.renders:
            reports = [output for output in render.outputs if output.kind == 'tuning_report']
            if not reports:
                continue
            evidence = next(item for item in render.evidence if item.name == 'controlled_tuning')
            if len(reports) != 1 or members[reports[0].file.path] != canonical_bytes(evidence.observations):
                raise ValueError('tuning report differs from admitted observations')
    if showcase.bridge.status == 'demonstrated':
        data = members['bridge/provenance.json']
        provenance = BridgeProvenance.from_bytes(data) if current else LegacyBridgeProvenance.from_bytes(data)
        if provenance.to_bytes() != data:
            raise ValueError('noncanonical bridge provenance')
        package = showcase.package_source()
        if (provenance.source['package_sha256'] != package.identity['package_sha256']
                or provenance.source['midi_sha256'] != package.identity['midi_sha256']):
            raise ValueError('bridge/showcase source identity mismatch')
        if isinstance(provenance, BridgeProvenance) and isinstance(showcase, Showcase):
            provenance.invocation.validate_bindings(
                showcase.asset, package.identity['package_sha256'], showcase.matrix_revision)
        elif isinstance(provenance, LegacyBridgeProvenance) and isinstance(showcase, LegacyShowcase):
            provenance.invocation.validate_bindings(
                showcase.asset, package.identity['package_sha256'], showcase.matrix_revision)
        else:
            raise ValueError('bridge and showcase schema mismatch')
        selected = {ShowcaseFile('bridge/' + ref.path, ref.sha256, ref.size)
                    for ref in provenance.inventory if ref.path.endswith(('.mid', '.wav'))}
        actual = {ShowcaseFile.from_dict(ref.to_dict()) for ref in showcase.bridge.outputs
                  if ref.path != 'bridge/provenance.json'}
        if selected != actual:
            raise ValueError('bridge output inventory identity mismatch')
    return showcase


def _verify_wavs(showcase: Showcase | LegacyShowcase, members: dict[str, bytes],
                 limits: ArchiveLimits) -> None:
    wavs = {reference.path for reference in showcase.references()
            if reference.path.endswith('.wav')}
    bridge_wavs = {reference.path for reference in showcase.bridge.outputs
                   if reference.path.endswith('.wav')}
    native_wavs = {output.file.path for render in showcase.renders for output in render.outputs
                   if output.file.path.endswith('.wav')}
    if bridge_wavs & native_wavs or any(path.startswith('bridge/') for path in native_wavs):
        raise ValueError('native and bridge WAV namespaces overlap')
    dimensions: dict[str, tuple[int, int]] = {}
    total_frames = 0
    for path in sorted(wavs):
        rate, frames = _wav(members[path], allow_peak_timestamp=path in bridge_wavs)
        if frames > limits.max_wav_frames:
            raise ValueError('WAV frame budget exceeded')
        total_frames += frames
        dimensions[path] = (rate, frames)
    if total_frames > limits.max_total_wav_frames:
        raise ValueError('total WAV frame budget exceeded')
    for render in showcase.renders:
        for output in render.outputs:
            if output.file.path.endswith('.wav'):
                if dimensions[output.file.path] != (output.sample_rate, output.frames):
                    raise ValueError('WAV dimensions differ from showcase record')


def verify_archive(archive: bytes | Path, *, expected_sha256: str,
                   limits: ArchiveLimits = ArchiveLimits()) -> VerifiedArchive:
    """Verify an archive completely before returning any member bytes."""
    limits.__post_init__()
    ShowcaseFile('digest', expected_sha256, 0)
    data = _read_archive(archive, limits.max_archive_bytes)
    if len(data) > limits.max_archive_bytes or _sha(data) != expected_sha256:
        raise ValueError('archive budget or trusted digest mismatch')
    try:
        if len(data) < 22:
            raise ValueError('truncated ZIP')
        signature, disk, cd_disk, disk_count, count, size, offset, comment = struct.unpack(
            '<4s4H2IH', data[-22:])
        if (signature != b'PK\x05\x06' or disk or cd_disk or comment
                or disk_count != count or not 0 < count <= limits.max_members
                or size > limits.max_members * (46 + 256)
                or offset + size != len(data) - 22):
            raise ValueError('malformed or over-budget ZIP directory')
        if data[-42:-38] == b'PK\x06\x07':
            raise ValueError('unsupported ZIP64 directory')
        with zipfile.ZipFile(io.BytesIO(data), 'r', allowZip64=False) as archive_file:
            infos = archive_file.infolist()
            names = [info.filename for info in infos]
            _names(names)
            if len(infos) != count or names != sorted(names):
                raise ValueError('ZIP count/order mismatch')
            for info in infos:
                if (info.compress_type != zipfile.ZIP_STORED or info.flag_bits
                        or info.extra or info.comment
                        or info.external_attr != 0o100644 << 16
                        or info.create_system != 3
                        or info.compress_size != info.file_size
                        or info.orig_filename != info.filename):
                    raise ValueError('unsupported ZIP metadata, compression, or special entry')
            _budget([info.file_size for info in infos], names, limits)
            members = {info.filename: archive_file.read(info) for info in infos}
        if _zip(members) != data:
            raise ValueError('noncanonical ZIP encoding')
        if MANIFEST not in members or len(members[MANIFEST]) > MAX_METADATA_BYTES:
            raise ValueError('missing or over-budget archive manifest')
        manifest = ArchiveManifest.from_bytes(members[MANIFEST])
        if manifest.to_bytes() != members[MANIFEST]:
            raise ValueError('noncanonical archive manifest')
        if {reference.path for reference in manifest.members} != set(members) - {MANIFEST}:
            raise ValueError('missing or extra manifest members')
        for reference in manifest.members:
            payload = members[reference.path]
            if len(payload) != reference.size or _sha(payload) != reference.sha256:
                raise ValueError('archive member digest/size mismatch')
        showcase = _verify_payloads(members, manifest)
        _verify_wavs(showcase, members, limits)
        return VerifiedArchive(expected_sha256, showcase, tuple(members.items()))
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, KeyError,
            TypeError, UnicodeError, RecursionError, OverflowError,
            struct.error) as exc:
        raise ValueError(f'invalid showcase archive: {exc}') from exc


def assemble_archive(*, showcase: Showcase, files: Mapping[str, bytes],
                     expected_showcase_sha256: str,
                     limits: ArchiveLimits = ArchiveLimits()) -> SealedArchive:
    """Assemble only version 3: exact graph references plus canonical Markdown."""
    limits.__post_init__()
    if type(showcase) is not Showcase:
        raise ValueError('strict showcase record required')
    showcase.__post_init__()
    if showcase.sha256 != expected_showcase_sha256:
        raise ValueError('showcase trusted digest mismatch')
    expected = _expected_files(showcase, README)
    _names(list(files))
    if {name.casefold() for name in files} != set(expected):
        raise ValueError('input files differ from exact showcase inventory')
    selected: dict[str, bytes] = {}
    for reference in expected.values():
        data = files[reference.path]
        if type(data) is not bytes or len(data) != reference.size or _sha(data) != reference.sha256:
            raise ValueError(f'input digest/size mismatch: {reference.path}')
        selected[reference.path] = data
    readme = render_readme(showcase)
    if len(readme) > MAX_METADATA_BYTES:
        raise ValueError('README byte budget exceeded')
    selected[SHOWCASE] = showcase.to_bytes()
    selected[README] = readme
    manifest = ArchiveManifest(
        'aimusic.showcase-archive/3', showcase.sha256,
        tuple(ShowcaseFile(name, _sha(data), len(data))
              for name, data in sorted(selected.items())),
    )
    selected[MANIFEST] = manifest.to_bytes()
    _budget([len(data) for data in selected.values()], list(selected), limits)
    data = _zip(selected)
    sealed = SealedArchive(data, _sha(data))
    verify_archive(data, expected_sha256=sealed.sha256, limits=limits)
    return sealed


__all__ = [
    'README', 'LEGACY_INDEX_V1', 'MANIFEST', 'SHOWCASE', 'ArchiveLimits', 'ArchiveManifest',
    'SealedArchive', 'VerifiedArchive', 'assemble_archive', 'verify_archive',
]
