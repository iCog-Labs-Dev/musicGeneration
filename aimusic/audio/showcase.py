"""One-shot generation and independent verification of capability showcases.

Only explicit admitted references become members. Failed work roots are retained
as private diagnostics, never resumed and never published as a success archive.
Importing this module (including verification) does not load renderers or DSP.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from aimusic.audio.byte_publication import publish_bytes
from aimusic.audio.publication import pin_output
from aimusic.audio.inputs import InputPlan, MAX_INPUT_BYTES, MAX_SOUNDFONT_BYTES, plan_inputs
from aimusic.audio.showcase_archive import (
    ArchiveLimits, _budget, assemble_archive, verify_archive,
)
from aimusic.audio.showcase_model import (
    MATRIX_REVISION, REQUIRED_CONDITIONS, REQUIRED_LIMITATIONS,
    BridgeProvenance, ConditionRecord, Showcase, SourceRecord,
)

if TYPE_CHECKING:
    from aimusic.audio.showcase_matrix import NativeRun


# Frozen acceptance baseline from docs/audio-capability-showcase.md:
# ZIP a92ab62a37ed22fc6bfe7fe2b0bbddd320b930b69ddf54f09b2c04b890d094bb
# has 15 WAV members but 12 unique payloads. No prior ZIP is needed at runtime.
PRIOR_ACCEPTANCE_WAV_SHA256: Final[frozenset[str]] = frozenset({
    '7c2da5b273770059eac530c38da6c702799105d15990d39ecf8cf8ab52278742',
    '48900f2b522d62ee1909154847ddf63e89f180810770db64a524a4615d7d5e9e',
    '071f378fdf989b2672f2fa8049807cdfa2e9d46ce05573d71574b5832243a471',
    '51257495039dee3343e6fb06be6b3d1e915454e32ee18d5f05d36adfca4a11f3',
    '5e2cb6f137fdcc6d11da543e2278b4921448b2a8a304cc438a9ac0707d03a316',
    '344c082e8f4739060c84e7c689619f03af1401cef18777577ea9f9251d01e635',
    '57d1c423a2a592fb9144ce92418609e644d22d6c9da44b5cde47279903edf468',
    '60da8c8688eb37eb9b0774b13e2e3c0752f96889c529b34705519eef9db76ff6',
    'e7ec2a21ae296ff1b7129dbc5d5de3ba290b0d453809aa8adc32aaeae7ee5d40',
    '1f2540c84abdc84c503ccd583880ce1e0cb1a6f55be793b0c5494a137f19f044',
    'c92651004e0effd95a7602da2cca297b69d51ec401247d20c819cc74c2430419',
    '4d1f470a1845e5cd3eb52283abb0f695456643f4f3fdba5b48382f8b0e6d0eea',
})

@dataclass(frozen=True)
class BuildResult:
    archive: Path
    sha256: str


def _preflight_run(run: NativeRun, limits: ArchiveLimits) -> None:
    # Admission must reread this allowlisted evidence before capture. Conservatively
    # bound even private reports, not only the smaller eventual public projection.
    refs = {r.path: r for r in (*run.candidate.source.files, *run.candidate.render.reports,
                               *run.source_evidence)}
    _budget([r.size for r in refs.values()], list(refs), limits)


def _preflight_inputs(package: Path, soundfont: Path, license_file: Path,
                      limits: ArchiveLimits) -> tuple[InputPlan, InputPlan, InputPlan]:
    # Retain the identities and budgets for the actual descriptor-based capture.
    return (plan_inputs(package, package=True, limit=min(MAX_INPUT_BYTES, limits.max_member_bytes)),
            plan_inputs(soundfont, limit=MAX_SOUNDFONT_BYTES), plan_inputs(license_file))


def build_showcase(*, work_root: Path, out: Path, package: Path, soundfont: Path,
                   soundfont_license: Path, asset_name: str, approval_reference: str,
                   limits: ArchiveLimits = ArchiveLimits()) -> BuildResult:
    """Generate the fixed matrix, re-admit, seal, verify, then publish create-only.

    Caller-owned absolute prerequisites and existing destination parents are
    required. No asset discovery or installation is performed. Limits may only
    tighten the archive contract; evidence-read preflight is conservative.
    """
    limits.__post_init__()
    paths = (work_root, out, package, soundfont, soundfont_license)
    if not all(Path(path).is_absolute() for path in paths):
        raise ValueError('showcase prerequisites and destinations must be absolute paths')
    # Every native condition has an audio member and an admission report, besides
    # the three root records. Reject an impossible count before any generation.
    if limits.max_members < 3 + 2 * len(REQUIRED_CONDITIONS):
        raise ValueError('showcase archive member budget cannot fit the fixed matrix')
    expected = _preflight_inputs(package, soundfont, soundfont_license, limits)
    from aimusic.audio import showcase_matrix as matrix
    from aimusic.audio.showcase_bridge import capture_bridge
    from aimusic.audio.showcase_provenance import capture_code_revision, capture_native

    with pin_output(Path(out).parent) as destination:
        destination.check_new_files([Path(out).name])
        inputs = matrix.prepare_inputs(
            Path(work_root), archive=Path(out), package=Path(package), soundfont=Path(soundfont),
            soundfont_license=Path(soundfont_license), asset_name=asset_name,
            approval_reference=approval_reference, expected=expected,
        )
        revision = capture_code_revision()
        runs: dict[str, NativeRun] = {}
        sources: dict[str, SourceRecord] = {}
        renders = []
        files: dict[str, bytes] = {}

        def add_files(rows: tuple[tuple[str, bytes], ...]) -> None:
            for name, data in rows:
                if name in files and files[name] != data:
                    raise ValueError('conflicting selected member identity')
                files[name] = data
            _budget([len(data) for data in files.values()], list(files), limits)

        for generate in (matrix.generate_base_conditions, matrix.generate_parity_conditions,
                         matrix.generate_groove_conditions, matrix.generate_tuning_conditions):
            inputs.verify()
            group = generate(inputs)
            for condition, run in group.items():
                if condition in runs or condition != run.condition or condition not in REQUIRED_CONDITIONS:
                    raise ValueError('duplicate or unexpected native condition')
                _preflight_run(run, limits)
                captured = capture_native(inputs, run, code_revision=revision)
                if captured.source.id in sources and sources[captured.source.id] != captured.source:
                    raise ValueError('conflicting immutable source identity')
                sources[captured.source.id] = captured.source
                renders.append(captured.render)
                add_files(captured.files)
                runs[condition] = run
        if tuple(runs) != REQUIRED_CONDITIONS:
            raise ValueError('incomplete or reordered native matrix')
        bridge = capture_bridge(inputs)
        add_files(bridge.files)
        showcase = Showcase(
            'aimusic.showcase/2', MATRIX_REVISION, revision, inputs.asset,
            tuple(sources.values()), tuple(renders),
            tuple(ConditionRecord.fixed(run.condition, run.classification, run.condition) for run in runs.values()),
            bridge.record, REQUIRED_LIMITATIONS,
        )

        # Capture has already bound these selected outputs to their newly rendered
        # bytes; assembly verifies them again. Reject historical identities for
        # musical audio. The deterministic 1 kHz click is intentionally stable and
        # may be byte-identical after a fresh render, so digest novelty is not a
        # valid freshness test for that timing cue.
        for render in showcase.renders:
            for output in render.outputs:
                reference = output.file
                if (output.kind != 'click' and reference.path.endswith('.wav')
                        and reference.sha256 in PRIOR_ACCEPTANCE_WAV_SHA256):
                    raise ValueError(f'prior acceptance audio payload reused: {reference.path}')
        for reference in showcase.bridge.outputs:
            if reference.path.endswith('.wav') and reference.sha256 in PRIOR_ACCEPTANCE_WAV_SHA256:
                raise ValueError(f'prior acceptance audio payload reused: {reference.path}')

        def verify_sources() -> None:
            # Unlike inputs.verify(), this also runs inside the publication
            # transaction, when the archive leaf is already provisionally visible.
            inputs.package_snapshot.verify()
            inputs.soundfont_snapshot.verify()
            inputs.license_snapshot.verify()
            if capture_code_revision() != revision:
                raise ValueError('code revision changed during showcase build')
            for run in runs.values():
                for ref in (*run.candidate.source.files, *run.candidate.render.reports,
                            run.candidate.render.manifest, *run.source_evidence):
                    ref.read_verified(inputs.work_root)
            if bridge.record.status == 'demonstrated':
                provenance = BridgeProvenance.from_bytes(files['bridge/provenance.json'])
                for ref in provenance.inventory:
                    ref.read_verified(inputs.work_root / 'bridge-run')
            destination.verify()

        verify_sources()
        sealed = assemble_archive(showcase=showcase, files=files,
                                  expected_showcase_sha256=showcase.sha256, limits=limits)
        verify_archive(sealed.data, expected_sha256=sealed.sha256, limits=limits)
        inputs.verify()
        verify_sources()
        publish_bytes(inputs.archive, sealed.data, before_commit=verify_sources)
        return BuildResult(inputs.archive, sealed.sha256)


__all__ = ['BuildResult', 'build_showcase', 'verify_archive']


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys
    from aimusic.audio.showcase_model import canonical_bytes

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest='command', required=True)
    generate = commands.add_parser('generate', allow_abbrev=False, help='build a verified showcase create-only')
    for option in ('package', 'soundfont', 'soundfont-license', 'asset-name',
                   'asset-approval-reference', 'work-root', 'out'):
        generate.add_argument('--' + option, required=True)
    verify = commands.add_parser('verify', allow_abbrev=False, help='verify offline using an independent digest')
    verify.add_argument('--archive', required=True)
    verify.add_argument('--expected-sha256', required=True)
    args = parser.parse_args(argv)
    try:
        # A renderer or optional bridge may print diagnostics. Only the completed
        # canonical result belongs on stdout, including when generation fails.
        if args.command == 'generate':
            from aimusic.audio.generation_output import generation_diagnostics
            with generation_diagnostics():
                result = build_showcase(
                    package=Path(args.package), soundfont=Path(args.soundfont),
                    soundfont_license=Path(args.soundfont_license), asset_name=args.asset_name,
                    approval_reference=args.asset_approval_reference,
                    work_root=Path(args.work_root), out=Path(args.out),
                )
                archive, digest = result.archive, result.sha256
        else:
            archive = Path(args.archive).absolute()
            digest = verify_archive(archive, expected_sha256=args.expected_sha256).sha256
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        hint = " Install with: pip install 'aimusic[audio-render]'." if isinstance(exc, ImportError) else ''
        print(f'Error: showcase {args.command}: {exc}.{hint}', file=sys.stderr)
        return 1
    sys.stdout.write(canonical_bytes({
        'schema': 'aimusic.showcase-result/1', 'operation': args.command,
        'archive': str(archive), 'archive_sha256': digest,
    }).decode('utf-8'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
