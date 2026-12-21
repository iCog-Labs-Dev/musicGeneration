"""Explicit offline scoring and lightweight verification. No discovery or rendering."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
import hashlib
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Any, Iterator, Sequence


NAMES = ('score.targets.json', 'score.report.json')


def add_arguments(parser: argparse.ArgumentParser, operation: str) -> None:
    """Shared parser surface; paths and roles are separate repeatable arguments."""
    if operation == 'score':
        for name in ('reference', 'render-manifest', 'profile', 'out'):
            parser.add_argument('--' + name, required=True, type=Path)
        parser.add_argument('--candidate', action='append', required=True, type=Path)
        parser.add_argument('--role', action='append', required=True,
                            choices=('drums', 'bass', 'lead', 'comping', 'pads', 'ornament', 'piano', 'mix', 'unknown'))
        parser.add_argument('--source-track', action='append', required=True,
                            help='Source MIDI track index, or mix; one per candidate in order')
    else:
        parser.add_argument('--targets', required=True, type=Path)
        parser.add_argument('--report', required=True, type=Path)
        parser.add_argument('--input', action='append', required=True, type=Path)
        parser.add_argument('--input-name', action='append', required=True,
                            help='Portable identity in the report; one per --input in order')


@contextmanager
def _diagnostics() -> Iterator[None]:
    """Keep Python, fd1 and inherited child stdout out of the JSON result stream.

    Spool fd1 separately because captured stderr need not expose a descriptor.
    This process-wide command boundary is deliberately not a threaded API.
    """
    from aimusic.audio.generation_output import _flush_native, _sync_windows_stdout
    sys.stdout.flush()
    _flush_native()
    inheritable = os.get_inheritable(1)
    saved = os.dup(1)
    with tempfile.TemporaryFile(mode='w+b') as captured:
        try:
            os.dup2(captured.fileno(), 1)
            if os.name == 'nt':
                _sync_windows_stdout()
            with redirect_stdout(sys.stderr):
                yield
        finally:
            try:
                sys.stdout.flush()
                _flush_native()
            finally:
                try:
                    os.dup2(saved, 1, inheritable=inheritable)
                    if os.name == 'nt':
                        _sync_windows_stdout()
                finally:
                    os.close(saved)
            captured.seek(0)
            while chunk := captured.read(65536):
                sys.stderr.write(chunk.decode('utf-8', errors='replace'))
            sys.stderr.flush()


def score(args: argparse.Namespace) -> dict[str, Any]:
    """Snapshot explicit files, use the canonical producer, publish exactly two files."""
    from aimusic.audio import require_audio_extra
    require_audio_extra()
    from aimusic.audio.publication import pin_output
    from aimusic.audio.scoring.fidelity_model import InputRef, ScoringRequest, _json_object
    from aimusic.audio.scoring.manifest_validation import validate_scoring_manifest
    from aimusic.audio.scoring.serialized import validate_score_report
    from aimusic.audio.scoring.graph import produce_report
    from aimusic.audio.scoring.profile import load_fidelity_profile
    from aimusic.audio.scoring.snapshots import ScoringInput, ScoringSnapshot, publish_scoring_outputs
    from aimusic.audio.scoring.targets import MidiReference, derive_targets

    if not (len(args.candidate) == len(args.role) == len(args.source_track)):
        raise ValueError('candidate, role and source-track counts must agree')
    indices = [None if value == 'mix' else int(value) for value in args.source_track]
    roles = {}
    for role, index in zip(args.role, indices):
        if index is None:
            if role != 'mix':
                raise ValueError('mix source-track requires mix role')
        elif index < 0 or index in roles:
            raise ValueError('source tracks must be unique nonnegative indices')
        elif role != 'unknown':
            roles[index] = role
    output = Path(args.out)
    # Canonicalize ancestors (e.g. macOS /var), never the selected leaf. The
    # retained publication backend rejects links/reparse points again on open.
    try:
        info = output.lstat()
    except FileNotFoundError:
        pass
    else:
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('scoring output must not be a symlink or reparse point')
    output.parent.mkdir(parents=True, exist_ok=True)
    output = output.parent.resolve(strict=True) / output.name
    items = (ScoringInput(args.reference, 'midi'), ScoringInput(args.render_manifest, 'render_manifest'),
             ScoringInput(args.profile, 'source_manifest'),
             *(ScoringInput(path, 'audio') for path in args.candidate))
    with pin_output(output) as destination, tempfile.TemporaryDirectory(prefix='aimusic-score-') as temporary:
        root = Path(temporary).resolve()
        snapshot = ScoringSnapshot.capture(items, root / 'inputs', output=output)
        payloads = [s.files[0].path.read_bytes() for s in snapshot.snapshots]

        def identity(name: str, data: bytes, kind: str, role: str | None = None) -> InputRef:
            return InputRef(name, hashlib.sha256(data).hexdigest(), len(data), kind, role)

        destination.verify()
        reference = identity('reference.mid', payloads[0], 'midi')
        manifest = identity('render.json', payloads[1], 'render_manifest')
        profile = load_fidelity_profile(_json_object(payloads[2]), enabled=True)
        candidates = tuple(identity(f'candidates/{index:03d}.wav', data, 'audio', role)
                           for index, (data, role) in enumerate(zip(payloads[3:], args.role)))
        request = ScoringRequest(reference, candidates, manifest, profile, NAMES)
        targets = derive_targets(MidiReference(reference, payloads[0]), roles=roles)
        inputs = {reference.path: payloads[0], manifest.path: payloads[1],
                  **{ref.path: data for ref, data in zip(candidates, payloads[3:])}}
        validate_scoring_manifest(payloads[1], request, targets.to_dict(),
                                  {ref.path: index for ref, index in zip(candidates, indices)})
        report = produce_report(request, targets, {ref.path: inputs[ref.path] for ref in candidates},
                                source_tracks={ref.path: index for ref, index in zip(candidates, indices)},
                                reference_bytes=payloads[0], inputs=inputs)
        # The same lightweight acceptance gate governs direct score and verify.
        # In particular a permissive decoder cannot bless a contradictory WAV.
        report = validate_score_report(report.canonical_bytes(), targets.canonical_bytes(), inputs=inputs)
        destination.verify()
        staging = root / 'publish'
        staging.mkdir()
        (staging / NAMES[0]).write_bytes(targets.canonical_bytes())
        (staging / NAMES[1]).write_bytes(report.canonical_bytes())
        publish_scoring_outputs(snapshot, staging, destination)
        return {'state': report.aggregate.state, 'targets_sha256': targets.sha256, 'report_sha256': report.sha256}


def verify(args: argparse.Namespace) -> dict[str, Any]:
    """Read explicit retained snapshots and validate relationships, never features."""
    from aimusic.audio.inputs import InputSnapshot, plan_inputs
    from aimusic.audio.scoring.fidelity_model import _path
    from aimusic.audio.scoring.serialized import validate_score_report

    if len(args.input) != len(args.input_name) or len(set(args.input_name)) != len(args.input_name):
        raise ValueError('input paths need unique paired input names')
    for name in args.input_name:
        _path(name)
    if len(args.input) > 66:
        raise ValueError('too many verification inputs')
    with tempfile.TemporaryDirectory(prefix='aimusic-verify-') as temporary:
        root = Path(temporary).resolve()
        paths = [args.report, args.targets, *args.input]
        plans = [plan_inputs(path, limit=64 * 1024**2) for path in paths]
        if sum(item.stamp.size for plan in plans for item in plan if item.stamp) > 512 * 1024**2:
            raise ValueError('verification byte budget exceeded')
        snapshots = [InputSnapshot.capture(path, root / f'input-{i}', limit=64 * 1024**2, expected=plan)
                     for i, (path, plan) in enumerate(zip(paths, plans))]
        payloads = [s.files[0].path.read_bytes() for s in snapshots]
        if sum(map(len, payloads)) > 512 * 1024**2:
            raise ValueError('verification byte budget exceeded')
        report = validate_score_report(payloads[0], payloads[1], inputs=dict(zip(args.input_name, payloads[2:])))
        for snapshot in snapshots:
            snapshot.verify()
        return {'state': report.aggregate.state, 'targets_sha256': report.targets_sha256, 'report_sha256': report.sha256}


def run(args: argparse.Namespace) -> int:
    from aimusic.audio.scoring.fidelity_model import canonical_bytes
    try:
        with _diagnostics():
            result = score(args) if args.operation == 'score' else verify(args)
        code = 0 if result['state'] == 'passed' else 3
        if code:
            print('Fidelity evidence is valid but admission failed.', file=sys.stderr)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f'{args.operation}: {exc}', file=sys.stderr)
        result, code = {'state': 'error'}, 1
    result = {'schema': 'aimusic.audio-fidelity-result/1', 'operation': args.operation, **result}
    sys.stdout.write(canonical_bytes(result).decode('utf-8'))
    return code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest='operation', required=True)
    for operation in ('score', 'verify'):
        child = commands.add_parser(operation, allow_abbrev=False)
        add_arguments(child, operation)
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    sys.exit(main())
