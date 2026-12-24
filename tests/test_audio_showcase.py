"""One-shot capability builds: real admission with synthetic renderer boundaries."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aimusic.audio import showcase_bridge, showcase_matrix, showcase_provenance
from aimusic.audio.render import registry, stems
from aimusic.audio.render.util import peak_normalize, write_float_wav
from aimusic.audio.showcase_archive import ArchiveLimits, assemble_archive, verify_archive
from aimusic.audio.showcase_bridge import BridgeCapture, BridgeProbe
from aimusic.audio.showcase_model import (
    BridgeRecord, MATRIX_REVISION, REQUIRED_CONDITIONS, REQUIRED_LIMITATIONS,
    SOURCE_CONDITIONS, ShowcaseFile,
)
from aimusic.audio.showcase_pages import render_readme
from tests.test_audio_review_matrix import BACKEND
from tests import test_audio_showcase_matrix as input_fixtures


# Fifteen WAV members in the documented v2 acceptance ZIP contain 12 unique
# payloads. Keep this independent oracle; no historical ZIP is needed by tests.
PRIOR_ACCEPTANCE_WAV_SHA256 = frozenset({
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


class TestShowcaseBuilder(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module('aimusic.audio.showcase')
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        package, asset, license_file = input_fixtures.TestShowcaseInputPreparation().inputs(self.root)
        self.kwargs = dict(package=package, soundfont=asset, soundfont_license=license_file,
                           asset_name='Synthetic asset', approval_reference='test-approval',
                           work_root=self.root / 'private-new', out=self.root / 'showcase.zip')
        for patcher in (patch.dict(registry._BACKENDS, {'fluidsynth': lambda asset: BACKEND}),
                        patch('aimusic.audio.showcase_bridge.probe_bridge',
                              return_value=BridgeProbe(None, 'not_installed'))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def build(self, **changes):
        return self.module.build_showcase(**{**self.kwargs, **changes})

    def test_generation_admission_selection_readme_verification_and_deterministic_archive(self):
        result = self.build()
        data = self.kwargs['out'].read_bytes()
        self.assertEqual(result.archive, self.kwargs['out'])
        self.assertEqual(result.sha256, hashlib.sha256(data).hexdigest())
        verified = verify_archive(data, expected_sha256=result.sha256)
        graph, members = verified.showcase, dict(verified.members)
        self.assertEqual(tuple(c.id for c in graph.conditions), REQUIRED_CONDITIONS)
        self.assertEqual(graph.limitations, REQUIRED_LIMITATIONS)
        self.assertEqual(graph.bridge.status, 'unavailable')
        self.assertEqual(graph.bridge.reason, 'not_installed')
        self.assertEqual(graph.conditions[-1].status, 'rejected_control')
        self.assertEqual(members['README.md'], render_readme(graph))
        self.assertEqual(json.loads(members['manifest.json'])['schema'], 'aimusic.showcase-archive/3')
        self.assertEqual(graph.schema, 'aimusic.showcase/2')
        self.assertFalse(any(name.casefold().endswith('.html') for name in members))
        self.assertEqual(graph.matrix_revision, MATRIX_REVISION)
        self.assertEqual(MATRIX_REVISION, 'aimusic.showcase-matrix/3')
        sources = {source.id: source for source in graph.sources}
        composition_ids = set()
        for render in graph.renders:
            self.assertEqual(render.source_id, SOURCE_CONDITIONS[render.id])
            source = sources[render.source_id]
            if render.id in ('package-12', 'imported-12'):
                self.assertEqual(source.identity['midi_sha256'],
                                 sources['package-12'].identity['midi_sha256'])
            else:
                self.assertEqual(source.identity['source_schema'], 'aimusic.listening-sources/3')
                intent = json.loads(members[f'sources/{source.id}/expected.json'])
                self.assertEqual(intent['schema'], 'aimusic.listening-sources/3')
                self.assertEqual(source.identity['composition_id'], intent['composition_id'])
                composition_ids.add(intent['composition_id'])
            audio = [output.file for output in render.outputs if output.file.path.endswith('.wav')]
            self.assertTrue(audio, render.id)
            for output in render.outputs:
                ref = output.file
                if not ref.path.endswith('.wav'):
                    continue
                digest = hashlib.sha256(members[ref.path]).hexdigest()
                self.assertEqual(ref.sha256, digest)
                if output.kind != 'click':
                    self.assertNotIn(digest, PRIOR_ACCEPTANCE_WAV_SHA256, ref.path)
        self.assertEqual(len(composition_ids), 1)
        wavs = [payload for name, payload in members.items() if name.endswith('.wav')]
        self.assertEqual(len(wavs), 15)
        musical_wavs = [members[output.file.path] for render in graph.renders
                        for output in render.outputs
                        if output.file.path.endswith('.wav') and output.kind != 'click']
        self.assertTrue(PRIOR_ACCEPTANCE_WAV_SHA256.isdisjoint(
            hashlib.sha256(payload).hexdigest() for payload in musical_wavs))
        self.assertEqual({r.id for r in graph.renders}, set(REQUIRED_CONDITIONS))
        fluid = next(r for r in graph.renders if r.id == 'fluidsynth-12')
        self.assertEqual(len(fluid.outputs), 10)
        self.assertEqual({o.role for o in fluid.outputs if o.kind == 'role_stem'},
                         {'drums', 'bass', 'comping', 'lead'})
        for r in graph.renders:
            evidence = {e.name: e.state for e in r.evidence}
            self.assertEqual(evidence['events'], 'event_only')
            self.assertEqual(evidence['polyphonic_f0'], 'unmeasured')
            self.assertEqual(evidence['mix_attenuation'], 'passed')
        self.assertNotIn(result.sha256.encode(), members['showcase.json'])
        for name, payload in members.items():
            self.assertNotIn(str(self.root).encode(), payload)
            self.assertFalse('cache' in name or name.endswith('.sf2'))
        files = {ref.path: members[ref.path] for ref in graph.references()}
        again = assemble_archive(showcase=graph, files=dict(reversed(list(files.items()))),
                                 expected_showcase_sha256=graph.sha256)
        self.assertEqual(again.data, data)
        self.assertEqual(again.sha256, result.sha256)
        if __import__('os').name != 'nt':
            self.assertEqual(stat.S_IMODE(self.kwargs['work_root'].stat().st_mode), 0o700)
        with self.assertRaises((OSError, ValueError)):
            self.build(work_root=self.root / 'another-work')
        self.assertEqual(self.kwargs['out'].read_bytes(), data)
        self.assertFalse((self.root / 'another-work').exists())

    def test_prior_acceptance_hash_contract_is_frozen_and_complete(self):
        contract = self.module.PRIOR_ACCEPTANCE_WAV_SHA256
        self.assertIsInstance(contract, frozenset)
        self.assertEqual(len(contract), 12)
        self.assertEqual(contract, PRIOR_ACCEPTANCE_WAV_SHA256)

    def test_every_selected_wav_rejects_prior_acceptance_hash_before_publication(self):
        capture = showcase_provenance.capture_native
        targets = ([(condition, 'rough_mix', None) for condition in REQUIRED_CONDITIONS]
                   + [('fluidsynth-12', 'role_stem', role)
                      for role in ('drums', 'bass', 'comping', 'lead')])
        prior_hashes = sorted(PRIOR_ACCEPTANCE_WAV_SHA256)
        for index, (condition, kind, role) in enumerate(targets):
            old_hash = prior_hashes[index % len(prior_hashes)]
            selected = []

            def reused(inputs, run, **kwargs):
                captured = capture(inputs, run, **kwargs)
                if run.condition != condition:
                    return captured
                output = next(row for row in captured.render.outputs
                              if row.kind == kind and row.role == role)
                self.assertTrue(output.file.path.endswith('.wav'))
                selected.append(output.file.path)
                # Inject at the admitted output-digest boundary: no old audio
                # files or SHA-256 preimages are needed. A generic inventory
                # mismatch is NOT the required prior-acceptance rejection.
                replacement = replace(output, file=replace(output.file, sha256=old_hash))
                return replace(captured, render=replace(captured.render, outputs=tuple(
                    replacement if row == output else row for row in captured.render.outputs)))

            out = self.root / f'reused-{index}.zip'
            work = self.root / f'reused-{index}-work'
            with self.subTest(condition=condition, kind=kind, role=role, sha256=old_hash):
                with patch.object(showcase_provenance, 'capture_native', side_effect=reused):
                    with self.assertRaisesRegex(ValueError, 'prior acceptance audio') as error:
                        self.build(work_root=work, out=out)
                self.assertEqual(len(selected), 1)
                self.assertIn(selected[0], str(error.exception))
                self.assertFalse(out.exists())
                self.assertTrue((work / 'renders').is_dir())

    def test_fresh_deterministic_click_may_match_prior_payload_identity(self):
        def prior_click(bounds, *, sample_rate, output_path, peak_dbfs, frames):
            # Freeze the prior renderer's actual waveform, not today's click
            # implementation: refreshing that implementation must stay possible.
            audio = np.zeros(frames, dtype=np.float64)
            size = int(0.01 * sample_rate)
            t = np.arange(size) / sample_rate
            pulse = np.sin(2 * np.pi * 1000.0 * t) * np.linspace(1.0, 0.0, size)
            for boundary in bounds[:-1]:
                start = int(boundary * sample_rate)
                if 0 <= start < frames:
                    stop = min(frames, start + size)
                    audio[start:stop] += pulse[:stop - start]
            write_float_wav(output_path, peak_normalize(audio, peak_dbfs).astype(np.float32), sample_rate)
            return output_path

        # Same eight-bar timing yields real prior WAV hash 48900f2b.... A fresh
        # deterministic render is valid even though its timing cue is identical.
        with patch.object(stems, 'render_click', side_effect=prior_click):
            self.build()
        self.assertTrue(self.kwargs['out'].exists())
        click = self.kwargs['work_root'] / 'renders/fluidsynth-12/stems/click.wav'
        self.assertEqual(hashlib.sha256(click.read_bytes()).hexdigest(),
                         '48900f2b522d62ee1909154847ddf63e89f180810770db64a524a4615d7d5e9e')

    def test_bridge_click_name_does_not_receive_native_click_exemption(self):
        previous = showcase_bridge.capture_bridge

        def historical_bridge(inputs):
            unavailable = previous(inputs).record
            provenance = b'{}'
            audio = b'fresh bytes are irrelevant before the digest rejection'
            outputs = (
                ShowcaseFile('bridge/provenance.json', hashlib.sha256(provenance).hexdigest(),
                             len(provenance)),
                ShowcaseFile('bridge/click.wav', next(iter(PRIOR_ACCEPTANCE_WAV_SHA256)),
                             len(audio)),
            )
            record = BridgeRecord('demonstrated', 'supported', unavailable.expected_pin,
                                  unavailable.install_hint, outputs)
            return BridgeCapture(record, (('bridge/click.wav', audio),
                                          ('bridge/provenance.json', provenance)))

        with patch.object(showcase_bridge, 'capture_bridge', side_effect=historical_bridge):
            with self.assertRaisesRegex(
                    ValueError, 'prior acceptance audio.*bridge/click.wav'):
                self.build()
        self.assertFalse(self.kwargs['out'].exists())

    def test_failure_retains_private_diagnostics_and_cannot_be_resumed(self):
        def fail(inputs):
            (inputs.work_root / 'diagnostic.txt').write_text('synthetic renderer failure')
            raise RuntimeError('synthetic renderer failure')
        with patch.object(showcase_matrix, 'generate_base_conditions', side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, 'synthetic renderer failure'):
                self.build()
        self.assertTrue((self.kwargs['work_root'] / 'diagnostic.txt').is_file())
        self.assertFalse(self.kwargs['out'].exists())
        with self.assertRaises((OSError, ValueError)):
            self.build()

    def test_impossible_budget_rejected_before_generation(self):
        with patch.object(showcase_matrix, 'generate_base_conditions',
                          side_effect=AssertionError('generation before preflight')):
            with self.assertRaisesRegex(ValueError, 'budget'):
                self.build(limits=ArchiveLimits(max_members=1))
        self.assertFalse(self.kwargs['out'].exists())

    def test_declared_output_budget_checked_before_provenance_payload_reads(self):
        generate = showcase_matrix.generate_base_conditions
        def oversized(inputs):
            runs = generate(inputs)
            run = runs['simple-12']
            reports = tuple(replace(r, size=16 * 1024 * 1024) if r.path.endswith('rough_mix.wav') else r
                            for r in run.candidate.render.reports)
            runs['simple-12'] = replace(run, candidate=replace(
                run.candidate, render=replace(run.candidate.render, reports=reports)))
            return runs
        with patch.object(showcase_matrix, 'generate_base_conditions', side_effect=oversized), patch.object(
                showcase_provenance, 'capture_native', side_effect=AssertionError('unbounded payload read')):
            with self.assertRaisesRegex(ValueError, 'budget'):
                self.build(limits=ArchiveLimits(max_member_bytes=8 * 1024 * 1024))
        self.assertFalse(self.kwargs['out'].exists())

    def test_source_asset_or_selected_output_mutation_after_assembly_prevents_publication(self):
        original = self.module.assemble_archive
        for target in ('soundfont', 'soundfont_license', 'package', 'output'):
            with self.subTest(target=target):
                out = self.root / f'{target}.zip'
                work = self.root / f'{target}-work'
                def changed(**kwargs):
                    sealed = original(**kwargs)
                    path = (work / 'renders/simple-12/stems/rough_mix.wav' if target == 'output' else
                            self.kwargs['package'] / 'score.mid' if target == 'package' else self.kwargs[target])
                    before = path.read_bytes()
                    path.write_bytes(before + b'changed')
                    self.addCleanup(path.write_bytes, before)
                    return sealed
                # Source restoration keeps each subcase independent.
                originals = {p: p.read_bytes() for p in (self.kwargs['soundfont'], self.kwargs['soundfont_license'],
                                                         self.kwargs['package'] / 'score.mid')}
                with patch.object(self.module, 'assemble_archive', side_effect=changed):
                    with self.assertRaises(ValueError):
                        self.build(work_root=work, out=out)
                self.assertFalse(out.exists())
                for p, data in originals.items():
                    p.write_bytes(data)

    def test_independent_verifier_failure_never_publishes(self):
        with patch.object(self.module, 'verify_archive', side_effect=ValueError('independent verification failed')):
            with self.assertRaisesRegex(ValueError, 'independent verification failed'):
                self.build()
        self.assertFalse(self.kwargs['out'].exists())

    def test_oversized_prerequisites_fail_before_snapshot_reads(self):
        for target, limit in ((self.kwargs['soundfont'], 2 * 1024**3),
                              (self.kwargs['soundfont_license'], 32 * 1024**2),
                              (self.kwargs['package'] / 'score.mid', 32 * 1024**2)):
            before = target.read_bytes()
            with self.subTest(target=target.name):
                with target.open('wb') as stream:
                    stream.truncate(limit + 1)
                with patch.object(showcase_matrix, 'prepare_inputs',
                                  side_effect=AssertionError('unbounded prerequisite read')):
                    with self.assertRaisesRegex(ValueError, 'budget'):
                        self.build()
                self.assertFalse(self.kwargs['out'].exists())
                self.assertFalse(self.kwargs['work_root'].exists())
            target.write_bytes(before)

    def test_post_publication_input_mutation_rolls_back_success_archive(self):
        from aimusic.audio import byte_publication
        original = byte_publication._verify_public
        def changed(*args):
            original(*args)
            if self.kwargs['out'].exists():
                self.kwargs['soundfont'].write_bytes(b'changed during publication')
        with patch.object(byte_publication, '_verify_public', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.build()
        self.assertFalse(self.kwargs['out'].exists())
        self.assertTrue((self.kwargs['work_root'] / 'renders').is_dir())

    def test_supported_bridge_runtime_failure_is_not_unavailable_success(self):
        with patch('aimusic.audio.showcase_bridge.capture_bridge', side_effect=RuntimeError('supported bridge failed')):
            with self.assertRaisesRegex(RuntimeError, 'supported bridge failed'):
                self.build()
        self.assertFalse(self.kwargs['out'].exists())


    def test_growth_after_preflight_is_rejected_before_unbounded_reads_or_generation(self):
        preflight = self.module._preflight_inputs
        target = self.kwargs['soundfont_license']
        def grow(*args):
            result = preflight(*args)
            with target.open('wb') as stream:
                stream.truncate(32 * 1024**2 + 1)
            return result
        with patch.object(self.module, '_preflight_inputs', side_effect=grow), patch.object(
                showcase_matrix, 'generate_base_conditions', side_effect=AssertionError('generation after growth')):
            with self.assertRaisesRegex(ValueError, 'budget|changed'):
                self.build()
        self.assertFalse(self.kwargs['out'].exists())
        self.assertFalse((self.kwargs['work_root'] / 'inputs/license/LICENSE.txt').exists())

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'POSIX FIFO regression')
    def test_fifo_replacement_after_preflight_before_capture_cannot_hang_or_publish(self):
        program = r"""
import importlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
from aimusic.audio.inputs import InputSnapshot
module = importlib.import_module('aimusic.audio.showcase')
package, asset, license_file, work, out = map(Path, sys.argv[1:])
capture = InputSnapshot.capture
def replace(source, directory, **kwargs):
    if source == license_file:
        license_file.unlink()
        os.mkfifo(license_file)
    return capture(source, directory, **kwargs)
with patch.object(InputSnapshot, 'capture', side_effect=replace):
    try:
        module.build_showcase(package=package, soundfont=asset, soundfont_license=license_file,
                              work_root=work, out=out, asset_name='Asset', approval_reference='approval')
    except (OSError, ValueError):
        assert not out.exists()
        print('rejected without publication')
    else:
        raise AssertionError('FIFO was accepted')
"""
        try:
            result = subprocess.run([sys.executable, '-c', program, *map(str, (
                self.kwargs[key] for key in ('package', 'soundfont', 'soundfont_license', 'work_root', 'out')))],
                capture_output=True, timeout=10)
        except subprocess.TimeoutExpired:
            self.fail('snapshot blocked reading a FIFO after successful preflight')
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertIn(b'rejected without publication', result.stdout)
        self.assertFalse(self.kwargs['out'].exists())

    @unittest.skipIf(os.name == 'nt', 'POSIX symlinked temporary root')
    def test_build_uses_private_nested_scratch_with_macos_style_default_tmpdir(self):
        # Emulate /var -> /private/var without requiring the caller to set TMPDIR.
        actual = self.root / 'private-temp'
        actual.mkdir()
        alias = self.root / 'var-temp'
        alias.symlink_to(actual, target_is_directory=True)
        with patch.object(tempfile, 'tempdir', str(alias)):
            result = self.build()
        self.assertEqual(verify_archive(result.archive, expected_sha256=result.sha256).sha256, result.sha256)


    def test_tightened_package_budget_survives_growth_before_snapshot_and_parsing(self):
        target = self.kwargs['package'] / 'score.mid'
        cap = max(path.stat().st_size for path in self.kwargs['package'].iterdir() if path.is_file())
        preflight = self.module._preflight_inputs
        def grow(*args):
            result = preflight(*args)
            with target.open('ab') as stream:
                stream.truncate(cap + 1)
            return result
        with patch.object(self.module, '_preflight_inputs', side_effect=grow), patch.object(
                showcase_matrix, 'from_score', side_effect=AssertionError('parsing before bounded capture')):
            with self.assertRaisesRegex(ValueError, 'changed|budget'):
                self.build(limits=ArchiveLimits(max_member_bytes=cap))
        self.assertFalse(self.kwargs['out'].exists())
        self.assertFalse((self.kwargs['work_root'] / 'inputs/package/score.mid').exists())
