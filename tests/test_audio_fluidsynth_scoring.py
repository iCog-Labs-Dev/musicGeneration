"""Scorer acceptance harness contracts; synthetic tests are not native evidence."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests import fluidsynth_scoring_evidence as evidence


class ScorerEvidenceContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def test_explicit_opt_in_fails_before_assets_or_outputs(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(evidence, 'load_native_manifest') as load:
            with self.assertRaisesRegex(ValueError, 'AIMUSIC_RUN_FLUIDSYNTH_SCORING'):
                evidence.run_native()
            load.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_missing_manifest_after_opt_in_is_error_not_skip(self):
        with patch.dict(os.environ, {'AIMUSIC_RUN_FLUIDSYNTH_SCORING': '1'}, clear=True):
            with self.assertRaisesRegex(AssertionError, 'AIMUSIC_FLUIDSYNTH_MANIFEST'):
                evidence.run_native()

    def test_profile_is_bounded_and_incompatible_changes_fail(self):
        config = evidence.scoring_config('/not-opened.sf2')
        self.assertTrue(config['stages']['scoring'])
        self.assertFalse(config['render']['allow_simple_fallback'])
        self.assertEqual(config['scoring']['floors']['rhythm_f'], .85)
        self.assertEqual(config['scoring']['floors']['notes_f1'], .70)
        for key, value in [('weights', {'rhythm': .45, 'notes': .45, 'tuning': .1}),
                           ('enabled', False), ('max_polyphony', 2)]:
            changed = deepcopy(config)
            changed['scoring'][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'profile'):
                evidence.validate_setup(changed)

    def test_simple_backend_exercises_complete_output_contract_and_tamper_refusal(self):
        config = evidence.scoring_config(None, backend='simple')
        summary = evidence.run_series(self.root, config, expected_backend='simple')
        self.assertEqual(summary['schema'], 'aimusic.fluidsynth-scoring-evidence/2')
        self.assertEqual(summary['status'], 'passed')
        self.assertEqual(set(summary['runs']), {'cold', 'cold-repeat', 'warm'})
        self.assertEqual(summary['comparisons'], {
            'targets_bytes_equal': True, 'report_bytes_equal': True, 'candidate_bytes_equal': True,
            'cold_receipt_bytes_equal': True, 'warm_receipt_semantics_equal': True})
        for name, run in summary['runs'].items():
            self.assertEqual(run['cache_hits'].get('scoring', 0), int(name == 'warm'))
            self.assertEqual(run['cache_misses'].get('scoring', 0), int(name != 'warm'))
            self.assertEqual(set(run['artifact_sha256']), {'score.targets.json', 'score.report.json', 'audio.run.json'})
            self.assertEqual(len(run['candidate_sha256']), 3)
            self.assertEqual({row['role'] for row in run['metrics']}, {'bass', 'lead', 'mix'})
            for row in run['metrics']:
                self.assertEqual(row['metrics']['notes']['state'], 'passed')
                self.assertEqual(row['metrics']['tuning']['state'], 'unmeasured' if row['role'] == 'mix' else 'not_applicable')
        self.assertFalse((self.root / 'diagnostics/warm').exists())
        self.assertTrue((self.root / 'diagnostics/cold-repeat/score.report.json').is_file())
        out = self.root / 'warm'
        candidate = next((out / 'stems').glob('*.wav'))
        candidate.write_bytes(candidate.read_bytes() + b' ')
        with self.assertRaises(ValueError):
            evidence.verify_run(out, self.root / 'source.mid', config, expected_backend='simple')

    def test_silent_supported_render_completes_all_three_without_admission(self):
        config = evidence.scoring_config(None, backend='simple')
        real_produce = evidence.graph.produce_report
        with patch('aimusic.audio.render.simple_r.peak_normalize', side_effect=lambda pcm, peak: pcm * 0), \
                patch.object(evidence.graph, 'produce_report', wraps=real_produce) as produce:
            summary = evidence.run_series(self.root, config, expected_backend='simple')
        self.assertEqual(produce.call_count, 2, 'warm failed-report validation must not rerun DSP')
        self.assertEqual(summary['status'], 'quality_failed')
        self.assertTrue(summary['procedure_complete'])
        self.assertEqual(set(summary['runs']), {'cold', 'cold-repeat', 'warm'})
        self.assertEqual(summary['comparisons'], {
            'targets_bytes_equal': True, 'report_bytes_equal': True, 'candidate_bytes_equal': True,
            'cold_receipt_bytes_equal': None, 'warm_receipt_semantics_equal': None})
        for name, row in summary['runs'].items():
            self.assertEqual(row['gate_state'], 'failed')
            self.assertEqual(row['scoring_cache'], {'scope': 'unadmitted_diagnostic',
                                                  'hit': int(name == 'warm'), 'miss': int(name != 'warm')})
            self.assertEqual(row['cache_hits'].get('render', 0), int(name == 'warm'))
            self.assertEqual(row['cache_misses'].get('render', 0), int(name != 'warm'))
            self.assertNotIn('scoring', row['cache_hits'])
            self.assertNotIn('scoring', row['cache_misses'])
            self.assertEqual(set(row['artifact_sha256']), {'score.targets.json', 'score.report.json'})
            self.assertTrue((self.root / 'diagnostics' / name / 'score.report.json').is_file())
            for public in ('audio.run.json', 'score.report.json', 'render.json'):
                self.assertFalse((self.root / name / public).exists())
            self.assertTrue(any(r['metrics']['notes']['state'] == 'failed' for r in row['metrics']))
        self.assertFalse(list(self.root.rglob('audio.run.json')))
        self.assertFalse(list((self.root / 'cache-a/scoring').glob('*/cache_manifest.json')))

    def test_failed_warm_cache_tamper_never_recomputes_or_completes(self):
        real_cached = evidence.diagnostic_report
        real_produce = evidence.graph.produce_report
        calls = 0
        def changed(directory, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 3:
                path = next(directory.glob('*/score.report.json'))
                path.write_bytes(path.read_bytes() + b' ')
                # Re-sign the hash: independent canonical/semantic validation is still mandatory.
                manifest = path.parent / 'cache_manifest.json'
                value = json.loads(manifest.read_bytes())
                value['outputs']['score.report.json'] = evidence.digest(path.read_bytes())
                manifest.write_bytes(evidence.canonical_bytes(value))
            return real_cached(directory, *args, **kwargs)
        with patch('aimusic.audio.render.simple_r.peak_normalize', side_effect=lambda pcm, peak: pcm * 0), \
                patch.object(evidence, 'diagnostic_report', changed), \
                patch.object(evidence.graph, 'produce_report', wraps=real_produce) as produce:
            with self.assertRaises(ValueError):
                evidence.run_series(self.root, evidence.scoring_config(None, backend='simple'), expected_backend='simple')
        self.assertEqual(produce.call_count, 2)
        summary = json.loads((self.root / 'summary.json').read_bytes())
        self.assertEqual(summary['status'], 'failed')
        self.assertFalse(summary['procedure_complete'])
        self.assertFalse(list(self.root.rglob('audio.run.json')))
        self.assertFalse((self.root / 'diagnostics/warm/score.report.json').exists())

    def test_executable_exit_codes_distinguish_quality_from_procedure_failure(self):
        for status, code in [('passed', 0), ('quality_failed', 2), ('failed', 1)]:
            (self.root / 'summary.json').write_text(json.dumps({'status': status}))
            with self.subTest(status=status), patch.object(evidence, 'run_native', return_value=self.root):
                self.assertEqual(evidence.main(), code)
        with patch.object(evidence, 'run_native', side_effect=ValueError('missing prerequisite')):
            self.assertEqual(evidence.main(), 1)

    def test_gate_message_without_verified_diagnostic_is_procedure_failure(self):
        with patch.object(evidence.graph, 'produce_report', side_effect=ValueError(evidence.GATE_FAILURE)):
            with self.assertRaises(ValueError):
                evidence.run_series(self.root, evidence.scoring_config(None, backend='simple'), expected_backend='simple')
        summary = json.loads((self.root / 'summary.json').read_bytes())
        self.assertFalse(summary['procedure_complete'])
        self.assertEqual(summary['status'], 'failed')
        self.assertFalse((self.root / 'cold-repeat').exists())

    def test_reference_domain_change_is_not_skipped(self):
        from dataclasses import replace
        original = evidence.classify_note_domain
        def unsupported(*args, **kwargs):
            return replace(original(*args, **kwargs), state='unmeasured', reason='unsupported_polyphony')
        with patch.object(evidence, 'classify_note_domain', unsupported), self.assertRaisesRegex(ValueError, 'domain'):
            evidence.run_series(self.root, evidence.scoring_config(None, backend='simple'), expected_backend='simple')
        self.assertFalse((self.root / 'cold').exists())
        self.assertEqual(json.loads((self.root / 'summary.json').read_bytes())['status'], 'failed')

    def test_external_output_and_runtime_preflight_fail_closed(self):
        environment = {'AIMUSIC_RUN_FLUIDSYNTH_SCORING': '1', 'AIMUSIC_FLUIDSYNTH_ARTIFACTS': str(Path.cwd())}
        with patch.dict(os.environ, environment, clear=True), patch.object(evidence, 'load_native_manifest', return_value={'soundfont_path': '/not-opened.sf2'}), \
                patch.object(evidence, 'verify_native_runtime', return_value={}):
            with self.assertRaisesRegex(ValueError, 'external directory'):
                evidence.run_native()
        with patch.dict(os.environ, environment, clear=True), patch.object(evidence, 'load_native_manifest', return_value={}), \
                patch.object(evidence, 'verify_native_runtime', side_effect=AssertionError('runtime mismatch')):
            with self.assertRaisesRegex(AssertionError, 'runtime mismatch'):
                evidence.run_native()

    def test_manifest_approval_hash_and_runtime_mismatch_refuse(self):
        from tests.audio_native_support import load_native_manifest, verify_native_runtime
        asset = self.root / 'fake.sf2'
        asset.write_bytes(b'not a soundfont; never rendered')
        manifest = {'soundfont_path': str(asset), 'soundfont_sha256': evidence.digest(asset.read_bytes()),
                    'soundfont_name': 'mock', 'soundfont_version': 'test', 'source_url': 'https://example.org/source',
                    'source_commit': 'a' * 40, 'license_url': 'https://example.org/license',
                    'license_summary': 'test only', 'license_approved': True,
                    'native_version': 'expected', 'binding_version': 'expected'}
        path = self.root / 'manifest.json'
        for field, value in [('license_approved', False), ('soundfont_sha256', 'b' * 64)]:
            path.write_text(json.dumps({**manifest, field: value}))
            with patch.dict(os.environ, {'AIMUSIC_FLUIDSYNTH_MANIFEST': str(path)}), self.assertRaises(AssertionError):
                load_native_manifest()
        with patch('aimusic.audio.render.fluidsynth_r.load_binding', return_value=object()), \
                patch('aimusic.audio.render.fluidsynth_r.versions', return_value=(('libfluidsynth', 'wrong'),)), \
                self.assertRaisesRegex(AssertionError, 'native_version'):
            verify_native_runtime(manifest)


@unittest.skipUnless(os.environ.get('AIMUSIC_RUN_FLUIDSYNTH_SCORING') == '1',
                     'opt in with AIMUSIC_RUN_FLUIDSYNTH_SCORING=1; docs/audio-fluidsynth-scoring.md')
class FluidSynthScoringAcceptance(unittest.TestCase):
    def test_cold_repeat_warm_monophonic_scoring(self):
        root = evidence.run_native()
        self.assertEqual(json.loads((root / 'summary.json').read_bytes())['status'], 'passed',
                         f'Procedure completed with failed quality gate; inspect {root}')


class IndependentRunVerification(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.config = evidence.scoring_config(None, backend='simple')
        evidence.run_series(self.root, self.config, expected_backend='simple')
        self.out = self.root / 'cold'
        self.stem = json.loads((self.out / 'stems/role_index.json').read_bytes())['stems'][0]

    def verify(self):
        return evidence.verify_run(self.out, self.root / 'source.mid', self.config, expected_backend='simple')

    def resign_envelope(self, path):
        envelope = self.out / 'stems/cache_manifest.json'
        data = json.loads(envelope.read_bytes())
        data['outputs'][path.name] = evidence.digest(path.read_bytes())
        envelope.write_bytes(evidence.canonical_bytes(data))

    def test_published_source_must_equal_external_reference(self):
        source = self.out / 'source.mid'
        source.write_bytes(source.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'published source'):
            self.verify()

    def test_isolated_midi_cannot_hide_behind_resigned_envelope(self):
        path = self.out / 'stems' / self.stem['midi']
        path.write_bytes(path.read_bytes() + b' ')
        self.resign_envelope(path)
        with self.assertRaisesRegex(ValueError, 'isolated MIDI'):
            self.verify()

    def test_wav_sidecar_cannot_hide_behind_resigned_envelope(self):
        path = self.out / 'stems' / (self.stem['wav'] + '.json')
        data = json.loads(path.read_bytes())
        data['midi_sha256'] = '0' * 64
        path.write_bytes(evidence.canonical_bytes(data))
        self.resign_envelope(path)
        with self.assertRaisesRegex(ValueError, 'renderer receipt'):
            self.verify()

    def test_incomplete_render_envelope_is_rejected(self):
        path = self.out / 'stems/cache_manifest.json'
        data = json.loads(path.read_bytes())
        data['complete'] = False
        path.write_bytes(evidence.canonical_bytes(data))
        with self.assertRaisesRegex(ValueError, 'render envelope'):
            self.verify()

    def test_render_envelope_output_digest_is_verified(self):
        path = self.out / 'stems/cache_manifest.json'
        data = json.loads(path.read_bytes())
        data['outputs'][self.stem['midi']] = '0' * 64
        path.write_bytes(evidence.canonical_bytes(data))
        with self.assertRaisesRegex(ValueError, 'render envelope'):
            self.verify()

    def test_resigned_stem_render_copy_must_equal_root_manifest(self):
        path = self.out / 'stems/render.json'
        path.write_bytes(path.read_bytes() + b' ')
        self.resign_envelope(path)
        with self.assertRaisesRegex(ValueError, 'render envelope'):
            self.verify()

    def test_extra_unbound_stem_is_rejected(self):
        (self.out / 'stems/unbound.mid').write_bytes(b'not admitted')
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.verify()


class EvidenceParentCanonicalization(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def run_with_parent(self, parent):
        manifest_path = self.root / 'mock-manifest.json'
        manifest_path.write_text('{}')
        environment = {'AIMUSIC_RUN_FLUIDSYNTH_SCORING': '1', 'AIMUSIC_FLUIDSYNTH_ARTIFACTS': str(parent),
                       'AIMUSIC_FLUIDSYNTH_MANIFEST': str(manifest_path)}
        with patch.dict(os.environ, environment, clear=True), \
                patch.object(evidence, 'load_native_manifest', return_value={'soundfont_path': '/never-opened.sf2'}), \
                patch.object(evidence, 'verify_native_runtime', return_value={}), patch.object(evidence, 'run_series') as run, \
                patch.object(evidence.tempfile, 'mkdtemp', wraps=tempfile.mkdtemp) as create:
            result = evidence.run_native()
            self.assertEqual(create.call_args.kwargs['dir'], parent.resolve(strict=True))
        self.assertEqual(result, result.resolve(strict=True))
        self.assertEqual(result.parent, parent.resolve(strict=True))
        self.assertEqual(run.call_args.args[0], result)
        from aimusic.audio.publication import pin_output
        with pin_output(result):
            pass  # Actual publication policy admits the canonical root; no rendering.
        return result

    def test_existing_parent_dotdot_is_canonicalized_before_creation(self):
        nested = self.root / 'nested'
        nested.mkdir()
        self.run_with_parent(nested / '..')

    def test_external_symlink_alias_is_resolved_once_before_creation(self):
        alias = self.root / 'alias'
        target = self.root / 'actual'
        target.mkdir()
        alias.symlink_to(target, target_is_directory=True)
        result = self.run_with_parent(alias)
        self.assertEqual(result.parent, target)

    def test_alias_to_checkout_is_not_external(self):
        alias = self.root / 'checkout-alias'
        alias.symlink_to(Path(evidence.__file__).resolve().parents[1], target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'external directory'):
            self.run_with_parent(alias)

    @unittest.skipUnless(Path('/var').is_symlink() and Path('/var').resolve() == Path('/private/var'),
                         'standard macOS /var alias unavailable')
    def test_standard_unresolved_var_alias(self):
        if not self.root.is_relative_to('/private/var'):
            self.skipTest('temporary directory is not beneath /private/var')
        alias = Path('/var') / self.root.relative_to('/private/var')
        self.assertNotEqual(alias, alias.resolve(strict=True))
        self.run_with_parent(alias)
