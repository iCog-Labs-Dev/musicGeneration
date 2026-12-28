"""Migration invariants: stages own identity; execution observations do not."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.cache import fingerprint, verified_entry
from aimusic.audio.orchestrator import Orchestrator
from tests.test_audio_stems import _make_two_pianos_one_bass_midi


class TestStageIdentityMigration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.source = _make_two_pianos_one_bass_midi(self.root / 'source.mid')
        self.config = {'stages': {'analysis': True, 'expressivization': True, 'render': True,
                                  'scoring': False},
                       'render': {'backend': 'simple', 'sample_rate': 8000,
                                  'allow_simple_fallback': True},
                       'groove': {'spec': {}}}
        self.count = 0

    def run_audio(self, config=None):
        self.count += 1
        runner = Orchestrator(config or self.config, self.root / 'cache')
        out = runner.run(self.source, output_dir=self.root / f'out{self.count}')
        return runner, out

    def test_scorer_config_never_changes_upstream_bytes_or_keys(self):
        from aimusic.audio.render_manifest import RENDER_SCHEMA, validate_render_manifest
        _, cold = self.run_audio()
        for field, value in [('scoring', {'floors': {'rhythm_f': .99}, 'tolerances': {'x': 2}}),
                             ('budget', {'max_endpoint_calls': 0}), ('restyle', {'anything': True}),
                             ('search', {'seeds': 99}), ('mixmaster', {'lufs': -8})]:
            config = deepcopy(self.config)
            config[field] = value
            runner, warm = self.run_audio(config)
            self.assertEqual(runner.cache_hits, {'analysis': 1, 'expressivization': 1, 'render': 1})
            self.assertEqual((cold / 'render.json').read_bytes(), (warm / 'render.json').read_bytes())
        doc = json.loads((cold / 'render.json').read_bytes())
        self.assertEqual(doc['schema'], RENDER_SCHEMA)
        validate_render_manifest(doc)
        self.assertNotIn('scoring', doc['effective_config'])
        self.assertNotIn('scoring', doc['effective_config']['stages'])
        self.assertEqual(doc['transformation']['renderer_midi_sha256'], doc['expressive_midi_sha256'])
        self.assertEqual(doc['transformation']['original_midi_sha256'], doc['source']['midi_sha256'])

    def test_owned_code_and_dependency_projections_are_complete_and_separate(self):
        from aimusic.audio.stage_identity import STAGE_FILES, stage_code_identity, stage_identity
        original = stage_code_identity('render')
        from aimusic.audio import stage_identity as module
        real = module.file_digest
        for name in STAGE_FILES['render']:
            with self.subTest(name=name), patch.object(module, 'file_digest', side_effect=lambda path:
                    'a' * 64 if path == module.SOURCE_ROOT / name else real(path)):
                self.assertNotEqual(stage_code_identity('render'), original)
        for stage in ('analysis', 'expressivization', 'render'):
            before = stage_identity(stage, self.config)
            config = deepcopy(self.config)
            config['stages']['scoring'] = True
            config['scoring'] = {'new': 'configuration'}
            self.assertEqual(stage_identity(stage, config), before)
            self.assertFalse(any('/scoring/' in name for name in stage_code_identity(stage)))

    def test_old_cache_envelope_is_not_a_candidate_and_tamper_still_fails(self):
        _, out = self.run_audio()
        doc = json.loads((out / 'render.json').read_bytes())
        key = fingerprint(doc)
        cache = self.root / 'cache' / 'render' / key
        manifest = json.loads((cache / 'cache_manifest.json').read_bytes())
        names = list(manifest['outputs'])
        self.assertTrue(verified_entry(cache, key, names))
        manifest['schema_version'] = 1
        (cache / 'cache_manifest.json').write_text(json.dumps(manifest))
        self.assertFalse(verified_entry(cache, key, names))
        runner, _ = self.run_audio()
        self.assertEqual(runner.cache_misses.get('render'), 1)
        (cache / 'rough_mix.wav').write_bytes(b'corrupt')
        self.assertFalse(verified_entry(cache, key, names))

    def test_manifest_schema_is_closed_and_legacy_is_explicit(self):
        from aimusic.audio.render_manifest import validate_render_manifest
        _, out = self.run_audio()
        doc = json.loads((out / 'render.json').read_bytes())
        for change in ({'schema': 'unknown'}, {'cache_hit': True}):
            bad = {**doc, **change}
            with self.assertRaises(ValueError):
                validate_render_manifest(bad)
        bad = deepcopy(doc)
        bad['effective_config']['scoring'] = {}
        with self.assertRaises(ValueError):
            validate_render_manifest(bad)
        bad = deepcopy(doc)
        bad['transformation']['renderer_midi_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            validate_render_manifest(bad)

    def test_scorer_source_and_shared_loader_changes_do_not_affect_owned_code(self):
        from aimusic.audio import stage_identity as module
        before = {stage: module.stage_code_identity(stage) for stage in module.STAGE_FILES}
        real_read = Path.read_text

        def scorer_edit(path, *args, **kwargs):
            text = real_read(path, *args, **kwargs)
            if path.name == 'config.py':
                text = text.replace('scoring_enabled = bool(stages.get("scoring", False))',
                                    'scoring_enabled = bool(stages.get("scoring", False))  # scorer-only change')
            return text

        with patch.object(Path, 'read_text', scorer_edit):
            self.assertEqual({stage: module.stage_code_identity(stage) for stage in module.STAGE_FILES}, before)
        real_digest = module.file_digest
        with patch.object(module, 'file_digest', side_effect=lambda path:
                          'b' * 64 if 'scoring' in path.parts else real_digest(path)):
            self.assertEqual({stage: module.stage_code_identity(stage) for stage in module.STAGE_FILES}, before)

    def test_legacy_full_config_review_remains_readable_but_never_cache_candidate(self):
        from dataclasses import replace
        from aimusic.audio.from_midi import from_midi
        from aimusic.audio.render.registry import file_digest
        from aimusic.audio.render_manifest import validate_render_manifest, LEGACY_RENDER_SCHEMA
        from aimusic.audio.review_admission import CandidateRequest, read_candidate
        from aimusic.audio.cache import output_digests
        config = deepcopy(self.config)
        config['stages']['expressivization'] = False
        runner = Orchestrator(config, self.root / 'cache')
        out = runner.run(from_midi(self.source), output_dir=self.root / 'legacy')
        manifest = json.loads((out / 'render.json').read_bytes())
        for field in ('schema', 'stage_identity_version', 'transformation'):
            manifest.pop(field)
        manifest['effective_config'].pop('schema')
        manifest['effective_config']['paths'] = {}
        manifest['effective_config']['stages'].update(
            analysis=True, prompts=False, restyle=False, scoring=False, mixmaster=False)
        manifest['effective_config']['scoring'] = {'weights': {'clap': .1}, 'floors': {}, 'role_overrides': {}}
        self.assertEqual(validate_render_manifest(manifest), LEGACY_RENDER_SCHEMA)
        with self.assertRaisesRegex(ValueError, 'legacy'):
            validate_render_manifest(manifest, allow_legacy=False)
        for path in (out / 'render.json', out / 'stems/render.json'):
            path.write_text(json.dumps(manifest))
        envelope_path = out / 'stems/cache_manifest.json'
        envelope = json.loads(envelope_path.read_bytes())
        names = list(envelope['outputs'])
        envelope.update(schema_version=1, key=fingerprint(manifest), fingerprint=manifest,
                        outputs=output_digests(out / 'stems', names))
        envelope_path.write_text(json.dumps(envelope))
        request = CandidateRequest('legacy', 'source.mid', 'imported_midi',
                                   {'midi_sha256': file_digest(self.source), 'input_kind': 'imported_midi'},
                                   file_digest(out / 'render.json'), 'simple', None,
                                   cache_manifest_sha256=file_digest(envelope_path))
        candidate = read_candidate(self.root, request)
        candidate.render.require_admitted()
        self.assertTrue(all(metric.state == 'unmeasured' for metric in candidate.render.metrics
                            if metric.name in ('rhythm_f_score', 'note_f1', 'CLAP', 'FAD')))
        self.assertFalse(verified_entry(out / 'stems', envelope['key'], names))
        envelope['schema_version'] = 2
        envelope_path.write_text(json.dumps(envelope))
        with self.assertRaisesRegex(ValueError, 'cache manifest'):
            read_candidate(self.root, replace(request, cache_manifest_sha256=file_digest(envelope_path)))

    def test_resigned_cache_render_document_cannot_claim_another_projection(self):
        from aimusic.audio.render.registry import file_digest
        _, out = self.run_audio()
        doc = json.loads((out / 'render.json').read_bytes())
        key = fingerprint(doc)
        cache = self.root / 'cache/render' / key
        doc['effective_config']['scoring'] = {'floor': .1}
        (cache / 'render.json').write_text(json.dumps(doc))
        envelope = json.loads((cache / 'cache_manifest.json').read_bytes())
        envelope['outputs']['render.json'] = file_digest(cache / 'render.json')
        (cache / 'cache_manifest.json').write_text(json.dumps(envelope))
        with self.assertRaisesRegex(ValueError, 'cached render manifest differs'):
            self.run_audio()
        self.assertFalse((self.root / f'out{self.count}' / 'render.json').exists())
        self.assertEqual(list((self.root / f'out{self.count}').rglob('*.wav')), [])

    def test_disabled_transformation_has_no_unused_config_or_receipt(self):
        config = deepcopy(self.config)
        config['stages']['expressivization'] = False
        _, cold = self.run_audio(config)
        config['groove'] = {'spec': {'velocity': {'accent_map_16': [.1] * 16}}, 'light_cleanup': True}
        runner, warm = self.run_audio(config)
        self.assertEqual(runner.cache_hits.get('render'), 1)
        doc = json.loads((warm / 'render.json').read_bytes())
        self.assertNotIn('groove', doc['effective_config'])
        self.assertEqual(doc['transformation']['kind'], 'none')
        self.assertEqual(doc['source']['midi_sha256'], doc['expressive_midi_sha256'])
        self.assertEqual((cold / 'render.json').read_bytes(), (warm / 'render.json').read_bytes())
        self.assertFalse((warm / 'audio.run.json').exists())
