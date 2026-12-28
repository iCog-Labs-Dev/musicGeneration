"""A render cannot publish transformation provenance for different diff bytes."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.orchestrator import Orchestrator
from aimusic.audio.publication import PinnedOutput
from tests.test_audio_stems import _make_two_pianos_one_bass_midi


class TestTransformationIntegrity(unittest.TestCase):
    def exercise_mutation(self, warm, phase):
        from aimusic.audio import cache as cache_module, spine
        from aimusic.audio.render import stems
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = _make_two_pianos_one_bass_midi(root / 'source.mid')
            config = {'stages': {'analysis': True, 'expressivization': True},
                      'groove': {'spec': {}},
                      'render': {'backend': 'simple', 'sample_rate': 8000, 'allow_simple_fallback': True}}
            cache = root / 'cache'
            if warm:
                Orchestrator(config, cache).run(source, output_dir=root / 'cold')
            out = root / 'run'
            (out / 'stems').mkdir(parents=True)
            (out / 'keep.txt').write_bytes(b'root user file')
            (out / 'stems/keep.txt').write_bytes(b'stem user file')
            touched = []
            diff_name = 'source.expressive.mid.diff.json'

            def mutate(path):
                self.assertTrue(path.is_file())
                path.write_bytes(path.read_bytes() + b' ')
                touched.append(path)

            original_cached = Orchestrator._cached_stage

            def cached(runner, stage, identity, names, produce, **kwargs):
                if phase == 'cache_lookup' and stage == 'render':
                    # Identity has already captured diff_sha256.
                    captured = produce.__closure__
                    self.assertTrue(captured)
                    verify = kwargs['verify_inputs']
                    from inspect import getclosurevars
                    scratch = getclosurevars(verify).nonlocals['expressive_midi'].parent
                    mutate(scratch / diff_name)
                return original_cached(runner, stage, identity, names, produce, **kwargs)

            original_digests = cache_module.output_digests

            def digests(directory, names):
                result = original_digests(directory, names)
                if phase == 'cache_publication' and 'render.json' in names and not touched:
                    # After producer verification, before the cache envelope/rename.
                    candidates = list(directory.parents)
                    self.assertIn(cache / 'render', candidates)
                    # The render call retained the staged diff path below.
                    mutate(retained_diff[0])
                return result

            retained_diff = []
            original_render = stems.render_role_stems

            def render(midi, **kwargs):
                retained_diff.append(Path(midi).parent / diff_name)
                result = original_render(midi, **kwargs)
                if phase == 'cache_producer':
                    mutate(Path(midi).parent / diff_name)
                return result

            original_restore = spine.restored_entry

            @contextmanager
            def restore(entry, *args, **kwargs):
                with original_restore(entry, *args, **kwargs) as restored:
                    if phase == 'cache_restore' and entry.parent.name == 'render':
                        mutate(Path(kwargs['scratch_parent']) / diff_name)
                    yield restored

            original_stages = Orchestrator._run_stages

            def stages(runner, midi, scratch, *args):
                result = original_stages(runner, midi, scratch, *args)
                if phase == 'before_publication':
                    mutate(scratch / diff_name)
                elif phase == 'replaced_identity':
                    diff = scratch / diff_name
                    replacement = scratch / 'replacement.diff'
                    replacement.write_bytes(diff.read_bytes())
                    replacement.replace(diff)
                    touched.append(diff)
                return result

            original_publication = PinnedOutput.publication

            @contextmanager
            def publication(pinned, staging, names, **kwargs):
                with original_publication(pinned, staging, names, **kwargs) as owners:
                    if phase == 'root_copy' and pinned.path == out:
                        mutate(staging / diff_name)
                    if pinned.path == out / 'stems':
                        if phase == 'stems_copy':
                            mutate(staging.parent / diff_name)
                        elif phase == 'public_diff':
                            mutate(out / diff_name)
                        elif phase == 'public_manifest':
                            mutate(out / 'render.json')
                        elif phase == 'public_stem_manifest':
                            mutate(out / 'stems/render.json')
                    yield owners

            with patch.object(Orchestrator, '_cached_stage', cached), \
                    patch.object(stems, 'render_role_stems', render), \
                    patch.object(cache_module, 'output_digests', digests), \
                    patch.object(spine, 'restored_entry', restore), \
                    patch.object(Orchestrator, '_run_stages', stages), \
                    patch.object(PinnedOutput, 'publication', publication):
                with self.assertRaisesRegex(ValueError, 'changed|digest|identity'):
                    Orchestrator(config, cache).run(source, output_dir=out)
            self.assertEqual(len(touched), 1)
            remaining = {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob('*') if p.is_file()}
            self.assertEqual(remaining, {'keep.txt': b'root user file', 'stems/keep.txt': b'stem user file'})
            # A failure before cache completion cannot leave a successful render entry.
            if phase in ('cache_lookup', 'cache_producer', 'cache_publication') and not warm:
                self.assertEqual(list((cache / 'render').glob('*/cache_manifest.json')), [])
            # Previously valid entries may survive later publication failure, but
            # a fresh run must never publish the poisoned diff under their identity.
            clean = Orchestrator(config, cache).run(source, output_dir=root / 'clean')
            manifest = json.loads((clean / 'render.json').read_bytes())
            self.assertEqual(manifest['transformation']['diff_sha256'],
                             hashlib.sha256((clean / diff_name).read_bytes()).hexdigest())
            self.assertEqual((clean / 'render.json').read_bytes(), (clean / 'stems/render.json').read_bytes())

    def test_cold_mutation_rolls_back_run_and_preserves_unrelated_files(self):
        for phase in ('cache_lookup', 'cache_producer', 'cache_publication', 'cache_restore', 'before_publication',
                      'root_copy', 'stems_copy', 'public_diff', 'public_manifest', 'public_stem_manifest',
                      'replaced_identity'):
            with self.subTest(phase=phase):
                self.exercise_mutation(False, phase)

    def test_warm_mutation_rolls_back_run_and_preserves_unrelated_files(self):
        for phase in ('cache_lookup', 'cache_restore', 'before_publication', 'root_copy',
                      'stems_copy', 'public_diff', 'public_manifest', 'public_stem_manifest', 'replaced_identity'):
            with self.subTest(phase=phase):
                self.exercise_mutation(True, phase)
