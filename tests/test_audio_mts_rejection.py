"""Valid interchange must never be mistaken for a certified native MTS route."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.from_midi import from_midi
from aimusic.audio.orchestrator import Orchestrator
from aimusic.audio.render import fluidsynth_r, registry
from aimusic.theory.mts import decode_mts_bulk_dump, encode_mts_bulk_dump, edo_mts_bulk_dump
from tests.test_mts_midi_compatibility import render_case


class TestNativeMTSRejection(unittest.TestCase):
    def test_valid_mts_rejects_before_any_cache_transform_or_render(self):
        for backend in ('simple', 'portable', 'fluidsynth'):
            for fallback in (False, True):
                for imported in (False, True):
                    with self.subTest(backend=backend, fallback=fallback, imported=imported), \
                            tempfile.TemporaryDirectory() as tmp:
                        root = Path(tmp).resolve()
                        source = root / 'mts.mid'
                        original = render_case(19, 60, 'score', source)
                        # Independently establish that the supported interchange payload is valid.
                        dump = edo_mts_bulk_dump(19, 60)
                        self.assertEqual(decode_mts_bulk_dump(encode_mts_bulk_dump(dump)), dump)
                        asset = root / 'probe-only.sf2'
                        asset.write_bytes(b'probe only; no synthesizer reads this')
                        config = {'render': {'backend': backend, 'allow_simple_fallback': fallback},
                                  'paths': {'soundfont': str(asset)}}
                        runner = Orchestrator(config, root / 'cache')
                        context = from_midi(source) if imported else source
                        with patch.object(fluidsynth_r, 'load_binding'), \
                                patch.object(fluidsynth_r, 'versions', return_value=(('libfluidsynth', '2.6.2'),
                                                                                   ('pyfluidsynth', '1.3.4'))), \
                                patch.object(fluidsynth_r, 'render') as native, \
                                patch.object(registry, '_simple') as simple, \
                                patch('aimusic.audio.render.portable.render') as portable, \
                                patch('aimusic.audio.groove.apply.apply_groove') as groove, \
                                patch('aimusic.audio.orchestrator.cached_stage') as cache:
                            with self.assertRaisesRegex(registry.UnsupportedTuning, 'mts'):
                                runner.run(context, output_dir=root / 'out', scratch_parent=root)
                            for effect in (native, simple, portable, groove, cache):
                                effect.assert_not_called()
                        self.assertEqual(source.read_bytes(), original)
                        self.assertFalse(list((root / 'cache').rglob('*')))
                        self.assertFalse([p for p in (root / 'out').rglob('*') if p.is_file()])
                        self.assertEqual(runner.cache_hits, {})
                        self.assertEqual(runner.cache_misses, {})
