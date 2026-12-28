"""Execution receipts are bounded, immutable and separate from cached evidence."""
from dataclasses import replace
import tempfile
from pathlib import Path
import unittest


class TestAudioRunReceipt(unittest.TestCase):
    def test_current_config_and_observations_round_trip_without_claiming_scores(self):
        from aimusic.audio.run_receipt import AudioRunReceipt, build_run_receipt
        from aimusic.audio.review_bundle import FileRef
        render = FileRef('render.json', 'a' * 64, 42)
        cold = build_run_receipt({'stages': {'scoring': False}, 'scoring': {'floor': .85}},
                                 statuses={'analysis': 'passed', 'expressivization': 'passed', 'render': 'passed'},
                                 cache_hits={}, cache_misses={'render': 1}, render=render)
        warm = replace(cold, cache_hits={'render': 1}, cache_misses={}, scoring_config={'floor': .9})
        self.assertNotEqual(cold.digest, warm.digest)
        self.assertEqual(cold.render, warm.render)
        self.assertEqual(cold.score_references, ())
        self.assertEqual(AudioRunReceipt.from_bytes(cold.to_bytes()), cold)
        with self.assertRaises(TypeError):
            cold.scoring_config['floor'] = 1

    def test_bounds_malformed_states_and_false_success_fail_closed(self):
        from aimusic.audio.run_receipt import build_run_receipt, AudioRunReceipt, MAX_RECEIPT_BYTES
        receipt = build_run_receipt({'stages': {'analysis': False, 'expressivization': False, 'render': False}},
                                    statuses={}, cache_hits={}, cache_misses={}, render=None)
        for change in ({'statuses': {'render': 'passed'}}, {'cache_hits': {'scoring': True}},
                       {'cache_hits': {'render': -1}}, {'scoring_config': {'x': 'x' * MAX_RECEIPT_BYTES}},
                       {'schema': 'unknown'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(receipt, **change)
        with self.assertRaises(ValueError):
            AudioRunReceipt.from_bytes(b' ' * (MAX_RECEIPT_BYTES + 1))
        with self.assertRaises(ValueError):
            build_run_receipt({'stages': {'scoring': True}}, statuses={'scoring': 'passed'},
                              cache_hits={}, cache_misses={}, render=None)

    def test_create_only_publication_binds_artifacts_and_rolls_back(self):
        from aimusic.audio.run_receipt import build_run_receipt, publish_run_receipt
        from aimusic.audio.review_bundle import FileRef
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / 'render.json').write_bytes(b'{}')
            reference = FileRef('render.json', hashlib.sha256(b'{}').hexdigest(), 2)
            receipt = build_run_receipt({'stages': {'analysis': False, 'expressivization': False}},
                                        statuses={'render': 'passed'}, cache_hits={}, cache_misses={'render': 1},
                                        render=reference)
            publish_run_receipt(root, receipt)
            with self.assertRaises(FileExistsError):
                publish_run_receipt(root, receipt)
            (root / 'audio.run.json').unlink()
            (root / 'render.json').write_bytes(b'bad')
            with self.assertRaises(ValueError):
                publish_run_receipt(root, receipt)
            self.assertFalse((root / 'audio.run.json').exists())
