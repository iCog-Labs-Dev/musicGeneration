"""REQ-07 trained artifact, preflight, inference, and public execution checks."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import subprocess
import sys
import unittest

from aimusic.core.config import StyleConfig
from aimusic.core.core_types import BeatState
from aimusic.core.vocab import build_default_vocabularies
from aimusic.ml.evaluate_prior import evaluate
from aimusic.ml.inference import BUILTIN_BUNDLE, describe_prior, load_trained_neural_prior
from aimusic.ml.symbolic_mlp import InferenceConfig
from aimusic.ml.symbolic_training import reference_examples
from aimusic.scoring.priors import NeuralPrior, NullPrior, PriorQuery, prior_logps


class TestSymbolicNeuralPrior(unittest.TestCase):
    def test_checkpoint_changes_expected_ranking_and_batch_matches_scalar(self):
        prior = load_trained_neural_prior(inference=InferenceConfig(dtype="float64", batch_size=2))
        self.assertIsInstance(prior, NeuralPrior)
        vocabs = prior.expected_vocabularies
        fixture = next(
            query for query in reference_examples(vocabs)
            if vocabs.chords.token_for_id(query.prev_state.chord_id).label == "G7"
            and vocabs.chords.token_for_id(query.next_state.chord_id).label == "Cmaj"
            and query.prev_state.key_id == 0
        )
        alternative = replace(fixture.next_state, chord_id=vocabs.chords.token_for_label("F#dim").id)
        expected = replace(fixture, target_streams=("chord",))
        unlikely = replace(expected, next_state=alternative)
        queries = (expected, unlikely, expected)
        scalar = tuple(prior.logp_query(query) for query in queries)
        self.assertEqual(scalar, prior_logps(prior, queries))
        self.assertGreater(scalar[0], scalar[1])
        self.assertEqual(prior_logps(NullPrior(), queries), (0.0, 0.0, 0.0))
        self.assertGreater(prior.model._distribution.cache_info().hits, 0)
        details = describe_prior(prior)
        self.assertEqual(details["mode"], "trained")
        self.assertEqual(details["inference"]["dtype"], "float64")
        self.assertEqual(set(details["artifact_hashes"]), {"manifest", "checkpoint", "tokenizer"})

    def test_order_vocabulary_edo_and_runtime_preflight(self):
        with self.assertRaisesRegex(ValueError, "12-EDO"):
            load_trained_neural_prior(edo=19)
        with self.assertRaisesRegex(ValueError, "memory_order=1"):
            load_trained_neural_prior(memory_order=2)
        with self.assertRaisesRegex(ValueError, "cpu"):
            InferenceConfig(device="cuda")
        with self.assertRaisesRegex(ValueError, "float32 or float64"):
            InferenceConfig(dtype="float16")
        with self.assertRaisesRegex(ValueError, "batch_size"):
            InferenceConfig(batch_size=0)
        vocabs = build_default_vocabularies(StyleConfig())
        chord_vocab = vocabs.chords
        mismatched = replace(chord_vocab, tokens=(
            replace(chord_vocab.tokens[0], label="different_chord"),
            *chord_vocab.tokens[1:],
        ))
        with self.assertRaisesRegex(ValueError, "chord token"):
            load_trained_neural_prior(vocabularies=replace(vocabs, chords=mismatched))

    def test_corrupt_version_streams_factorization_and_capabilities_fail_closed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "bundle"
            shutil.copytree(BUILTIN_BUNDLE, root)
            path = root / "manifest.json"
            original = json.loads(path.read_bytes())
            for changes, expected in (
                ({"manifest_version": 99}, "version"),
                ({"token_streams": ["chord"]}, "eight token streams"),
                ({"factorization_mode": "whole_state"}, "factorized"),
                ({"supports_batch_scoring": False}, "batch capability"),
                ({"memory_order": 0}, "memory_order"),
                ({"checkpoint_path": "../weights.npz"}, "inside the prior bundle"),
                ({"checkpoint_sha256": "bad"}, "SHA-256"),
                ({"tokenizer_sha256": "bad"}, "SHA-256"),
            ):
                with self.subTest(changes=changes):
                    path.write_text(json.dumps({**original, **changes}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, expected):
                        load_trained_neural_prior(root, inference=InferenceConfig(on_unavailable="neutral"))

    def test_tokenizer_crlf_checkout_preserves_digest_and_rejects_edits(self):
        original = describe_prior(load_trained_neural_prior())["artifact_hashes"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "bundle"
            shutil.copytree(BUILTIN_BUNDLE, root)
            path = root / "vocabularies.json"
            payload = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            path.write_bytes(payload)
            loaded = describe_prior(load_trained_neural_prior(root))["artifact_hashes"]
            self.assertEqual(loaded["tokenizer"], original["tokenizer"])

            edited = payload.replace(b'Cmaj', b'Xmaj', 1)
            self.assertNotEqual(edited, payload)
            path.write_bytes(edited)
            with self.assertRaisesRegex(ValueError, "SHA-256.*vocabularies.json"):
                load_trained_neural_prior(root)

    def test_missing_bundle_requires_explicit_fallback(self):
        with TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"
            with self.assertRaisesRegex(ValueError, "unavailable"):
                load_trained_neural_prior(missing)
            prior = load_trained_neural_prior(missing, inference=InferenceConfig(on_unavailable="neutral"))
        self.assertEqual(describe_prior(prior)["mode"], "unavailable_fallback")
        self.assertEqual(describe_prior(NullPrior())["mode"], "algorithmic_neutral")
        event = BeatState(0, 0, 0, 0, 0, 0, 0, 0)
        self.assertEqual(prior_logps(prior, (PriorQuery(event, event, 0),)), (0.0,))

    def test_executable_records_provenance_and_reports_incompatibility(self):
        with TemporaryDirectory() as tmp:
            opts = [sys.executable, "-m", "aimusic.app.cli", "generate", "--seed", "7",
                    "--beats", "4", "--prior-bundle", "builtin", "--out", tmp]
            process = subprocess.run(opts, capture_output=True, text=True, timeout=90)
            self.assertEqual(process.returncode, 0, process.stderr)
            artifact, = Path(tmp).glob("*_manifest.json")
            details = json.loads(artifact.read_bytes())["config"]["prior"]
            self.assertEqual(details["mode"], "trained")
            self.assertEqual(len(details["artifact_hashes"]["checkpoint"]), 64)
            invalid = subprocess.run([*opts, "--edo", "19"], capture_output=True, text=True, timeout=30)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("12-EDO", invalid.stderr)
            self.assertNotIn("Graph built", invalid.stderr)

    def test_offline_report_compares_neural_and_neutral_priors(self):
        report = evaluate(seeds=(7,))
        self.assertGreater(report["held_out_transitions"], 0)
        self.assertEqual(set(report["models"]), {"null", "neural"})
        for name, details in report["models"].items():
            with self.subTest(prior=name):
                self.assertLess(details["held_out"]["log_likelihood"], 0)
                run, = details["graph_runs"]
                self.assertTrue(run["bridge_converged"])
                self.assertGreater(run["retained_edges"], 0)
                self.assertGreaterEqual(run["tension_mae"], 0)
