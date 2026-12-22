"""REQ-07 trained artifact, preflight, inference, and public execution checks."""
from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import subprocess
import sys
import unittest

import mido
import numpy as np

from aimusic.core.config import StyleConfig
from aimusic.core.core_types import BeatState
from aimusic.core.vocab import build_default_vocabularies
from aimusic.ml.evaluate_prior import archive_queries, evaluate
from aimusic.ml.inference import BUILTIN_BUNDLE, checkpoint_digest, describe_prior, load_trained_neural_prior
from aimusic.ml.midi_archive import load_archive, song_partition, transition_windows
from aimusic.ml.symbolic_mlp import InferenceConfig
from aimusic.ml.symbolic_training import fit_token_pairs, reference_examples, token_pairs, write_bundle
from aimusic.planning.candidates import propose_groove_ids
from aimusic.planning.sections import PlanningSection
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

    def test_corpus_checkpoint_learns_beat_progression(self):
        bundle = "main_model"
        prior = load_trained_neural_prior(bundle, inference=InferenceConfig(batch_size=2, cache_size=0))
        self.assertIsInstance(prior, NeuralPrior)
        self.assertEqual(dict(prior.manifest.metadata)["training_source"], "prog_rock_jazz_fusion_v1.0.zip")
        meter = prior.expected_vocabularies.meters.token_for_label("4/4").id
        start = BeatState(meter, 0, 0, 0, 0, 0, 0, 0)
        for position in range(4):
            source = replace(start, beat_in_bar=position)
            correct = PriorQuery(source, replace(start, beat_in_bar=(position + 1) % 4), position,
                                 target_streams=("beat_position",))
            repeated = replace(correct, next_state=source)
            queries = (correct, repeated, correct)
            scores = prior_logps(prior, queries)
            self.assertGreater(scores[0], scores[1])
            self.assertEqual(scores, tuple(prior.logp_query(q) for q in queries))
        chords = prior.expected_vocabularies.chords
        for current, other in (("Cmaj", "Dmaj"), ("Dmaj", "Cmaj")):
            chord = chords.token_for_label(current)
            source = replace(start, key_id=chord.root_pc, chord_id=chord.id)
            repeat = PriorQuery(source, source, 0, target_streams=("chord",))
            change = replace(repeat, next_state=replace(source, chord_id=chords.token_for_label(other).id))
            self.assertGreater(prior.logp_query(repeat), prior.logp_query(change))
        with self.assertRaisesRegex(ValueError, "12-EDO"):
            load_trained_neural_prior(bundle, edo=19)

    def test_second_order_history_resets_at_gaps_and_scores_in_batches(self):
        model = load_trained_neural_prior("prog_rock_jazz_fusion_order2_epoch24", memory_order=2)
        vocab = model.expected_vocabularies
        meter = vocab.meters.token_for_label("4/4").id
        tokens = np.array([[meter, i % 4, 0, 0, 0, 0, 0, 0] for i in range(7)], dtype=np.int32)
        indices = np.array([0, 1, 2, 4, 5, 6, 7])
        windows, times = transition_windows(tokens, indices, 2)
        pairs, times_one = transition_windows(tokens, indices, 1)
        np.testing.assert_array_equal(times, times_one)
        np.testing.assert_array_equal(pairs, windows[:, -2:])
        self.assertEqual(times.tolist(), [0, 1, 4, 5, 6])
        self.assertEqual(windows[:, 0, 0].tolist(), [-1, meter, -1, meter, meter])
        queries = archive_queries(windows, times, 2)
        batched = prior_logps(model, queries)
        np.testing.assert_allclose(batched, [model.logp_query(q) for q in queries], atol=1e-6)
        altered = windows.copy()
        altered[1, 0, 1] = 3
        alternate = archive_queries(altered[1:2], times[1:2], 2)[0]
        self.assertNotAlmostEqual(model.logp_query(alternate), batched[1], places=5)
        with self.assertRaisesRegex(ValueError, "memory_order"):
            load_trained_neural_prior("prog_rock_jazz_fusion_order2_epoch24", memory_order=1)

    def test_resume_uses_verified_parent_parameters_and_records_lineage(self):
        child = load_trained_neural_prior("prog_rock_jazz_fusion_v1_epoch24")
        metadata = dict(child.manifest.metadata)
        self.assertEqual(metadata["parent_checkpoint_sha256"], "28b0a1fe4100322228dffc5ca7e5d152ec565a6e9bfae8b38a6d8bb90bf4c44c")
        self.assertEqual(checkpoint_digest(child), checkpoint_digest(load_trained_neural_prior("main_model")))
        self.assertEqual(int(metadata["epochs"]), int(metadata["parent_epochs"]) + int(metadata["stage_epochs"]))
        # With a negligible update, every array should agree with the saved checkpoint.
        vocab = child.expected_vocabularies
        pairs = token_pairs(reference_examples(vocab)[:4])
        original = child.model.training_parameters()
        fitted = fit_token_pairs(pairs, vocab, initial_model=child.model, learning_rate=1e-14,
                                 epochs=1, batch_size=2, seed=29)
        for name, values in original.items():
            np.testing.assert_allclose(fitted[name], values, atol=1e-12)
            np.testing.assert_array_equal(child.model.training_parameters()[name], values)

    def test_song_partition_groups_numbered_versions_and_covers(self):
        names = ("jazz_Chick Corea - Spain.mid", "jazz_Chick Corea - Spain.2.mid", "prog_Other - Spain_1.mid")
        self.assertEqual(len({song_partition(name) for name in names}), 1)

    def test_archive_excludes_gaps_and_identical_content_across_partitions(self):
        vocab = build_default_vocabularies(StyleConfig())
        names = [f"artist - piece{i}.mid" for i in range(30)]
        train = next(n for n in names if song_partition(n) == "train")
        heldout = next(n for n in names if song_partition(n) == "heldout")

        def passage(note):
            midi = mido.MidiFile(ticks_per_beat=96)
            track = midi.add_track()
            for delta in (0, 96, 2 * 96, 96):
                track.append(mido.Message("note_on", note=note, velocity=64, time=delta))
            payload = BytesIO()
            midi.save(file=payload)
            return payload.getvalue()

        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "corpus.zip"
            with ZipFile(archive, "w") as z:
                z.writestr(train, passage(60))
                z.writestr(heldout, passage(64))
                z.writestr("unreadable.mid", b"broken")
            corpus = load_archive(archive, vocab)
            self.assertEqual(corpus.training.shape, (2, 2, 8))
            self.assertEqual(corpus.heldout.shape, (2, 2, 8))
            np.testing.assert_array_equal(corpus.heldout_times, [0, 3])
            self.assertEqual(sum("excluded" in row for row in corpus.files), 1)
            with ZipFile(archive, "w") as z:
                z.writestr(train, passage(60))
                z.writestr(heldout, passage(60))
            with self.assertRaisesRegex(ValueError, "Identical MIDI"):
                load_archive(archive, vocab)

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
                    "--beats", "4", "--out", tmp]
            process = subprocess.run(opts, capture_output=True, text=True, timeout=90)
            self.assertEqual(process.returncode, 0, process.stderr)
            artifact, = Path(tmp).glob("*_manifest.json")
            config = json.loads(artifact.read_bytes())["config"]
            self.assertEqual(config["prior_bundle"], "main_model")
            details = config["prior"]
            self.assertEqual(details["mode"], "trained")
            self.assertEqual(details["training_metadata"]["training_source"], "prog_rock_jazz_fusion_v1.0.zip")
            self.assertEqual(details["artifact_hashes"]["checkpoint"], checkpoint_digest(load_trained_neural_prior("main_model")))
            invalid = subprocess.run([*opts, "--prior-bundle", "main_model", "--edo", "19"], capture_output=True, text=True, timeout=30)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("12-EDO", invalid.stderr)
            self.assertNotIn("Graph built", invalid.stderr)

    def test_offline_report_compares_neural_and_neutral_priors(self):
        with TemporaryDirectory() as tmp:
            write_bundle(Path(tmp), epochs=1)
            report = evaluate(Path(tmp), reference_split=True, seeds=(7,))
        self.assertGreater(report["held_out_transitions"], 0)
        self.assertEqual(set(report["models"]), {"null", "neural"})
        for name, details in report["models"].items():
            with self.subTest(prior=name):
                self.assertLess(details["held_out"]["log_likelihood"], 0)
                run, = details["graph_runs"]
                self.assertTrue(run["bridge_converged"])
                self.assertGreater(run["retained_edges"], 0)
                self.assertGreaterEqual(run["tension_mae"], 0)

    def test_evaluator_requires_an_explicit_corpus(self):
        with self.assertRaisesRegex(ValueError, "--midi-zip"):
            evaluate()
        with self.assertRaisesRegex(ValueError, "--midi-zip"):
            evaluate("main_model", reference_split=True)
        process = subprocess.run([sys.executable, "-m", "aimusic.ml.evaluate_prior"],
                                 capture_output=True, text=True, timeout=30)
        self.assertEqual(process.returncode, 2)
        self.assertIn("--midi-zip", process.stderr)
        self.assertIn("required", process.stderr)

    def test_section_groove_preference_respects_requested_families(self):
        vocab = load_trained_neural_prior().expected_vocabularies
        allowed = tuple(g.id for g in vocab.grooves if g.family == "straight")
        state = BeatState(0, 0, 0, 0, 0, 0, 0, allowed[0])
        section = PlanningSection(name="B", start_time=0, end_time=4, boundary_level=2, groove_family="syncopated")
        proposals = propose_groove_ids(state, 2, state.role_id, vocab, section, allowed_families=("straight",))
        self.assertEqual(proposals, allowed)

    def test_default_vocabulary_is_shared_by_trained_and_neutral_runs(self):
        vocab = load_trained_neural_prior().expected_vocabularies
        meter_id = vocab.meters.token_for_label("5/4").id
        allowed = {g.id for g in vocab.grooves if g.family == "straight"}
        with TemporaryDirectory() as tmp:
            for flag, mode in (("--prior", "trained"), ("--no-prior", "algorithmic_neutral")):
                with self.subTest(flag=flag):
                    out = Path(tmp) / mode
                    subprocess.run([sys.executable, "-m", "aimusic.app.cli", "generate", "--meter", "5/4",
                                    "--beats", "5", "--groove-family", "straight", flag, "--out", str(out)],
                                   check=True, capture_output=True, text=True, timeout=90)
                    config = json.loads(next(out.glob("*_manifest.json")).read_bytes())["config"]
                    self.assertEqual((config["prior_bundle"], config["prior"]["mode"]), ("main_model", mode))
                    path = next(out.rglob("beatstates.jsonl"))
                    beats = [json.loads(line) for line in path.read_text().splitlines()]
                    self.assertTrue(beats)
                    self.assertEqual({b["meter_id"] for b in beats}, {meter_id})
                    self.assertTrue(all(b["groove_id"] in allowed for b in beats))
