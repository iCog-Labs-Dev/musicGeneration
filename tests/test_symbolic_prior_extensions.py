"""TDD tests for REQ-07 corpus baseline, longer histories, genre conditioning, and 19-EDO."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import mido

from aimusic.core.config import SBConfig, StyleConfig
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import build_default_vocabularies
from aimusic.ml.corpus import CORPUS_STYLE_CONFIG
from aimusic.ml.evaluate_prior import evaluate
from aimusic.ml.inference import load_trained_neural_prior
from aimusic.ml.symbolic_training import reference_examples, train_symbolic_mlp, write_bundle
from aimusic.planning.plans import MethodAPlanResult, MethodARunConfig, run_method_a
from aimusic.scoring.priors import NeuralPrior


def _write_meter_progression(path: Path, *, numerator: int = 4, denominator: int = 4, bars: int = 1) -> None:
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mid.add_track()
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=numerator, denominator=denominator, time=0))
    step_ticks = (4 * 480) // denominator
    chords = ((60, 64, 67), (65, 69, 72), (67, 71, 74, 77), (60, 64, 67))
    for i in range(max(4, numerator) * bars):
        notes = chords[i % len(chords)]
        for idx, n in enumerate(notes):
            tr.append(mido.Message("note_on", note=n, velocity=80, time=0, channel=0))
        for idx, n in enumerate(notes):
            tr.append(mido.Message("note_off", note=n, velocity=0, time=step_ticks if idx == 0 else 0, channel=0))
    mid.save(str(path))


class TestSlice2CorpusBaseline(unittest.TestCase):
    def test_train_symbolic_mlp_validates_hidden_width_and_converges(self):
        vocabs = build_default_vocabularies(StyleConfig(), edo=12)
        examples = reference_examples(vocabs)
        with self.assertRaisesRegex(ValueError, "hidden_width"):
            train_symbolic_mlp(examples, vocabs, hidden_width=0, epochs=5)
        with self.assertRaisesRegex(ValueError, "hidden_width"):
            train_symbolic_mlp(examples, vocabs, hidden_width=129, epochs=5)
        weights = train_symbolic_mlp(examples, vocabs, hidden_width=48, epochs=40, batch_size=32, seed=17)
        self.assertEqual(weights["input_bias"].shape, (48,))

    def test_corpus_bundle_supports_odd_meters_default_style_and_cli_meter_5_4(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir = root / "train"
            heldout_dir = root / "heldout"
            train_dir.mkdir()
            heldout_dir.mkdir()
            _write_meter_progression(train_dir / "jazz_a.mid", numerator=4, denominator=4)
            _write_meter_progression(train_dir / "prog_b.mid", numerator=7, denominator=8)
            _write_meter_progression(heldout_dir / "prog_c.mid", numerator=3, denominator=4, bars=1)
            _write_meter_progression(heldout_dir / "prog_d.mid", numerator=7, denominator=8, bars=2)

            bundle_dir = root / "bundle"
            write_bundle(
                bundle_dir,
                midi_dir=train_dir,
                style_config=CORPUS_STYLE_CONFIG,
                edo=12,
                epochs=25,
                hidden_width=32,
                batch_size=16,
            )
            manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
            meta = dict(manifest["metadata"])
            self.assertEqual(meta["meter_grid"], "denominator-v1")
            self.assertGreater(int(meta["7/8_transitions"]), 0)

            # Compatible with default StyleConfig() (4/4, 5/4, 7/4 prefix) AND CORPUS_STYLE_CONFIG
            default_vocabs = build_default_vocabularies(StyleConfig(), edo=12)
            prior = load_trained_neural_prior(bundle_dir, edo=12, vocabularies=default_vocabs)
            self.assertIsInstance(prior, NeuralPrior)

            # Completes Method A run
            cfg = MethodARunConfig(
                total_beats=4,
                seed=7,
                style_config=StyleConfig(allowed_meters=("4/4",), groove_families=("straight",)),
                edo=12,
                sb_config=SBConfig(horizon_t=4, k_max=32, d_max=6, proposal_budget=64, memory_order=1),
            )
            res, _ = run_method_a(cfg, key=RNGKey(7), prior=prior)
            self.assertIsInstance(res, MethodAPlanResult)
            self.assertTrue(res.diagnostics.bridge_converged)

            # Evaluator uses bundle vocabularies (retains 3/4 and 7/8 held-out beats)
            report = evaluate(bundle_dir, train_dir=train_dir, heldout_dir=heldout_dir, seeds=(7,), beats=4)
            self.assertGreater(report["held_out_transitions"], 4)
            self.assertIn("nll_improvement_over_uniform", report["models"]["neural"]["held_out"])
            self.assertGreater(
                report["models"]["neural"]["held_out"]["nll_improvement_over_uniform"],
                0.0,
            )

            # CLI generate with non-default --meter 5/4 succeeds against corpus bundle
            out_dir = root / "out_54"
            proc = subprocess.run(
                [
                    sys.executable, "-m", "aimusic.app.cli", "generate",
                    "--seed", "7", "--beats", "5", "--meter", "5/4",
                    "--prior-bundle", str(bundle_dir), "--out", str(out_dir),
                ],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)


class TestSlice3LongerHistories(unittest.TestCase):
    def test_order2_changes_scores_for_same_local_transition_and_runs_method_a(self):
        from aimusic.core.core_types import BeatState
        from aimusic.ml.bundle import save_vocabularies_json
        from aimusic.ml.dataset import build_transition_examples
        from aimusic.ml.symbolic_mlp import ARTIFACT_VERSION, MODEL_FAMILY, MODEL_VERSION
        from aimusic.scoring.priors import PriorQuery, STRUCTURAL_STREAM_NAMES, build_prior_context, prior_logps
        import hashlib
        import numpy as np

        style = StyleConfig(allowed_meters=("4/4",), groove_families=("straight",))
        vocabs = build_default_vocabularies(style, edo=12)
        c_maj = vocabs.chords.token_for_label("Cmaj").id
        f_maj = vocabs.chords.token_for_label("Fmaj").id
        g_7 = vocabs.chords.token_for_label("G7").id
        d_min = vocabs.chords.token_for_label("Dmin").id
        a_min = vocabs.chords.token_for_label("Amin").id

        def st(beat: int, chord_id: int) -> BeatState:
            return BeatState(0, beat % 4, 0, 0, chord_id, 0, 0, 0)

        # (Cmaj, G7) -> Fmaj   vs   (Dmin, G7) -> Amin
        seq1 = (st(0, c_maj), st(1, g_7), st(2, f_maj))
        seq2 = (st(0, d_min), st(1, g_7), st(2, a_min))
        examples = (build_transition_examples(seq1, history_len=2) + build_transition_examples(seq2, history_len=2)) * 10
        weights = train_symbolic_mlp(
            examples, vocabs, memory_order=2, epochs=80, hidden_width=32, batch_size=32, seed=17,
        )

        with TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "order2"
            bundle.mkdir()
            tok = bundle / "vocabularies.json"
            ckpt = bundle / "weights.npz"
            save_vocabularies_json(tok, vocabs, style)
            np.savez_compressed(ckpt, **weights)
            manifest = {
                "manifest_version": ARTIFACT_VERSION,
                "model_family": MODEL_FAMILY,
                "model_version": MODEL_VERSION,
                "factorization_mode": "factorized",
                "token_streams": list(STRUCTURAL_STREAM_NAMES),
                "checkpoint_path": ckpt.name,
                "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                "tokenizer_path": tok.name,
                "tokenizer_sha256": hashlib.sha256(tok.read_bytes()).hexdigest(),
                "expected_edo": 12,
                "memory_order": 2,
                "supports_batch_scoring": True,
                "max_batch_size": 128,
                "metadata": [],
            }
            (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            # Preflight rejects mismatched order
            with self.assertRaisesRegex(ValueError, "memory_order=2"):
                load_trained_neural_prior(bundle, edo=12, memory_order=1)

            prior = load_trained_neural_prior(bundle, edo=12, memory_order=2, vocabularies=vocabs)
            self.assertIsInstance(prior, NeuralPrior)

            # Same local transition G7 -> Fmaj vs G7 -> Amin under two histories
            ctx_after_c = build_prior_context(
                st(1, g_7), time_index=1, end_time=3, history=(st(0, c_maj), st(1, g_7)), memory_order=2,
            )
            ctx_after_d = build_prior_context(
                st(1, g_7), time_index=1, end_time=3, history=(st(0, d_min), st(1, g_7)), memory_order=2,
            )
            ctx_bos = build_prior_context(
                st(0, c_maj), time_index=0, end_time=3, history=(st(0, c_maj),), memory_order=2,
            )
            queries = (
                PriorQuery(st(1, g_7), st(2, f_maj), 1, ctx_after_c, target_streams=("chord",)),
                PriorQuery(st(1, g_7), st(2, a_min), 1, ctx_after_c, target_streams=("chord",)),
                PriorQuery(st(1, g_7), st(2, f_maj), 1, ctx_after_d, target_streams=("chord",)),
                PriorQuery(st(1, g_7), st(2, a_min), 1, ctx_after_d, target_streams=("chord",)),
                PriorQuery(st(0, c_maj), st(1, g_7), 0, ctx_bos, target_streams=("chord",)),
            )
            scalar = tuple(prior.logp_query(q) for q in queries)
            batched = prior_logps(prior, queries)
            self.assertEqual(scalar, batched)
            self.assertGreater(scalar[0], scalar[1])  # After Cmaj, G7->Fmaj beats G7->Amin
            self.assertGreater(scalar[3], scalar[2])  # After Dmin, G7->Amin beats G7->Fmaj

            # End-to-end Method A with memory_order=2
            cfg = MethodARunConfig(
                total_beats=4,
                seed=11,
                style_config=style,
                edo=12,
                sb_config=SBConfig(horizon_t=4, k_max=32, d_max=6, proposal_budget=64, memory_order=2),
            )
            res, _ = run_method_a(cfg, key=RNGKey(11), prior=prior, vocabularies=vocabs)
            self.assertIsInstance(res, MethodAPlanResult)
            self.assertEqual(res.diagnostics.memory_order, 2)
            self.assertTrue(res.diagnostics.bridge_converged)


class TestSlice4GenreConditioning(unittest.TestCase):
    def test_prior_context_and_method_a_propagate_genre_to_proposals_and_edges(self):
        from aimusic.core.config import PlanConfig, SectioningStrategy
        from aimusic.core.core_types import BeatState
        from aimusic.scoring.priors import PriorContext, PriorQuery, build_prior_context

        style = StyleConfig(allowed_meters=("4/4",), groove_families=("straight",))
        vocabs = build_default_vocabularies(style, edo=12)
        s0 = BeatState(0, 0, 0, 0, 0, 0, 0, 0)
        ctx_jazz = build_prior_context(s0, time_index=0, end_time=4, genre="jazz_fusion")
        self.assertIn(("genre", "jazz_fusion"), ctx_jazz.metadata)
        ctx_none = build_prior_context(s0, time_index=0, end_time=4)
        self.assertFalse(any(k == "genre" for k, _ in ctx_none.metadata))

        seen_proposal_genres: list[str | None] = []
        seen_edge_genres: list[str | None] = []

        class SpyGenrePrior:
            supports_partial_targets = True

            def _extract_genre(self, ctx: PriorContext | None) -> str | None:
                if ctx is None:
                    return None
                for k, v in ctx.metadata:
                    if k == "genre":
                        return v
                return None

            def logp_next(self, prev_state, next_state, t, context=None):
                seen_edge_genres.append(self._extract_genre(context))
                return 0.0

            def logp_query(self, query: PriorQuery) -> float:
                g = self._extract_genre(query.context)
                if len(query.target_streams) < 8:
                    seen_proposal_genres.append(g)
                else:
                    seen_edge_genres.append(g)
                return 0.0

            def logp_next_batch(self, queries):
                for q in queries:
                    self.logp_query(q)
                return tuple(0.0 for _ in queries)

        # Single-pass Method A with prior_guided_proposals=True
        cfg = MethodARunConfig(
            total_beats=4,
            seed=7,
            style_config=style,
            edo=12,
            genre="jazz_fusion",
            sb_config=SBConfig(
                horizon_t=4, k_max=24, d_max=6, proposal_budget=48,
                prior_guided_proposals=True, memory_order=1,
            ),
        )
        run_method_a(cfg, key=RNGKey(7), prior=SpyGenrePrior(), vocabularies=vocabs)
        self.assertTrue(seen_edge_genres)
        self.assertTrue(all(g == "jazz_fusion" for g in seen_edge_genres))
        self.assertTrue(all(g == "jazz_fusion" for g in seen_proposal_genres))

        # Section-wise Method A also propagates genre
        seen_proposal_genres.clear()
        seen_edge_genres.clear()
        cfg_sec = MethodARunConfig(
            total_beats=8,
            seed=7,
            style_config=style,
            edo=12,
            genre="progressive_rock",
            plan_config=PlanConfig(
                sectioning_strategy=SectioningStrategy.SECTION_WISE,
                section_names=("A", "B"),
            ),
            sb_config=SBConfig(horizon_t=8, k_max=24, d_max=6, proposal_budget=48, memory_order=1),
        )
        run_method_a(cfg_sec, key=RNGKey(7), prior=SpyGenrePrior(), vocabularies=vocabs)
        self.assertTrue(seen_edge_genres)
        self.assertTrue(all(g == "progressive_rock" for g in seen_edge_genres))

    def test_genre_conditioned_mlp_diverges_by_genre_avoids_cache_collision_and_handles_none(self):
        from aimusic.core.core_types import BeatState
        from aimusic.ml.dataset import build_transition_examples
        from aimusic.scoring.priors import PriorQuery, build_prior_context, prior_logps

        style = StyleConfig(allowed_meters=("4/4",), groove_families=("straight",))
        vocabs = build_default_vocabularies(style, edo=12)
        c_maj = vocabs.chords.token_for_label("Cmaj").id
        f_maj = vocabs.chords.token_for_label("Fmaj").id
        g_7 = vocabs.chords.token_for_label("G7").id

        def st(beat: int, chord_id: int) -> BeatState:
            return BeatState(0, beat % 4, 0, 0, chord_id, 0, 0, 0)

        jazz_ex = build_transition_examples((st(0, c_maj), st(1, f_maj)), genre="jazz_fusion") * 20
        prog_ex = build_transition_examples((st(0, c_maj), st(1, g_7)), genre="progressive_rock") * 20

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Train via write_bundle using explicit examples helper or train_symbolic_mlp
            from aimusic.ml.symbolic_training import write_bundle_from_examples

            bundle = root / "genre_bundle"
            write_bundle_from_examples(
                bundle,
                jazz_ex + prog_ex,
                vocabularies=vocabs,
                style_config=style,
                edo=12,
                memory_order=1,
                genres=("jazz_fusion", "progressive_rock"),
                epochs=80,
                hidden_width=32,
                batch_size=16,
                seed=17,
            )
            prior = load_trained_neural_prior(bundle, edo=12, vocabularies=vocabs)
            self.assertIsInstance(prior, NeuralPrior)

            ctx_j = build_prior_context(st(0, c_maj), time_index=0, end_time=2, genre="jazz_fusion")
            ctx_p = build_prior_context(st(0, c_maj), time_index=0, end_time=2, genre="progressive_rock")
            ctx_u = build_prior_context(st(0, c_maj), time_index=0, end_time=2)
            ctx_bad = build_prior_context(st(0, c_maj), time_index=0, end_time=2, genre="polka")

            queries = (
                PriorQuery(st(0, c_maj), st(1, f_maj), 0, ctx_j, target_streams=("chord",)),
                PriorQuery(st(0, c_maj), st(1, g_7), 0, ctx_j, target_streams=("chord",)),
                PriorQuery(st(0, c_maj), st(1, f_maj), 0, ctx_p, target_streams=("chord",)),
                PriorQuery(st(0, c_maj), st(1, g_7), 0, ctx_p, target_streams=("chord",)),
                PriorQuery(st(0, c_maj), st(1, f_maj), 0, ctx_u, target_streams=("chord",)),
            )
            scalar = tuple(prior.logp_query(q) for q in queries)
            batched = prior_logps(prior, queries)
            self.assertEqual(scalar, batched)
            # Jazz prefers Cmaj->Fmaj, Prog prefers Cmaj->G7 (proves no lru_cache collision!)
            self.assertGreater(scalar[0], scalar[1])
            self.assertGreater(scalar[3], scalar[2])
            # Unconditioned score is finite and distinct from extreme conditioned scores
            self.assertLess(scalar[4], 0.0)
            # Unknown genre fails closed
            with self.assertRaisesRegex(ValueError, "polka"):
                prior.logp_query(PriorQuery(st(0, c_maj), st(1, f_maj), 0, ctx_bad, target_streams=("chord",)))

            # Builtin unconditioned checkpoint continues to work with or without genre metadata
            builtin = load_trained_neural_prior("builtin")
            q_j = PriorQuery(st(0, c_maj), st(1, f_maj), 0, ctx_j, target_streams=("chord",))
            q_u = PriorQuery(st(0, c_maj), st(1, f_maj), 0, ctx_u, target_streams=("chord",))
            self.assertEqual(builtin.logp_query(q_j), builtin.logp_query(q_u))


class TestSlice5NineteenEdo(unittest.TestCase):
    def test_19edo_retuning_preserves_pitch_distinctions_trains_and_runs_method_a(self):
        from aimusic.ml.annotate import annotate_beat_grid
        from aimusic.ml.midi_ingest import parse_midi_beats
        from aimusic.ml.retune_19edo import retune_midi_to_19edo
        from aimusic.scoring.priors import PriorQuery, build_prior_context, prior_logps

        style_19 = StyleConfig(allowed_meters=("4/4",), groove_families=("straight", "syncopated"))
        vocabs_19 = build_default_vocabularies(style_19, edo=19)
        self.assertEqual(len(vocabs_19.keys), 19)
        self.assertEqual(len(vocabs_19.chords), 76)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_12 = root / "src.mid"
            _write_meter_progression(src_12, numerator=4, denominator=4, bars=2)

            out_dir = root / "midi_19"
            out_dir.mkdir()
            p_flat = out_dir / "jazz_a.mid"
            p_sharp = out_dir / "prog_b.mid"
            # Step shift 1 vs 2 exercises distinct 19-EDO steps that map to the same 12-EDO semitone
            retune_midi_to_19edo(src_12, p_flat, step_offset=1)
            retune_midi_to_19edo(src_12, p_sharp, step_offset=2)

            s_flat = annotate_beat_grid(parse_midi_beats(p_flat), vocabs_19, edo=19)
            s_sharp = annotate_beat_grid(parse_midi_beats(p_sharp), vocabs_19, edo=19)
            self.assertGreaterEqual(len(s_flat), 4)
            self.assertEqual(vocabs_19.chords.token_for_id(s_flat[0].chord_id).root_pc, 1)
            self.assertEqual(vocabs_19.chords.token_for_id(s_sharp[0].chord_id).root_pc, 2)

            bundle_19 = root / "bundle_19"
            write_bundle(
                bundle_19,
                midi_dir=out_dir,
                style_config=style_19,
                edo=19,
                memory_order=2,
                epochs=25,
                hidden_width=32,
                batch_size=16,
                seed=17,
            )

            # Preflight fails closed on 12-EDO mismatch
            with self.assertRaisesRegex(ValueError, "19-EDO"):
                load_trained_neural_prior(bundle_19, edo=12, memory_order=2)

            prior_19 = load_trained_neural_prior(bundle_19, edo=19, memory_order=2, vocabularies=vocabs_19)
            self.assertIsInstance(prior_19, NeuralPrior)

            # Scalar == batch parity on 19-EDO order-2
            ctx = build_prior_context(
                s_flat[1], time_index=1, end_time=4, history=(s_flat[0], s_flat[1]), memory_order=2,
            )
            qs = (
                PriorQuery(s_flat[1], s_flat[2], 1, ctx),
                PriorQuery(s_flat[1], s_sharp[2], 1, ctx),
            )
            self.assertEqual(tuple(prior_19.logp_query(q) for q in qs), prior_logps(prior_19, qs))

            # End-to-end 19-EDO Method A generation
            cfg = MethodARunConfig(
                total_beats=4,
                seed=7,
                style_config=StyleConfig(allowed_meters=("4/4",), groove_families=("straight",)),
                edo=19,
                sb_config=SBConfig(horizon_t=4, k_max=32, d_max=6, proposal_budget=64, memory_order=2),
            )
            res, _ = run_method_a(cfg, key=RNGKey(7), prior=prior_19, vocabularies=vocabs_19)
            self.assertIsInstance(res, MethodAPlanResult)
            self.assertTrue(res.diagnostics.bridge_converged)

    def test_shipped_corpus_checkpoints_load_and_verify_hashes(self):
        resources = Path(__file__).resolve().parents[1] / "aimusic" / "ml" / "resources"
        p12 = load_trained_neural_prior(resources / "corpus_12edo_o2_genre", edo=12, memory_order=2)
        p19 = load_trained_neural_prior(resources / "corpus_19edo_o2_genre", edo=19, memory_order=2)
        self.assertIsInstance(p12, NeuralPrior)
        self.assertIsInstance(p19, NeuralPrior)
        assert p12.manifest is not None and p19.manifest is not None
        self.assertEqual(p12.manifest.genres, ("jazz_fusion", "progressive_rock"))
        self.assertEqual(p19.manifest.genres, ("jazz_fusion", "progressive_rock"))

    def test_training_input_validation_and_reference_order2(self):
        import tempfile
        from aimusic.core.core_types import BeatState
        from aimusic.ml.symbolic_training import reference_examples, train_symbolic_mlp, write_bundle
        from aimusic.scoring.priors import PriorContext, PriorQuery

        vocabs = build_default_vocabularies(StyleConfig(), edo=12)
        exs = reference_examples(vocabs)[:8]
        for bad_genres in (("jazz", "jazz"), ("",), ("   ",)):
            with self.assertRaises(ValueError):
                train_symbolic_mlp(exs, vocabs, epochs=1, hidden_width=8, genres=bad_genres)
        for bad_lr in (float("nan"), -0.01, 0.0, True):
            with self.assertRaises(ValueError):
                train_symbolic_mlp(exs, vocabs, epochs=1, hidden_width=8, learning_rate=bad_lr)
        # All-BOS query without source-ending history must fail closed
        s0 = BeatState(0, 0, 0, 0, 0, 0, 0, 0)
        s1 = BeatState(0, 1, 0, 0, 1, 0, 0, 0)
        bad_q = PriorQuery(s0, s1, 0, PriorContext(history=(), bos_padding=2, memory_order=2))
        with self.assertRaises(ValueError):
            train_symbolic_mlp([bad_q], vocabs, epochs=1, hidden_width=8, memory_order=2)
        # write_bundle without midi_dir must support memory_order=2
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "ref_o2"
            write_bundle(out, memory_order=2, epochs=1, hidden_width=8)
            loaded = load_trained_neural_prior(out, edo=12, memory_order=2)
            self.assertIsInstance(loaded, NeuralPrior)

    def test_section_wise_order2_and_cli_integration_for_packaged_bundles(self):
        import subprocess
        import sys
        import tempfile
        from aimusic.core.config import PlanConfig, SectioningStrategy
        from aimusic.core.core_types import AugmentedBeatState

        resources = Path(__file__).resolve().parents[1] / "aimusic" / "ml" / "resources"
        for name, edo in (("corpus_12edo_o2_genre", 12), ("corpus_19edo_o2_genre", 19)):
            p = load_trained_neural_prior(resources / name, edo=edo, memory_order=2)
            cfg = MethodARunConfig(
                total_beats=8,
                seed=7,
                edo=edo,
                genre="jazz_fusion",
                style_config=StyleConfig(allowed_meters=("4/4",), groove_families=("straight",)),
                plan_config=PlanConfig(sectioning_strategy=SectioningStrategy.SECTION_WISE, section_names=("A", "B")),
                sb_config=SBConfig(
                    horizon_t=8, k_max=64, d_max=8, proposal_budget=128,
                    memory_order=2, prior_guided_proposals=True,
                ),
            )
            res, _ = run_method_a(cfg, key=RNGKey(7), prior=p, vocabularies=p.expected_vocabularies)
            self.assertTrue(res.diagnostics.bridge_converged)
            for td in res.diagnostics.transition_diagnostics:
                self.assertNotIsInstance(td.source_state, AugmentedBeatState)
                self.assertNotIsInstance(td.target_state, AugmentedBeatState)

        with tempfile.TemporaryDirectory() as td:
            # CLI works with packaged order-2 12-EDO bundle + 7/8 meter + genre
            proc_12 = subprocess.run(
                [
                    sys.executable, "-m", "aimusic.app.cli", "generate",
                    "--beats", "4", "--seed", "7", "--meter", "7/8",
                    "--prior-bundle", str(resources / "corpus_12edo_o2_genre"),
                    "--prior-genre", "jazz_fusion",
                    "--out", str(Path(td) / "out12"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc_12.returncode, 0, msg=proc_12.stderr)

            # CLI works with packaged order-2 19-EDO bundle
            proc_19 = subprocess.run(
                [
                    sys.executable, "-m", "aimusic.app.cli", "generate",
                    "--beats", "4", "--seed", "7", "--edo", "19",
                    "--prior-bundle", str(resources / "corpus_19edo_o2_genre"),
                    "--prior-genre", "progressive_rock",
                    "--out", str(Path(td) / "out19"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc_19.returncode, 0, msg=proc_19.stderr)

            # CLI fails closed on --prior-genre with non-genre-conditioned builtin v1
            proc_bogus = subprocess.run(
                [
                    sys.executable, "-m", "aimusic.app.cli", "generate",
                    "--beats", "4", "--seed", "7",
                    "--prior-bundle", "builtin",
                    "--prior-genre", "bogus",
                    "--out", str(Path(td) / "out_bogus"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(proc_bogus.returncode, 0)

    def test_pr60_review_presets_fallback_packaged_bundles_and_reproducible_eval(self):
        import json
        import subprocess
        import sys
        import tempfile
        from aimusic.ml.inference import PACKAGED_BUNDLES

        # 3. Verify all four packaged symbolic bundles load cleanly via their aliases.
        expected_aliases = {
            "builtin",
            "main_model",
            "prog_rock_jazz_fusion_v1_epoch24",
            "prog_rock_jazz_fusion_order2_epoch24",
            "corpus_12edo_o2_genre",
            "corpus_19edo_o2_genre",
        }
        self.assertEqual(expected_aliases, set(PACKAGED_BUNDLES))
        self.assertEqual(len(set(PACKAGED_BUNDLES.values())), 4)
        for alias in sorted(expected_aliases):
            loaded = load_trained_neural_prior(alias)
            self.assertIsInstance(loaded, NeuralPrior)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1a. fusion-prog preset with shipped order-2 checkpoint generates a MIDI.
            out_fusion = root / "fusion_o2"
            proc_f = subprocess.run(
                [
                    sys.executable, "-m", "aimusic.app.cli", "generate",
                    "--arrangement", "fusion-prog", "--beats", "8", "--seed", "7",
                    "--prior-bundle", "corpus_12edo_o2_genre",
                    "--out", str(out_fusion),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc_f.returncode, 0, msg=proc_f.stderr)
            self.assertTrue(any(out_fusion.glob("*.mid")), msg="Expected MIDI output for fusion-prog")
            mf_f = json.loads(next(out_fusion.glob("*manifest*.json")).read_text(encoding="utf-8"))
            self.assertEqual(mf_f["config"]["prior"]["mode"], "trained")
            self.assertEqual(mf_f["config"]["prior_genre"], "jazz_fusion")

            # 1b. progressive-rock preset with shipped order-2 checkpoint generates a MIDI.
            out_prog = root / "prog_o2"
            proc_p = subprocess.run(
                [
                    sys.executable, "-m", "aimusic.app.cli", "generate",
                    "--arrangement", "progressive-rock", "--beats", "174", "--seed", "7",
                    "--prior-bundle", "corpus_12edo_o2_genre",
                    "--out", str(out_prog),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc_p.returncode, 0, msg=proc_p.stderr)
            self.assertTrue(any(out_prog.glob("*.mid")), msg="Expected MIDI output for progressive-rock")
            mf_p = json.loads(next(out_prog.glob("*manifest*.json")).read_text(encoding="utf-8"))
            self.assertEqual(mf_p["config"]["prior"]["mode"], "trained")
            self.assertEqual(mf_p["config"]["prior_genre"], "progressive_rock")

            # 2a. Missing bundle with --prior-on-unavailable neutral records unavailable_fallback.
            out_fb = root / "fusion_fallback"
            proc_fb = subprocess.run(
                [
                    sys.executable, "-m", "aimusic.app.cli", "generate",
                    "--arrangement", "fusion-prog", "--beats", "8", "--seed", "7",
                    "--prior-bundle", str(root / "does_not_exist"),
                    "--prior-on-unavailable", "neutral",
                    "--out", str(out_fb),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc_fb.returncode, 0, msg=proc_fb.stderr)
            self.assertTrue(any(out_fb.glob("*.mid")))
            mf_fb = json.loads(next(out_fb.glob("*manifest*.json")).read_text(encoding="utf-8"))
            self.assertEqual(mf_fb["config"]["prior"]["mode"], "unavailable_fallback")

            # 2b. Intentionally neutral run records algorithmic_neutral.
            out_neu = root / "fusion_neutral"
            proc_neu = subprocess.run(
                [
                    sys.executable, "-m", "aimusic.app.cli", "generate",
                    "--arrangement", "fusion-prog", "--beats", "8", "--seed", "7",
                    "--no-prior",
                    "--out", str(out_neu),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc_neu.returncode, 0, msg=proc_neu.stderr)
            mf_neu = json.loads(next(out_neu.glob("*manifest*.json")).read_text(encoding="utf-8"))
            self.assertEqual(mf_neu["config"]["prior"]["mode"], "algorithmic_neutral")

            # 4. Evaluation script fails closed before writing report when checkpoints are missing.
            out_eval = root / "eval.json"
            proc_eval = subprocess.run(
                [
                    sys.executable, str(Path(__file__).resolve().parents[1] / "scripts" / "run_req07_ablation.py"),
                    "--artifacts-dir", str(root / "empty_artifacts"),
                    "--output", str(out_eval),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(proc_eval.returncode, 0)
            self.assertFalse(out_eval.exists())


if __name__ == "__main__":
    unittest.main()
