import math
import tempfile
import unittest
from pathlib import Path

import mido

from aimusic.core.config import PriorWeights, StyleConfig
from aimusic.core.core_types import BeatState
from aimusic.core.vocab import DEFAULT_VOCABULARIES
from aimusic.planning.plans import MethodARunConfig, run_method_a
from aimusic.core.rng import RNGKey
from aimusic.progressive_rock import METERS, compose_progressive_rock
from aimusic.scoring.priors import NullPrior, calculate_transition_log_weight
from tests.conftest import HAS_JAX, requires_jax, skip_unless_jax
from tests.test_midi_ingest import write_simple_c_g_progression

if HAS_JAX:
    from aimusic.ml.bundle import load_vocabularies_json
    from aimusic.ml.inference import load_trained_neural_prior
    from aimusic.ml.train import train_prior_from_corpus


def _state(chord: str = "Cmaj") -> BeatState:
    return BeatState(
        meter_id=DEFAULT_VOCABULARIES.meters.token_for_label("4/4").id,
        beat_in_bar=0,
        boundary_lvl=0,
        key_id=DEFAULT_VOCABULARIES.keys.token_for_label("C").id,
        chord_id=DEFAULT_VOCABULARIES.chords.token_for_label(chord).id,
        role_id=DEFAULT_VOCABULARIES.roles.token_for_label("hold").id,
        head_id=DEFAULT_VOCABULARIES.heads.token_for_label("root").id,
        groove_id=DEFAULT_VOCABULARIES.grooves.token_for_label("straight_8ths").id,
    )


@requires_jax
@skip_unless_jax
class TestMLIntegration(unittest.TestCase):
    def test_odd_meter_bundle_scores_a_progressive_rock_bridge(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            midi = mido.MidiFile(ticks_per_beat=480)
            track = midi.add_track()
            track.append(mido.MetaMessage("time_signature", numerator=7, denominator=8))
            track.append(mido.Message("note_on", note=60, velocity=80))
            track.append(mido.Message("note_off", note=60, time=1680))
            midi.save(root / "odd.mid")
            bundle = root / "bundle"
            trained = train_prior_from_corpus(root, bundle, style_config=StyleConfig(allowed_meters=METERS))
            self.assertEqual(trained.transition_count, 6)
            prior = load_trained_neural_prior(str(bundle))
            manifest = prior.manifest
            assert manifest is not None
            self.assertEqual(dict(manifest.metadata)["7/8_transitions"], "6")
            _, _, vocab = load_vocabularies_json(bundle / "vocabularies.json")
            arranged = compose_progressive_rock(RNGKey(42), prior=prior, vocabularies=vocab)
            self.assertTrue(arranged.solution.trace.converged)
            self.assertEqual(len(arranged.path), 245)
            self.assertEqual(sum(section.bars for section in arranged.score.sections), 44)

    def test_loaded_prior_runs_method_a(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            midi_dir = Path(tmp_dir) / "corpus"
            midi_dir.mkdir()
            write_simple_c_g_progression(midi_dir / "piece.mid")
            bundle_dir = Path(tmp_dir) / "bundle"
            train_prior_from_corpus(
                midi_dir,
                bundle_dir,
                style_config=StyleConfig(allowed_meters=("4/4",), groove_families=("straight", "syncopated", "swing")),
            )
            prior = load_trained_neural_prior(str(bundle_dir))
            run_config = MethodARunConfig(
                total_beats=4,
                seed=7,
                style_config=StyleConfig(allowed_meters=("4/4",), groove_families=("straight", "syncopated", "swing")),
            )
            result, _ = run_method_a(run_config, key=RNGKey(seed=7), prior=prior)

        self.assertGreater(len(result.path), 1)

    def test_trained_prior_changes_transition_weight(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            midi_dir = Path(tmp_dir) / "corpus"
            midi_dir.mkdir()
            write_simple_c_g_progression(midi_dir / "piece.mid")
            bundle_dir = Path(tmp_dir) / "bundle"
            train_prior_from_corpus(
                midi_dir,
                bundle_dir,
                style_config=StyleConfig(allowed_meters=("4/4",), groove_families=("straight", "syncopated", "swing")),
            )
            prior = load_trained_neural_prior(str(bundle_dir))

        prev = _state("Cmaj")
        nxt = _state("G7")
        weights = PriorWeights(lambda_data=1.0, lambda_gttm=0.0)
        null_weight = calculate_transition_log_weight(
            prev, nxt, 0, prior=NullPrior(), weights=weights
        )
        trained_weight = calculate_transition_log_weight(
            prev, nxt, 0, prior=prior, weights=weights
        )
        self.assertNotEqual(null_weight, trained_weight)
        self.assertTrue(math.isfinite(trained_weight))


if __name__ == "__main__":
    unittest.main()
