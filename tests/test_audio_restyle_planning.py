"""Pure prompt and structural chunk planning for the optional M3 stage."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import unittest

from aimusic.audio.chunking import (
    BarBoundary, ChunkPlan, boundaries_from_structure,
    continue_after_chunk_validation, plan_chunks,
)
from aimusic.audio.prompts import (
    PromptFacts, PromptRecord, PromptTemplate, PromptVariant, project_prompt,
)


SHA_A = "a" * 64
SHA_B = "b" * 64
FIXTURES = Path(__file__).parent / "fixtures/audio_restyle"


class TestPromptPlanning(unittest.TestCase):
    def facts(self, **changes):
        values = dict(source_sha256=SHA_A, analysis_sha256=SHA_B, chunk_id="lead-000",
                      role="lead", tempo_bpm=110, meter="7/8", key=None, section=None,
                      tension=None, tuning_class="direct_12")
        values.update(changes)
        return PromptFacts(**values)

    def test_records_are_frozen_canonical_and_round_trip(self):
        record = project_prompt(self.facts(), variant=PromptVariant(0, "acoustic texture"))
        rebuilt = PromptRecord.from_dict(json.loads(record.canonical_bytes()))
        self.assertEqual(rebuilt, record)
        self.assertEqual(rebuilt.sha256, record.sha256)
        with self.assertRaises(FrozenInstanceError):
            record.positive = "changed"  # type: ignore[misc]
        changed = project_prompt(self.facts(section="B"),
                                 variant=PromptVariant(0, "acoustic texture"))
        self.assertNotEqual(changed.sha256, record.sha256)

    def test_documented_prompt_fixture_is_exact_canonical_output(self):
        record = project_prompt(self.facts(), variant=PromptVariant(0, "acoustic texture"))
        self.assertEqual((FIXTURES / "prompt.json").read_bytes(), record.canonical_bytes())

    def test_deserialization_rejects_text_contradicting_bound_facts(self):
        record = project_prompt(self.facts(), variant=PromptVariant(0, "acoustic texture"))
        data = record.to_dict()
        data["positive"] = "drums stem; 200 BPM; meter 4/4; wrong tuning"
        with self.assertRaisesRegex(ValueError, "contradicts"):
            PromptRecord.from_dict(data)

    def test_odd_meter_and_unknown_facts_are_explicit(self):
        record = project_prompt(self.facts(), variant=PromptVariant(1, "dry close sound"))
        self.assertIn("meter 7/8", record.positive)
        self.assertIn("unknown key", record.positive)
        self.assertIn("unknown section", record.positive)
        self.assertIn("unknown tension", record.positive)
        self.assertIn("no four-on-the-floor pulse", record.negative)
        even = project_prompt(self.facts(meter="4/4"),
                              variant=PromptVariant(1, "dry close sound"))
        self.assertNotIn("four-on-the-floor", even.negative)

    def test_controlled_tuning_is_not_silently_normalized(self):
        record = project_prompt(self.facts(tuning_class="controlled_microtonal"),
                                variant=PromptVariant(0, "clear articulation"))
        self.assertIn("preserve", record.positive)
        self.assertIn("no twelve-tone equal-temperament", record.negative)

    def test_malformed_or_conflicting_facts_fail(self):
        for changes in ({"role": "vocals"}, {"tempo_bpm": float("nan")},
                        {"meter": "0/4"}, {"meter": "7/3"}, {"tension": 2},
                        {"source_sha256": "secret"}, {"tuning_class": "mts"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.facts(**changes)
        with self.assertRaises(ValueError):
            PromptRecord.from_dict({"schema": "wrong"})
        with self.assertRaises(ValueError):
            PromptTemplate(odd_meter_negative=" ")


class TestChunkPlanning(unittest.TestCase):
    def boundaries(self):
        return (BarBoundary(0, 0, 0), BarBoundary(1, 100, 1),
                BarBoundary(2, 200, 3), BarBoundary(3, 300, 2),
                BarBoundary(4, 400, 3), BarBoundary(5, 500, 0))

    def test_single_chunk_has_no_artificial_seam(self):
        plan = plan_chunks(self.boundaries(), sample_rate=100, total_frames=500,
                           max_chunk_frames=600, overlap_bars=2,
                           seam_on_boundary_lvl=2)
        self.assertEqual(len(plan.chunks), 1)
        self.assertIsNone(plan.chunks[0].seam_boundary_lvl)
        self.assertEqual((plan.chunks[0].source_start_frame,
                          plan.chunks[0].source_end_frame), (0, 500))

    def test_strongest_boundary_then_longest_tie_is_deterministic(self):
        plan = plan_chunks(self.boundaries(), sample_rate=100, total_frames=500,
                           max_chunk_frames=350, overlap_bars=0,
                           seam_on_boundary_lvl=2)
        # Bar 2 has stronger evidence than the later eligible bar 3.
        self.assertEqual([chunk.core_start_frame for chunk in plan.chunks], [0, 200])
        self.assertEqual(plan.chunks[1].seam_boundary_lvl, 3)
        tied = tuple(BarBoundary(item.bar, item.frame, 2 if item.bar in (2, 3) else item.boundary_lvl)
                     for item in self.boundaries())
        plan = plan_chunks(tied, sample_rate=100, total_frames=500,
                           max_chunk_frames=350, overlap_bars=0,
                           seam_on_boundary_lvl=2)
        self.assertEqual([chunk.core_start_frame for chunk in plan.chunks], [0, 300])

    def test_cores_cover_exactly_and_overlap_is_resolved_in_frames(self):
        plan = plan_chunks(self.boundaries(), sample_rate=100, total_frames=500,
                           max_chunk_frames=450, overlap_bars=1,
                           seam_on_boundary_lvl=3)
        self.assertEqual([(c.core_start_frame, c.core_end_frame) for c in plan.chunks],
                         [(0, 400), (400, 500)])
        self.assertEqual(plan.chunks[0].source_end_frame, 400)
        self.assertEqual(plan.chunks[1].source_start_frame, 300)
        rebuilt = ChunkPlan.from_dict(json.loads(plan.canonical_bytes()))
        self.assertEqual(rebuilt, plan)
        self.assertEqual(rebuilt.sha256, plan.sha256)

    def test_documented_chunk_fixture_is_exact_canonical_output(self):
        plan = plan_chunks(self.boundaries(), sample_rate=100, total_frames=500,
                           max_chunk_frames=350, overlap_bars=0,
                           seam_on_boundary_lvl=2)
        self.assertEqual((FIXTURES / "chunk-plan.json").read_bytes(),
                         plan.canonical_bytes())

    def test_exact_chunk_limit_is_allowed_and_limit_plus_one_fails(self):
        plan = plan_chunks(self.boundaries(), sample_rate=100, total_frames=500,
                           max_chunk_frames=300, overlap_bars=0,
                           seam_on_boundary_lvl=3, max_chunks=2)
        self.assertEqual(len(plan.chunks), 2)
        with self.assertRaisesRegex(ValueError, "chunk count"):
            plan_chunks(self.boundaries(), sample_rate=100, total_frames=500,
                        max_chunk_frames=200, overlap_bars=0,
                        seam_on_boundary_lvl=2, max_chunks=2)

    def test_deserialization_rejects_chunks_contradicting_bound_structure(self):
        plan = plan_chunks(self.boundaries(), sample_rate=100, total_frames=500,
                           max_chunk_frames=350, overlap_bars=0,
                           seam_on_boundary_lvl=2)
        data = plan.to_dict()
        data["chunks"][-1]["source_end_frame"] = 501
        with self.assertRaises(ValueError):
            ChunkPlan.from_dict(data)

    def test_structure_conversion_binds_section_levels_and_horizon(self):
        boundaries = boundaries_from_structure(
            [[0, 0.0], [1, 1.0], [2, 2.0]],
            [{"label": "A", "bars": [0, 1], "energy": .3, "tension": .2,
              "boundary_lvl": 2},
             {"label": "B", "bars": [1, 2], "energy": .4, "tension": .3,
              "boundary_lvl": 3}],
            sample_rate=100, total_frames=200)
        self.assertEqual([(b.frame, b.boundary_lvl) for b in boundaries],
                         [(0, 2), (100, 3), (200, 0)])

    def test_invalid_structures_fail_before_a_plan_exists(self):
        for boundaries in (
            (),
            (BarBoundary(0, 0, 0), BarBoundary(1, 0, 3)),
            (BarBoundary(0, 1, 0), BarBoundary(1, 500, 3)),
        ):
            with self.subTest(boundaries=boundaries), self.assertRaises(ValueError):
                plan_chunks(boundaries, sample_rate=100, total_frames=500,
                            max_chunk_frames=300, overlap_bars=0,
                            seam_on_boundary_lvl=2)
        with self.assertRaisesRegex(ValueError, "no eligible"):
            plan_chunks((BarBoundary(0, 0, 0), BarBoundary(1, 100, 1),
                         BarBoundary(2, 500, 0)), sample_rate=100, total_frames=500,
                        max_chunk_frames=300, overlap_bars=0,
                        seam_on_boundary_lvl=2)
        with self.assertRaises(ValueError):
            boundaries_from_structure([[0, 0.0], [2, 2.0]], [],
                                      sample_rate=100, total_frames=200)

    def test_invalid_plans_cannot_cross_the_effect_boundary(self):
        effects = {name: 0 for name in
                   ("admission", "budget", "cache", "provider", "staging", "publication")}

        def all_later_effects(_plan):
            for name in effects:
                effects[name] += 1
            return "reached"

        invalid_cases = (
            (),
            (BarBoundary(0, 0, 0), BarBoundary(1, 500, 0)),
            (BarBoundary(0, 0, 0), BarBoundary(1, 100, 3), BarBoundary(2, 500, 0)),
        )
        for boundaries in invalid_cases:
            with self.subTest(boundaries=boundaries), self.assertRaises(ValueError):
                continue_after_chunk_validation(
                    boundaries, sample_rate=100, total_frames=500,
                    max_chunk_frames=200, overlap_bars=0,
                    seam_on_boundary_lvl=3, max_chunks=1,
                    continuation=all_later_effects)
        self.assertEqual(set(effects.values()), {0})
        reached = continue_after_chunk_validation(
            self.boundaries(), sample_rate=100, total_frames=500,
            max_chunk_frames=600, overlap_bars=0, seam_on_boundary_lvl=3,
            continuation=all_later_effects)
        self.assertEqual(reached, "reached")
        self.assertEqual(set(effects.values()), {1})

    def test_conflicting_and_out_of_stem_structure_never_reaches_effects(self):
        with self.assertRaisesRegex(ValueError, "conflicting"):
            boundaries_from_structure(
                [[0, 0.0], [1, 1.0], [2, 2.0]],
                [{"bars": [1, 2], "boundary_lvl": 2},
                 {"bars": [1, 2], "boundary_lvl": 3}],
                sample_rate=100, total_frames=200)
        with self.assertRaisesRegex(ValueError, "horizon"):
            boundaries_from_structure([[0, 0.0], [1, 3.0]], [],
                                      sample_rate=100, total_frames=200)


if __name__ == "__main__":
    unittest.main()
