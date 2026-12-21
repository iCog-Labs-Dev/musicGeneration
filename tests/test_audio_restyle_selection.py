"""Finite non-perceptual M3 search and selection policy."""
from __future__ import annotations

from dataclasses import replace
import json
import math
import random
import unittest

from aimusic.audio.restyle_config import (
    METRIC_DIRECTIONS, METRIC_ORDER, SELECTION_POLICY, SearchConfig,
    SelectionConfig,
)
from aimusic.audio.restyle_selection import (
    CANDIDATE_SCHEMA, CandidateEvidence, MetricValue, enumerate_search,
    select_candidates,
)


class TestRestyleSelection(unittest.TestCase):
    def search_config(self, **changes):
        values = dict(strength_grid=(.2, .8), prompt_variants=(0, 1), seeds=(7, 9),
                      max_candidates=32)
        values.update(changes)
        return SearchConfig(**values)

    def selection_config(self):
        return SelectionConfig(SELECTION_POLICY, METRIC_ORDER, METRIC_DIRECTIONS)

    def candidate(self, identity, role="lead", values=(.9, .8, 4.0), cost=.04, names=METRIC_ORDER):
        metrics = tuple(MetricValue(name, METRIC_DIRECTIONS[METRIC_ORDER.index(name)], value, "pass")
                        for name, value in zip(names, values))
        return CandidateEvidence(CANDIDATE_SCHEMA, identity * 64, role, metrics,
                                 cost, True)

    def test_search_order_is_declared_stable_and_canonical(self):
        plan = enumerate_search({"lead": ("a" * 64,), "pad": ("b" * 64,)},
                                self.search_config(max_candidates=16))
        projection = [(p.role, p.prompt_variant, p.strength, p.seed)
                      for p in plan.points]
        self.assertEqual(projection[:4], [
            ("lead", 0, .2, 7), ("lead", 0, .2, 9),
            ("lead", 0, .8, 7), ("lead", 0, .8, 9)])
        self.assertEqual(projection[8][0], "pad")
        self.assertEqual(json.loads(plan.canonical_bytes())["points"][0]["ordinal"], 0)
        self.assertEqual(plan.sha256, enumerate_search(
            {"lead": ("a" * 64,), "pad": ("b" * 64,)},
            self.search_config(max_candidates=16)).sha256)

    def test_search_rejects_empty_duplicates_and_expanded_overflow(self):
        cases = ({}, {"lead": ()}, {"lead": ("a" * 64, "a" * 64)},
                 {"lead": ("bad",)})
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                enumerate_search(case, self.search_config())
        with self.assertRaisesRegex(ValueError, "exceeds"):
            enumerate_search({"lead": ("a" * 64, "b" * 64)},
                             self.search_config(max_candidates=8))
        for change in ({"strength_grid": ()}, {"seeds": (7, 7)},
                       {"prompt_variants": ()}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.search_config(**change)

    def test_lexicographic_metric_then_cost_then_identity(self):
        candidates = [self.candidate("c", values=(.9, .8, 4), cost=.01),
                      self.candidate("b", values=(.9, .81, 30), cost=.9),
                      self.candidate("a", values=(.9, .81, 3), cost=.2)]
        result = select_candidates(candidates, required_roles=("lead",),
                                   config=self.selection_config())
        self.assertEqual(result.selected[0].candidate_sha256, "a" * 64)

        cost_tie = [self.candidate("b", cost=.1), self.candidate("a", cost=.2)]
        self.assertEqual(select_candidates(
            cost_tie, required_roles=("lead",), config=self.selection_config()
        ).selected[0].candidate_sha256, "b" * 64)
        identity_tie = [self.candidate("b"), self.candidate("a")]
        self.assertEqual(select_candidates(
            identity_tie, required_roles=("lead",), config=self.selection_config()
        ).selected[0].candidate_sha256, "a" * 64)

    def test_selection_is_arrival_order_independent_and_role_complete(self):
        candidates = [self.candidate("a", "lead"), self.candidate("b", "bass"),
                      self.candidate("c", "lead", (.8, .9, 2))]
        first = select_candidates(candidates, required_roles=("bass", "lead"),
                                  config=self.selection_config())
        random.Random(8).shuffle(candidates)
        second = select_candidates(candidates, required_roles=("bass", "lead"),
                                   config=self.selection_config())
        self.assertEqual(first.canonical_bytes(), second.canonical_bytes())
        with self.assertRaisesRegex(ValueError, "every required role"):
            select_candidates([self.candidate("a", "lead")],
                              required_roles=("bass", "lead"),
                              config=self.selection_config())
        with self.assertRaises(ValueError):
            select_candidates([self.candidate("a", "lead")],
                              required_roles=("lead",), config=self.selection_config(),
                              completion_reason="cancelled")

    def test_scalar_aesthetic_unsupported_and_failed_reports_are_forbidden(self):
        good = self.candidate("a")
        raw = good.to_dict()
        for forbidden in ("score", "weighted_sum", "aesthetic_score", "rank"):
            changed = dict(raw)
            changed[forbidden] = 1
            with self.subTest(forbidden=forbidden), self.assertRaises(ValueError):
                CandidateEvidence.from_dict(changed)
        with self.assertRaises(ValueError):
            MetricValue("clap", "higher", .8, "pass")
        with self.assertRaises(ValueError):
            MetricValue("notes_f1", "higher", math.nan, "pass")
        with self.assertRaises(ValueError):
            MetricValue("notes_f1", "higher", 1000, "pass")
        with self.assertRaises(ValueError):
            MetricValue("notes_f1", "higher", .8, "unmeasured")
        with self.assertRaises(ValueError):
            CandidateEvidence(CANDIDATE_SCHEMA, "a" * 64, "lead", good.metrics,
                              .1, False)

    def test_required_subsets_round_trip_and_preserve_order_and_directions(self):
        for candidate, names in (
            (self.candidate("a", values=(.9, .8)), ("notes_f1", "rhythm_f")),
            (self.candidate("b", "bass"), METRIC_ORDER),
            (self.candidate("c", "drums", values=(.9,), names=("rhythm_f",)), ("rhythm_f",)),
        ):
            with self.subTest(role=candidate.role, names=names):
                restored = CandidateEvidence.from_dict(candidate.to_dict())
                self.assertEqual(restored, candidate)
                self.assertEqual(tuple(metric.name for metric in restored.metrics), names)
                self.assertEqual(tuple(metric.direction for metric in restored.metrics),
                                 tuple(METRIC_DIRECTIONS[METRIC_ORDER.index(name)] for name in names))

    def test_subset_selection_uses_metrics_before_cost_without_padding(self):
        candidates = [
            self.candidate("a", values=(.9, .8), cost=.01),
            self.candidate("b", values=(.91, .8), cost=.9),
            self.candidate("c", "drums", values=(.9,), cost=.9, names=("rhythm_f",)),
            self.candidate("d", "drums", values=(.8,), cost=.01, names=("rhythm_f",)),
            self.candidate("e", "bass", values=(.9, .8, 4), cost=.01),
            self.candidate("f", "bass", values=(.9, .8, 3), cost=.9),
        ]
        first = select_candidates(candidates, required_roles=("bass", "drums", "lead"),
                                  config=self.selection_config())
        self.assertEqual(tuple(item.candidate_sha256 for item in first.selected),
                         ("f" * 64, "c" * 64, "b" * 64))
        second = select_candidates(candidates[::-1], required_roles=("bass", "drums", "lead"),
                                   config=self.selection_config())
        self.assertEqual(first, second)

    def test_incompatible_same_role_vectors_are_not_compared(self):
        with self.assertRaisesRegex(ValueError, "incompatible required metric domains"):
            select_candidates([self.candidate("a"), self.candidate("b", values=(.9, .8))],
                              required_roles=("lead",), config=self.selection_config())

    def test_missing_extra_reordered_and_malformed_subset_metrics_fail_closed(self):
        good = self.candidate("a", values=(.9, .8))
        for metrics in ((), good.metrics[:1], good.metrics[1:], good.metrics[::-1],
                        (good.metrics[0], good.metrics[0]), (None,)):
            with self.subTest(metrics=metrics), self.assertRaises(ValueError):
                replace(good, metrics=metrics)
        for role in ("pad", "comping", "mix", "drums"):
            with self.subTest(role=role), self.assertRaises(ValueError):
                replace(good, role=role)
        for value in (None, True, "0.9", math.inf, -1):
            raw = good.to_dict()
            raw["metrics"][0]["value"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                CandidateEvidence.from_dict(raw)
        for direction in ("lower", True, None):
            raw = good.to_dict()
            raw["metrics"][0]["direction"] = direction
            with self.subTest(direction=direction), self.assertRaises(ValueError):
                CandidateEvidence.from_dict(raw)
        raw = good.to_dict()
        raw["metrics"] = None
        with self.assertRaises(ValueError):
            CandidateEvidence.from_dict(raw)

    def test_selection_revalidates_typed_evidence_and_config(self):
        candidate = self.candidate("a", values=(.9, .8))
        object.__setattr__(candidate.metrics[0], "direction", "lower")
        with self.assertRaises(ValueError):
            select_candidates([candidate], required_roles=("lead",), config=self.selection_config())
        config = self.selection_config()
        object.__setattr__(config, "metric_order", METRIC_ORDER[::-1])
        with self.assertRaises(ValueError):
            select_candidates([self.candidate("a")], required_roles=("lead",), config=config)
        config = self.selection_config()
        object.__setattr__(config, "directions", ("higher", "higher", "higher"))
        with self.assertRaises(ValueError):
            select_candidates([self.candidate("a")], required_roles=("lead",), config=config)

    def test_policy_name_explicitly_excludes_perceptual_ranking(self):
        result = select_candidates([self.candidate("a")],
                                   required_roles=("lead",),
                                   config=self.selection_config(),
                                   completion_reason="budget_limited")
        encoded = result.canonical_bytes()
        self.assertIn(b"bounded_fidelity_lexicographic_v1", encoded)
        self.assertNotIn(b"perceptual", encoded.lower())
        self.assertNotIn(b"aesthetic", encoded.lower())


if __name__ == "__main__":
    unittest.main()
