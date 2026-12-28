"""M3 configuration admission is pure and fails closed before effects."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

import yaml

from aimusic.audio.config import load_audio_config
from aimusic.audio.restyle_config import parse_restyle_config


def active_settings() -> dict[str, Any]:
    raw = load_audio_config().to_dict()
    raw["restyle"]["mode"] = "mock"
    raw["stages"].update(prompts=True, restyle=True, scoring=True)
    return raw


class TestRestyleConfig(unittest.TestCase):
    def test_modes_are_explicit_and_all_records_frozen(self) -> None:
        dormant = load_audio_config()
        self.assertIsNone(dormant.restyle.mode)
        for mode in ("mock", "replay", "live"):
            raw = active_settings()
            raw["restyle"]["mode"] = mode
            config = parse_restyle_config(raw)
            self.assertEqual(config.mode, mode)
            self.assertEqual(config.provider.model, "stable-audio-2.5")
            for record in (config, config.provider, config.prompts, config.chunk,
                           config.search, config.retry, config.budget, config.selection):
                name = next(iter(record.__dataclass_fields__))
                with self.assertRaises(FrozenInstanceError):
                    setattr(record, name, None)
            raw["search"]["seeds"].append(99)
            self.assertEqual(config.search.seeds, (11, 29))

    def test_invalid_configuration_matrix_has_no_effects(self) -> None:
        cases: tuple[tuple[tuple[str, ...], Any], ...] = (
            (("restyle", "mode"), None), (("restyle", "mode"), "automatic"),
            (("restyle", "mode"), []), (("stages", "scoring"), False),
            (("stages", "prompts"), False), (("stages", "render"), False),
            (("stages", "scoring"), "true"), (("restyle", "endpoints"), []),
            (("restyle", "endpoints"), ["stable_audio_a2a", "stable_audio_a2a"]),
            (("restyle", "provider", "endpoint"), "https://example.invalid"),
            (("restyle", "provider", "model"), "stable-audio-3"),
            (("restyle", "provider", "contract_version"), "unknown"),
            (("restyle", "provider", "output_format"), "mp3"),
            (("restyle", "provider", "price_estimate_version"), "unknown"),
            (("restyle", "provider", "estimated_usd_per_call"), float("nan")),
            (("restyle", "provider", "estimated_credits_per_call"), 0),
            (("restyle", "provider", "max_duration_sec"), 191),
            (("restyle", "provider", "max_response_bytes"), 100_000_001),
            (("restyle", "provider", "timeout_sec"), float("inf")),
            (("restyle", "provider", "authorization"), "synthetic-forbidden"),
            (("restyle", "chunk", "max_duration_sec"), 191),
            (("restyle", "chunk", "channel_policy"), "downmix"),
            (("restyle", "chunk", "max_chunks"), 129),
            (("restyle", "chunk", "overlap_bars"), -1),
            (("restyle", "retry", "max_attempts"), 0),
            (("restyle", "retry", "delays_sec"), []),
            (("restyle", "retry", "retryable_errors"), ["authentication"]),
            (("restyle", "retry", "retryable_errors"), ["server", "server"]),
            (("restyle", "selection", "policy"), "weighted_sum"),
            (("restyle", "selection", "metric_order"), ["clap"]),
            (("restyle", "selection", "directions"), ["lower", "higher", "lower"]),
            (("prompts", "max_positive_chars"), 10000),
            (("prompts", "template_version"), "llm"),
            (("prompts", "max_negative_chars"), 1),
            (("search", "strength_grid"), [0.6, 0.6]),
            (("search", "strength_grid"), [float("inf")]),
            (("search", "strength_grid"), [True]),
            (("search", "prompt_variants"), [0, 0]),
            (("search", "seeds"), []), (("search", "seeds"), [1, 1]),
            (("search", "seeds"), [0]), (("search", "seeds"), [4294967295]),
            (("search", "max_candidates"), 1),
            (("search", "successive_halving"), True),
            (("budget", "max_endpoint_calls"), 10001),
            (("budget", "max_usd_estimate"), -1),
            (("scoring", "weights", "clap"), 0.1),
            (("scoring", "name"), "aesthetic-v1"),
            (("edo", "allow_microtonal_diffusion"), "true"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.yaml"
            for keys, value in cases:
                raw = active_settings()
                target = raw
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = value
                path.write_text(yaml.safe_dump(raw))
                before = path.read_bytes()
                with self.subTest(field=keys, value=value), patch("socket.create_connection") as network, patch(
                    "pathlib.Path.mkdir"
                ) as mkdir, patch("pathlib.Path.write_bytes") as write, patch(
                    "aimusic.audio.orchestrator.BudgetGuard.record"
                ) as budget:
                    with self.assertRaises(ValueError):
                        load_audio_config(path)
                    network.assert_not_called()
                    mkdir.assert_not_called()
                    write.assert_not_called()
                    budget.assert_not_called()
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_missing_required_effective_fields_and_cross_bounds(self) -> None:
        for section in ("restyle", "prompts", "search", "budget"):
            raw = active_settings()
            raw[section].pop(next(iter(raw[section])))
            with self.subTest(section=section), self.assertRaisesRegex(ValueError, "missing"):
                parse_restyle_config(raw)
        raw = active_settings()
        raw["restyle"]["provider"]["max_duration_sec"] = 10
        with self.assertRaisesRegex(ValueError, "contradict"):
            parse_restyle_config(raw)
        raw = active_settings()
        raw["stages"].update(prompts=False, restyle=False)
        with self.assertRaisesRegex(ValueError, "requires"):
            parse_restyle_config(raw)

    def test_dataclass_replacement_revalidates_settings(self) -> None:
        config = parse_restyle_config(active_settings())
        with self.assertRaises(ValueError):
            replace(config.provider, estimated_usd_per_call=float("nan"))
        with self.assertRaises(ValueError):
            replace(config.search, seeds=(3, 3))
        with self.assertRaises(ValueError):
            replace(config, scoring=None)
        disabled = load_audio_config()
        with self.assertRaises(ValueError):
            replace(disabled, stages=replace(disabled.stages, restyle=True))


class TestRestyleProfiles(unittest.TestCase):
    def test_operator_yaml_rejects_duplicate_nested_keys(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.yaml"
            path.write_text("restyle:\n  mode: mock\n  mode: live\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate key"):
                load_audio_config(path)

    def test_checkout_and_packaged_defaults_and_m3_match(self) -> None:
        root = Path(__file__).parents[1]
        for name, checkout in ((None, "audio.default.yaml"), ("m3", "audio.m3.yaml")):
            self.assertEqual(load_audio_config(name).to_dict(), load_audio_config(root / "config" / checkout).to_dict())
        for name in (None, "preview", "listening", "portable-preview", "m3"):
            config = load_audio_config(name)
            self.assertFalse(config.stages.prompts)
            self.assertFalse(config.stages.restyle)
            self.assertIsNone(config.restyle.mode)
        for mode in ("mock", "replay", "live"):
            config = load_audio_config("m3", restyle_mode=mode)  # type: ignore[arg-type]
            self.assertEqual(config.restyle.mode, mode)
            self.assertTrue(config.stages.prompts)
            self.assertTrue(config.stages.restyle)
            self.assertTrue(config.stages.scoring)
            self.assertEqual(config.restyle.search.max_candidates, 1)


class TestRestyleConfigIdentity(unittest.TestCase):
    def test_round_trip_and_stable_hash_bind_mode_versions_and_estimates(self) -> None:
        import hashlib
        import json
        from aimusic.audio.restyle_config import RestyleConfig

        for mode in (None, "mock", "replay", "live"):
            raw = active_settings() if mode is not None else load_audio_config().to_dict()
            raw["restyle"]["mode"] = mode
            config = parse_restyle_config(raw)
            self.assertEqual(RestyleConfig.from_json(config.canonical_bytes()), config)
            self.assertEqual(RestyleConfig.from_dict(config.to_dict()), config)
            reversed_keys = dict(reversed(list(config.to_dict().items())))
            self.assertEqual(RestyleConfig.from_json(json.dumps(reversed_keys)).sha256, config.sha256)
            self.assertEqual(config.sha256, hashlib.sha256(config.canonical_bytes()).hexdigest())
            self.assertIn(config.provider.contract_version.encode(), config.canonical_bytes())
            self.assertIn(config.provider.price_estimate_version.encode(), config.canonical_bytes())
            changed = replace(config, provider=replace(config.provider, price_estimate_version="local-estimate/2"))
            self.assertNotEqual(changed.sha256, config.sha256)
            changed = replace(config, provider=replace(config.provider, estimated_usd_per_call=0.2))
            self.assertNotEqual(changed.sha256, config.sha256)
        identities = {load_audio_config("m3", restyle_mode=mode).restyle.sha256
                      for mode in ("mock", "replay", "live")}  # type: ignore[arg-type]
        self.assertEqual(len(identities), 3)

    def test_serialized_malformed_missing_duplicate_and_unbounded_inputs_fail(self) -> None:
        import json
        from aimusic.audio.restyle_config import MAX_CONFIG_BYTES, RestyleConfig

        config = parse_restyle_config(active_settings())
        canonical = config.canonical_bytes()
        malformed = [b"", b"[]", b"null", b"\xff", b"{}", b"{" + b" " * MAX_CONFIG_BYTES,
                     b'{"mode":"mock","mode":"live"}', b'{"budget":NaN}', b"[" * 2000]
        malformed.append(canonical.replace(b'"max_usd_estimate":25.0', b'"max_usd_estimate":Infinity'))
        for data in malformed:
            with self.subTest(data=data[:80]), self.assertRaises(ValueError):
                RestyleConfig.from_json(data)
        for key in config.to_dict():
            raw = config.to_dict()
            del raw[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                RestyleConfig.from_json(json.dumps(raw))
        for key in ("authorization", "api_key", "credential", "cassette_path", "source_path"):
            raw = config.to_dict()
            raw["provider"][key] = "SYNTHETIC-FORBIDDEN-VALUE"
            with self.subTest(unknown=key), self.assertRaises(ValueError) as caught:
                RestyleConfig.from_dict(raw)
            self.assertNotIn("SYNTHETIC-FORBIDDEN-VALUE", str(caught.exception))
        raw = config.to_dict()
        raw["provider"]["contract_version"] = "unknown"
        with self.assertRaises(ValueError):
            RestyleConfig.from_dict(raw)
        raw = config.to_dict()
        del raw["scoring"]["floors"]["rhythm_f"]
        with self.assertRaises(ValueError):
            RestyleConfig.from_dict(raw)

    def test_secret_free_identity_is_detached_and_environment_independent(self) -> None:
        import os

        secret = "SYNTHETIC-CREDENTIAL-NOT-REAL"
        clean = load_audio_config("m3", restyle_mode="live").restyle
        with patch.dict(os.environ, {"STABILITY_API_KEY": secret, "AIMUSIC_AUDIO_BACKEND": "m2a"}):
            configured = load_audio_config("m3", restyle_mode="live").restyle
        self.assertEqual(configured.sha256, clean.sha256)
        self.assertNotIn(secret, repr(configured))
        self.assertNotIn(secret.encode(), configured.canonical_bytes())
        self.assertNotIn(b"credential", configured.canonical_bytes())
        detached = configured.to_dict()
        detached["search"]["seeds"].append(99)
        detached["scoring"]["floors"]["rhythm_f"] = 0
        self.assertEqual(configured.sha256, clean.sha256)


class TestRestyleDocumentation(unittest.TestCase):
    def test_every_offline_yaml_example_parses_against_checkout_defaults(self) -> None:
        import re

        root = Path(__file__).parents[1]
        examples = re.findall(r"```yaml\n(.*?)```", (root / "docs/audio-restyle-config.md").read_text(), re.DOTALL)
        self.assertEqual(len(examples), 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "documented.yaml"
            for example, mode in zip(examples, (None, "mock", "replay"), strict=True):
                from aimusic.audio.config import merge_configs
                base = yaml.safe_load((root / "config/audio.default.yaml").read_text())
                path.write_text(yaml.safe_dump(merge_configs(base, yaml.safe_load(example))))
                config = load_audio_config(path)
                self.assertEqual(config.restyle.mode, mode)
                self.assertEqual(config.stages.prompts, mode is not None)
                self.assertEqual(config.stages.restyle, mode is not None)
                self.assertEqual(config.restyle.search.max_candidates, 1)
