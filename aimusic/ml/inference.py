from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from io import BytesIO
from math import prod
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from aimusic.core.config import NeuralPriorConfig, PriorFactorization
from aimusic.core.vocab import Vocabularies
from aimusic.ml.bundle import decode_vocabularies_json, load_prior_bundle
from aimusic.ml.symbolic_mlp import (
    ARTIFACT_VERSION, MAX_BATCH, MAX_CONTEXT, MODEL_FAMILY, MODEL_VERSION,
    InferenceConfig, SymbolicMLP,
)
from aimusic.scoring.priors import (
    STRUCTURAL_STREAM_NAMES,
    NeuralPrior,
    NeuralPriorManifest,
    NullPrior,
    validate_prior_compatibility,
)

BUILTIN_BUNDLE = Path(__file__).parent / "resources" / "symbolic_mlp_v1"
PACKAGED_BUNDLES = {
    "builtin": BUILTIN_BUNDLE,
    "prog_rock_jazz_fusion_order2_epoch24": BUILTIN_BUNDLE.with_name("prog_rock_jazz_fusion_order2_epoch24"),
    "prog_rock_jazz_fusion_v1": BUILTIN_BUNDLE.with_name("prog_rock_jazz_fusion_v1"),
    "prog_rock_jazz_fusion_v1_epoch24": BUILTIN_BUNDLE.with_name("prog_rock_jazz_fusion_v1_epoch24"),
    "corpus_12edo_o2_genre": BUILTIN_BUNDLE.with_name("corpus_12edo_o2_genre"),
    "corpus_19edo_o2_genre": BUILTIN_BUNDLE.with_name("corpus_19edo_o2_genre"),
}
_ARRAYS = ("input_weights", "input_bias", "output_weights", "output_bias")
_MAX_METADATA = 1_000_000
_MAX_CHECKPOINT = 16_000_000


@dataclass(frozen=True)
class UnavailablePrior(NullPrior):
    reason: str = ""
    requested_bundle: str = ""


def checkpoint_digest(prior: NeuralPrior) -> str:
    hashes = prior.artifact_provenance.get("artifact_hashes")
    if not isinstance(hashes, dict) or not isinstance(hashes.get("checkpoint"), str):
        raise ValueError("Expected a verified neural checkpoint digest.")
    return hashes["checkpoint"]


def describe_prior(prior: object) -> dict[str, object]:
    if isinstance(prior, UnavailablePrior):
        return {"mode": "unavailable_fallback", "reason": prior.reason, "bundle": prior.requested_bundle}
    if prior is None or isinstance(prior, NullPrior):
        return {"mode": "algorithmic_neutral"}
    if isinstance(prior, NeuralPrior):
        assert prior.manifest is not None
        return {
            "mode": "trained" if prior.model is not None else "placeholder",
            "model_family": prior.manifest.model_family,
            "model_version": prior.manifest.model_version,
            "manifest_version": prior.manifest.manifest_version,
            "training_metadata": dict(prior.manifest.metadata),
            **dict(prior.artifact_provenance),
        }
    return {"mode": "custom", "model_family": type(prior).__name__}


def _bounded_read(path: Path, limit: int) -> bytes:
    with path.open("rb") as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError(f"Prior artifact {path.name} exceeds its size limit of {limit} bytes.")
    return payload


def _artifact(
    root: Path, name: str | None, expected_hash: object, limit: int, *, allow_crlf: bool = False,
) -> bytes:
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Artifact paths must be file names inside the prior bundle.")
    location = root / name
    if location.resolve().parent != root:
        raise ValueError(f"Prior artifact {name!r} resolves outside the bundle.")
    payload = _bounded_read(location, limit)
    if hashlib.sha256(payload).hexdigest() == expected_hash:
        return payload
    if allow_crlf and b"\r\n" in payload:
        # A Windows checkout can convert the tokenizer JSON from LF to CRLF.
        canonical = payload.replace(b"\r\n", b"\n")
        if hashlib.sha256(canonical).hexdigest() == expected_hash:
            return canonical
    raise ValueError(f"SHA-256 mismatch for prior artifact {name!r}; restore the original bundle.")


def _read_checkpoint(payload: bytes) -> dict[str, np.ndarray]:
    try:
        with ZipFile(BytesIO(payload)) as archive:
            entries = archive.infolist()
            if sorted(item.filename for item in entries) != sorted(f"{name}.npy" for name in _ARRAYS):
                raise ValueError("Unexpected symbolic MLP checkpoint entries.")
            if sum(item.file_size for item in entries) > _MAX_CHECKPOINT:
                raise ValueError("Expanded symbolic MLP checkpoint exceeds its size limit.")
            for item in entries:
                with archive.open(item) as stream:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                    else:
                        raise ValueError(f"Unsupported array header in {item.filename}.")
                    if dtype.kind != "f" or prod(shape) * dtype.itemsize != item.file_size - stream.tell():
                        raise ValueError(f"Invalid array dimensions or dtype in {item.filename}.")
        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            return {name: archive[name] for name in _ARRAYS}
    except (BadZipFile, OSError, ValueError, EOFError) as exc:
        raise ValueError(f"Invalid symbolic MLP checkpoint: {exc}") from exc


def _wrap_model(manifest, root, model, vocabulary, batch_size, provenance) -> NeuralPrior:
    config = NeuralPriorConfig(
        model_family=manifest.model_family,
        model_version=manifest.model_version,
        factorization_mode=manifest.factorization_mode,
        checkpoint_path=manifest.checkpoint_path,
        tokenizer_path=manifest.tokenizer_path,
        manifest_path=str(root / "manifest.json"),
        supports_batch_scoring=manifest.supports_batch_scoring,
        batch_size=batch_size,
        memory_order=manifest.memory_order,
    )
    return NeuralPrior(
        config=config, manifest=manifest, model=model, expected_vocabularies=vocabulary,
        artifact_provenance=provenance,
    )


def _load_bundle(root: Path, config: InferenceConfig) -> NeuralPrior:
    manifest_bytes = _bounded_read(root / "manifest.json", _MAX_METADATA)
    data = json.loads(manifest_bytes)
    if not isinstance(data, dict):
        raise ValueError("Prior manifest must be a JSON object.")
    version = data.get("manifest_version")
    family = data.get("model_family")
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if family == MODEL_FAMILY:
        if type(version) is not int or version != ARTIFACT_VERSION or data.get("model_version") != MODEL_VERSION:
            raise ValueError(f"Unsupported symbolic MLP version; expected manifest {ARTIFACT_VERSION} and model {MODEL_VERSION}.")
        fields = ("factorization_mode", "token_streams", "checkpoint_path", "tokenizer_path",
                  "supports_batch_scoring", "expected_edo", "memory_order")
        if any(field not in data for field in fields):
            raise ValueError("Symbolic MLP manifest is missing required model capabilities.")
        manifest = NeuralPriorManifest.from_dict(data)
        if manifest.factorization_mode is not PriorFactorization.FACTORIZED:
            raise ValueError("symbolic_mlp requires factorized scoring.")
        if manifest.token_streams != STRUCTURAL_STREAM_NAMES:
            raise ValueError("symbolic_mlp requires all eight token streams in canonical order.")
        context_length = manifest.memory_order
        if context_length is None or not 1 <= context_length <= MAX_CONTEXT:
            raise ValueError(f"symbolic_mlp memory_order must be in [1, {MAX_CONTEXT}].")
        if manifest.expected_edo is None:
            raise ValueError("symbolic_mlp manifest must declare expected_edo.")
        max_batch = data.get("max_batch_size")
        if data["supports_batch_scoring"] is not True or type(max_batch) is not int or not 1 <= max_batch <= MAX_BATCH:
            raise ValueError("symbolic_mlp requires batch capability and a valid max_batch_size.")
        tokenizer = _artifact(
            root, manifest.tokenizer_path, data.get("tokenizer_sha256"), _MAX_METADATA, allow_crlf=True,
        )
        checkpoint = _artifact(root, manifest.checkpoint_path, data.get("checkpoint_sha256"), _MAX_CHECKPOINT)
        export, _, vocabulary = decode_vocabularies_json(tokenizer, edo=manifest.expected_edo)
        sizes = tuple(len(export[stream]) for stream in STRUCTURAL_STREAM_NAMES)
        model = SymbolicMLP(
            _read_checkpoint(checkpoint), sizes, context_length, max_batch, config, genres=manifest.genres,
        )
        inference_meta: dict[str, object] = {
            **asdict(config), "batch_size": model.max_batch_size, "cache_size": model.cache_size, "backend": "numpy",
        }
        if manifest.genres:
            inference_meta["genres"] = list(manifest.genres)
        return _wrap_model(manifest, root, model, vocabulary, model.max_batch_size, {
            "artifact_hashes": {
                "manifest": manifest_hash, "checkpoint": data["checkpoint_sha256"],
                "tokenizer": data["tokenizer_sha256"],
            },
            "inference": inference_meta,
        })
    if type(version) is not int or version != 1 or family not in {"jax_count_prior", "external_neural_prior"}:
        raise ValueError(f"Unsupported prior bundle family/version {family!r}/{version!r}.")
    from aimusic.ml.count_prior import CountPriorConfig, CountPriorModel

    bundle = load_prior_bundle(root)
    if bundle.manifest.factorization_mode is not PriorFactorization.FACTORIZED:
        raise ValueError("Count prior bundles require factorized scoring.")
    count_model = CountPriorModel.from_count_state(
        bundle.count_state, bundle.vocabularies, config=CountPriorConfig(),
    )
    return _wrap_model(bundle.manifest, root, count_model, bundle.vocabularies, config.batch_size, {
        "artifact_hashes": {"manifest": manifest_hash},
        "inference": {"backend": "jax", "batch_size": config.batch_size},
    })


def load_trained_neural_prior(
    bundle_dir: str | Path = "builtin",
    *,
    inference: InferenceConfig | None = None,
    edo: int | None = None,
    vocabularies: Vocabularies | None = None,
    memory_order: int | None = None,
) -> NeuralPrior | NullPrior:
    """Load a verified local bundle and optionally preflight a generation request.

    Only a missing artifact or optional runtime can use an explicitly requested
    neutral fallback. Invalid hashes, schemas, values and compatibility fail closed.
    """
    config = inference if inference is not None else InferenceConfig()
    location = PACKAGED_BUNDLES.get(bundle_dir, Path(bundle_dir)) if isinstance(bundle_dir, str) else bundle_dir
    root = location.resolve()
    try:
        prior = _load_bundle(root, config)
    except (FileNotFoundError, ImportError) as exc:
        if config.on_unavailable == "neutral":
            return UnavailablePrior(reason=str(exc), requested_bundle=str(bundle_dir))
        raise ValueError(f"Prior bundle unavailable at {root}: {exc}") from exc
    except (TypeError, KeyError, ValueError, OSError) as exc:
        raise ValueError(f"Cannot load prior bundle at {root}: {exc}") from exc

    assert prior.manifest is not None
    expected_edo = prior.manifest.expected_edo
    resolved_edo = edo if edo is not None else expected_edo
    vocabulary = vocabularies if vocabularies is not None else prior.expected_vocabularies
    assert vocabulary is not None
    validate_prior_compatibility(
        prior, memory_order if memory_order is not None else (prior.manifest.memory_order or 1),
        resolved_edo if resolved_edo is not None else len(vocabulary.keys), vocabulary,
    )
    return prior
