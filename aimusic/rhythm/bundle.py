"""Versioned on-disk bundle for one genre's rhythm prior.

Layout (all plain JSON, so a bundle can be audited without this code)::

    <bundle>/rhythm_bundle.json     index with format version and file checksums
    <bundle>/rhythm/spec.json       genre, meters, groove vocabulary, feature version
    <bundle>/rhythm/counts.json.gz  sparse conditional counts
    <bundle>/rhythm/split_manifest.json   song -> split, files and their checksums
    <bundle>/rhythm/training_spec.json    configuration, seed, bar and example counts
    <bundle>/rhythm/coverage.json         meter, role, grouping and groove coverage
    <bundle>/rhythm/metrics.json          held-out results (optional)

The directory may also hold the legacy ``manifest.json`` / ``vocabularies.json``
/ ``counts/`` files; the legacy loader ignores everything added here.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from aimusic.rhythm.genre import FEATURE_VERSION
from aimusic.rhythm.model import RhythmPriorModel

BUNDLE_FORMAT = "aimusic-rhythm-prior"
BUNDLE_VERSION = 1
INDEX = "rhythm_bundle.json"
_FILES = ("spec.json", "counts.json.gz", "split_manifest.json", "training_spec.json",
          "coverage.json", "metrics.json")


class BundleError(ValueError):
    """The bundle is missing, altered or from an incompatible version."""


@dataclass(frozen=True)
class RhythmBundle:
    model: RhythmPriorModel
    spec: Dict[str, Any]
    training_spec: Dict[str, Any]
    split_manifest: Dict[str, Any]
    coverage: Dict[str, Any]
    metrics: Optional[Dict[str, Any]]
    path: Path

    @property
    def genre(self) -> str:
        return str(self.spec["genre"])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def save_rhythm_bundle(
    bundle_dir: str | Path, model: RhythmPriorModel, *, training_spec: Mapping[str, Any],
    split_manifest: Mapping[str, Any], coverage: Mapping[str, Any],
    metrics: Optional[Mapping[str, Any]] = None,
) -> Path:
    root = Path(bundle_dir)
    folder = root / "rhythm"
    folder.mkdir(parents=True, exist_ok=True)
    spec = dict(model.spec, feature_version=FEATURE_VERSION, bundle_version=BUNDLE_VERSION)
    _dump(folder / "spec.json", spec)
    # mtime=0 keeps the archive byte-for-byte reproducible.
    with gzip.GzipFile(folder / "counts.json.gz", "wb", mtime=0) as handle:
        handle.write(json.dumps(model.counts_to_json(), sort_keys=True,
                                separators=(",", ":")).encode("utf-8"))
    _dump(folder / "split_manifest.json", dict(split_manifest))
    _dump(folder / "training_spec.json", dict(training_spec))
    _dump(folder / "coverage.json", dict(coverage))
    if metrics is not None:
        _dump(folder / "metrics.json", dict(metrics))
    elif (folder / "metrics.json").exists():
        (folder / "metrics.json").unlink()
    _write_index(root)
    return root


def _write_index(root: Path) -> None:
    folder = root / "rhythm"
    files = {name: _sha256(folder / name) for name in _FILES if (folder / name).exists()}
    _dump(root / INDEX, {"format": BUNDLE_FORMAT, "bundle_version": BUNDLE_VERSION,
                         "feature_version": FEATURE_VERSION, "files": files})


def update_metrics(bundle_dir: str | Path, metrics: Mapping[str, Any]) -> None:
    """Attach held-out results to an existing bundle and refresh the checksums."""
    root = Path(bundle_dir)
    _dump(root / "rhythm" / "metrics.json", dict(metrics))
    _write_index(root)


def load_rhythm_bundle(bundle_dir: str | Path) -> RhythmBundle:
    root = Path(bundle_dir)
    index_path = root / INDEX
    if not index_path.is_file():
        raise BundleError(f"Not a rhythm prior bundle (missing {INDEX}): {root}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("format") != BUNDLE_FORMAT or index.get("bundle_version") != BUNDLE_VERSION:
        raise BundleError(f"Unsupported rhythm bundle version: {index.get('bundle_version')!r}")
    if index.get("feature_version") != FEATURE_VERSION:
        raise BundleError("Bundle was trained with different rhythm features "
                          f"({index.get('feature_version')!r}, expected {FEATURE_VERSION!r}).")
    folder = root / "rhythm"
    for name, digest in index["files"].items():
        path = folder / name
        if not path.is_file() or _sha256(path) != digest:
            raise BundleError(f"Bundle file is missing or changed: {name}")
    spec = json.loads((folder / "spec.json").read_text(encoding="utf-8"))
    with gzip.open(folder / "counts.json.gz", "rb") as handle:
        counts = json.loads(handle.read().decode("utf-8"))

    def read(name: str) -> Dict[str, Any]:
        return json.loads((folder / name).read_text(encoding="utf-8"))

    metrics = read("metrics.json") if (folder / "metrics.json").exists() else None
    return RhythmBundle(RhythmPriorModel.from_json(spec, counts), spec, read("training_spec.json"),
                        read("split_manifest.json"), read("coverage.json"), metrics, root)
