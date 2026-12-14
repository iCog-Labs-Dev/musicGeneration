"""Benchmark matrix runner: expansion, resumable execution, manifest, aggregation.

Layout of an output directory::

    manifest.json     # config + every expected run id and its status
    runs/<run_id>.json  # one raw result per run (kept forever; never overwritten)
    results.jsonl     # all raw results, one per line
    aggregate.json    # per-cell summaries, CIs, paired ablation deltas
    report.md         # concise human-readable report

A failed, timed-out or crashed run is stored as a normal result.  Re-running the
same command resumes: finished runs are skipped.  A directory created from a
different config, or from a different source revision (``source_sha256``), is refused rather
than overwritten: results from two code states are never mixed in one benchmark.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from aimusic.evaluation.config import BenchmarkConfig
from aimusic.evaluation.runner import reproducibility_info, source_fingerprint
from aimusic.evaluation.schema import (
    AGGREGATE_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    STATUS_CRASHED,
    STATUS_TIMEOUT,
    RunSpec,
    canonical_hash,
    new_result,
)
from aimusic.evaluation.stats import aggregate


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    os.replace(tmp, path)


def _run_path(out_dir: Path, spec: RunSpec) -> Path:
    return out_dir / "runs" / f"{spec.run_id}.json"


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def prepare_output_dir(
    config: BenchmarkConfig, specs: Sequence[RunSpec], out_dir: Path
) -> Dict[str, Any]:
    """Create/validate the output dir and write the manifest; refuse a foreign config."""
    manifest_path = out_dir / "manifest.json"
    existing = _load_json(manifest_path)
    fingerprint = source_fingerprint()
    if existing is not None and existing.get("config_hash") != config.config_hash:
        raise FileExistsError(
            f"{out_dir} already holds results for a different config "
            f"({existing.get('config_name')!r}, hash {str(existing.get('config_hash'))[:12]}). "
            "Choose another --out directory."
        )
    if existing is not None:
        original = existing.get("source_sha256") or (existing.get("created_with") or {}).get("source_sha256")
        if original != fingerprint:
            raise FileExistsError(
                f"{out_dir} was created from a different source revision "
                f"(source fingerprint {str(original)[:12]}, current {fingerprint[:12]}). "
                "Resuming would mix results from two code states. Choose another --out directory "
                "or check out the original revision."
            )
        # Resuming from the same source: keep the original provenance record.
        created_with = existing.get("created_with") or reproducibility_info()
    else:
        created_with = reproducibility_info()
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "config_name": config.name,
        "config_version": config.config_version,
        "config_hash": config.config_hash,
        "source_sha256": fingerprint,
        "config": dict(config.raw),
        "created_with": created_with,
        "expected_runs": [{"run_id": s.run_id, "spec": s.to_dict()} for s in specs],
    }
    _atomic_write_json(manifest_path, manifest)
    return manifest


def _require_matching_run_sources(out_dir: Path, specs: Sequence[RunSpec]) -> None:
    """Refuse to reuse any stored run that was produced by a different source revision."""
    fingerprint = source_fingerprint()
    for spec in specs:
        stored = _load_json(_run_path(out_dir, spec))
        if stored is None:
            continue
        found = (stored.get("reproducibility") or {}).get("source_sha256")
        if found != fingerprint:
            raise FileExistsError(
                f"Stored run {spec.run_id} comes from source fingerprint {str(found)[:12]}, but the "
                f"current source is {fingerprint[:12]}. Refusing to mix revisions; choose another "
                "--out directory or check out the original revision."
            )


def execute_run(spec: RunSpec, out_dir: Path, timeout_s: float) -> Dict[str, Any]:
    """Run one spec in a fresh subprocess and persist its result."""
    out_dir = out_dir.resolve()  # the worker runs with cwd=out_dir, so paths must be absolute
    run_dir = out_dir / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    spec_file = run_dir / f".{spec.run_id}.spec.json"
    out_file = run_dir / f".{spec.run_id}.out.json"
    _atomic_write_json(spec_file, spec.to_dict())
    started = time.perf_counter()
    result: Optional[Dict[str, Any]] = None
    failure: Optional[Dict[str, Any]] = None
    status = STATUS_CRASHED
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "aimusic.evaluation.worker", str(spec_file), str(out_file)],
            cwd=out_dir,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        result = _load_json(out_file)
        if result is None:
            failure = {
                "kind": "worker_crashed",
                "stage": "subprocess",
                "message": f"worker exited with code {proc.returncode} without writing a result",
                "traceback_tail": (proc.stderr or "")[-1500:],
            }
    except subprocess.TimeoutExpired:
        status = STATUS_TIMEOUT
        failure = {
            "kind": "timeout",
            "stage": "subprocess",
            "message": f"run exceeded timeout_s={timeout_s}",
            "traceback_tail": "",
        }
    if result is None:
        result = new_result(spec)
        result["status"] = status
        result["failure"] = failure
        result["runtime"] = {"wall_s": time.perf_counter() - started}
        result["reproducibility"] = reproducibility_info()
    _atomic_write_json(_run_path(out_dir, spec), result)
    for tmp in (spec_file, out_file):
        try:
            tmp.unlink()
        except OSError:
            pass
    return result


def run_matrix(
    config: BenchmarkConfig,
    all_specs: Sequence[RunSpec],
    selected: Sequence[RunSpec],
    out_dir: Path,
    *,
    workers: int = 1,
    retry_failed: bool = False,
    progress: Callable[[str], None] = print,
) -> List[Dict[str, Any]]:
    """Execute ``selected`` runs (skipping finished ones) and return all results on disk."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prepare_output_dir(config, all_specs, out_dir)
    _require_matching_run_sources(out_dir, all_specs)

    pending: List[RunSpec] = []
    for spec in selected:
        prior = _load_json(_run_path(out_dir, spec))
        if prior is not None and (prior.get("status") == "ok" or not retry_failed):
            continue
        pending.append(spec)
    skipped = len(selected) - len(pending)
    progress(f"{len(selected)} selected runs: {skipped} already finished, {len(pending)} to run")

    def work(item: tuple[int, RunSpec]) -> None:
        idx, spec = item
        res = execute_run(spec, out_dir, config.timeout_s)
        wall = (res.get("runtime") or {}).get("wall_s", float("nan"))
        progress(f"[{idx + 1}/{len(pending)}] {spec.run_id}: {res['status']} ({wall:.1f}s)")

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(work, enumerate(pending)))
    return load_results(out_dir)


def load_results(out_dir: Path) -> List[Dict[str, Any]]:
    manifest = _load_json(out_dir / "manifest.json")
    if manifest is None:
        raise FileNotFoundError(f"No manifest.json in {out_dir}.")
    results = []
    for entry in manifest["expected_runs"]:
        res = _load_json(out_dir / "runs" / f"{entry['run_id']}.json")
        if res is not None:
            results.append(res)
    return results


def write_outputs(out_dir: Path) -> Dict[str, Any]:
    """Regenerate the report from live runs or a preserved results.jsonl export."""
    from aimusic.evaluation.report import render_report

    manifest = _load_json(out_dir / "manifest.json")
    if manifest is None:
        raise FileNotFoundError(f"No manifest.json in {out_dir}.")
    expected = [e["run_id"] for e in manifest["expected_runs"]]
    expected_ids = set(expected)
    live = load_results(out_dir)
    live_ids = {r["run_id"] for r in live}
    export_path = out_dir / "results.jsonl"
    exported: Dict[str, Dict[str, Any]] = {}
    try:
        with export_path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    run_id = record.get("run_id") if isinstance(record, dict) else None
                    if (
                        not isinstance(run_id, str) or run_id not in expected_ids or run_id in exported
                        or not isinstance(record.get("spec"), dict) or not isinstance(record.get("status"), str)
                    ):
                        raise ValueError("invalid or duplicate run record")
                except ValueError as exc:
                    raise ValueError(f"Cannot regenerate report: invalid {export_path} line {number}.") from exc
                exported[run_id] = record
    except FileNotFoundError:
        pass
    if live and not exported.keys() <= live_ids:
        raise ValueError(f"Cannot regenerate report: {export_path} contains runs missing from runs/.")
    results = sorted(live or exported.values(), key=lambda r: r["run_id"])
    agg = aggregate(results) if results else {"cells": {}, "paired_vs_control": {}}
    done = {r["run_id"] for r in results}
    agg.update(
        {
            "schema_version": AGGREGATE_SCHEMA_VERSION,
            "config_name": manifest["config_name"],
            "config_version": manifest["config_version"],
            "config_hash": manifest["config_hash"],
            "expected_runs": len(expected),
            "completed_runs": len(done),
            "results_hash": canonical_hash(results),
            "missing_run_ids": [r for r in expected if r not in done],
        }
    )
    report = render_report(manifest, results, agg)
    if live or not export_path.exists():
        fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=export_path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                for res in results:
                    handle.write(json.dumps(res, sort_keys=True) + "\n")
            os.replace(tmp, export_path)
        finally:
            Path(tmp).unlink(missing_ok=True)
    _atomic_write_json(out_dir / "aggregate.json", agg)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    return agg
