"""Independent serialized bindings for cached M3 candidate graphs."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from aimusic.audio.restyle_cache_validation import (
    MAX_AUDIO, canonical, digest, document, fields, integer, sha, validate_prompt,
)


def validate_candidate_graph(payloads: Mapping[str, bytes], report: Any, source: Any,
                             endpoints: Sequence[Mapping[str, bytes]]) -> None:
    from aimusic.audio.restyle_cache_reconstruction import validate_reconstruction
    graph = fields(document(payloads["candidate.graph.json"]), (
        "schema", "claim", "source_gate_sha256", "source", "targets_sha256", "source_report_sha256",
        "profile_sha256", "scorer_sha256", "runtime_sha256", "material", "plan_sha256", "chunks"))
    gate = fields(document(payloads["source.gate.json"]), (
        "schema", "claim", "request_sha256", "targets_sha256", "report_sha256", "profile_sha256",
        "scorer_sha256", "runtime_sha256", "inputs", "source_tracks", "tuning_intents"))
    if (graph["schema"] != "aimusic.audio.restyle-candidate-graph/1"
            or gate["schema"] != "aimusic.audio.restyle-source-gate/1"
            or graph["claim"] != "bounded_fidelity_admission_only" or graph["claim"] != gate["claim"]
            or graph["source_gate_sha256"] != digest(payloads["source.gate.json"])
            or graph["targets_sha256"] != digest(payloads["score.targets.json"])
            or graph["source_report_sha256"] != digest(payloads["source.report.json"])
            or gate["targets_sha256"] != graph["targets_sha256"]
            or gate["report_sha256"] != graph["source_report_sha256"]
            or gate["request_sha256"] != source.request.sha256):
        raise ValueError("candidate source gate identity contradiction")
    source_raw, report_raw = source.to_dict(), report.to_dict()
    for name in ("profile", "runtime", "scorer"):
        expected_digest = digest(canonical(source_raw[name]))
        if graph[name + "_sha256"] != expected_digest or gate[name + "_sha256"] != expected_digest or report_raw[name] != source_raw[name]:
            raise ValueError("candidate changed source profile/scorer/runtime")
    if (report.request.reference != source.request.reference
            or report.request.render_manifest != source.request.render_manifest):
        raise ValueError("candidate scoring request changed source reference/render identity")
    refs = [ref for ref in source.request.candidates if ref.to_dict() == graph["source"]]
    if len(refs) != 1:
        raise ValueError("graph source is not an exact admitted source artifact")
    ref = refs[0]
    source_wav = payloads["source.wav"]
    if (ref.sha256, ref.size) != (digest(source_wav), len(source_wav)):
        raise ValueError("candidate source bytes contradict admitted source identity")
    analyses = source.graph["analyses"]
    tracks = {item.path: analyses[item.path]["source_track_index"] for item in source.request.candidates}
    intents = {a.path: m.to_dict()["observations"]["intent"] for a in source.artifacts for m in a.metrics
               if m.name == "tuning" and m.to_dict()["observations"]["intent"] is not None}
    if (canonical(gate["source_tracks"]) != canonical(tracks) or canonical(gate["tuning_intents"]) != canonical(intents)
            or tracks[ref.path] is None):
        raise ValueError("source gate track/tuning intent contradiction")
    inputs = gate["inputs"]
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 66:
        raise ValueError("source gate input inventory outside bound")
    names = []
    for row in inputs:
        fields(row, ("path", "sha256", "size"))
        if not isinstance(row["path"], str) or not row["path"] or len(row["path"]) > 256:
            raise ValueError("source input path outside bound")
        names.append(row["path"])
        sha(row["sha256"])
        integer(row["size"], 1, 512 * 1024**2)
    if names != sorted(set(names)):
        raise ValueError("source gate inputs must be unique and canonical")
    for item in source.inputs:
        if {"path": item.path, "sha256": item.sha256, "size": item.size} not in inputs:
            raise ValueError("source gate lost scoring input identity")
    candidate_ref = report.request.candidates[0]
    if candidate_ref.path != "candidate.wav" or report.request.output_names != ("candidate.targets.json", "candidate.report.json"):
        raise ValueError("candidate scoring request differs from bound graph contract")
    if (candidate_ref.role != ref.role or report.graph["analyses"][candidate_ref.path]["source_track_index"] != tracks[ref.path]):
        raise ValueError("candidate changed exact source role/track")
    plan = validate_reconstruction(payloads["chunk.plan.json"], payloads["reconstruction.json"],
                                   source_wav, payloads["candidate.wav"], endpoints)
    if graph["plan_sha256"] != digest(payloads["chunk.plan.json"]):
        raise ValueError("graph plan identity contradiction")
    pcm = analyses[ref.path]["pcm"]
    if plan["sample_rate"] != pcm["sample_rate"] or plan["total_frames"] != pcm["frames"]:
        raise ValueError("plan differs from scored source horizon")
    material = fields(document(payloads["source.material.json"]), (
        "role", "source_sha256", "sample_rate", "total_frames", "tuning_requirement", "frequency_evidence",
        "required_windows", "tuning_config", "tuning_report", "tuning_source_sha256"))
    tuning = next(m.to_dict() for a in source.artifacts if a.path == ref.path for m in a.metrics if m.name == "tuning")
    controlled = ref.path in intents
    if controlled:
        measured = tuning["observations"]["report"]
        if measured is None or tuning["state"] != "passed" or not tuning["required"]:
            raise ValueError("controlled source must require complete tuning")
        windows = [row["window"] for row in measured["windows"]]
        expected_material = {"kind": "controlled_microtonal", "required_windows": windows, "sample_rate": pcm["sample_rate"]}
        extra = {"tuning_requirement": "channel_pitch", "frequency_evidence": "controlled_monophonic_audio",
                 "required_windows": windows, "tuning_config": measured["config"], "tuning_report": measured,
                 "tuning_source_sha256": ref.sha256}
        reason, kind = "admitted_controlled_microtonal", "controlled_monophonic_audio"
        returned = next(m.to_dict() for m in report.artifacts[0].metrics if m.name == "tuning")
        after = returned["observations"]["report"]
        if (not returned["required"] or after is None or returned["floor"] != tuning["floor"]
                or returned["observations"]["intent"] != intents[ref.path]
                or after["config"] != measured["config"] or after["sample_rate"] != measured["sample_rate"]
                or [row["window"] for row in after["windows"]] != windows):
            raise ValueError("candidate changed required original tuning windows/floors")
    else:
        expected_material = {"kind": "direct_12", "required_windows": [], "sample_rate": None}
        extra = {"tuning_requirement": "direct_12", "frequency_evidence": "unmeasured", "required_windows": [],
                 "tuning_config": {"min_hz": 40., "max_hz": 2000., "min_confidence": .9, "min_rms": 1e-5,
                                   "max_tone_cents": 5., "max_mean_cents": 15., "max_p95_cents": 15.},
                 "tuning_report": None, "tuning_source_sha256": None}
        reason, kind = "admitted_12_edo", "direct_12"
        notes = document(payloads["score.targets.json"])["notes"]
        if any(n["pitch_mode"] not in ("direct_12", "percussion") for n in notes if n["source_track_index"] == tracks[ref.path]):
            raise ValueError("direct material contradicts original notes")
    expected_source = {"role": ref.role, "source_sha256": ref.sha256, "sample_rate": pcm["sample_rate"],
                       "total_frames": pcm["frames"], **extra}
    if canonical(material) != canonical(expected_source) or canonical(graph["material"]) != canonical(expected_material):
        raise ValueError("candidate material contradicts admitted source evidence")
    prompts = fields(document(payloads["prompts.json"]), ("prompts",))["prompts"]
    if not isinstance(prompts, list) or len(prompts) != len(endpoints) or len(graph["chunks"]) != len(endpoints):
        raise ValueError("graph prompt/chunk inventory contradiction")
    for chunk, prompt_raw, row, endpoint in zip(plan["chunks"], prompts, graph["chunks"], endpoints):
        prompt = validate_prompt(canonical(prompt_raw))
        request = document(endpoint["request.json"])
        identity = digest(canonical({"source_evidence_sha256": digest(payloads["source.material.json"]),
                                     "role": ref.role, "plan_sha256": graph["plan_sha256"], "chunk": chunk}))
        expected = {"chunk_sha256": identity, "prompt_sha256": digest(canonical(prompt)),
                    "request_sha256": digest(endpoint["request.json"]),
                    "decision": {"admitted": True, "reason": reason, "evidence_kind": kind, "evidence_failures": [],
                                 "request_sha256": digest(endpoint["request.json"]),
                                 "source_evidence_sha256": digest(payloads["source.material.json"])}}
        facts = prompt["facts"]
        if (canonical(row) != canonical(expected) or request["chunk_sha256"] != identity
                or facts["chunk_id"] != identity or facts["source_sha256"] != ref.sha256 or facts["role"] != ref.role
                or facts["tuning_class"] != expected_material["kind"]
                or request["prompt_sha256"] != expected["prompt_sha256"] or request["prompt"] != prompt["positive"]):
            raise ValueError("candidate graph prompt/request/decision chunk substitution")
        if controlled and not any(not w["percussion"] and w["start_sample"] >= chunk["source_start_frame"]
                                  and w["stop_sample"] <= chunk["source_end_frame"] for w in material["required_windows"]):
            raise ValueError("controlled chunk has no complete original pitched window")
    if len(source_wav) > MAX_AUDIO:
        raise ValueError("source audio outside cache bound")
