"""Independent bounded serialized M3 cache verifier; no producers or DSP calls.

Hashes establish custody relative to an expected key, not provider authenticity.
The schemas/constants here intentionally do not import the cache producers.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from typing import Any, Mapping, Sequence

MAX_JSON = 16 * 1024**2
MAX_AUDIO = 64 * 1024**2
MAX_ENTRY = 192 * 1024**2
MANIFEST = "restyle.cache.json"
STAGES = ("prompt", "endpoint", "failed", "candidate", "selection")
INVENTORIES = {
    "prompt": ("prompt.json",),
    "endpoint": ("request.json", "result.json", "source.wav", "response.wav", "wave.policy.json"),
    "failed": ("request.json", "result.json"),
    "candidate": ("candidate.wav", "score.targets.json", "score.report.json", "source.report.json", "endpoints.json",
                  "candidate.graph.json", "source.gate.json", "source.material.json", "source.wav", "chunk.plan.json",
                  "prompts.json", "reconstruction.json", "candidate.admission.json", "candidate.metrics.json"),
    "selection": ("selection.json", "policy.json", "candidates.json"),
}
CANDIDATE_BINDINGS = {
    "audio_sha256": "candidate.wav", "targets_sha256": "score.targets.json", "report_sha256": "score.report.json",
    "source_report_sha256": "source.report.json", "endpoints_sha256": "endpoints.json",
    "graph_sha256": "candidate.graph.json", "source_gate_sha256": "source.gate.json",
    "source_material_sha256": "source.material.json", "source_sha256": "source.wav", "plan_sha256": "chunk.plan.json",
    "prompts_sha256": "prompts.json", "reconstruction_sha256": "reconstruction.json",
    "admission_sha256": "candidate.admission.json", "metrics_sha256": "candidate.metrics.json",
}
ERROR_KINDS = ("invalid_request", "invalid_response", "authentication", "insufficient_credits", "moderation",
               "payload_too_large", "unprocessable_input", "rate_limit", "server", "transport")
METRICS = ("notes_f1", "rhythm_f", "tuning_cents_p95")
DIRECTIONS = {"notes_f1": "higher", "rhythm_f": "higher", "tuning_cents_p95": "lower"}
POLICY = "bounded_fidelity_lexicographic_v1"
SHA = re.compile(r"[0-9a-f]{64}")
SECRET = re.compile(r"bearer\s|sk-[a-zA-Z0-9_-]+|authorization|api[_-]?key|access[_-]?token|password", re.I)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=True, allow_nan=False) + "\n").encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fields(value: Any, names: Sequence[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError("missing, unknown, or duplicate record fields")
    return value


def integer(value: Any, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError("integer outside cache bound")
    return value


def number(value: Any, low: float, high: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError("number outside finite cache bound")
    return float(value)


def sha(value: Any) -> str:
    if not isinstance(value, str) or SHA.fullmatch(value) is None:
        raise ValueError("invalid SHA-256")
    return value


def text(value: Any, maximum: int = 800) -> str:
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or any(not 32 <= ord(char) <= 126 for char in value) or SECRET.search(value)):
        raise ValueError("unbounded, nonprintable, or secret-shaped cache text")
    return value


def document(payload: bytes) -> dict[str, Any]:
    def pairs(rows: list[tuple[str, Any]]) -> dict[str, Any]:
        if len(dict(rows)) != len(rows):
            raise ValueError("duplicate JSON fields")
        return dict(rows)

    if not isinstance(payload, bytes) or not 1 <= len(payload) <= MAX_JSON:
        raise ValueError("JSON outside cache byte bound")
    try:
        value = json.loads(payload, object_pairs_hook=pairs)
        if not isinstance(value, dict) or canonical(value) != payload:
            raise ValueError("cache JSON must be an exact canonical object")
        return value
    except (UnicodeError, RecursionError, OverflowError) as exc:
        raise ValueError("malformed cache JSON") from exc


def validate_prompt(payload: bytes) -> dict[str, Any]:
    value = fields(document(payload), ("schema", "facts", "template", "variant", "positive", "negative"))
    if value["schema"] != "aimusic.audio.restyle-prompt/1":
        raise ValueError("unsupported prompt schema")
    fact = fields(value["facts"], ("source_sha256", "analysis_sha256", "chunk_id", "role", "tempo_bpm",
                                  "meter", "key", "section", "tension", "tuning_class"))
    sha(fact["source_sha256"])
    sha(fact["analysis_sha256"])
    text(fact["chunk_id"], 120)
    if fact["role"] not in ("bass", "comping", "drums", "lead"):
        raise ValueError("unsupported prompt role")
    number(fact["tempo_bpm"], 20, 400)
    meter = fact["meter"]
    if not isinstance(meter, str) or re.fullmatch(r"[1-9][0-9]?/[1-9][0-9]?", meter) is None:
        raise ValueError("invalid prompt meter")
    numerator, denominator = map(int, meter.split("/"))
    if numerator > 32 or denominator not in (1, 2, 4, 8, 16, 32):
        raise ValueError("unsupported prompt meter")
    for name in ("key", "section"):
        if fact[name] is not None:
            text(fact[name], 120)
            if fact[name].strip() != fact[name]:
                raise ValueError("noncanonical prompt fact")
    if fact["tension"] is not None:
        number(fact["tension"], 0, 1)
    if fact["tuning_class"] not in ("direct_12", "controlled_microtonal"):
        raise ValueError("unsupported prompt tuning")
    template = fields(value["template"], ("identity", "odd_meter_negative"))
    text(template["identity"], 120)
    text(template["odd_meter_negative"], 160)
    variant = fields(value["variant"], ("index", "descriptor"))
    integer(variant["index"], 0, 31)
    text(variant["descriptor"], 160)
    tuning = ("12-EDO tuning" if fact["tuning_class"] == "direct_12" else
              "preserve the supplied controlled microtonal tuning")
    tension = "unknown tension" if fact["tension"] is None else f"tension {fact['tension']:.3f}"
    expected = (f"{fact['role']} stem; {fact['tempo_bpm']:.3f} BPM; meter {meter}; "
                f"{fact['key'] if fact['key'] is not None else 'unknown key'}; section "
                f"{fact['section'] if fact['section'] is not None else 'unknown section'}; "
                f"{tension}; {tuning}; {variant['descriptor']}")
    negative = ["no tempo drift", "no meter change", "no role substitution"]
    if meter != "4/4":
        negative.append(template["odd_meter_negative"])
    if fact["tuning_class"] == "controlled_microtonal":
        negative.append("no twelve-tone equal-temperament pitch correction")
    if text(value["positive"]) != expected or text(value["negative"]) != "; ".join(negative):
        raise ValueError("prompt text contradicts independent fact projection")
    return value


def validate_request(payload: bytes) -> dict[str, Any]:
    value = fields(document(payload), ("schema", "endpoint", "model", "contract_version", "mode", "prompt",
                                       "prompt_sha256", "chunk_sha256", "source_sha256", "source_size", "seed",
                                       "strength", "duration_seconds", "sample_rate", "channels", "expected_frames",
                                       "max_response_size", "output_format", "price"))
    if value["schema"] != "aimusic.audio.restyle-request/1" or value["mode"] not in ("mock", "replay", "live"):
        raise ValueError("unsupported request schema/mode")
    for name in ("endpoint", "model", "contract_version"):
        text(value[name], 160)
    if (value["endpoint"] != "stable_audio_a2a" or value["model"] != "stable-audio-2.5"
            or value["contract_version"] != "stable-audio-2-a2a/2026-12-21"):
        raise ValueError("unsupported provider endpoint/model/contract")
    text(value["prompt"])
    for name in ("prompt_sha256", "chunk_sha256", "source_sha256"):
        sha(value[name])
    integer(value["source_size"], 1, 49_000_000)
    integer(value["seed"], 0, 2**32 - 1)
    number(value["strength"], 0, 1)
    duration = number(value["duration_seconds"], .001, 190)
    rate = integer(value["sample_rate"], 8000, 192000)
    integer(value["channels"], 1, 2)
    frames = integer(value["expected_frames"], 1, 36_480_000)
    integer(value["max_response_size"], 44, 100_000_000)
    if abs(frames / rate - duration) > 1 / rate or value["output_format"] != "wav":
        raise ValueError("request duration/output contradiction")
    price = fields(value["price"], ("version", "credits", "usd"))
    text(price["version"], 160)
    number(price["credits"], 0, 1_000_000)
    number(price["usd"], 0, 1_000_000)
    return value


def validate_result(payload: bytes, request: bytes, *, failed: bool) -> dict[str, Any]:
    value = fields(document(payload), ("schema", "request_sha256", "attempt", "response", "error"))
    if value["schema"] != "aimusic.audio.restyle-result/1" or value["request_sha256"] != digest(request):
        raise ValueError("result request/schema contradiction")
    attempt = fields(value["attempt"], ("schema", "request_sha256", "number", "retry_of_sha256"))
    if attempt["schema"] != "aimusic.audio.restyle-attempt/1" or attempt["request_sha256"] != digest(request):
        raise ValueError("attempt request/schema contradiction")
    count = integer(attempt["number"], 1, 32)
    if (count == 1) != (attempt["retry_of_sha256"] is None):
        raise ValueError("retry ancestry contradiction")
    if count > 1:
        sha(attempt["retry_of_sha256"])
    if (value["response"] is None) != failed or (value["error"] is not None) != failed:
        raise ValueError("success/failure namespace contradiction")
    evidence = value["error"] if failed else value["response"]
    names = (("request_sha256", "attempt_sha256", "kind", "retryable", "status_code", "diagnostic") if failed else
             ("request_sha256", "attempt_sha256", "content_type", "size", "sha256", "elapsed_ms"))
    fields(evidence, names)
    if evidence["request_sha256"] != digest(request) or evidence["attempt_sha256"] != digest(canonical(attempt)):
        raise ValueError("result evidence request/attempt contradiction")
    if failed:
        if evidence["kind"] not in ("invalid_request", "invalid_response", "authentication", "insufficient_credits", "moderation",
                                    "payload_too_large", "unprocessable_input", "rate_limit", "server", "transport"):
            raise ValueError("unsupported failed diagnostic")
        if evidence["retryable"] is not (evidence["kind"] in ("rate_limit", "server", "transport")):
            raise ValueError("retry classification contradiction")
        status = evidence["status_code"]
        if status is not None:
            integer(status, 100, 599)
        expected = evidence["kind"] if status is None else f"{evidence['kind']} (HTTP {status})"
        if evidence["diagnostic"] != expected:
            raise ValueError("failed cache retains only sanitized categorical diagnostics")
    else:
        if evidence["content_type"] not in ("audio/wav", "audio/x-wav", "audio/wave"):
            raise ValueError("unsupported response content type")
        integer(evidence["size"], 1, MAX_AUDIO)
        sha(evidence["sha256"])
        number(evidence["elapsed_ms"], 0, 3_600_000)
    return value


def validate_wave(payload: bytes, request: Mapping[str, Any], tolerance: int = 0) -> None:
    """Independent PCM16 RIFF walk; no production reader or DSP dependency."""
    if (not isinstance(payload, bytes) or not 44 <= len(payload) <= min(MAX_AUDIO, request["max_response_size"])
            or payload[:4] != b"RIFF" or payload[8:12] != b"WAVE"
            or struct.unpack_from("<I", payload, 4)[0] + 8 != len(payload)):
        raise ValueError("incomplete or oversized RIFF WAV")
    offset, chunks = 12, 0
    fmt = pcm = None
    while offset < len(payload):
        chunks += 1
        if offset + 8 > len(payload) or chunks > 128:
            raise ValueError("incomplete or excessive WAV chunk headers")
        kind, size = payload[offset:offset + 4], struct.unpack_from("<I", payload, offset + 4)[0]
        start = offset + 8
        offset = start + size + size % 2
        if offset > len(payload):
            raise ValueError("truncated WAV chunk")
        if kind == b"fmt ":
            if fmt is not None or pcm is not None or size not in (16, 18):
                raise ValueError("duplicate/unordered WAV format")
            fmt = payload[start:start + size]
        elif kind == b"data":
            if fmt is None or pcm is not None:
                raise ValueError("duplicate/unordered WAV data")
            pcm = payload[start:start + size]
    if fmt is None or pcm is None:
        raise ValueError("missing WAV format/data")
    encoding, channels, rate, byte_rate, align, bits = struct.unpack_from("<HHIIHH", fmt)
    if (encoding != 1 or bits != 16 or (len(fmt) == 18 and fmt[16:] != b"\0\0")
            or channels != request["channels"] or rate != request["sample_rate"]
            or align != channels * 2 or byte_rate != rate * align or len(pcm) % align):
        raise ValueError("WAV format contradicts request")
    frames = len(pcm) // align
    if not request["expected_frames"] <= frames <= request["expected_frames"] + tolerance:
        raise ValueError("WAV frame horizon contradicts request")
    if not any(pcm):
        raise ValueError("unexpectedly silent WAV")


def validate_policy(payload: bytes) -> dict[str, Any]:
    value = fields(document(payload), ("schema", "policy", "metric_order", "directions"))
    if (value["schema"] != "aimusic.audio.restyle-cache-policy/1" or value["policy"] != POLICY
            or not isinstance(value["metric_order"], list) or len(value["metric_order"]) != 3
            or set(value["metric_order"]) != set(METRICS)
            or value["directions"] != [DIRECTIONS[name] for name in value["metric_order"]]):
        raise ValueError("incompatible selection policy")
    return value


def _candidate_report(payloads: Mapping[str, bytes]) -> Any:
    # Reuse the existing independent serialized M2A verifier, never its producer.
    from aimusic.audio.scoring.serialized import validate_score_report
    report = validate_score_report(payloads["score.report.json"], payloads["score.targets.json"])
    source = validate_score_report(payloads["source.report.json"], payloads["score.targets.json"])
    if report.aggregate.state != "passed" or source.aggregate.state != "passed":
        raise ValueError("failed source/candidate report cannot enter a success cache")
    if report.profile != source.profile:
        raise ValueError("candidate changed the admitted source profile/floors")
    if report.request is None or len(report.request.candidates) != 1:
        raise ValueError("candidate cache requires one complete reconstructed role")
    reference = report.request.candidates[0]
    audio = payloads["candidate.wav"]
    if len(audio) != reference.size or digest(audio) != reference.sha256:
        raise ValueError("candidate WAV contradicts scoring request")
    analysis = report.graph["analyses"][reference.path]
    matching = [artifact for artifact in source.artifacts if artifact.role == reference.role
                and source.graph["analyses"][artifact.path]["source_track_index"] == analysis["source_track_index"]]
    if len(matching) != 1:
        raise ValueError("candidate changed the admitted source role/track")
    source_tuning = next(metric for metric in matching[0].metrics if metric.name == "tuning")
    candidate_tuning = next(metric for metric in report.artifacts[0].metrics if metric.name == "tuning")
    if source_tuning.to_dict()["observations"].get("intent") != candidate_tuning.to_dict()["observations"].get("intent"):
        raise ValueError("candidate changed the original controlled tuning targets")
    pcm = analysis["pcm"]
    validate_wave(audio, {"channels": pcm["channels"], "sample_rate": pcm["sample_rate"],
                          "expected_frames": pcm["frames"], "max_response_size": MAX_AUDIO})
    return report, source


def _candidate_evidence(payloads: Mapping[str, bytes], key: str) -> dict[str, Any]:
    report, _ = _candidate_report(payloads)
    reference = report.request.candidates[0]
    metrics = {m.name: m for m in report.artifacts[0].metrics}
    controlled = document(payloads["candidate.graph.json"])["material"]["kind"] == "controlled_microtonal"
    domains = report.profile.domain_for(reference.role, controlled_tuning=controlled)
    required = {name for name, status in domains.items()
                if status == "required" or (status == "unmeasured" and report.profile.weights.get(name, 0) > 0)}
    if not required or {m.name for m in metrics.values() if m.required} != required:
        raise ValueError("candidate vector differs from bound role/domain profile")
    selected = []
    for name, scoring_name in zip(METRICS, ("notes", "rhythm", "tuning")):
        metric = metrics[scoring_name]
        if scoring_name not in required:
            continue
        if domains[scoring_name] != "required":
            raise ValueError("unsupported required metric cannot enter selection")
        if metric.state != "passed" or metric.value is None:
            raise ValueError("selection needs every declared metric measured and passing")
        selected.append({"name": name, "direction": DIRECTIONS[name], "value": metric.value, "status": "pass"})
    assessment = fields(document(payloads["candidate.admission.json"]), (
        "schema", "claim", "graph_sha256", "audio_sha256", "audio_size", "report_sha256", "state", "diagnostic",
        "metrics", "limitations"))
    expected_assessment = {
        "schema": "aimusic.audio.restyle-assessment/1", "claim": "bounded_fidelity_admission_only",
        "graph_sha256": digest(payloads["candidate.graph.json"]), "audio_sha256": digest(payloads["candidate.wav"]),
        "audio_size": len(payloads["candidate.wav"]), "report_sha256": digest(payloads["score.report.json"]),
        "state": "passed", "diagnostic": "required_fidelity_passed",
        "metrics": [{"name": m.name, "value": m.value, "higher_is_better": m.higher_is_better}
                    for m in sorted(metrics.values(), key=lambda m: m.name) if m.required],
        "limitations": report.to_dict()["limitations"],
    }
    if canonical(assessment) != canonical(expected_assessment):
        raise ValueError("candidate admission receipt contradicts complete report/graph")
    evidence = {"schema": "aimusic.audio.restyle-candidate/1", "candidate_sha256": key,
                "role": reference.role, "metrics": selected, "admitted": True}
    persisted = {**evidence, "candidate_sha256": digest(payloads["candidate.admission.json"]), "reserved_usd": 0.}
    if payloads["candidate.metrics.json"] != canonical(persisted):
        raise ValueError("public assessment metric projection contradicts required report evidence")
    return evidence



def validate_cache_entry(manifest: bytes, payloads: Mapping[str, bytes], *, expected_key: str,
                         dependencies: Sequence[tuple[bytes, Mapping[str, bytes], Sequence[Any]]] = ()) -> dict[str, Any]:
    """Verify complete captured bytes. Upstream dependencies must be separately captured."""
    try:
        return _validate_entry(manifest, payloads, expected_key, dependencies)
    except (KeyError, TypeError, AttributeError, IndexError, RecursionError, OverflowError) as exc:
        raise ValueError("malformed restyle cache graph") from exc


def _validate_entry(manifest: bytes, payloads: Mapping[str, bytes], expected_key: str,
                    dependencies: Sequence[tuple[bytes, Mapping[str, bytes], Sequence[Any]]]) -> dict[str, Any]:
    envelope = fields(document(manifest), ("schema", "namespace", "key", "identity", "outputs", "complete"))
    identity = fields(envelope["identity"], ("schema", "stage", "mode", "bindings"))
    stage, mode = identity["stage"], identity["mode"]
    if stage not in STAGES or mode not in ((None,) if stage == "prompt" else ("mock", "replay", "live")):
        raise ValueError("unsupported cache stage/mode")
    namespace = f"restyle-{stage}" + (f"-{mode}" if mode else "") + "-v1"
    if (identity["schema"] != "aimusic.audio.restyle-cache-identity/1"
            or envelope["schema"] != f"aimusic.audio.restyle-{stage}-cache/1"
            or envelope["namespace"] != namespace or envelope["complete"] is not True
            or envelope["key"] != sha(expected_key) or digest(canonical(identity)) != expected_key):
        raise ValueError("cache envelope identity/namespace contradiction")
    bindings = identity["bindings"]
    if not isinstance(bindings, dict) or not 1 <= len(bindings) <= 32:
        raise ValueError("cache binding inventory outside bound")
    for name, value in bindings.items():
        if re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name) is None:
            raise ValueError("invalid cache binding name")
        sha(value)
    names = INVENTORIES[stage]
    if set(payloads) != set(names) or sum(len(data) for data in payloads.values()) > MAX_ENTRY:
        raise ValueError("cache inventory/aggregate size contradiction")
    expected = {}
    for name in names:
        data = payloads[name]
        if not isinstance(data, bytes) or not 1 <= len(data) <= (MAX_AUDIO if name.endswith(".wav") else MAX_JSON):
            raise ValueError("cache file outside byte bound")
        expected[name] = {"sha256": digest(data), "size": len(data)}
        if name.endswith(".json"):
            document(data)
    fields(envelope["outputs"], names)
    for row in envelope["outputs"].values():
        fields(row, ("size", "sha256"))
        integer(row["size"], 1, MAX_AUDIO)
        sha(row["sha256"])
    if envelope["outputs"] != expected:
        raise ValueError("cache inventory sizes/digests contradict captured bytes")
    if len(dependencies) > 4096:
        raise ValueError("cache dependency inventory outside bound")
    dep = {document(m)["key"]: (m, p, children) for m, p, children in dependencies}
    if len(dep) != len(dependencies):
        raise ValueError("duplicate cache dependencies")
    required = {"implementation_sha256", "runtime_sha256"}
    if stage == "prompt":
        required |= {"prompt_sha256"}
        validate_prompt(payloads["prompt.json"])
        if bindings.get("prompt_sha256") != digest(payloads["prompt.json"]):
            raise ValueError("prompt binding contradiction")
        if dep:
            raise ValueError("prompt has unexpected dependencies")
    elif stage in ("endpoint", "failed"):
        required |= {"request_sha256", "result_sha256", "mode_evidence_sha256"}
        request = validate_request(payloads["request.json"])
        result = validate_result(payloads["result.json"], payloads["request.json"], failed=stage == "failed")
        if (request["mode"] != mode or bindings.get("request_sha256") != digest(payloads["request.json"])
                or bindings.get("result_sha256") != digest(payloads["result.json"])):
            raise ValueError("endpoint key/request/result contradiction")
        if dep:
            raise ValueError("endpoint has unexpected dependencies")
        if stage == "endpoint":
            required |= {"wave_policy_sha256"}
            policy = fields(document(payloads["wave.policy.json"]), ("schema", "tolerance_frames"))
            if policy["schema"] != "aimusic.audio.restyle-wave-policy/1":
                raise ValueError("unsupported wave policy")
            tolerance = integer(policy["tolerance_frames"], 0, request["sample_rate"])
            if bindings.get("wave_policy_sha256") != digest(payloads["wave.policy.json"]):
                raise ValueError("wave policy binding contradiction")
            source = payloads["source.wav"]
            if len(source) != request["source_size"] or digest(source) != request["source_sha256"]:
                raise ValueError("exact source chunk binding contradiction")
            validate_wave(source, {**request, "max_response_size": MAX_AUDIO})
            audio, response = payloads["response.wav"], result["response"]
            if len(audio) != response["size"] or digest(audio) != response["sha256"]:
                raise ValueError("response bytes contradict result")
            validate_wave(audio, request, tolerance)
    elif stage == "candidate":
        required |= set(CANDIDATE_BINDINGS)
        for binding, name in CANDIDATE_BINDINGS.items():
            if bindings.get(binding) != digest(payloads[name]):
                raise ValueError("candidate evidence binding contradiction")
        endpoint_ids = fields(document(payloads["endpoints.json"]), ("keys",))["keys"]
        if (not isinstance(endpoint_ids, list) or not 1 <= len(endpoint_ids) <= 128
                or len(set(endpoint_ids)) != len(endpoint_ids) or set(endpoint_ids) != set(dep)):
            raise ValueError("candidate endpoint dependency inventory contradiction")
        for key, (m, p, children) in dep.items():
            if document(m)["identity"]["stage"] != "endpoint":
                raise ValueError("candidate requires endpoint dependencies")
            row = validate_cache_entry(m, p, expected_key=key, dependencies=children)
            if row["identity"]["stage"] != "endpoint" or row["identity"]["mode"] != mode:
                raise ValueError("candidate endpoint mode/stage contradiction")
        report, source = _candidate_report(payloads)
        from aimusic.audio.restyle_cache_graph import validate_candidate_graph
        validate_candidate_graph(payloads, report, source, [dep[key][1] for key in endpoint_ids])
        _candidate_evidence(payloads, expected_key)
        if bindings["runtime_sha256"] != digest(canonical(report.to_dict()["runtime"])):
            raise ValueError("candidate runtime contradicts report runtime")
    elif stage == "selection":
        required |= {"policy_sha256", "candidates_sha256", "selection_sha256"}
        for binding, name in (("policy_sha256", "policy.json"), ("candidates_sha256", "candidates.json"),
                              ("selection_sha256", "selection.json")):
            if bindings.get(binding) != digest(payloads[name]):
                raise ValueError("selection evidence binding contradiction")
        policy = validate_policy(payloads["policy.json"])
        inventory = fields(document(payloads["candidates.json"]), ("candidates", "required_roles"))
        rows, roles = inventory["candidates"], inventory["required_roles"]
        if not isinstance(rows, list) or not 1 <= len(rows) <= 4096:
            raise ValueError("selection candidates outside bound")
        if not isinstance(roles, list) or not roles or roles != sorted(set(roles)):
            raise ValueError("selection required roles must be canonical")
        for role in roles:
            if not isinstance(role, str) or re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", role) is None:
                raise ValueError("unsupported selection role")
        keys = [row["candidate_sha256"] for row in rows]
        if keys != sorted(set(keys)) or set(keys) != set(dep):
            raise ValueError("selection candidate dependency inventory contradiction")
        for row in rows:
            fields(row, ("schema", "candidate_sha256", "role", "metrics", "reserved_usd", "admitted"))
            key = row["candidate_sha256"]
            m, p, children = dep[key]
            if document(m)["identity"]["stage"] != "candidate":
                raise ValueError("selection requires candidate dependencies")
            upstream = validate_cache_entry(m, p, expected_key=key, dependencies=children)
            if upstream["identity"]["stage"] != "candidate" or upstream["identity"]["mode"] != mode:
                raise ValueError("selection candidate stage/mode contradiction")
            evidence = _candidate_evidence(p, key)
            number(row["reserved_usd"], 0, 1_000_000)
            cost = sum(document(files["request.json"])["price"]["usd"] *
                       document(files["result.json"])["attempt"]["number"] for _, files, _ in children)
            if row["reserved_usd"] != cost:
                raise ValueError("selection cost contradicts conservative endpoint attempts")
            if {k: v for k, v in row.items() if k != "reserved_usd"} != evidence:
                raise ValueError("selection vector contradicts candidate report")
        for role in roles:
            group = [row for row in rows if row["role"] == role]
            if len({tuple(m["name"] for m in row["metrics"]) for row in group}) != 1:
                raise ValueError("same-role candidates disagree on required metrics")
            if len({dep[row["candidate_sha256"]][1]["source.gate.json"] for row in group}) != 1:
                raise ValueError("same-role candidates changed source gate/profile")
        result = fields(document(payloads["selection.json"]),
                        ("schema", "policy", "completion_reason", "selected", "attempted_candidates"))
        if (result["schema"] != "aimusic.audio.restyle-selection/1" or result["policy"] != POLICY
                or result["completion_reason"] not in ("search_complete", "budget_limited")
                or result["attempted_candidates"] != keys or {row["role"] for row in rows} != set(roles)):
            raise ValueError("selection declared inventory/completion contradiction")

        def comparison(row: dict[str, Any]) -> tuple[Any, ...]:
            values = {metric["name"]: metric["value"] for metric in row["metrics"]}
            return (*(values[name] * (-1 if DIRECTIONS[name] == "higher" else 1)
                      for name in policy["metric_order"] if name in values), row["reserved_usd"], row["candidate_sha256"])

        selected = [{"role": role, "candidate_sha256": min(
            (row for row in rows if row["role"] == role), key=comparison)["candidate_sha256"]} for role in roles]
        if result["selected"] != selected:
            raise ValueError("selection contradicts independently recomputed lexicographic winner")
    if set(bindings) != required:
        raise ValueError("unknown or missing stage identity bindings")
    return envelope
