"""Independent serialized chunk/PCM custody checks; no production DSP imports.

Candidate graphs describe a transformed response for every slot. Bypass belongs
in the dry-render lane and cannot be disguised as endpoint success evidence.
"""
from __future__ import annotations

import math
import struct
from typing import Any, Mapping, Sequence

from aimusic.audio.restyle_cache_validation import (
    MAX_AUDIO, canonical, digest, document, fields, integer, validate_wave,
)


def validate_plan(payload: bytes) -> dict[str, Any]:
    plan = fields(document(payload), ("schema", "sample_rate", "total_frames", "max_chunk_frames",
                                      "overlap_bars", "seam_on_boundary_lvl", "boundaries", "chunks"))
    if plan["schema"] != "aimusic.audio.restyle-chunk-plan/1":
        raise ValueError("unsupported cached chunk plan")
    integer(plan["sample_rate"], 8000, 192000)
    total = integer(plan["total_frames"], 1, MAX_AUDIO // 2)
    maximum = integer(plan["max_chunk_frames"], 1, 192000 * 190)
    overlap = integer(plan["overlap_bars"], 0, 64)
    level = integer(plan["seam_on_boundary_lvl"], 0, 32)
    boundaries = plan["boundaries"]
    if not isinstance(boundaries, list) or not 2 <= len(boundaries) <= 100_000:
        raise ValueError("chunk boundary inventory outside bound")
    for row in boundaries:
        fields(row, ("bar", "frame", "boundary_lvl"))
        integer(row["bar"], 0, 1_000_000)
        integer(row["frame"], 0, total)
        integer(row["boundary_lvl"], 0, 32)
    if (boundaries[0]["frame"] != 0 or boundaries[-1]["frame"] != total
            or any(a["frame"] >= b["frame"] or a["bar"] >= b["bar"] for a, b in zip(boundaries, boundaries[1:]))):
        raise ValueError("unordered or incomplete structural coverage")
    chunks = plan["chunks"]
    if not isinstance(chunks, list) or not 1 <= len(chunks) <= 128:
        raise ValueError("chunk inventory outside cache bound")
    # Independently derive strongest eligible seam, then longest range on ties.
    starts, cursor, last = [0], 0, len(boundaries) - 1
    while boundaries[cursor]["frame"] + maximum < total:
        eligible = [(b["boundary_lvl"], b["frame"], i) for i, b in enumerate(boundaries)
                    if cursor < i < last and b["frame"] - boundaries[cursor]["frame"] <= maximum
                    and b["boundary_lvl"] >= level]
        if not eligible:
            raise ValueError("no bounded structural seam")
        cursor = max(eligible)[2]
        starts.append(cursor)
        if len(starts) > 128:
            raise ValueError("chunk plan exceeds cache count bound")
    starts.append(last)
    expected = []
    for index, (a, b) in enumerate(zip(starts, starts[1:])):
        lo = max(0, a - overlap) if index else a
        hi = min(last, b + overlap) if index < len(starts) - 2 else b
        while boundaries[hi]["frame"] - boundaries[lo]["frame"] > maximum and hi > b:
            hi -= 1
        while boundaries[hi]["frame"] - boundaries[lo]["frame"] > maximum and lo < a:
            lo += 1
        expected.append({"index": index, "core_start_frame": boundaries[a]["frame"],
                         "core_end_frame": boundaries[b]["frame"], "source_start_frame": boundaries[lo]["frame"],
                         "source_end_frame": boundaries[hi]["frame"], "start_bar": boundaries[a]["bar"],
                         "end_bar": boundaries[b]["bar"], "seam_boundary_lvl": boundaries[a]["boundary_lvl"] if index else None})
    if canonical(chunks) != canonical(expected):
        raise ValueError("chunk plan contradicts canonical ordered coverage")
    return plan


def wave_evidence(payload: bytes, request: Mapping[str, Any], tolerance: int = 0, *,
                  native: bool = False) -> tuple[dict[str, Any], bytes]:
    if not native:
        validate_wave(payload, request, tolerance)
    if (not 44 <= len(payload) <= MAX_AUDIO or payload[:4] != b"RIFF" or payload[8:12] != b"WAVE"
            or struct.unpack_from("<I", payload, 4)[0] + 8 != len(payload)):
        raise ValueError("invalid native source container")
    offset, count = 12, 0
    fmt = pcm = None
    while offset < len(payload):
        count += 1
        if count > 128 or offset + 8 > len(payload):
            raise ValueError("native source chunk count/header outside bound")
        size = struct.unpack_from("<I", payload, offset + 4)[0]
        kind = payload[offset:offset + 4]
        start = offset + 8
        offset = start + size + size % 2
        if offset > len(payload):
            raise ValueError("truncated native source chunk")
        if kind == b"fmt ":
            if fmt is not None or pcm is not None or size not in (16, 18):
                raise ValueError("duplicate or unordered native format")
            fmt = payload[start:start + size]
        elif kind == b"data":
            if fmt is None or pcm is not None:
                raise ValueError("duplicate or unordered native samples")
            pcm = payload[start:start + size]
    if fmt is None or pcm is None:
        raise ValueError("missing native source format/samples")
    encoding, channels, rate, byte_rate, align, bits = struct.unpack_from("<HHIIHH", fmt)
    width = bits // 8
    if ((encoding, bits) not in (((1, 16), (3, 32)) if native else ((1, 16),))
            or channels != request["channels"] or rate != request["sample_rate"]
            or align != channels * width or byte_rate != rate * align or len(pcm) % align
            or (len(fmt) == 18 and fmt[16:] != b"\0\0")):
        raise ValueError("native source format contradicts request")
    frames = len(pcm) // align
    if not request["expected_frames"] <= frames <= request["expected_frames"] + tolerance:
        raise ValueError("native source horizon contradicts request")
    peak = 0.0
    for (value,) in struct.iter_unpack("<f" if width == 4 else "<h", pcm):
        if width == 4 and (not math.isfinite(value) or not -1 <= value <= 1):
            raise ValueError("native FLOAT32 samples must be finite and normalized")
        peak = max(peak, abs(value))
    return {"sample_rate": rate, "channels": channels, "frames": frames, "sample_width": width,
            "size": len(payload), "sha256": digest(payload), "peak": peak if width == 4 else int(peak),
            "pcm_sha256": digest(pcm)}, pcm


def encode_wave(pcm: bytes, rate: int, channels: int) -> bytes:
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, channels, rate, rate * channels * 2, channels * 2, 16)
            + b"data" + struct.pack("<I", len(pcm)) + pcm)


def _mix(left: bytes, right: bytes, channels: int) -> tuple[bytes, int]:
    frames = len(left) // (channels * 2)
    if not frames or len(right) != len(left):
        raise ValueError("invalid cached seam width")
    output, clipped = bytearray(), 0
    for sample, ((a,), (b,)) in enumerate(zip(struct.iter_unpack("<h", left), struct.iter_unpack("<h", right))):
        frame = sample // channels
        if frames == 1:
            x = y = math.sqrt(.5)
        elif frame == 0:
            x, y = 1., 0.
        elif frame == frames - 1:
            x, y = 0., 1.
        else:
            theta = math.pi * frame / (2 * (frames - 1))
            x, y = math.cos(theta), math.sin(theta)
        value = round(a * x + b * y)
        limited = min(32767, max(-32768, value))
        clipped += limited != value
        output.extend(struct.pack("<h", limited))
    return bytes(output), clipped


def validate_reconstruction(plan_payload: bytes, record_payload: bytes, source_wav: bytes,
                            output_wav: bytes, endpoints: Sequence[Mapping[str, bytes]]) -> dict[str, Any]:
    """Recheck exact slices, response ordering, every operation and final PCM bytes."""
    plan = validate_plan(plan_payload)
    record = document(record_payload)
    fields(record, ("schema", "plan_sha256", "source", "channel_policy", "tolerance_frames", "chunks", "joins", "output",
                    *(("source_conversions",) if "source_conversions" in record else ())))
    if (record["schema"] != "aimusic.audio.restyle-reconstruction/1" or record["plan_sha256"] != digest(plan_payload)
            or record["channel_policy"] != "preserve" or len(endpoints) != len(plan["chunks"])):
        raise ValueError("reconstruction plan/channel/inventory contradiction")
    tolerance = integer(record["tolerance_frames"], 0, plan["sample_rate"])
    requests = [document(item["request.json"]) for item in endpoints]
    channels = integer(requests[0]["channels"], 1, 2)
    expected_wave = {"sample_rate": plan["sample_rate"], "channels": channels,
                     "expected_frames": plan["total_frames"], "max_response_size": MAX_AUDIO}
    source, source_pcm = wave_evidence(source_wav, expected_wave, native=True)
    source_width = channels * source["sample_width"]
    conversions = []
    width = channels * 2
    chunks = plan["chunks"]
    joins: list[dict[str, Any]] = []
    for a, b in zip(chunks, chunks[1:]):
        start = max(a["source_start_frame"], b["source_start_frame"])
        end = min(a["source_end_frame"], b["source_end_frame"])
        if start < end:
            if not a["core_start_frame"] <= start <= b["core_start_frame"] <= end <= b["core_end_frame"]:
                raise ValueError("overlap exceeds adjacent chunk cores")
            kind = "equal_power"
        else:
            start = end = b["core_start_frame"]
            kind = "hard_boundary"
        if joins and joins[-1]["end_frame"] > start:
            raise ValueError("ambiguous intersecting seams")
        joins.append({"left_index": a["index"], "right_index": b["index"], "start_frame": start,
                      "end_frame": end, "kind": kind, "clipped_samples": 0})
    inputs, custody = [], []
    for i, (chunk, endpoint, request) in enumerate(zip(chunks, endpoints, requests)):
        start, end = chunk["source_start_frame"], chunk["source_end_frame"]
        count = end - start
        raw_source = source_pcm[start * source_width:end * source_width]
        if source["sample_width"] == 4:
            converted, clipped = bytearray(), 0
            for (sample,) in struct.iter_unpack("<f", raw_source):
                rounded = round(sample * 32768)
                limited = min(32767, max(-32768, rounded))
                clipped += rounded != limited
                converted.extend(struct.pack("<h", limited))
            exact_source = encode_wave(bytes(converted), plan["sample_rate"], channels)
            conversions.append({"chunk_index": i, "policy": "float32_to_pcm16_round_even_saturate_v1",
                                "source_pcm_sha256": digest(raw_source), "request_pcm_sha256": digest(bytes(converted)),
                                "request_wav_sha256": digest(exact_source), "clipped_samples": clipped})
        else:
            exact_source = source_wav if start == 0 and end == plan["total_frames"] else encode_wave(
                raw_source, plan["sample_rate"], channels)
        if (endpoint["source.wav"] != exact_source or request["source_sha256"] != digest(exact_source)
                or request["source_size"] != len(exact_source) or request["expected_frames"] != count
                or request["sample_rate"] != plan["sample_rate"] or request["channels"] != channels
                or document(endpoint["wave.policy.json"])["tolerance_frames"] != tolerance):
            raise ValueError("endpoint substitution contradicts exact original chunk")
        response = document(endpoint["result.json"])["response"]
        evidence, pcm = wave_evidence(endpoint["response.wav"], request, tolerance)
        if response["sha256"] != evidence["sha256"] or response["size"] != evidence["size"]:
            raise ValueError("reconstruction response custody contradiction")
        inputs.append(pcm[:count * width])
        if not any(inputs[-1]):
            raise ValueError("trimmed response is silent")
        lo = (joins[i - 1]["start_frame"] if i else 0) - start
        hi = (joins[i]["end_frame"] if i < len(joins) else plan["total_frames"]) - start
        if not 0 <= lo < hi <= count:
            raise ValueError("invalid used chunk range")
        if not any(inputs[-1][lo * width:hi * width]):
            raise ValueError("retained provider interval is silent")
        trims = []
        for a, b, reason in ((0, lo, "unused_context"), (hi, count, "unused_context"),
                             (count, evidence["frames"], "provider_tail")):
            if a < b:
                trims.append({"chunk_index": i, "start_frame": a, "end_frame": b, "reason": reason})
        custody.append({"index": i, "transformed": True, "source_start_frame": start, "source_end_frame": end,
                        "core_start_frame": chunk["core_start_frame"], "core_end_frame": chunk["core_end_frame"],
                        "source_pcm_sha256": digest(raw_source), "request_sha256": digest(endpoint["request.json"]),
                        "attempt_sha256": response["attempt_sha256"], "response_sha256": response["sha256"],
                        "input_frames": evidence["frames"], "used_start_frame": lo, "used_end_frame": hi, "trims": trims})
    output = bytearray()
    for i, (chunk, pcm) in enumerate(zip(chunks, inputs)):
        start = chunk["source_start_frame"]
        lo = joins[i - 1]["end_frame"] if i else 0
        hi = joins[i]["start_frame"] if i < len(joins) else plan["total_frames"]
        output.extend(pcm[(lo - start) * width:(hi - start) * width])
        if i < len(joins) and joins[i]["kind"] == "equal_power":
            a, b = joins[i]["start_frame"], joins[i]["end_frame"]
            right = chunks[i + 1]["source_start_frame"]
            mixed, clipped = _mix(pcm[(a - start) * width:(b - start) * width],
                                  inputs[i + 1][(a - right) * width:(b - right) * width], channels)
            output.extend(mixed)
            joins[i]["clipped_samples"] = clipped
    expected = (endpoints[0]["response.wav"] if len(chunks) == 1 and not custody[0]["trims"] else
                encode_wave(bytes(output), plan["sample_rate"], channels))
    final, _ = wave_evidence(output_wav, expected_wave)
    expected_record = {"schema": "aimusic.audio.restyle-reconstruction/1", "plan_sha256": digest(plan_payload),
                       "source": source, "channel_policy": "preserve", "tolerance_frames": tolerance,
                       "chunks": custody, "joins": joins, "output": final}
    if conversions:
        expected_record["source_conversions"] = conversions
    if output_wav != expected or canonical(expected_record) != record_payload:
        raise ValueError("reconstruction operations or final output contradict independent custody")
    return plan
