"""Replay seed-73 top-eight recall from the archived scored candidate pools."""

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def groove_scores(genre):
    tables = json.loads((ROOT / f"{genre}-tables.json").read_text())

    def logp(version, src, dst):
        row = tables[version][src]
        return math.log((row[dst] + 1) / (sum(row) + len(row)))

    return [[logp("new", i, j) - logp("old", i, j) for j in range(4)] for i in range(4)]


def reserve(ranked):
    """Protect the first four, then promote missing families before subdivisions."""
    chosen = ranked[:4]
    labels = {item[5] for item in chosen}
    families = {label // 2 for label in labels}
    extra = []
    for item in ranked[4:]:
        label = item[5]
        if label in labels:
            continue
        labels.add(label)
        (extra if label // 2 in families else chosen).append(item)
        families.add(label // 2)
    promoted = chosen[4:] + extra
    return (chosen + extra + [item for item in ranked[4:] if item not in promoted])[:8]


def replay():
    deltas = {genre: groove_scores(genre) for genre in "fp"}
    results = defaultdict(list)
    with gzip.open(ROOT / "probes.jsonl.gz", "rt") as probes:
        for line in probes:
            tag, sample, index, down, change, src, pool = json.loads(line)
            groups = ["all"] + (["down"] if down else []) + (["change"] if change else [])
            for version in (("baseline", "retrained") if sample == "fixed" else ("live",)):
                if version == "retrained":
                    for item in pool:
                        item[6] += deltas[tag[0]][src][item[5]]
                ranked = sorted(pool, key=lambda x: (-x[6], x[1:6]))
                eligible = [item for item in ranked if item[0]]
                if len(eligible) < 8:
                    raise ValueError(f"Insufficient candidates at {tag} {index}")
                reference = ranked[:8]
                for stage, selected in (("ranked", eligible[:8]), ("diverse", reserve(eligible))):
                    recall = sum(item in reference for item in selected) / 8
                    regret = mean(x[6] for x in reference) - mean(x[6] for x in selected)
                    for prefix in (tag, tag[0], "total"):
                        for group in groups:
                            results[prefix, group, stage, version].append((recall, regret))
    return results


def main():
    results = replay()
    with (ROOT / "summary.csv").open() as summary:
        for row in csv.DictReader(summary):
            key = tuple(row[field] for field in ("tag", "group", "stage", "version"))
            values = results.pop(key)
            actual = (len(values), *(round(mean(col), 6) for col in zip(*values)))
            expected = (int(row["n"]), float(row["recall"]), float(row["regret"]))
            if actual != expected:
                raise ValueError(f"{key} produced {actual}, expected {expected}")
            if key[1:] == ("all", "diverse", "live"):
                print(f"{key[0]:5}  n={actual[0]:4}  recall={actual[1]:.2%}  regret={actual[2]:.6f}")
    if results:
        raise ValueError("Missing summary rows")


if __name__ == "__main__":
    main()
