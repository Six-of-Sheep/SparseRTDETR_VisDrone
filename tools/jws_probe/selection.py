"""Freeze the selected images and cross-validation folds without reading payloads."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

CALIBRATION_SHA = "6806c3362724087d7e7afc980cb218a3a0795938c528daecf0de71831abcaabb"
SALT = "022-jws-pilot-v1"
RANDOM_SALT = "022-jws-random-v1"
SAMPLE_COUNT = 192
EXPECTED_ORDER_SHA = "f983c6c74e675575f5703d70fd52f615b6e1d54a662d6c9b860aad0a4ce0d038"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def salt_key(salt, image_id):
    return digest(f"{salt}:{image_id}".encode())


def sample(calibration_path, release_src):
    sys.path.insert(0, str(release_src / "src"))
    from sparse_rtdetr.data_protocol.split import ImageIdentity, build_atomic_groups

    raw = calibration_path.read_bytes()
    if digest(raw) != CALIBRATION_SHA:
        raise ValueError("Calibration manifest SHA mismatch")
    doc = json.loads(raw)
    rows = doc["records"]
    if len(rows) != 4558 or len({r["stable_image_id"] for r in rows}) != 4558:
        raise ValueError("Calibration manifest has the wrong image identities")
    groups = build_atomic_groups([
        ImageIdentity(r["relative_path"], r["sequence_key"], r["image_sha256"]) for r in rows
    ])
    if len(groups) != 151:
        raise ValueError("Unexpected calibration atomic group count")
    group_by_path = {path: g.group_id for g in groups for path in g.image_paths}
    ordered = sorted(rows, key=lambda r: (salt_key(SALT, r["stable_image_id"]), r["stable_image_id"]))
    selected = ordered[:SAMPLE_COUNT]
    order_sha = digest(compact([r["stable_image_id"] for r in selected]))
    if order_sha != EXPECTED_ORDER_SHA:
        raise ValueError("Ordered stable image IDs disagree with the independent sample recomputation")
    counts = Counter(group_by_path[r["relative_path"]] for r in selected)
    load = [0] * 4
    fold_for_group = {}
    for group in sorted(counts, key=lambda g: (-counts[g], g)):
        fold = min(range(4), key=lambda f: (load[f], f))
        fold_for_group[group] = fold
        load[fold] += counts[group]
    result = []
    for row in selected:
        group = group_by_path[row["relative_path"]]
        result.append({**row, "group_id": group, "fold": fold_for_group[group]})
    return {
        "calibration_sha256": CALIBRATION_SHA,
        "population": len(rows),
        "population_atomic_groups": len(groups),
        "selected_atomic_groups": len(counts),
        "sample_salt": SALT,
        "salt_serialization": "UTF-8(salt + ':' + stable_image_id)",
        "ordered_stable_ids_sha256": order_sha,
        "ordered_group_fold_sha256": digest(compact([
            [r["stable_image_id"], r["group_id"], r["fold"]] for r in result
        ])),
        "fold_sizes": load,
        "fold_upgrade_quotas": [n // 4 for n in load],
        "rows": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("release_src", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, sample(args.calibration, args.release_src))
