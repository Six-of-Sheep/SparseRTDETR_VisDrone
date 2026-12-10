"""Exercise the historical rank/ignore interfaces and the complete CPU output path."""
import argparse
import json
from pathlib import Path
import tempfile

import torch

from analyze import analyze
from contract import ARMS, load_checked
from infer import history_imports, score_quartet
from selection import compact, digest, write_json


def fixtures():
    from sparse_rtdetr.r0.evaluation import rank_candidates

    shared_times = (
        "decode", "H2D", "demand_resize_H", "demand_network", "F_nodes", "F_nodes_transfer",
        "I_features_R_def", "F_features_R_def", "shared_wall_decode_through_preprocessing",
        "quartet_wall_decode_to_top600",
    )
    arm_times = ("resample", "detector", "inverse", "D2H", "rank_top600", "arm_wall_prepared_input_to_top600")
    for i in range(16):
        key = digest(str(i).encode())
        row = {"stable_image_id": key, "width": 64, "height": 64, "group_id": f"group-{i//2}", "fold": i//4}
        annotation = b"10,10,8,8,0,0,0,0\n"
        if i % 4:
            annotation += b"24,24,8,8,1,1,0,0\n"
        # Top-ranked query can hit. Other queries are fully inside the ignore region.
        logits = torch.full((300, 10), -2.0, dtype=torch.float32)
        logits[0, 0] = 2.0
        base = torch.tensor([14, 14, 8, 8], dtype=torch.float32).repeat(300, 1)
        candidates = {}
        for j, arm in enumerate(ARMS):
            boxes = base.clone()
            yes = (i+j) % 3 == 0
            if yes:
                boxes[0, :2] = 28
            candidates[arm] = rank_candidates(logits, boxes / 64, row, 600)
        packet = {
            "stable_image_id": key, "F_node_sha256": key, "F_is_identity": False,
            "access": {"image": {"sha256": key}, "annotation": {"sha256": digest(annotation)}},
            "timing_ms": {**dict.fromkeys(shared_times, 1.0), **{a: dict.fromkeys(arm_times, 1.0) for a in ARMS}},
            "warp": {
                "I": {"x": [float(i)]*7, "z": [1.0]*8, "R_def": float(i), "demand_sum": float(i)},
                "F": {"x": [float(i)]*7, "z": [float(i % 3 + 1)]*8, "R_def": float(16-i), "demand_sum": float(i)},
            },
            "candidates": candidates,
        }
        yield row, annotation, packet


def smoke(c):
    history_imports(Path(c["release_021"]))
    if torch.cuda.is_available():
        raise ValueError("Score smoke must hide CUDA")
    torch.set_num_threads(1)
    selected, scored = [], []
    for row, raw, packet in fixtures():
        selected.append(row)
        actual = score_quartet(row, raw, json.loads(compact(packet)))
        n = int(row["fold"] * 4 + len(scored) % 4) % 4 != 0
        assert actual["n_small"] == n
        assert all(a["ignored_candidate_count"] > 0 for a in actual["arms"].values())
        assert any(a["hits"] == 1 for a in actual["arms"].values()) == n
        assert all(a["hits"] == a["hits_after_candidate_ignore"] for a in actual["arms"].values())
        scored.append(actual)
    with tempfile.TemporaryDirectory(prefix="probe022-cpu-fixture-") as tmp:
        root = Path(tmp)
        sample = root / "sample.json"
        write_json(sample, {"rows": selected})
        (root / "ROWS_022.jsonl").write_bytes(b"\n".join(compact(r) for r in scored) + b"\n")
        analyze({"sample": {"path": str(sample)}, "max_formal_forwards": len(scored) * 4, "arms_per_image": ARMS}, root)
        result = json.loads((root / "RESULT_022.json").read_bytes())
        fits = json.loads((root / "RIDGE_022.json").read_bytes())
        oof = json.loads((root / "OOF_022.json").read_bytes())
        assert result["n_no_small_gt_images"] == 4
        assert result["fold_quota"] == {str(i): 1 for i in range(4)}
        assert len(fits["0"]["conditional"]["weight"]) == 71 and len(oof) == 16
        assert {"conditional-equal_dimension", "conditional-R_def", "conditional-swapped"} <= set(result["streams"]["F"]["contrasts"])
        assert result["bootstrap"]["draws"] == 2000
    print("PASS synthetic historic ranking -> ignore -> 16 quartets -> OOF -> serialized results; real input reads 0, detector forwards 0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    args = parser.parse_args()
    smoke(load_checked(args.contract))
