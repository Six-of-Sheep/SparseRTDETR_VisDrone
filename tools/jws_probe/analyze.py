"""Score fixed OOF routing policies and paired group uncertainty on CPU."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata

from contract import load_checked, pin
from selection import RANDOM_SALT, salt_key, write_json

DRAWS = 2000
SEED = 20261122
POLICIES = ("conditional", "equal_dimension", "swapped", "R_def", "random", "oracle")


def matrix(x, z):
    return np.concatenate((x, z, (x[:, :, None] * z[:, None, :]).reshape(len(x), -1)), axis=1)


def ridge(X, y, train):
    mean = X[train].mean(axis=0)
    scale = X[train].std(axis=0)
    constant = X[train].max(axis=0) == X[train].min(axis=0)
    scale[constant] = 1
    standardized = (X[train] - mean) / scale
    intercept = y[train].mean()
    weight = np.linalg.solve(standardized.T @ standardized + np.eye(X.shape[1]),
                             standardized.T @ (y[train] - intercept))
    return {"mean": mean.tolist(), "scale": scale.tolist(),
            "weight": weight.tolist(), "intercept": float(intercept),
            "n_constant": int(constant.sum()), "train_rows": int(train.sum())}


def predict(X, fit):
    return (X - fit["mean"]) / fit["scale"] @ fit["weight"] + fit["intercept"]


def ranks(scores, ids, ascending=False):
    ordered = sorted(range(len(ids)), key=lambda i: (scores[i] if ascending else -scores[i], ids[i]))
    ranking = np.empty(len(ids), dtype=np.int64)
    ranking[ordered] = np.arange(1, len(ids) + 1)
    return ranking


def corr(first, second):
    ra, rb = [rankdata(x) for x in (first, second)]
    if len(ra) == 0 or ra.min() == ra.max() or rb.min() == rb.max():
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def intervals(groups):
    unique = sorted(set(groups))
    by_group = np.equal(np.asarray(unique)[:, None], np.asarray(groups)[None, :]).astype(np.int64)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(len(unique), size=(DRAWS, len(unique)))
    n_draw = by_group.sum(axis=1)[indices].sum(axis=1)

    def measure(values):
        aggregate = by_group @ values
        mean = float(values.mean())
        average_draw = aggregate[indices].sum(axis=1) / n_draw
        ci = np.percentile(average_draw, [2.5, 97.5])
        group_totals = {g: int(value) for g, value in zip(unique, aggregate)}
        return {
            "total": int(values.sum()),
            "mean_per_image": mean,
            "interval_mean_per_image": ci.tolist(),
            "interval_total_at_observed_n": (ci * len(values)).tolist(),
            "groups_positive": int((aggregate > 0).sum()),
            "groups_negative": int((aggregate < 0).sum()),
            "groups_zero": int((aggregate == 0).sum()),
            "largest_positive_group": int(aggregate.max()),
            "largest_negative_group": int(aggregate.min()),
            "leave_one_group_out_total_min": int(aggregate.sum() - aggregate.max()),
            "leave_one_group_out_total_max": int(aggregate.sum() - aggregate.min()),
            "group_totals": group_totals,
        }
    return measure


def policy_change(rows, a, b):
    """Exact added and lost targets when moving from selection b to a."""
    move = a.astype(int) - b.astype(int)
    add = np.array([row["H_added"] for row in rows])
    loss = np.array([row["H_lost"] for row in rows])
    return np.where(move == 1, add, np.where(move == -1, loss, 0)), np.where(
        move == 1, loss, np.where(move == -1, add, 0)
    )


def counts(values):
    return {"positive": int((values > 0).sum()), "negative": int((values < 0).sum()),
            "zero": int((values == 0).sum())}


def parse_bits(value, num_gt):
    return np.unpackbits(np.frombuffer(bytes.fromhex(value), dtype=np.uint8), bitorder="little")[:num_gt].astype(bool)


def verify_rows(rows, selected, c):
    pairs = [("IL", "IH"), ("FL", "FH")]
    if len(rows) != c["max_formal_forwards"] // 4 or len(rows) != len(selected):
        raise ValueError("Incomplete quartet rows")
    for row, expected in zip(rows, selected):
        for key in ("stable_image_id", "group_id", "fold"):
            if row[key] != expected[key]:
                raise ValueError(f"OOF row identity mismatch: {key}")
        if set(row["arms"]) != set(c["arms_per_image"]):
            raise ValueError("Missing an inference arm")
        for arm_l, arm_h in pairs:
            n = row["n_small"]
            a, b = (parse_bits(row["arms"][arm]["hits_bitset_little"], n) for arm in (arm_l, arm_h))
            if len(a) != n or len(b) != n:
                raise ValueError("Small-GT bitset is incomplete")
            for arm, hits in ((arm_l, a), (arm_h, b)):
                if int(hits.sum()) != row["arms"][arm]["hits"]:
                    raise ValueError("Per-arm counts disagree with the packed exact hits")
            w = row["warp"][arm_l[0]]
            if w["H_added"] != (b & ~a).sum() or w["H_lost"] != (a & ~b).sum():
                raise ValueError("Per-warp transitions disagree with the packed exact hits")
            if w["delta_hits"] != w["H_added"] - w["H_lost"]:
                raise ValueError("Inconsistent H-L counts")


def summarize_timing(rows):
    def stats(v):
        return {key: float(value) for key, value in zip(
            ("mean", "median", "p90", "min", "max"), (v.mean(), *np.percentile(v, [50, 90]), v.min(), v.max())
        )}

    series = {}
    for arm in ("IL", "IH", "FL", "FH"):
        basetimes, routetimes = [], []
        for row in rows:
            m = row["timing_ms"]
            a = m[arm]
            det_path = m["decode"] + m["H2D"] + sum(
                a[k] for k in ("resample", "detector", "inverse", "D2H", "rank_top600")
            )
            # Canonical H is generated once and reused by IH, and by FH if F is identity.
            is_shared_H = arm[1] == "H" and (arm[0] == "I" or row["F_is_identity"])
            if is_shared_H:
                det_path += m["demand_resize_H"]
            route_path = det_path + m["demand_network"] + m[arm[0] + "_features_R_def"]
            if not is_shared_H:
                route_path += m["demand_resize_H"]
            if arm[0] == "F":
                route_path += m["F_nodes"] + m["F_nodes_transfer"]
            basetimes.append(det_path)
            routetimes.append(route_path)
        series[arm] = (np.array(basetimes), np.array(routetimes))
    paths = {arm: {"image_to_top600_with_demand_ms": stats(t[1])} for arm, t in series.items()}
    for arm in ("IL", "IH"):
        paths[arm]["native_image_to_top600_ms"] = stats(series[arm][0])
    for w in "IF":
        paths[w+"_increment_H_minus_L_ms"] = stats(series[w+"H"][1] - series[w+"L"][1])
    stages = {
        k: stats(np.array([r["timing_ms"][k] for r in rows]))
        for k in ("decode", "H2D", "demand_resize_H", "demand_network", "F_nodes", "F_nodes_transfer",
                  "I_features_R_def", "F_features_R_def", "shared_wall_decode_through_preprocessing",
                  "quartet_wall_decode_to_top600")
    }
    per_arm = {
        arm: {k: stats(np.array([r["timing_ms"][arm][k] for r in rows]))
              for k in ("resample", "detector", "inverse", "D2H", "rank_top600", "arm_wall_prepared_input_to_top600", "cpu_score")}
        for arm in ("IL", "IH", "FL", "FH")
    }
    return {"path": paths, "shared_stages_ms": stages, "arm_stages_ms": per_arm,
            "method": "Synchronized, batch=1 stage time accounting, includes features and closed-form score, excludes audit I/O, truth scoring, ridge and live quota control",
            "deployment_route_arithmetic_timed": False}


def analyze(contract, root, *, rows_path=None):
    selected = json.loads(Path(contract["sample"]["path"]).read_bytes())["rows"]
    with (rows_path or (root / "ROWS_022.jsonl")).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    verify_rows(rows, selected, contract)
    groups = [r["group_id"] for r in rows]
    folds = np.array([r["fold"] for r in rows])
    ids = np.array([r["stable_image_id"] for r in rows])
    random = np.array([salt_key(RANDOM_SALT, si) for si in ids])
    gt = np.array([r["n_small"] for r in rows])
    measure = intervals(groups)
    x = np.asarray([r["warp"][w]["x"] for r in rows for w in "IF"])
    if not np.array_equal(x[::2], x[1::2]):
        raise ValueError("I and F demand features differ")
    z = np.asarray([r["warp"][w]["z"] for r in rows for w in "IF"])
    y = np.asarray([r["warp"][w]["delta_hits"] for r in rows for w in "IF"])
    rdef = np.asarray([r["warp"][w]["R_def"] for r in rows for w in "IF"])
    z_equal = np.repeat((z[::2] + z[1::2]) / 2, 2, axis=0)
    z_swap = z.reshape(len(rows), 2, 8)[:, ::-1, :].reshape(-1, 8)
    X, X_equal, X_swapped = (matrix(x, terms) for terms in (z, z_equal, z_swap))
    if X.shape != X_equal.shape or X.shape[1] != 71 or not np.isfinite((X, X_equal, X_swapped)).all():
        raise ValueError("Invalid feature dimensions or values")
    oof_scores = {policy: np.zeros(len(y)) for policy in POLICIES if policy != "random"}
    oof_rank = {policy: np.zeros(len(y), dtype=int) for policy in POLICIES}
    regression = {}
    for fold in range(4):
        train = np.repeat(folds != fold, 2)
        k = int((folds == fold).sum() // 4)
        fits = {"conditional": ridge(X, y, train), "equal_dimension": ridge(X_equal, y, train)}
        regression[str(fold)] = {"quota_per_warp": k, **fits}
        for j in range(2):
            idx = np.flatnonzero(folds == fold)
            pair = 2 * idx + j
            values = {
                "conditional": predict(X[pair], fits["conditional"]),
                "equal_dimension": predict(X_equal[pair], fits["equal_dimension"]),
                "swapped": predict(X_swapped[pair], fits["conditional"]),
                "R_def": rdef[pair],
                "random": random[idx],
                "oracle": y[pair],
            }
            for policy, value in values.items():
                if policy != "random":
                    oof_scores[policy][pair] = value
                oof_rank[policy][pair] = ranks(value, ids[idx], ascending=(policy == "random"))
    quota = (np.bincount(folds) // 4)[folds]
    oof_selected = {p: r <= np.repeat(quota, 2) for p, r in oof_rank.items()}
    for p, membership in oof_selected.items():
        if membership.sum() != 2 * sum(np.bincount(folds) // 4):
            raise ValueError(f"Incorrect frozen routing quota for {p}")
    oof = []
    for i, row in enumerate(rows):
        entry = {"stable_image_id": ids[i], "fold": int(folds[i]), "group_id": groups[i], "n_small": int(gt[i])}
        for j, w in enumerate("IF"):
            pair = 2 * i + j
            entry[w] = {
                p: {
                    "score": random[i] if p == "random" else float(oof_scores[p][pair]),
                    "rank": int(oof_rank[p][pair]),
                    "promote": bool(oof_selected[p][pair]),
                } for p in POLICIES
            }
        oof.append(entry)
    streams = {}
    for j, w in enumerate("IF"):
        w_rows = [r["warp"][w] for r in rows]
        selections = {p: v[j::2] for p, v in oof_selected.items()}
        reports = {}
        low = sum(r["arms"][w+"L"]["hits"] for r in rows)
        for policy, mask in selections.items():
            add, lose = policy_change(w_rows, mask, np.zeros(len(rows), dtype=bool))
            reports[policy] = {"added": int(add.sum()), "lost": int(lose.sum()), "net": int((add-lose).sum()),
                               "final_hits": int(low + (add-lose).sum())}
        pairs = [(p, None) for p in POLICIES]
        pairs += [("conditional", q) for q in POLICIES if q != "conditional"]
        diffs = {}
        for a, b in pairs:
            base = np.zeros(len(rows), dtype=bool) if b is None else selections[b]
            add, lose = policy_change(w_rows, selections[a], base)
            key = f"{a}-{b or 'all_L'}"
            diffs[key] = {
                "added": int(add.sum()), "lost": int(lose.sum()),
                "selected_only_by_first": int((selections[a] & ~base).sum()),
                "selected_only_by_second": int((base & ~selections[a]).sum()),
                **measure(add - lose),
                "folds": [
                    {"fold": i, "added": int(add[folds == i].sum()), "lost": int(lose[folds == i].sum()),
                     "net": int((add - lose)[folds == i].sum())} for i in range(4)
                ],
            }
        one = oof_scores["conditional"][j::2]
        sw = oof_scores["swapped"][j::2]
        outcome = y[j::2]
        streams[w] = {
            "absolute_policies": reports,
            "contrasts": diffs,
            "swap_prediction": {
                "conditional_rmse": float(np.sqrt(np.mean((one - outcome) ** 2))),
                "swap_rmse": float(np.sqrt(np.mean((sw - outcome) ** 2))),
                "fold_rank_correlations": [
                    corr(one[folds == f], sw[folds == f]) for f in range(4)
                ],
                "changed_rank_images": int(np.count_nonzero(
                    oof_rank["conditional"][j::2] != oof_rank["swapped"][j::2]
                )),
                "mean_absolute_rank_change": float(np.mean(np.abs(
                    oof_rank["conditional"][j::2] - oof_rank["swapped"][j::2]
                ))),
            },
        }
    paired = y[::2] - y[1::2]
    by_warp = {}
    for w in "IF":
        by_warp[w] = {
            scale: {
                "strict_hits": sum(r["arms"][w+scale]["hits"] for r in rows),
                "strict_hits_after_candidate_ignore": sum(r["arms"][w+scale]["hits_after_candidate_ignore"] for r in rows),
                "soft_sum": sum(r["arms"][w+scale]["soft_sum"] for r in rows),
            } for scale in "LH"
        }
        by_warp[w].update({
            "H_vs_L_added": sum(r["warp"][w]["H_added"] for r in rows),
            "H_vs_L_lost": sum(r["warp"][w]["H_lost"] for r in rows),
            "H_minus_L_strict_gain_distribution": dict(sorted(Counter(r["warp"][w]["delta_hits"] for r in rows).items())),
        })
    summary = {
        "n_images": len(rows), "n_groups": len(set(groups)), "n_small_gt": int(gt.sum()),
        "n_no_small_gt_images": int((gt == 0).sum()), "n_F_identity": sum(r["F_is_identity"] for r in rows),
        "fold_quota": {str(f): int(np.bincount(folds)[f] // 4) for f in range(4)},
        "absolute": by_warp,
        "I_delta_minus_F_delta": {
            **counts(paired), "histogram": dict(sorted(Counter(paired.tolist()).items())),
            **measure(paired), "ground_truth_gain_rank_correlation": corr(y[::2], y[1::2]),
            "ground_truth_gain_rank_corr_by_fold": [
                corr(y[::2][folds == f], y[1::2][folds == f]) for f in range(4)
            ],
            "oracle_membership_changed": int(np.count_nonzero(
                oof_selected["oracle"][::2] != oof_selected["oracle"][1::2]
            )),
        },
        "streams": streams, "timing_ms": summarize_timing(rows),
        "bootstrap": {"draws": DRAWS, "seed": SEED, "resampling": "whole atomic groups, frozen OOF decisions"},
    }
    write_json(root / "RIDGE_022.json", regression)
    write_json(root / "OOF_022.json", oof)
    write_json(root / "RESULT_022.json", summary)


def self_check():
    x = np.array([[1.0], [0.0], [2.0], [5.0]])
    z = np.array([[1.0], [1.0], [2.0], [2.0]])
    y = np.array([1.0, 1.0, 2.0, 2.0])
    m = matrix(x, z)
    train = np.array([True, True, False, False])
    fit = ridge(m, y, train)
    assert fit["n_constant"] == 1 and fit["intercept"] == 1
    assert np.allclose(predict(m, fit), 1)
    assert ranks([3, 3, 3], ["img-c", "img-b", "img-a"]).tolist() == [3, 2, 1]
    added, lost = policy_change([{"H_added": 3, "H_lost": 2}], np.array([False]), np.array([True]))
    assert added.tolist() == [2] and lost.tolist() == [3]
    ci = intervals(["g1", "g2"])(np.array([0, 0]))
    assert ci["interval_mean_per_image"] == [0.0, 0.0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    c = load_checked(args.contract)
    self_check()
    if args.self_check:
        print("CPU ridge and paired-score checks passed")
    else:
        output = args.contract.parent
        inference = json.loads((output / "INFERENCE_022.json").read_bytes())
        if inference["status"] != "PASS" or inference["contract_sha256"] != c["contract_sha256"]:
            raise ValueError("Inference did not pass under this contract")
        start = time.perf_counter()
        analyze(c, output)
        write_json(output / "ANALYSIS_022.json", {
            "status": "PASS", "elapsed_seconds": time.perf_counter() - start,
            "contract_sha256": c["contract_sha256"],
            "artifacts": [pin(output / name) for name in ("ROWS_022.jsonl", "RIDGE_022.json", "OOF_022.json", "RESULT_022.json")],
        })
