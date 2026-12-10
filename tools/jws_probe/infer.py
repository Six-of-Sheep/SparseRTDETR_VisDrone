"""Run frozen M1 on four real canvases per selected image, scoring each on CPU."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torchvision.transforms.v2 import functional as TF

from contract import campaign_size, load_checked
from selection import compact, digest, write_json


def history_imports(release):
    for path in (release, release / "src", release / "tools/r28"):
        sys.path.insert(0, str(path))


def audited_read(ref):
    raw = Path(ref["path"]).read_bytes()
    if len(raw) != ref["bytes"] or digest(raw) != ref["sha256"]:
        raise ValueError(f"Input digest mismatch: {ref['path']}")
    return raw


def node_digest(plan):
    data = b"".join(t.cpu().numpy().astype("<f8", copy=False).tobytes() for t in (plan.gx, plan.gy))
    return hashlib.sha256(data).hexdigest()


def features(demand, gx, gy, rdef):
    d = demand[0]
    h, w = d.shape
    quadrants = (d[:h//2, :w//2], d[:h//2, w//2:], d[h//2:, :w//2], d[h//2:, w//2:])
    x = [float(v) for v in (d.mean(), d.std(), d.max(), *(q.mean() for q in quadrants))]
    z = []
    for axis in (gx, gy):
        mag = 1 / ((axis.shape[-1] - 1) * np.diff(axis[0]))
        z.extend(float(v) for v in (mag.min(), mag.max(), mag.mean(), mag.std()))
    return {
        "x": x,
        "z": z,
        "R_def": float(rdef(demand, gx, gy, scale_factor=1.0)[0]),
        "demand_sum": float(d.sum()),
    }


def outcomes(gt, classes, scores, boxes):
    if not len(gt["classes"]) or not len(classes):
        return np.zeros(len(gt["classes"]), dtype=bool), 0.0
    xyxy = np.asarray(gt["boxes"], dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64)
    intersection = np.clip(
        np.minimum(xyxy[:, None, 2:], boxes[None, :, 2:])
        - np.maximum(xyxy[:, None, :2], boxes[None, :, :2]), 0, None,
    ).prod(axis=2)
    union = (xyxy[:, 2:] - xyxy[:, :2]).prod(axis=1)[:, None] + (
        boxes[:, 2:] - boxes[:, :2]
    ).prod(axis=1)[None, :] - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    same = gt["classes"][:, None] == classes[None, :]
    hits = np.any(same & (iou >= 0.75), axis=1)
    soft = np.where(same, scores[None, :] / (1 + np.exp((0.75 - iou) / 0.08)), 0).max(axis=1)
    return hits, float(soft.sum())


def take_small_ground_truth(row, ann_bytes):
    from sparse_rtdetr.baseline import primary_evaluator as primary
    from sparse_rtdetr.data_protocol.evaluation import PrimaryImageV2
    from sparse_rtdetr.localization.data import parse_raw
    from sparse_rtdetr.r0.evaluation import bridge_inputs, truth
    from th2_core import SMALL_AREA

    parsed = parse_raw(ann_bytes, row["stable_image_id"])
    dataset, _, counts = bridge_inputs([row], [parsed], [])
    small = [
        a for a in dataset["annotations"]
        if not a["iscrowd"] and a["area"] <= SMALL_AREA
    ]
    from_xywh = np.asarray([a["bbox"] for a in small], dtype=np.float64).reshape(-1, 4)
    from_xywh[:, 2:] += from_xywh[:, :2]
    image = PrimaryImageV2(row["stable_image_id"], row["width"], row["height"])
    ignore = primary._build_integral(image, [g for g in truth(row, parsed) if g.category_id == 0])
    return {"classes": np.array([a["category_id"] for a in small]), "boxes": from_xywh}, (ignore, image), counts


def score(candidates, gt, ignore_input):
    from sparse_rtdetr.baseline import primary_evaluator as primary
    from th2_core import outcomes as endpoint_outcomes

    if len(candidates) != 600:
        raise ValueError("Incorrect global top600 count")
    classes = np.asarray([p["category_id"] for p in candidates])
    scores = np.asarray([p["score"] for p in candidates])
    boxes = np.asarray([p["bbox_xyxy"] for p in candidates])
    hits, soft = outcomes(gt, classes, scores, boxes)
    legacy_iou, _ = endpoint_outcomes(gt["boxes"], gt["classes"], classes, scores, boxes)
    if not np.array_equal(hits, legacy_iou >= 0.75):
        raise ValueError("Strict score differs from the 021 endpoint")
    retained = np.array([
        primary._ignored_fraction(*ignore_input, tuple(p["bbox_xyxy"])) < 0.5 for p in candidates
    ])
    filtered_hits, _ = outcomes(gt, classes[retained], scores[retained], boxes[retained])
    return {
        "hits": int(hits.sum()),
        "soft_sum": soft,
        "hits_after_candidate_ignore": int(filtered_hits.sum()),
        "ignored_candidate_count": int((~retained).sum()),
        "hits_bitset_little": np.packbits(hits, bitorder="little").tobytes().hex(),
    }, hits


def synthetic_score_checks():
    gt = {"classes": np.array([1, 2]), "boxes": np.array([[0, 0, 4, 4], [0, 0, 4, 4]])}
    hits, q = outcomes(gt, np.array([1]), np.array([0.9]), np.array([[0, 0, 3, 4]]))
    if not np.array_equal(hits, [True, False]) or abs(q - 0.45) > 1e-14:
        raise ValueError("Failed inclusive IoU or missing-class scoring check")
    if outcomes(gt, np.empty(0), np.empty(0), np.empty((0, 4)))[1] != 0:
        raise ValueError("Empty-candidate score is nonzero")
    gt = {"classes": np.empty(0), "boxes": np.empty((0, 4))}
    no_hits, q = outcomes(gt, np.ones(1), np.ones(1), np.ones((1, 4)))
    if len(no_hits) or q != 0:
        raise ValueError("Empty-GT scoring failed")


class Runtime:
    def __init__(self, c):
        from elastic_multiscale_021_stage6 import load_trained_arm_ema
        from elastic_multiscale_021_train import _state_dict_sha256
        from elastic_multiscale_021_control import setup_deterministic_cuda
        from route_a_stage1_control import load_demand_net
        from sparse_rtdetr.research import elastic_multiscale_021 as E21

        self.c = c
        self.digest_model = _state_dict_sha256
        self.clock = time.perf_counter()
        setup_deterministic_cuda(torch, allow_tf32=False)
        self.device = torch.device("cuda:0")
        self.net, self.demand_state = load_demand_net({"references": {"demand_net": c["demand_net"]}}, self.device)
        det = load_trained_arm_ema(Path(c["round_021"]), "M1", self.device)
        if det["pin"] != c["m1_ema"] or self.digest_model(det["doc"]["ema_det"]) != c["m1_state_sha256"]:
            raise ValueError("Unexpected frozen M1 weight identity")
        self.model, self.cache = det["model"], det["ecache"]
        self.ema_before = self.digest_model(self.model.state_dict())
        if self.ema_before != c["m1_state_sha256"]:
            raise ValueError("M1 runtime state differs from the frozen EMA")
        if [list(E21.L_HW), list(E21.H_HW)] != [c["canvas"]["L"], c["canvas"]["H"]]:
            raise ValueError("021 scale mismatch")
        if any(p.requires_grad for net in (self.net, self.model) for p in net.parameters()):
            raise ValueError("Unexpected mutable detector or demand parameters")
        self.forwards = 0

    def timed(self, timings, key, fn):
        start = time.perf_counter()
        value = fn()
        torch.cuda.synchronize()
        timings[key] = 1000 * (time.perf_counter() - start)
        return value

    def to_original(self, u8):
        return u8.to(device=self.device, dtype=torch.float32, non_blocking=True).unsqueeze(0).mul_(1.0 / 255.0)

    def forward(self, canvas, tag):
        from sparse_rtdetr.research import elastic_multiscale_021 as E21

        self.cache.set_resolution(tuple(self.c["canvas"][tag]))
        with E21.set_model_scale(self.model, tag):
            self.forwards += 1
            return self.model(canvas)

    def geometry(self, x, timings):
        from route_a_stage1_bench import _fast_rdef_from_plan
        from route_a_stage1_control import extract_demand_tensor
        from sparse_rtdetr.research import elastic_multiscale_021 as E21
        from sparse_rtdetr.research import r28_fovea_geo as FG

        demand_h = self.timed(timings, "demand_resize_H", lambda: E21.resize_to_canvas_gpu(x, E21.H_HW))
        demand = self.timed(timings, "demand_network", lambda: extract_demand_tensor(self.net, demand_h))
        plan = self.timed(timings, "F_nodes", lambda: FG.plan_from_demand(demand))
        gx, gy = plan.gx.numpy(), plan.gy.numpy()
        z_identity_x = np.linspace(0, 1, gx.shape[-1])[None, :]
        z_identity_y = np.linspace(0, 1, gy.shape[-1])[None, :]
        d = demand.numpy()
        start = time.perf_counter()
        f = features(d, gx, gy, _fast_rdef_from_plan)
        timings["F_features_R_def"] = 1000 * (time.perf_counter() - start)
        start = time.perf_counter()
        i = features(d, z_identity_x, z_identity_y, _fast_rdef_from_plan)
        i["z"] = [1.0, 1.0, 1.0, 0.0] * 2
        i["R_def"] = float(d.sum() * np.log(1.5))
        timings["I_features_R_def"] = 1000 * (time.perf_counter() - start)
        plan_dev = self.timed(timings, "F_nodes_transfer", lambda: plan.to(self.device))
        return plan, plan_dev, {"I": i, "F": f}, demand_h

    def render(self, x, plan, arm, demand_h):
        from sparse_rtdetr.research import elastic_multiscale_021 as E21
        from sparse_rtdetr.research import r28_fovea as FV

        scale = tuple(self.c["canvas"][arm[1]])
        if arm[0] == "I" or bool(plan.identity.all()):
            return demand_h if arm[1] == "H" else E21.resize_to_canvas_gpu(x, scale)
        return FV.resample(x, plan, scale)[0]

    def mapped_boxes(self, out, plan, arm):
        from sparse_rtdetr.research import r28_fovea as FV

        boxes = out["pred_boxes"].float()
        if arm[0] == "F" and not bool(plan.identity.all()):
            return FV.map_boxes(plan, boxes, inverse=True)
        return boxes

    @torch.inference_mode()
    def acceptance(self, output):
        from sparse_rtdetr.research import elastic_multiscale_021 as E21
        from sparse_rtdetr.research import r28_fovea as FV
        from sparse_rtdetr.research import r28_fovea_geo as FG
        from route_a_stage1_bench import _fast_rdef_from_plan

        synthetic_score_checks()
        u8 = (torch.arange(3 * 107 * 241).reshape(3, 107, 241) % 251).to(torch.uint8)
        x = self.to_original(u8)
        native_l, native_h, _ = E21.render_paired_batch_gpu([u8], self.device)
        d = torch.zeros((1, 12, 21), dtype=torch.float64)
        d[:, 1:6, 3:11] = 2.0
        cpu_plan = FG.plan_from_demand(d)
        if bool(cpu_plan.identity.all()):
            raise ValueError("Synthetic warp unexpectedly became identity")
        gx, gy = cpu_plan.gx.numpy(), cpu_plan.gy.numpy()
        f_feature = features(d.numpy(), gx, gy, _fast_rdef_from_plan)
        if not np.isfinite([*f_feature["z"], f_feature["R_def"]]).all():
            raise ValueError("Synthetic warp feature failure")
        plan = cpu_plan.to(self.device)
        boxes = torch.tensor([[[0.45, 0.52, 0.1, 0.24], [0.01, 0.99, 0.2, 0.2]]],
                             dtype=torch.float64, device=self.device)
        errors = {}
        for inverse in (True, False):
            roundtrip = FV.map_boxes(plan, FV.map_boxes(plan, boxes, inverse=inverse), inverse=not inverse)
            error = float((roundtrip - boxes).abs().max())
            if error > 1e-12:
                raise ValueError(f"F normalized box roundtrip failed: {error}")
            errors[str(inverse)] = error
        for scale, native in (("L", native_l), ("H", native_h)):
            rendered = self.render(x, plan, "I" + scale, E21.resize_to_canvas_gpu(x, E21.H_HW))
            if not torch.equal(rendered, native):
                raise ValueError(f"Non-native input for I{scale}")
            a, b = self.forward(rendered, scale), self.forward(native, scale)
            if any(not torch.equal(a[key], b[key]) for key in ("pred_logits", "pred_boxes")):
                raise ValueError(f"Non-native M1 output for I{scale}")
        # Warm up both real code paths on synthetic RGB before any formal prediction.
        for rep in range(self.c["warmup_rounds"]):
            _, f_plan, _, demand_h = self.geometry(x, {})
            for arm in (("FL", "FH") if rep == 0 else self.c["arms_per_image"]):
                canvas = self.render(x, f_plan, arm, demand_h)
                out = self.forward(canvas, arm[1])
                torch.cuda.synchronize()
                if not torch.isfinite(self.mapped_boxes(out, f_plan, arm)).all():
                    raise ValueError(f"Nonfinite warmup output: {arm}")
        if self.forwards != self.c["max_synthetic_detector_forwards"]:
            raise ValueError("Unexpected acceptance forward count")
        write_json(output / "ACCEPTANCE_022.json", {
            "status": "PASS",
            "interpreter": sys.executable,
            "native_I_tensors_and_predictions_bitwise": ["L", "H"],
            "same_F_nodes_roundtrip_max_abs": errors,
            "synthetic_plan_sha256": node_digest(cpu_plan),
            "strict_and_soft_cpu_tests": "PASS",
            "synthetic_detector_forwards": self.forwards,
            "detector_updates": 0,
            "gpu": torch.cuda.get_device_name(self.device),
            "torch": torch.__version__,
            "elapsed_seconds": time.perf_counter() - self.clock,
        })

    @torch.inference_mode()
    def process_row(self, row, inputs, ordinal, output):
        from sparse_rtdetr.r0.evaluation import rank_candidates

        times = {}
        start = time.perf_counter()
        rgb_bytes, ann_bytes = (audited_read(inputs[k]) for k in ("image", "annotation"))
        times["image_and_annotation_hash_io"] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        pipeline_start = start
        with Image.open(io.BytesIO(rgb_bytes)) as src:
            if src.size != (row["width"], row["height"]):
                raise ValueError("Image dimensions mismatch")
            u8 = TF.pil_to_tensor(src.convert("RGB"))
        times["decode"] = (time.perf_counter() - start) * 1000

        x = self.timed(times, "H2D", lambda: self.to_original(u8))
        plan, device_plan, xf, demand_h = self.geometry(x, times)
        times["shared_wall_decode_through_preprocessing"] = (time.perf_counter() - start) * 1000
        observed_plan_sha = node_digest(plan)
        quartet = {}
        # Cycle the order within each quartet to distribute executor order effects.
        arms = self.c["arms_per_image"]
        offset = ordinal % len(arms)
        for arm in arms[offset:] + arms[:offset]:
            arm_time = {}
            arm_start = time.perf_counter()
            canvas = self.timed(arm_time, "resample", lambda: self.render(x, device_plan, arm, demand_h))
            out = self.timed(arm_time, "detector", lambda: self.forward(canvas, arm[1]))
            boxes = self.timed(arm_time, "inverse", lambda: self.mapped_boxes(out, device_plan, arm))
            pair = self.timed(arm_time, "D2H", lambda: (out["pred_logits"][0].float().cpu(), boxes[0].cpu()))
            start = time.perf_counter()
            candidates = rank_candidates(*pair, row, 600)
            arm_time["rank_top600"] = (time.perf_counter() - start) * 1000
            arm_time["arm_wall_prepared_input_to_top600"] = (time.perf_counter() - arm_start) * 1000
            quartet[arm] = candidates
            times[arm] = arm_time
        times["quartet_wall_decode_to_top600"] = (time.perf_counter() - pipeline_start) * 1000
        # Keep one complete quartet for CPU recovery if scoring stops.
        packet = {
            "stable_image_id": row["stable_image_id"],
            "contract_sha256": self.c["contract_sha256"],
            "access": inputs,
            "F_node_sha256": observed_plan_sha,
            "F_is_identity": bool(plan.identity.all()),
            "warp": xf,
            "timing_ms": times,
            "candidates": quartet,
        }
        pending = output / "PENDING_QUARTET_022.json"
        work = pending.with_suffix(".tmp")
        payload = compact(packet) + b"\n"
        if len(payload) > self.c["max_pending_quartet_bytes"] or pending.exists():
            raise ValueError("Invalid pending quartet file size or identity")
        with work.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(work, pending)
        if node_digest(device_plan) != observed_plan_sha:
            raise ValueError("F normalized nodes changed between scales")
        return score_quartet(row, ann_bytes, packet)


def score_quartet(row, ann_bytes, packet):
    if packet["stable_image_id"] != row["stable_image_id"]:
        raise ValueError("Quartet image identity mismatch")
    gt, ignore, gt_counts = take_small_ground_truth(row, ann_bytes)
    arm_stats, passes = {}, {}
    times = packet["timing_ms"]
    xf = packet["warp"]
    for arm, candidates in packet["candidates"].items():
        start = time.perf_counter()
        arm_stats[arm], passes[arm] = score(candidates, gt, ignore)
        times[arm]["cpu_score"] = (time.perf_counter() - start) * 1000
    for warp in "IF":
        l, h = passes[warp+"L"], passes[warp+"H"]
        xf[warp]["H_added"] = int((h & ~l).sum())
        xf[warp]["H_lost"] = int((l & ~h).sum())
        xf[warp]["delta_hits"] = int(h.sum() - l.sum())
        xf[warp]["delta_soft"] = arm_stats[warp+"H"]["soft_sum"] - arm_stats[warp+"L"]["soft_sum"]
    inputs = packet["access"]
    return {
        "stable_image_id": row["stable_image_id"],
        "group_id": row["group_id"],
        "fold": row["fold"],
        "n_small": len(gt["classes"]),
        "gt_counts": gt_counts,
        "sample_sha256": inputs["image"]["sha256"],
        "annotation_sha256": inputs["annotation"]["sha256"],
        "F_node_sha256": packet["F_node_sha256"],
        "F_is_identity": packet["F_is_identity"],
        "arms": arm_stats,
        "warp": xf,
        "timing_ms": times,
    }


def run(c, output):
    samples = json.loads(Path(c["sample"]["path"]).read_bytes())["rows"]
    access = json.loads(Path(c["access"]["path"]).read_bytes())
    if len(samples) * len(c["arms_per_image"]) != c["max_formal_forwards"] or len(access) != len(samples):
        raise ValueError("Invalid image limit or access manifest")
    prior = c["prior_production"]
    prior_formal = 0 if prior is None else prior["formal_image_forwards"]
    if prior_formal + c["max_formal_forwards"] > c["max_campaign_formal_forwards"]:
        raise ValueError("Production launch would exceed the cumulative detector-forward allowance")
    rt = Runtime(c)
    rt.acceptance(output)
    before = rt.forwards
    torch.cuda.reset_peak_memory_stats()
    with (output / "ROWS_022.jsonl").open("x", encoding="utf-8", newline="\n") as file:
        for i, (row, inputs) in enumerate(zip(samples, access)):
            if time.perf_counter() - rt.clock >= c["max_job_elapsed_seconds"] - 60:
                raise TimeoutError("GPU time cap reached")
            if inputs["stable_image_id"] != row["stable_image_id"]:
                raise ValueError("Access manifest mismatch")
            if campaign_size(Path(c["campaign_root"])) + c["max_pending_quartet_bytes"] > c["max_new_bytes"]:
                raise ValueError("Campaign storage cap reached")
            record = rt.process_row(row, inputs, i, output)
            file.write(compact(record).decode() + "\n")
            file.flush()
            os.fsync(file.fileno())
            (output / "PENDING_QUARTET_022.json").unlink()
            if (i + 1) % 24 == 0:
                print(f"processed {i + 1}/{len(samples)} quartets", flush=True)
    after = rt.digest_model(rt.model.state_dict())
    if after != rt.ema_before or rt.forwards - before != c["max_formal_forwards"]:
        raise ValueError("Detector state or formal count failed the closing check")
    write_json(output / "INFERENCE_022.json", {
        "status": "PASS",
        "contract_sha256": c["contract_sha256"],
        "ema_state_before": rt.ema_before,
        "ema_state_after": after,
        "demand_state_sha256": rt.demand_state,
        "formal_image_forwards": rt.forwards - before,
        "cumulative_formal_image_forwards": prior_formal + rt.forwards - before,
        "prior_engineering_image_forwards": 0 if prior is None else prior["engineering_image_forwards"],
        "engineering_image_forwards": before,
        "num_images": len(samples),
        "detector_updates": 0,
        "program_elapsed_seconds": time.perf_counter() - rt.clock,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "extra_split_reads": 0,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    contract = load_checked(args.contract)
    history_imports(Path(contract["release_021"]))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.cpu_check:
        synthetic_score_checks()
        print("Pinned release and synthetic scores passed")
    else:
        run(contract, args.contract.parent)
