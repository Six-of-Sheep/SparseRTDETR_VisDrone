"""Build the Probe 022 runtime contract from independently pinned source and data."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from selection import compact, digest, sample, write_json

EMA_FILE_SHA = "de93d7fae158de4ee499675bc605019d1a2d9efb9abfc403fcca319db1fded03"
EMA_STATE_SHA = "d4260e819f413f9a6a11e5ac4236ec5e1c3e74c32815fc42e30d2273b41c523c"
DEMAND_SHA = "c9ffc7505e47adbcc45d70949c3d87371c6f3a7795f1aaaab886d98b15ee9e5a"
SOURCE_021_SHA = "37bcae97d99ac1b973e12ddede0419ee435a98de762b4a5661f3db2122b99088"
SOURCE_021_COMMIT = "c0056945cc7bed667f1c07e228ff9dcd67e814b6"
STORAGE_LIMIT = 2**30
WALL_LIMIT_SECONDS = 2 * 3600
CANVAS = {"L": [768, 1344], "H": [1152, 2016]}
ARMS = ["IL", "FL", "IH", "FH"]
WARMUP_ROUNDS = 2


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pin(path, expected=None):
    value = {"path": str(path), "bytes": path.stat().st_size, "sha256": file_sha(path)}
    if expected is not None and value["sha256"] != expected:
        raise ValueError(f"Pin mismatch: {path}")
    return value


def verify(ref):
    if pin(Path(ref["path"]), ref["sha256"]) != ref:
        raise ValueError(f"Reference mismatch: {ref['path']}")


def copy_source(historical, target):
    manifest = historical.parent / "MANIFEST.json"
    manifest_pin = pin(manifest, SOURCE_021_SHA)
    doc = json.loads(manifest.read_bytes())
    if doc["commit"] != SOURCE_021_COMMIT or len(doc["files"]) != doc["file_count"]:
        raise ValueError("Unexpected 021 source manifest")
    target.mkdir()
    for ref in doc["files"]:
        rel = Path(ref["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("Invalid path in pinned 021 manifest")
        src, dst = historical / rel, target / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        observed = pin(src, ref["sha256"])
        if observed["bytes"] != ref["bytes"]:
            raise ValueError(f"Source size mismatch: {src}")
        shutil.copyfile(src, dst)
        if pin(dst, ref["sha256"])["bytes"] != ref["bytes"]:
            raise ValueError(f"Copied source size mismatch: {dst}")
    return manifest_pin


def campaign_size(path):
    size = subprocess.check_output(["du", "-s", "-B1", "--", str(path)], text=True)
    return int(size.split()[0])


def prior_attempt(attempt, formal_forwards):
    if attempt is None:
        return None
    exit_path = attempt / "EXIT_022.txt"
    fields = dict(line.split("=", 1) for line in exit_path.read_text().splitlines())
    started = datetime.fromisoformat(fields["started_utc"].replace("Z", "+00:00"))
    finished = datetime.fromisoformat(fields["finished_utc"].replace("Z", "+00:00"))
    acceptance = attempt / "ACCEPTANCE_022.json"
    previous = json.loads(acceptance.read_bytes())
    if int(fields["exit"]) == 0 or (attempt / "INFERENCE_022.json").exists():
        raise ValueError("Previous result is not an eligible failed production attempt")
    if formal_forwards != 4 or (attempt / "ROWS_022.jsonl").stat().st_size != 0:
        raise ValueError("Prior first-quartet STOP evidence does not match the recovery contract")
    stop = (attempt / "console.log").read_text()
    if "arm_stats[arm], passes[arm] = score" not in stop or "must be a builtin numeric scalar" not in stop:
        raise ValueError("Prior failure is not the reviewed first-quartet scorer interface exception")
    return {
        "exit_receipt": pin(exit_path),
        "acceptance_receipt": pin(acceptance),
        "trace": pin(attempt / "console.log"),
        "rows": pin(attempt / "ROWS_022.jsonl"),
        "formal_image_forwards": formal_forwards,
        "engineering_image_forwards": previous["synthetic_detector_forwards"],
        "charged_seconds_upper_bound": int((finished - started).total_seconds()) + 1,
    }


def freeze(args):
    if sys.executable != args.python:
        raise ValueError(f"Wrong Python interpreter: {sys.executable}")
    prior = prior_attempt(args.prior_attempt, args.prior_formal_forwards)
    charged = 0 if prior is None else prior["charged_seconds_upper_bound"]
    if args.max_campaign_forwards not in (768, 772) or (args.max_campaign_forwards == 772 and prior is None):
        raise ValueError("Invalid campaign forward budget")
    if campaign_size(args.output.parent) >= STORAGE_LIMIT:
        raise ValueError("Campaign disk budget exhausted")
    args.output.mkdir(exist_ok=False)
    release = args.output / "source_021"
    source_pin = copy_source(args.round_021 / "release-001" / "source", release)
    sample_doc = sample(args.calibration, release)
    selected = sample_doc["rows"]
    sample_path = args.output / "SAMPLE_022.json"
    write_json(sample_path, sample_doc)

    access = []
    for row in selected:
        name = Path(row["relative_path"]).name
        image = pin(args.images / name, row["image_sha256"])
        if image["bytes"] != row["image_size_bytes"]:
            raise ValueError(f"Image size mismatch for {name}")
        access.append({
            "stable_image_id": row["stable_image_id"],
            "image": image,
            "annotation": pin(args.annotations / Path(name).with_suffix(".txt")),
        })
    access_path = args.output / "ACCESS_022.json"
    write_json(access_path, access)
    config = {
        "schema": "study2-jws-probe-022-v1",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "python": args.python,
        "python_version": sys.version,
        "probe_commit": args.commit,
        "source_022": [pin(p) for p in sorted(p for p in Path(__file__).parent.iterdir() if p.suffix in {".py", ".sh"})],
        "source_021_commit": SOURCE_021_COMMIT,
        "source_021_manifest": source_pin,
        "release_021": str(release),
        "round_021": str(args.round_021),
        "m1_ema": pin(args.round_021 / "arms/M1/final_ema_weights.pt", EMA_FILE_SHA),
        "m1_state_sha256": EMA_STATE_SHA,
        "demand_net": pin(args.demand, DEMAND_SHA),
        "calibration": pin(args.calibration, sample_doc["calibration_sha256"]),
        "sample": pin(sample_path),
        "access": pin(access_path),
        "canvas": CANVAS,
        "arms_per_image": ARMS,
        "max_formal_forwards": 768,
        "max_synthetic_detector_forwards": 10,
        "warmup_rounds": WARMUP_ROUNDS,
        "detector_updates": 0,
        "max_campaign_gpu_seconds": WALL_LIMIT_SECONDS,
        "max_job_elapsed_seconds": WALL_LIMIT_SECONDS - charged,
        "prior_production": prior,
        "max_campaign_formal_forwards": args.max_campaign_forwards,
        "campaign_root": str(args.output.parent),
        "max_pending_quartet_bytes": 2 * 1024 * 1024,
        "max_new_bytes": STORAGE_LIMIT,
        "policy": {
            "I": "021 Stage 7 canonical GPU bilinear antialias resize from original RGB",
            "F": "F_geo width 19.03125, normalized X/Y nodes solved once, common F_geo tent renderer directly from original RGB, inverse maps predicted edges before top600",
            "demand": "018 FP32 frozen demand on canonical H then demand_input; shared 12x21 demand tensor for F and I",
            "strict": "021 Stage 7 R0 exact top600 then same-class IoU >= .75, non-crowd GT with raw area <= 32^2 after 021 raster GT ignore; candidate raster ignore sensitivity separate",
            "soft": "strict inputs, max same-class detection confidence times sigmoid((IoU-.75)/.08), zero with no same-class candidate",
            "R_def": "018 formula with true L normalized nodes for both streams and scale_factor=1; I analytically equals total demand times log(1.5)",
            "z": "inverse normalized node slope on each axis, min max mean std over uniform output-node intervals",
            "x": "row-major quadrant means along floor half with central column in right; global mean std max; all on same frozen demand",
            "ridge": "training-only population standardization (constant scales treated as 1); unweighted four-fold ridge lambda=1, unpenalized intercept, 71 features per model; z-average same-image equal-width comparator",
            "swapped": "reuse fixed conditional fit; swap same-image z across I/F only on validation; rerank with same quota and unchanged labels",
            "random": "ascending SHA256 UTF-8('022-jws-random-v1:' + image_id); same seed both streams",
            "ci": "paired percentile 2.5% and 97.5% over 2000 draws of whole canonical groups with replacement, seed 20261122, frozen OOF decisions",
            "timing": "synchronized batch 1 segment sums; includes JPEG decode, H2D and top600, I uses demand for route, F shares demand+node generation across experimental arms; includes feature and R_def costs once per alternative path; quartet decode-to-top600 wall-clock excludes GT scoring; OOF ridge and quota controller are not timed as a deployed route",
        },
    }
    config["contract_sha256"] = digest(compact(config))
    write_json(args.output / "CONTRACT_022.json", config)


def load_checked(contract_path):
    contract = json.loads(contract_path.read_bytes())
    if digest(compact({k: v for k, v in contract.items() if k != "contract_sha256"})) != contract["contract_sha256"]:
        raise ValueError("Contract content SHA mismatch")
    if sys.executable != contract["python"]:
        raise ValueError(f"Wrong Python interpreter: {sys.executable}")
    for key in ("source_021_manifest", "m1_ema", "demand_net", "sample", "access", "calibration"):
        verify(contract[key])
    if contract["prior_production"] is not None:
        for key in ("exit_receipt", "acceptance_receipt", "trace", "rows"):
            verify(contract["prior_production"][key])
    for ref in contract["source_022"]:
        verify(ref)
    manifest = json.loads(Path(contract["source_021_manifest"]["path"]).read_bytes())
    for ref in manifest["files"]:
        path = Path(contract["release_021"]) / ref["path"]
        verify({**ref, "path": str(path)})
    return contract


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--prior-attempt", type=Path)
    parser.add_argument("--prior-formal-forwards", type=int, default=0)
    parser.add_argument("--max-campaign-forwards", type=int, default=768)
    for item in ("output", "round-021", "calibration", "images", "annotations", "demand"):
        parser.add_argument(f"--{item}", type=Path, required=True)
    freeze(parser.parse_args())
