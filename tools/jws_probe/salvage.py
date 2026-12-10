"""Audit a completed quartet stream after a closing-check STOP, without GPU use."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import torch

from analyze import analyze, verify_rows
from contract import campaign_size, load_checked, pin
from infer import history_imports
from selection import write_json

ONLY_EXPECTED_CACHE_KEYS = {"decoder.anchors", "decoder.valid_mask"}


def cache_replay(c):
    from elastic_multiscale_021_stage6 import load_trained_arm_ema
    from elastic_multiscale_021_train import _state_dict_sha256
    from sparse_rtdetr.research import elastic_multiscale_021 as E21

    if torch.cuda.is_available():
        raise ValueError("The terminal audit requires an isolated CPU process")
    torch.set_num_threads(1)
    loaded = load_trained_arm_ema(Path(c["round_021"]), "M1", torch.device("cpu"))
    model, cache = loaded["model"], loaded["ecache"]
    before = model.state_dict()
    before_sha = _state_dict_sha256(before)
    if before_sha != c["m1_state_sha256"] or loaded["pin"] != c["m1_ema"]:
        raise ValueError("CPU audit loaded a different frozen EMA identity")
    cache.set_resolution(tuple(c["canvas"]["L"]))
    canonical_l = model.state_dict()
    canonical_l_sha = _state_dict_sha256(canonical_l)
    for i in range(c["max_formal_forwards"] // 4):
        order = c["arms_per_image"]
        pivot = i % 4
        for arm in order[pivot:] + order[:pivot]:
            tag = arm[1]
            cache.set_resolution(tuple(c["canvas"][tag]))
            with E21.set_model_scale(model, tag):
                pass
    after = model.state_dict()
    changed = set(k for k, value in before.items() if not torch.equal(value, after[k]))
    if changed != ONLY_EXPECTED_CACHE_KEYS:
        raise ValueError(f"Unexpected CPU-replay state changes: {sorted(changed)}")
    params = set(dict(model.named_parameters()))
    learned_before_sha = _state_dict_sha256({k: v for k, v in before.items() if k not in changed})
    learned_after_sha = _state_dict_sha256({k: v for k, v in after.items() if k not in changed})
    full_after_sha = _state_dict_sha256(after)
    cache.set_resolution(tuple(c["canvas"]["L"]))
    restored = _state_dict_sha256(model.state_dict())
    if changed & params or learned_before_sha != learned_after_sha or restored != canonical_l_sha:
        raise ValueError("CPU cache replay failed to isolate the expected resolution buffers")
    return {
        "status": "REPRODUCED_CLOSING_CHECK_FAILURE_WITH_CACHE_ONLY_CPU_REPLAY",
        "detector_forward_calls": 0,
        "cuda_visible": False,
        "initial_full_state_sha256": before_sha,
        "terminal_H_full_state_sha256_CPU_REPLAY": full_after_sha,
        "first_canonical_L_full_state_sha256_CPU_REPLAY": canonical_l_sha,
        "restored_L_full_state_sha256_CPU_REPLAY": restored,
        "canonical_L_equals_checkpoint_full_state": restored == before_sha,
        "nonresolution_state_sha256_before_CPU_REPLAY": learned_before_sha,
        "nonresolution_state_sha256_after_CPU_REPLAY": learned_after_sha,
        "changed_cache_tensor_shapes": {k: [list(before[k].shape), list(after[k].shape)] for k in sorted(changed)},
        "observed_GPU_terminal_state_sha256": None,
    }


def derive(args):
    start = time.perf_counter()
    attempt = args.contract.parent
    c = load_checked(args.contract)
    history_imports(Path(c["release_021"]))
    console = pin(attempt / "console.log", args.console_sha)
    rows_path = attempt / "ROWS_022.jsonl"
    row_pin = pin(rows_path, args.rows_sha)
    exit_pin = pin(attempt / "EXIT_022.txt", args.exit_sha)
    gate = pin(attempt / "ACCEPTANCE_022.json", args.acceptance_sha)
    stage = json.loads(Path(gate["path"]).read_bytes())
    fields = dict(line.split("=", 1) for line in Path(exit_pin["path"]).read_text().splitlines())
    if fields["exit"] == "0" or stage["status"] != "PASS" or (attempt / "INFERENCE_022.json").exists():
        raise ValueError("This routine is only for the documented terminal assertion STOP")
    log = Path(console["path"]).read_text()
    if f'processed {c["max_formal_forwards"] // 4}/{c["max_formal_forwards"] // 4} quartets' not in log:
        raise ValueError("No complete stream marker")
    if 'Detector state or formal count failed the closing check' not in log:
        raise ValueError("Unexpected terminal exception")
    selected = json.loads(Path(c["sample"]["path"]).read_bytes())["rows"]
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    verify_rows(rows, selected, c)
    cache = cache_replay(c)
    before = datetime.fromisoformat(fields["started_utc"].replace("Z", "+00:00"))
    after = datetime.fromisoformat(fields["finished_utc"].replace("Z", "+00:00"))
    elapsed_upper_bound = int((after - before).total_seconds()) + 1 + c["prior_production"]["charged_seconds_upper_bound"]
    prior_formals = c["prior_production"]["formal_image_forwards"]
    complete_formals = sum(len(r["arms"]) for r in rows)
    if complete_formals != 768 or elapsed_upper_bound > c["max_campaign_gpu_seconds"]:
        raise ValueError("Unexpected formal count or aggregate charge")
    args.output.mkdir(exist_ok=False)
    analyze(c, args.output, rows_path=rows_path)
    result_files = [pin(args.output / name) for name in ("RIDGE_022.json", "OOF_022.json", "RESULT_022.json")]
    allocated = campaign_size(Path(c["campaign_root"]))
    if allocated > c["max_new_bytes"]:
        raise ValueError("Campaign storage exceeded cap")
    write_json(args.output / "CPU_DERIVATION_022.json", {
        "disposition": "CPU_DESCRIPTIVE_DERIVATION_FROM_COMPLETE_ROWS_AFTER_FORMAL_CLOSING_STOP",
        "formal_close_status": "STOP_PRESERVED",
        "formal_terminal_state_digest_known": False,
        "interpreter": sys.executable,
        "contract": pin(args.contract),
        "input": {"rows": row_pin, "console": console, "exit": exit_pin, "acceptance": gate},
        "cache_diagnostic": cache,
        "row_and_bitset_integrity": "PASS",
        "num_complete_sample_quartets": len(rows),
        "formal_image_forwards_from_complete_quartets": complete_formals,
        "prior_formal_image_forwards": prior_formals,
        "campaign_formal_image_forwards": complete_formals + prior_formals,
        "campaign_synthetic_image_forwards": stage["synthetic_detector_forwards"] + c["prior_production"]["engineering_image_forwards"],
        "campaign_gpu_reservation_upper_bound_seconds": elapsed_upper_bound,
        "campaign_allocated_bytes_before_derivation_receipt": allocated,
        "cpu_derivation_seconds": time.perf_counter() - start,
        "outputs": result_files,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("output", type=Path)
    for ref in ("rows", "console", "exit", "acceptance"):
        parser.add_argument(f"--{ref}-sha", required=True)
    derive(parser.parse_args())
