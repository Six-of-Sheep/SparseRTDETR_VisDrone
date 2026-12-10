# Study 2 Probe 022

Compare separate uniform and frozen F_geo streams at the same two resolution slots of the frozen Study 2 Round 021 M1 detector. Each calibration image goes through all four arms. The study tests whether a fixed change in resampling changes which images benefit from a higher detection canvas.

Run the stages in this order.

1. Run selection.py with the registered calibration manifest, certified source and a fresh output path to audit image IDs and folds.
2. Run contract.py with the registered interpreter, Round 021 release, calibration inputs, frozen demand checkpoint and probe commit. It copies and verifies the historical release, pins the new source files, verifies the selected image hashes and records annotation hashes. Invoke it with a fresh attempt path and inspect the contract before launch.
3. Run infer.py --cpu-check, analyze.py --self-check and smoke.py on the frozen contract. The GPU launcher run.sh independently runs the synthetic acceptance and then exactly 192 quartets. A failed attempt leaves all receipts in place. The recovery path charges prior elapsed time, allocated disk and formal forwards to the campaign. It saves one bounded current-image candidate quartet until the CPU score row is durably written. Invoke this launcher only within the applicable authorization.
4. Check the terminal receipt and result SHAs. The whitelist contains contract, selected access manifest, engineering receipts, per-image score and timing records, fold-specific fits, out-of-fold predictions, and paired group-bootstrap results. No detector boxes or images are in the return.

I uses the canonical Round 021 GPU resize directly from original RGB. F uses the fixed 19.03125-node F_geo attraction kernel and original-image RGB, with one normalized pair of axes per image. Both F canvases use the same axes and exact edge inverse. The demand network uses the canonical H preprocessing from Round 018. The small-object rule and exact 600-candidate ranking use Round 021 Stage 7. Spatial ignore filtering for candidates is reported as a separate sensitivity reading. Each row stores strict hit bitsets in the post-ignore, non-crowd small-GT order so the H-vs-L gains and losses can be verified.

The CPU route analysis uses the same frozen grouped folds and upgrade quotas across policies. The oracle uses the labels to estimate capacity. Batch-one stage timing includes the feature and closed-form score cost, and the program records shared-wall and arm-wall paths before GT scoring. Fixed-count routing results do not measure deployment under an equal measured latency budget.
