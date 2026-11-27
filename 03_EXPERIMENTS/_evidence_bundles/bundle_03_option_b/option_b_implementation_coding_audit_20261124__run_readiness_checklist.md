# Future pre-training readiness checklist

**Training authorisation from this coding task: NOT GRANTED.**

## Already done (coding)

- [x] Option B nested loss + SoftDice/`L_cond` in `src/`
- [x] OccupancyHead + HU isolation + RNG-safe init
- [x] Pilot configs M0-101/202, A-101, B-101, conditional C-101
- [x] G4 doc-only evaluator + G5 harness (synthetic-tested)
- [x] 27/27 synthetic CPU tests PASS
- [x] C config blocked until `c_gate_satisfied`

## Still required before any pilot run

- [ ] Explicit **user training authorisation** for named arms
- [ ] Wire/complete train loop under that authorisation (draw store, AMP, checkpoint save 4/8/12, constant LR, no ES)
- [ ] Load V1 init with SHA gate (do not skip)
- [ ] Assert seed-101 digests match across M0/A/B/(C) for each epoch
- [ ] Unique new run directories; never overwrite
- [ ] Disk/GPU availability check
- [ ] Confirm no test-split access in runner
- [ ] After M0/A/B epoch-12: run G5 on validation Protocol A aggregates only; G4 doc-only
- [ ] Launch C-101 only if harness `c_gate.run_c` is true **and** user re-authorises C

## Forbidden until separately authorised

- Training, inference, validation/test evaluation on real arrays  
- Opening V1 checkpoint except under authorised train  
- Commit/push of results as promotion  
