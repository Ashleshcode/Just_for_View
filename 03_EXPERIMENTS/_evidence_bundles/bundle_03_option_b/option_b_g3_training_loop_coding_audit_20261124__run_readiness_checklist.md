# Future Option B pilot run checklist

**TRAINING AUTHORISATION: NOT GRANTED BY THIS G3 CODING TASK**

## Code readiness (done)

- [x] Training loop implemented behind fail-closed gate  
- [x] V1 SHA verification path implemented (not executed on real ckpt here)  
- [x] Seed-101 digest reference store implemented  
- [x] C gate artifact validation implemented  
- [x] Synthetic tests green (42)  

## Before any real arm launch (future user task)

- [ ] Explicit user training authorisation for named arm(s)  
- [ ] Set `OPTION_B_TRAINING_AUTHORISED=1` only for that authorised session  
- [ ] Pass `--arm` matching config  
- [ ] Pass `--init-generator` to V1 `best_mae.pt` (SHA must match)  
- [ ] Confirm unique run output directory  
- [ ] Confirm digest store path for seed-101 arms  
- [ ] For C only: valid Protocol-A G5 artifact + separate C authorisation  
- [ ] Disk/GPU check at run time  
- [ ] Never open test split  

Do **not** start training from this coding audit alone.
