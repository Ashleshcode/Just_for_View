# Unresolved / Not Proven by This Task

Synthetic and config-only tests do **not** prove the following. These remain blockers or open items before any real pilot run.

1. **Real M0-101 reference on the production digest store** — No real draw digests were created from the dataset. A/B cannot launch until an authorised M0-101 run (future explicit authorisation) publishes the reference.
2. **Real train patient-ID list ↔ digest match** — Digests were computed from synthetic ID lists matching `N_TRAIN_PATIENTS` cardinality, not from the real split file.
3. **Real V1 `best_mae.pt` SHA verification on disk** — Only synthetic checkpoint SHA paths were tested. The production expected SHA string remains configured but was not hashed against the real file.
4. **End-to-end authorised entrypoint** — `_run_authorised` was not executed with `OPTION_B_TRAINING_AUTHORISED=1` (forbidden). Factory wiring after the new digest preflight is covered by mocked `prepare_and_run` tests only.
5. **Multi-process / multi-host concurrent M0 creators** — Covered by `O_EXCL` semantics and an in-process collision simulation; not a networked lock proof.
6. **CUDA / AMP path** — Intentionally hidden (`CUDA_VISIBLE_DEVICES=`). Device selection after auth is untested here.
7. **Protocol A metrics / G4 / G5 decision outcomes on real predictions** — Explicitly out of scope; unchanged and unrun.
8. **Machine `local.yaml` overlays** — If a developer has a local overlay, dry-validate will include it; CI/synthetic tests used checked-in configs without a local overlay.
9. **Windows ACL immutability** — `chmod(0o444)` is best-effort; rely on exclusive-create + fail-closed second write.

Training remains unauthorised after this task.
