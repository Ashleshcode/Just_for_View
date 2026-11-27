# Unresolved / blocked items

1. **Full native-patch training loop integration**  
   `scripts/train_occupancy_intensity_pilot.py` validates configs and fail-closes without `OPTION_B_TRAINING_AUTHORISED=1`. Even with that flag, this coding task does **not** execute the data/checkpoint train loop (returns exit 5). A future authorised run task must wire `UNetWithOccupancy` + `option_b_total_loss` into the existing draw-store / AMP loop without opening data in this task.

2. **Protocol A volume→metric pipeline for G5**  
   The harness consumes **pre-aggregated** validation scalars/tables. Computing those from epoch-12 predictions on real validation volumes is out of scope here (would require inference + arrays).

3. **Exact “supported high-HU bin” patient-support threshold for B-signal bias**  
   Amended rules require ≥1 supported bin; numerical minimum support fraction/count is not separately numeric beyond “with patient support.” Harness accepts bins present in the metric dict; future eval should document the support rule used from design tables.

4. **Uncertainty intervals on Protocol A metrics**  
   Design mentions uncertainty; exact CI method for the pilot decision table was not uniquely pinned in the amended decision rules beyond existing Protocol A practice. Marked blocked for auto-invention — reuse whatever Protocol A report already defines when the eval task runs.

5. **Historical `train_native_patch.py` not modified**  
   Intentional for backward compatibility. Pilot uses a separate entrypoint + config namespace.
