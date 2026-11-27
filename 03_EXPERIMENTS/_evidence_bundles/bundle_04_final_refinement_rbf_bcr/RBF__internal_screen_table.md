| Criterion | Observed | Pass |
|---|---|---|
| bone_mae_improved_all_seeds_and_across_seed_mean | `{"across_seed_mean": -7.800148989140985, "seeds": {"RBF-301": -8.573574315120258, "RBF-302": -7.152229993521369, "RBF-303": -7.6746426587813295}}` | PASS |
| dense_bone_mae_improved_in_>=2_of_3_seeds | `{"seeds": {"RBF-301": -20.946062696732366, "RBF-302": -17.36560690706615, "RBF-303": -21.564767710352072}, "n_improved": 3}` | PASS |
| soft_mae_upper_ci_<=_1.5 | `{"across_seed_delta_mean": 2.575593028400173, "ci95_high": 2.786786120478626}` | FAIL |
| air_mae_upper_ci_<=_3.0 | `{"across_seed_delta_mean": 0.23483602572516463, "ci95_high": 0.33880833891996465}` | PASS |
| fp_bone_frac_upper_ci_<=_0.005 | `{"across_seed_delta_mean": 0.0021458950637835393, "ci95_high": 0.0023123094141570826}` | PASS |
| overall_mae_upper_ci_<=_1.5 | `{"across_seed_delta_mean": 0.9120330810546875, "ci95_high": 1.1933195273081463}` | PASS |
| no_severe_patient_regression | `{"worst_patient_overall_mae_delta": 2.9102071126302085, "worst_patient_soft_mae_delta": 5.071209752897545}` | FAIL |
| no_centre_subgroup_regression | `{"A": {"soft_mae_delta": 1.8325405601567977, "fp_bone_frac_delta": 0.0023979917581346336, "bone_mae_delta": -6.696976552513864}, "C": {"soft_mae_delta": 3.615866483940897, "fp_bone_frac_delta": 0.0017929596916920064, "bone_mae_delta": -9.344590400418953}}` | FAIL |

**All pass:** False  
**Decision:** NOT_ACCEPTED: V1 remains the fallback for the dosimetric phase
