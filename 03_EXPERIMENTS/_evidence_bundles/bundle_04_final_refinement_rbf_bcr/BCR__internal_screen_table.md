| Criterion | Observed | Pass |
|---|---|---|
| bone_mae_improved_all_seeds_and_across_seed_mean | `{"across_seed_mean": -1.8238325221890774, "seeds": {"BCR-401": -2.592961820131569, "BCR-402": -1.5561164514180454, "BCR-403": -1.9949938225192625, "BCR-404": -0.8942964527418766, "BCR-405": -2.080794064134634}}` | PASS |
| dense_bone_mae_improved_in_>=2_of_5_seeds | `{"seeds": {"BCR-401": -20.05328716377109, "BCR-402": -18.828610243174428, "BCR-403": -19.153555459885602, "BCR-404": -16.77913667350603, "BCR-405": -18.90798708230845}, "n_improved": 5}` | PASS |
| soft_mae_upper_ci_<=_1.5 | `{"across_seed_delta_mean": 1.9826440793020914, "ci95_high": 2.2081857155356315}` | FAIL |
| air_mae_upper_ci_<=_3.0 | `{"across_seed_delta_mean": 0.19373705183512713, "ci95_high": 0.31203482374675146}` | PASS |
| fp_bone_frac_upper_ci_<=_0.005 | `{"across_seed_delta_mean": 3.4892031138790125e-05, "ci95_high": 6.313228343896244e-05}` | PASS |
| overall_mae_upper_ci_<=_1.5 | `{"across_seed_delta_mean": 1.1229464213053386, "ci95_high": 1.4331104755401611}` | PASS |
| no_severe_patient_regression | `{"worst_patient_overall_mae_delta": 3.61016845703125, "worst_patient_soft_mae_delta": 4.875465875839728}` | PASS |
| no_centre_subgroup_regression | `{"A": {"soft_mae_delta": 1.1803523587611902, "fp_bone_frac_delta": 5.7959835860991274e-05, "bone_mae_delta": -1.6908598746974588}, "C": {"soft_mae_delta": 3.1058524880593525, "fp_bone_frac_delta": 2.5971045277085186e-06, "bone_mae_delta": -2.009994228677345}}` | FAIL |

**All pass:** False  
**Decision:** NOT_ACCEPTED: V1 remains the fallback for the dosimetric phase
