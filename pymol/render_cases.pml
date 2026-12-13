# PyMOL script to render SurfPLM-EGNN-Compact+ (650M) predicted binding sites
bg_color white
set ray_shadows, 0
set antialias, 2
set surface_quality, 1

# --- Case 1 (Test_60 Bound Showcase): 2ehbA (AUROC=96.46%, AUPRC=95.17%) ---
load case1_bound_2ehbA_pred.pdb, case1_bound_pred
show surface, case1_bound_pred
hide lines, case1_bound_pred
spectrum b, blue_white_red, case1_bound_pred, minimum=5, maximum=75
load case1_bound_2ehbA_truth.pdb, case1_bound_truth
show surface, case1_bound_truth
hide lines, case1_bound_truth
spectrum b, gray85_forest, case1_bound_truth, minimum=0, maximum=100
disable case1_bound_truth

# --- Case 2 (UBtest_31 Unbound Showcase): 1shuX (AUROC=99.34%, AUPRC=96.26%) ---
load case2_unbound_1shuX_pred.pdb, case2_unbound_pred
show surface, case2_unbound_pred
hide lines, case2_unbound_pred
spectrum b, blue_white_red, case2_unbound_pred, minimum=5, maximum=75
load case2_unbound_1shuX_truth.pdb, case2_unbound_truth
show surface, case2_unbound_truth
hide lines, case2_unbound_truth
spectrum b, gray85_forest, case2_unbound_truth, minimum=0, maximum=100
disable case2_unbound_truth

# --- Case 3 (Test_60 Challenging Failure): 3cqcA (AUROC=63.63%, AUPRC=13.28%) ---
load case3_hard_3cqcA_pred.pdb, case3_hard_pred
show surface, case3_hard_pred
hide lines, case3_hard_pred
spectrum b, blue_white_red, case3_hard_pred, minimum=5, maximum=75
load case3_hard_3cqcA_truth.pdb, case3_hard_truth
show surface, case3_hard_truth
hide lines, case3_hard_truth
spectrum b, gray85_forest, case3_hard_truth, minimum=0, maximum=100
disable case3_hard_truth
