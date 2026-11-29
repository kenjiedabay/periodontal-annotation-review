# Perio-KPT exploratory data analysis

Read-only audit of the protocol-approved `1_Experiment/standard_box` source.
The 18-image holdout is reported separately and was not pooled with folds.

## Coverage

| Partition | Images | Labels | Paired | Objects | Malformed rows | Integrity issues |
|---|---:|---:|---:|---:|---:|---:|
| f0 | 175 | 175 | 175 | 696 | 0 | 0 |
| f1 | 175 | 175 | 175 | 696 | 0 | 0 |
| f2 | 175 | 175 | 175 | 696 | 0 | 0 |
| f3 | 175 | 175 | 175 | 696 | 0 | 0 |
| f4 | 175 | 175 | 175 | 696 | 0 | 0 |
| holdout_test_standard_box | 18 | 18 | 18 | 78 | 1 | 0 |

## Fold-level label composition

Class counts and visibility counts are kept as annotation summaries; they are not disease labels.

### f0

Classes: `{"ARR": 49, "PLS": 130, "double-root": 151, "single-root": 333, "triple-root": 33}`

Visibility: `{"ARR:0": 647, "ARR:2": 49, "BL-d:0": 180, "BL-d:2": 516, "BL-m:0": 177, "BL-m:2": 519, "CEJ-d:0": 177, "CEJ-d:2": 519, "CEJ-m:0": 178, "CEJ-m:2": 518, "FA:0": 514, "FA:2": 182, "FBL-d:0": 514, "FBL-d:1": 163, "FBL-d:2": 19, "FBL-m:0": 514, "FBL-m:1": 163, "FBL-m:2": 19, "RL-c:0": 330, "RL-c:2": 366, "RL-d:0": 511, "RL-d:2": 185, "RL-m:0": 512, "RL-m:2": 184}`

Normalized box width: `{"min": 0.005462143101643041, "p25": 0.1663226017721826, "median": 0.21094764361355547, "p75": 0.28138658803623584, "max": 0.3958333333333333, "mean": 0.21225267449590998}`

Normalized box height: `{"min": 0.0622626655669205, "p25": 0.5748337614454313, "median": 0.7120384586760724, "p75": 0.8015610273059897, "max": 1.0, "mean": 0.6461220033695759}`

### f1

Classes: `{"ARR": 49, "PLS": 130, "double-root": 151, "single-root": 333, "triple-root": 33}`

Visibility: `{"ARR:0": 647, "ARR:2": 49, "BL-d:0": 180, "BL-d:2": 516, "BL-m:0": 177, "BL-m:2": 519, "CEJ-d:0": 177, "CEJ-d:2": 519, "CEJ-m:0": 178, "CEJ-m:2": 518, "FA:0": 514, "FA:2": 182, "FBL-d:0": 514, "FBL-d:1": 163, "FBL-d:2": 19, "FBL-m:0": 514, "FBL-m:1": 163, "FBL-m:2": 19, "RL-c:0": 330, "RL-c:2": 366, "RL-d:0": 511, "RL-d:2": 185, "RL-m:0": 512, "RL-m:2": 184}`

Normalized box width: `{"min": 0.005462143101643041, "p25": 0.1663226017721826, "median": 0.21094764361355547, "p75": 0.28138658803623584, "max": 0.3958333333333333, "mean": 0.21225267449590998}`

Normalized box height: `{"min": 0.0622626655669205, "p25": 0.5748337614454313, "median": 0.7120384586760724, "p75": 0.8015610273059897, "max": 1.0, "mean": 0.6461220033695759}`

### f2

Classes: `{"ARR": 49, "PLS": 130, "double-root": 151, "single-root": 333, "triple-root": 33}`

Visibility: `{"ARR:0": 647, "ARR:2": 49, "BL-d:0": 180, "BL-d:2": 516, "BL-m:0": 177, "BL-m:2": 519, "CEJ-d:0": 177, "CEJ-d:2": 519, "CEJ-m:0": 178, "CEJ-m:2": 518, "FA:0": 514, "FA:2": 182, "FBL-d:0": 514, "FBL-d:1": 163, "FBL-d:2": 19, "FBL-m:0": 514, "FBL-m:1": 163, "FBL-m:2": 19, "RL-c:0": 330, "RL-c:2": 366, "RL-d:0": 511, "RL-d:2": 185, "RL-m:0": 512, "RL-m:2": 184}`

Normalized box width: `{"min": 0.005462143101643041, "p25": 0.1663226017721826, "median": 0.21094764361355547, "p75": 0.28138658803623584, "max": 0.3958333333333333, "mean": 0.21225267449590998}`

Normalized box height: `{"min": 0.0622626655669205, "p25": 0.5748337614454313, "median": 0.7120384586760724, "p75": 0.8015610273059897, "max": 1.0, "mean": 0.6461220033695759}`

### f3

Classes: `{"ARR": 49, "PLS": 130, "double-root": 151, "single-root": 333, "triple-root": 33}`

Visibility: `{"ARR:0": 647, "ARR:2": 49, "BL-d:0": 180, "BL-d:2": 516, "BL-m:0": 177, "BL-m:2": 519, "CEJ-d:0": 177, "CEJ-d:2": 519, "CEJ-m:0": 178, "CEJ-m:2": 518, "FA:0": 514, "FA:2": 182, "FBL-d:0": 514, "FBL-d:1": 163, "FBL-d:2": 19, "FBL-m:0": 514, "FBL-m:1": 163, "FBL-m:2": 19, "RL-c:0": 330, "RL-c:2": 366, "RL-d:0": 511, "RL-d:2": 185, "RL-m:0": 512, "RL-m:2": 184}`

Normalized box width: `{"min": 0.005462143101643041, "p25": 0.1663226017721826, "median": 0.21094764361355547, "p75": 0.28138658803623584, "max": 0.3958333333333333, "mean": 0.21225267449590998}`

Normalized box height: `{"min": 0.0622626655669205, "p25": 0.5748337614454313, "median": 0.7120384586760724, "p75": 0.8015610273059897, "max": 1.0, "mean": 0.6461220033695759}`

### f4

Classes: `{"ARR": 49, "PLS": 130, "double-root": 151, "single-root": 333, "triple-root": 33}`

Visibility: `{"ARR:0": 647, "ARR:2": 49, "BL-d:0": 180, "BL-d:2": 516, "BL-m:0": 177, "BL-m:2": 519, "CEJ-d:0": 177, "CEJ-d:2": 519, "CEJ-m:0": 178, "CEJ-m:2": 518, "FA:0": 514, "FA:2": 182, "FBL-d:0": 514, "FBL-d:1": 163, "FBL-d:2": 19, "FBL-m:0": 514, "FBL-m:1": 163, "FBL-m:2": 19, "RL-c:0": 330, "RL-c:2": 366, "RL-d:0": 511, "RL-d:2": 185, "RL-m:0": 512, "RL-m:2": 184}`

Normalized box width: `{"min": 0.005462143101643041, "p25": 0.1663226017721826, "median": 0.21094764361355547, "p75": 0.28138658803623584, "max": 0.3958333333333333, "mean": 0.21225267449590998}`

Normalized box height: `{"min": 0.0622626655669205, "p25": 0.5748337614454313, "median": 0.7120384586760724, "p75": 0.8015610273059897, "max": 1.0, "mean": 0.6461220033695759}`

## Findings

- The five folds contain 875 fold-image entries and 3480 annotated objects; because each radiograph appears in a train/validation role in each frozen fold, these are fold-entry counts, not unique-radiograph counts.
- Visibility zero is unavailable/not applicable and should remain masked during heatmap training; visibility one and two are annotated points and should be reported separately.
- The dataset contains tooth/root-type and landmark annotations, not expert disease, stage, grade, CAL, probing-depth, or progression labels.
- Patient identifiers are unavailable, so patient-level independence cannot be verified from this EDA.
- See `summary.json` for complete aggregate statistics and row-level issue counts; filenames are retained there only for reproducibility of malformed/integrity checks.

## Scope limitations

This EDA does not validate clinical correctness of landmark placement, does not infer periodontal diagnosis, and does not evaluate model performance. The holdout remains untouched for later locked evaluation.
