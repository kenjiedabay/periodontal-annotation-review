# Synthetic fixture table — legacy evaluator v1

All coordinates are synthetic crop-space pixels. `C`, `B`, and `R` mean CEJ, bone level, and root landmark. RBL is `100 × Euclidean(C,B) / Euclidean(C,R)` after the projection gate `0 ≤ p ≤ 1.25` and root-length gate `L ≥ 5 px`. NME is landmark error divided by the mean available object root length.

| Case | Inputs / condition | Hand derivation | Expected |
| --- | --- | --- | --- |
| NME-L1 | Roots 100, 50; BL-m error 5 | mean root 75; 5/75 | NME 0.0667 |
| NME-L2 | Only root 100 available; BL-m error 5 | 5/100 | NME 0.05 |
| NME-L3 | Mean root 75; BL-m error 12 | 12/75 | NME 0.16; PCK.10 no, PCK.20 yes |
| NME-L4 | Mean root 75; BL-m offset (4.5,6) | 7.5/75 | NME 0.10; inclusive PCK.10 yes |
| NME-L5 | Mean root 75; BL-m offset (9,12) | 15/75 | NME 0.20; inclusive PCK.20 yes |
| NME-C0-1 | Class 0 central root; roots 100, 50; error 5 | 5/75 | NME 0.0667 |
| RBL-L1 | C=(100,50), B=(100,80), R=(100,150) | 100×30/100; p=.30 | 30%, assessable |
| RBL-L2 | C=(0,0), B=(15,20), R=(30,40) | 100×25/50 | 50%, assessable |
| RBL-L3 | C=(0,0), B=(23,4), R=(30,40) | 100×sqrt(545)/50 | 46.690%, assessable |
| RBL-L4 | Root 100; bone distance/projection 110 | 110/100; p=1.10 | 110%, assessable |
| RBL-L5 | Root 100; bone projection 130 | p=1.30 > 1.25 | not assessable: implausible projection |
| RBL-L6 | Root length 2 | 2 < 5 | not assessable: invalid root length |
| RBL-L7 | Root length 0 | 0 < 5 | not assessable: invalid root length |
| RBL-L8 | Bone landmark absent | required point absent | not assessable: missing landmarks |
| RBL-L9 | Bone is 10 px opposite the root axis | p=-.10 < 0 | not assessable: implausible projection |
| RBL-L10 | Bone equals CEJ | p=0; distance=0 | 0%, assessable |
| RBL-L11 | Root points upward in image coordinates | p=.30; distance/root=30/100 | 30%, assessable |
| RBL-L12 | Root 100; projection 125 | p=1.25 inclusive | 125%, assessable |
| RBL-L13 | Root 5; bone distance 2 | 100×2/5; p=.40 | 40%, assessable |
| RBL-C0-1 | Class 0 uses RL-c | 100×30/100 | 30%, assessable |
| RBL-C0-2 | Class 0 has RL-m but no RL-c | class-0 root is absent | not assessable: missing landmarks |
| RBL-C2-1 | Class 2 uses RL-m | same as RBL-L1 | 30%, assessable |
| SUM-L1 | GT-assessable errors: +10, -6, invalid, 0 | MAE=16/3; RMSE=sqrt(136/3); invalid=1/4 | MAE 5.333; RMSE 6.733; rate .25 |
| SUM-L2 | Two GT-assessable, zero predicted-assessable | no paired errors; invalid=2/2 | MAE/RMSE/bias null; rate 1.0 |

For full coordinates and exact decimal tolerances, attach `backend/golden_evaluator_fixtures_legacy_v1.json` as the machine-readable appendix. Its expected values are proposed for review, not reviewer-confirmed.
