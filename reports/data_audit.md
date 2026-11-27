# Data audit — UCI 891

This is a real UCI download audit, not a synthetic-fixture research result.
No model training, predictions, or test-set performance evaluation occurred.

- Source: [https://archive.ics.uci.edu/static/public/891/data.csv](https://archive.ics.uci.edu/static/public/891/data.csv)
- Retrieved (UTC): 2026-10-05T10:08:15.026938+00:00
- Raw CSV SHA-256: `9f71fda9d4ae5f4878c99b9233b6a16accfa9a17c194116a6b78100540934964`
- UCI metadata SHA-256: `15cdeccc6e8c979b9e06ff320aa0850c25aba1bc55fe167bb0fd80fdeb55bf1f`
- Questions SHA-256: `2434e630c95ab3eb943c24547ca84e651edffd48ac3d0984986eede1d0afaf33`
- Configuration SHA-256: `55d6a5b5c7986236aead2bd25e0966e3b36e23e394d779f8762930a91ffaa717`
- Shape: 253,680 rows × 23 total columns.
- Binary label counts: {'0': 218334, '1': 35346}
- Actual target: `Diabetes_binary`, 0=no reported diabetes, 1=reported prediabetes or diabetes.
- Meaning follows UCI's binary target definition; upstream survey recoding is not independently reconstructed.
- Task classifies reported current survey status, not diagnosis or onset.

## Actual modeling inputs

`HighBP`, `HighChol`, `CholCheck`, `BMI`, `Smoker`, `Stroke`, `HeartDiseaseorAttack`, `PhysActivity`, `Fruits`, `Veggies`, `HvyAlcoholConsump`, `AnyHealthcare`, `NoDocbcCost`, `GenHlth`, `MentHlth`, `PhysHlth`, `DiffWalk`, `Sex`, `Age`, `Education`, `Income`

IDs (`ID`, generated `row_id`) and target are lineage/label fields only, excluded from modeling features.
All input definitions and citations are in `config/questions.yaml`.

## Source discrepancies

- UCI narrative says 35 features, while its structured metadata and actual file expose 21 inputs.
- UCI narrative/class-label prose describes three statuses; actual downloaded target is binary 0/1.
- UCI mental/physical-health descriptions say 1-30; actual file includes valid zero-day answers.
- UCI links a 2014 BRFSS page while its external source is commonly labeled 2015; exact upstream year/recipe remains unresolved.

## Code, missingness, and range checks

| Column | Missing | Illegal | Non-numeric | Non-finite | Minimum | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Age | 0 | 0 | 0 | 0 | 1.0 | 13.0 |
| AnyHealthcare | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| BMI | 0 | 0 | 0 | 0 | 12.0 | 98.0 |
| CholCheck | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| Diabetes_binary | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| DiffWalk | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| Education | 0 | 0 | 0 | 0 | 1.0 | 6.0 |
| Fruits | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| GenHlth | 0 | 0 | 0 | 0 | 1.0 | 5.0 |
| HeartDiseaseorAttack | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| HighBP | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| HighChol | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| HvyAlcoholConsump | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| Income | 0 | 0 | 0 | 0 | 1.0 | 8.0 |
| MentHlth | 0 | 0 | 0 | 0 | 0.0 | 30.0 |
| NoDocbcCost | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| PhysActivity | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| PhysHlth | 0 | 0 | 0 | 0 | 0.0 | 30.0 |
| Sex | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| Smoker | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| Stroke | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| Veggies | 0 | 0 | 0 | 0 | 0.0 | 1.0 |

Legal domains use audited codes, not observed minimum/maximum as guessed codebooks.
BMI only has a positive-integer structural domain because the exact upstream integer transformation is unresolved.
BMI extremes are retained, with no clinical plausibility filtering.
Zero-day physical/mental-health values are retained; original BRFSS no-days code is 88, whereas this derived UCI file uses 0.
Do not pass original BRFSS unknown/refusal codes into this derived questionnaire.

## Duplicate observations and identity

- Duplicate observations after first, excluding IDs but including target: 24,206.
- Rows participating in duplicated observations: 35,575.
- Duplicate feature vectors after first, excluding IDs and target: 25,772.
- ID audit: {'ID': {'duplicated_after_first': 0, 'missing': 0, 'sequential_zero_based': True, 'unique': 253680}}.
- The UCI ID is unique and sequential in this snapshot; original respondent linkage is not independently documented.
- Identical answers do not prove shared respondent identity. No blind deduplication occurs.
- Confirmed repeats: None; respondent grouping column: None.
- Null confirmation means unknown, not a claim that respondents cannot repeat.

## Deterministic cleaning

No row removal, imputation, balancing, deduplication, extreme clipping, or rescaling. Validate and serialize integer-valued codes; add stable lineage ID.

Before: 253,680 rows, labels {'0': 218334, '1': 35346}.
After: 253680 rows, labels {'0': 218334, '1': 35346}. Dropped: 0.
Stable row IDs: `uci891:<complete_raw_csv_sha256>:<zero_based_original_row_position_9_digits>`. Each duplicate answer row keeps its own original-position ID.
Cleaned artifact: `data/processed/cleaned_9f71fda9d4ae5f48.csv`; SHA-256 `b9ceea04296f5073782348ff7f42c722b7ace67e63f636441598dc5911f90a34`.

## Questionnaire readiness

Verified candidates: HighBP, HighChol, CholCheck, Smoker, Stroke, HeartDiseaseorAttack, PhysActivity, AnyHealthcare, NoDocbcCost, GenHlth, MentHlth, PhysHlth, DiffWalk, Sex, Age, Education, Income.
Unresolved and ineligible for F5/F10: BMI, Fruits, Veggies, HvyAlcoholConsump.
Unresolved wording, human mappings, and actual prompt costs remain null; the schema records specific reasons.
No F5/F10 choice was made in audit. The full offline input list includes all 21 valid derived columns.
Unsupported/missing answers return explicit incomplete encoding; no guesses or imputation.

## Partition audit

| Partition | Rows | Class 0 | Class 1 | Proportion |
| --- | ---: | ---: | ---: | ---: |
| train | 177576 | 152834 | 24742 | 0.700000 |
| validation | 38052 | 32750 | 5302 | 0.150000 |
| test | 38052 | 32750 | 5302 | 0.150000 |

Algorithm: stratified train_test_split 70/30 then stratified held-out 50/50, seed42 for both.
Deviations from intended proportions: {'train': 0.0, 'validation': 0.0, 'test': 0.0}.
Disjointness, full coverage, class presence, and confirmed-group isolation are checked before persisting indices.
Manifest: `data/processed/split_manifest.json`; all partition/data/schema references have SHA-256 hashes.
