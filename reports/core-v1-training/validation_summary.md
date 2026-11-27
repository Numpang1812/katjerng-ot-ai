# UCI 891 validation findings — `core-v1-training`

Six calibrated pipelines trained on 177,576 rows. Validation used 38,052
untouched rows, including 5,302 positives (13.93%). All three fixed references
selected random forest by validation average precision (AP).

| Fixed reference | Validation AP | Recall | Feature questions |
|---|---:|---:|---:|
| Full | 0.4224 | 0.7124 | 21 |
| Fixed five | 0.3591 | 0.7158 | 5 |
| Fixed ten | 0.3714 | 0.7116 | 10 |

**No adaptive policy met all four validation targets.** The highest-AP routing
band that met both recall checks and the question limit had AP **0.3701**,
recall **0.7048**, and **7.3079** mean feature questions. It missed the required
AP of **0.3924** (full-reference AP minus 0.03). The highest AP across *all*
231 bands was 0.3714. The engineering recall-margin floor was 0.6816
(fixed-ten recall minus 0.03); this recommendation is separate from the
proposal recall floor of 0.70.

No policy was selected or frozen. The test partition was not evaluated.
`validation.json` contains all six fixed candidates, thresholds, Brier scores,
confusion counts, precision, false-positive rates, question/prompt counts,
reliability bins, and all 231 routing candidates. `validation_plots/` contains
the six fixed reliability plots. Full-reference human prompt cost is unknown
because four human encodings remain unresolved.

These models classify reported current survey status, not disease or future
onset.
