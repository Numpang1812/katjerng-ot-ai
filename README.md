# ITM-360 Diabetes AI Detector

Research software classifying **reported survey status** using UCI dataset 891.
This is not diagnosis, onset forecasting, or clinical advice. No new patient
data collection, accounts, payments, or deployment is part of this build.

**Label correction:** UCI describes class 1 as prediabetes or diabetes, but
the downloaded binary file puts all 4,631 matching prediabetes records in
class 0. The existing UCI results describe reported diabetes versus the
remaining records, not the intended combined target. The earlier CDC
augmentation used the combined target for CDC records, so it is not a
clean comparison of training-set size. See the
[verification record](reports/progress.md#bmi--cdc-compatibility-check).

## Current pipeline

![Research pipeline: audited UCI survey data, train-only modeling, validation routing, and a freeze gate that still blocks final test and live predictions.](docs/pipeline.svg)

## Environment and checks

Run from repository root in PowerShell:

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock
python -m pip install --no-build-isolation -e '.[test]'
python -m diabetes_ai --help
python -m diabetes_ai validate-config
python scripts/record_environment.py --check
python -m pytest -q
```

If activation is unavailable, use `.\.venv\Scripts\python.exe` in place of
`python`. The verified project environment inherits scientific packages from
the existing Anaconda installation; test/YAML dependencies live in `.venv`.
`requirements.lock` pins the project dependency closure; `reports/environment.json`
records actual Python/platform/package versions. Fresh-machine downloads of
all inherited versions have not been verified. Only Python 3.14 on this machine
has been tested. The optional Streamlit demo uses the separate, verified
`requirements-demo.lock`.

If Windows denies access to the default pytest temp/cache paths, run
`python -m pytest -q -p no:cacheprovider --basetemp <new-writable-directory>`.

To reproduce this specific run, keep its archived `data/raw/` and
`data/processed/` files alongside the checked-in reports. A fresh download
has different retrieval provenance. Do not replace archived inputs or reports
with a fresh audit under the same paths.

## Stage workflow

```powershell
python -m diabetes_ai audit
python -m diabetes_ai split
python -m diabetes_ai select-features
python -m diabetes_ai train
python -m diabetes_ai tune-policy
python -m diabetes_ai evaluate --frozen models/core-v1-training/frozen.json
python -m diabetes_ai predict --answers app/example_answers.json
```

Each command accepts `--config PATH` after its name. Audit, split and
`validate-config` default to `config/experiment.yaml`; modeling commands default
to `config/experiment_train.yaml`, the `core-v1-training` experiment. Its
predeclared smaller random forest grid (64 trees, four candidates, five folds)
makes CPU training practical without changing the original audited data,
split, or acceptance targets. With verified cached artifacts, start at feature
selection or train. Artifacts and checkpoints live under `models/<experiment-id>/`
and readable reports under `reports/<experiment-id>/`. To launch the optional
demo, see [`app/README.md`](app/README.md). The proposal attachment was unavailable;
supplied project requirements govern the implementation.

| Stage | Dependencies | Allowed work and outputs |
| --- | --- | --- |
| audit | supported source access | Raw provenance, codebook/target verification, questions and cleaning audit |
| split | successful audit | Stable row IDs, immutable cleaned references and stratified 70/15/15 IDs |
| select-features | audit, split | Training-only choice of ordered F5/F10; follow-up exactly F10 minus F5 |
| train | split, question selection | Six fixed pipelines; CV preprocessing/search/calibration fitted on training only |
| tune-policy | training artifacts | Validation family choices, thresholds, routing, and final experiment freeze |
| evaluate | frozen manifest | Verify all hashes and contracts, then one final test comparison |
| predict | audited questions, frozen models | Shared inference with explicit incomplete result for unsupported answers |

## Selection contract declared before test access

Configuration fixes seed 42 and intended proportions 0.70/0.15/0.15. Keep original
prevalence in validation and test. Group confirmed repeat respondents in both
splits and CV; document actual proportions. Identical feature vectors are not
respondent identities. Raw inputs and row indices must never be silently replaced.

Both logistic regression and random forest use identical full/F5/F10 feature
sets. Greedy forward selection maximizes mean three-fold training CV AP using a
standardized logistic regression reference. It uses a seeded stratified training
sample of up to 40,000 rows for row-level splitting; confirmed groups use all
training rows with group-aware folds instead. Ties use audited column order.
F5 is the first five ordered F10 features. Audited IDs, the target,
and all direct diabetes-status columns are excluded. Unknown code mappings and
question definitions remain null until verified. Unresolved questions cannot
enter questionnaire subsets.

For each family/set, evaluate at most the configured number of hyperparameter
candidates with seeded, stratified training CV and AP scoring. Train-only
out-of-fold calibration uses the configured method (default sigmoid, five
folds). Never fit transformations or calibrators to validation or test.
Training-CV AP selects hyperparameters; ties use candidate grid order. The
predeclared calibration method is not selected using test results.

Validation **average precision (AP)** selects the final family separately for
full, F5, and F10; family ties prefer logistic regression. Full-feature reference
is the family with the highest validation AP among full-feature candidates.
The same validation-selected pipelines are used by the adaptive policy; no
adaptive retraining is performed. AP uses
[`average_precision_score`](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html).

For every fixed candidate, search a uniform [0,1] threshold grid (default 101
points), predicting positive when p >= t. Select maximum validation precision
among thresholds with recall >= 0.70; ties prefer highest threshold. If no
threshold satisfies recall, select maximum recall, then precision, then highest
threshold, and report failure. Zero predicted positives implies precision zero.

Adaptive version uses L <= p5 <= U to request all five follow-ups; outside that
band it stops at five. It never stops at six through nine. t5/t10 reuse selected
fixed-five/fixed-ten thresholds. Adaptive score is p5 outside the band and p10
inside; adaptive decisions apply t5/t10 to the respective branches. Default
routing grid has 21 uniform [0,1] points and all 231 L<=U pairs. Select maximum
validation AP subject to all four constraints below, then smallest mean feature
questions, then lexicographically smallest (L,U). If no candidate is feasible,
record an infeasible report and do not freeze a final experiment. Do not relax
targets after seeing test results.

- Proposal: adaptive recall >= 0.70.
- Proposal: adaptive mean feature questions <= 8.
- Proposal: AP(adaptive) >= AP(full reference) - 0.03.
- **Engineering recommendation added to proposal:** recall(adaptive) >=
  recall(fixed-ten) - 0.03. Margin is configurable and frozen before evaluation.

Feature-question count and actual input-prompt count are separate: a feature
requiring two inputs costs one feature question but two prompts. Reliability
plots (10 equal-width bins), Brier score, recall, precision, confusion counts,
false-positive rate, AP, and question/prompt counts accompany final reports.
The full reference is offline only: its feature count is known, but full human
prompt count is unresolved. All acceptance checks are reported separately.

## Freeze and artifacts

See [freeze contract](docs/freeze_manifest.md) and
[manifest JSON Schema](config/freeze_manifest.schema.json). Freeze is produced
at the end of policy tuning, never by setup, audit, or split. Future evaluation
must reject missing or modified files, changed versions/configuration, pending
definitions, invalid subsets, and changed targets. An existing frozen experiment
cannot be overwritten; a changed experiment requires a new explicit identity.

Package modules share data, schema, feature selection, training, policy, metrics,
and inference. `config/questions.yaml` is the canonical question source after
audit; `diabetes_ai.schema` loads that file for every caller. Packaged
`resources/question_schema.json` specifies its JSON-compatible YAML format and
contains no second set of question definitions. Raw/processed data and
large fitted artifacts are ignored in Git; small configuration, reports, and
schemas are tracked. Preserve local data/manifests separately when archiving a
research run.

## Current audit and split

[`reports/data_audit.md`](reports/data_audit.md) records the source discrepancies,
all feature/label domain checks, identity limitations, duplicate counts, cleaning,
and partition counts. The supported UCI API supplies its authoritative metadata
and the declared CSV URL; raw bytes and retrieval provenance are in `data/raw`.
Cached copies are checked against their stored hashes on every audit rerun.
An unproven/conflicting file is never adopted or replaced silently.

The verified file has 253,680 rows and 23 columns: ID, target, 21 inputs. No rows
were removed. Duplicate observations and BMI extremes are retained. Unique,
sequential UCI IDs do not establish original respondent identities. No repeats
are confirmed, so this run uses stratified row splitting. Confirmed repeated
respondents would instead use 20 stratified group folds allocated 14/3/3;
group sizes may produce different proportions, which the manifest records.

Four human encodings remain unresolved: BMI integer derivation and the exact
fruit, vegetable, and heavy-alcohol reference-window/aggregation mappings. Their
wording, human mappings, and actual prompt costs are unset; F5/F10 cannot include
them until verified. Offline full-feature modeling still references their actual
valid derived dataset codes. Questions preserve lifetime/history/30-day/12-month/
five-year meanings where verified. Missing/refused/unknown values return
`incomplete`; no unknown answer is encoded as a negative answer.

`data/processed/split_manifest.json` references the immutable cleaned CSV,
source metadata, question schema, and three `.npy` positional index arrays with
hashes/byte counts. Original-row lineage IDs remain in the cleaned CSV; neither
these IDs nor the target enter `modeling_features`. Paths are relative to the
project root. The [split JSON Schema](config/split_manifest.schema.json) describes
the format. Repeating audit/split verifies identical artifact content. A changed
input/schema/configuration cannot silently replace saved raw or split artifacts;
review the change and choose separate experiment artifact directories.

Tests marked by their `test_real_artifacts.py` filename check the real cached
dataset's hashes, labels, lineage, exclusions, saved indices, and reproducibility.
They explicitly skip if local real artifacts are unavailable. Other small fixtures
verify software behavior only and never claim research-target performance.

## Current modeling result

All six fixed models are trained. [Validation results](reports/core-v1-training/validation_summary.md)
show that no adaptive uncertainty band met all four predeclared targets.
The best band satisfying recall and question-count limits missed the AP limit.
There is no freeze for this run, so final test evaluation and real questionnaire
predictions stay blocked. The saved fixed models and reports remain available
locally. Do not relax targets to force a test result.

### Optional Adam comparison

```powershell
python scripts/adam_experiment.py
```

This trains and validates a small scikit-learn MLP with Adam on the original
full/F5/F10 feature sets and split. The separate run (`adam-v1` by default)
keeps the same training CV AP objective, train-only sigmoid calibration, and
validation recall floor. It compares fixed models only; it does not tune routing,
freeze an experiment, or open the test partition. Use a new `--run-id` for
changed code or inputs.

### Gradient boosting and fewer personal questions

From the repository root, run the latest experiment with:

```powershell
.\.venv\Scripts\python.exe main.py
```

`main.py` calls the existing experiment script and reuses verified checkpoints
when available. It requires the audited split and baseline run artifacts.

Separate validation-only experiment. Compares boosted trees on the original
questions and new nested questions selected by boosted trees, excluding income,
education, and mental-health history. Also trains offline references on all 21
features, all features except BMI, and the 17 verified questionnaire features.
The stored BMI code is not converted into a user prompt. Outputs go to
`reports/boosted-low-intrusion-v1/`; no experiment is frozen or tested.

### Optional CDC 2019 training-data comparison

Download the [official CDC 2019 XPT ZIP](https://www.cdc.gov/brfss/annual_data/2019/files/LLCP2019XPT.zip)
to `data/raw/brfss2019/LLCP2019XPT.zip`, then run:

```powershell
.\.venv\Scripts\python.exe scripts/brfss2019_experiment.py
```

Add `--audit-only` to check mappings and counts without training. This separate
experiment keeps the best boosted ten questionnaire features and model settings
fixed, then compares UCI-only training with UCI training plus compatible 2019
BRFSS rows. Both models are compared on the same UCI validation split; neither
uses the UCI test set. Direct diabetes responses form the target only. Records
with incomplete inputs or unaligned target codes are excluded, not guessed.

### Offline BMI comparison

```powershell
.\.venv\Scripts\python.exe scripts/bmi_experiment.py
```

Compares the boosted ten-feature baseline, the same ten plus stored BMI, and
a ten-feature variant that replaces one input with BMI. Training CV picks
which input to replace. All three use the same UCI split, boosting settings,
and calibration method. Results appear in `reports/boosted-bmi-v1/`.
This experiment does not add a BMI question to the demo, freeze a policy,
or evaluate the test set.

### Matched BMI training on UCI and CDC

With the pinned three-class counterpart at
`data/raw/brfss2015-linked/diabetes_012_health_indicators_BRFSS2015.csv` and the
CDC 2019 ZIP from above, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.harmonized_bmi_experiment
```

The command checks both source hashes, verifies exact UCI row alignment, and
uses the same target definition in both sources: reported prediabetes or diabetes
is positive. It preserves the original UCI split membership and original files.
`--prepare-only` writes three hashed local CSVs under
`data/processed/harmonized-bmi-cdc-v2/`: UCI training, CDC training, and corrected
UCI validation. The default run also fits a UCI-only and a pooled model with
the same BMI inputs, settings, and validation rows. No test set or live
questionnaire is part of this experiment.

The separately authorized fixed-model final evaluation uses the validation
thresholds without retuning:

```powershell
.\.venv\Scripts\python.exe -m scripts.harmonized_bmi_test freeze
.\.venv\Scripts\python.exe -m scripts.harmonized_bmi_test evaluate
```

This freeze applies only to the two offline ten-feature BMI models. It does
not freeze an adaptive policy or enable live predictions. The
[held-out results](reports/harmonized-bmi-cdc-v2/fixed_test.json) are final for
these models. Do not reuse this holdout to judge later model changes.

Packaging follows the [official PyPA configuration guide](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/).
Test execution follows [pytest documentation](https://docs.pytest.org/en/stable/getting-started.html).
