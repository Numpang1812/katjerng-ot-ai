# Project progress

## Intake inspection — 2026-10-05

Status: repository and environment inspection complete. No numbered implementation
step or research experiment has been completed.

### Scope and assumptions

- Follow the project requirements supplied in the conversation.
- Wait for the first step prompt before implementing a numbered step, consistent
  with the requested step-by-step workflow.
- The proposal attachment is not visible in the conversation or repository.
- Attempted to read root `AGENTS.md` first; it does not exist. Repository searches
  also found no `AGENTS.md`. The user-supplied instruction to read it first was
  followed by making that attempt before other inspection.
- Existing `.gitignore`, `LICENSE`, `.agent`, `.agents`, and `.env` were preserved.
  Secret-bearing `.env` contents were not inspected.

### Files created or changed

- Created `reports/progress.md` with inspection evidence and unresolved inputs.
- No existing files changed.

### Commands actually run and outcomes

- `Get-Content -LiteralPath AGENTS.md -Encoding UTF8`: file absent.
- `rg --files --hidden -g '!node_modules' -g '!.git' -g '!.venv' -g '!venv'`:
  initial sandbox process creation failed; approved escalation retry succeeded,
  listing `LICENSE` and `.gitignore`.
- `git status --short`: existing untracked `.gitignore` and `LICENSE`;
  warning about inaccessible global Git ignore configuration.
- `python --version; python -m pip list --format=json`: succeeded.
- `Get-Content -LiteralPath .gitignore,LICENSE; Get-ChildItem -Force | Select-Object Name,Mode; Get-ChildItem -LiteralPath .agents -Recurse -Filter AGENTS.md -ErrorAction SilentlyContinue | Select-Object FullName`:
  inspected existing ignore rules and license, listed repository entries;
  no nested instructions found in `.agents`.
- `rg --files --hidden --no-ignore .agent .agents -g AGENTS.md -g '*.pdf' -g '*.docx' -g '*proposal*'; Get-ChildItem -LiteralPath .agent -Force | Select-Object Name,Mode`:
  no matching instruction or proposal files found; `.agent` contains skills.
- Python import probe using `importlib.util.find_spec` and package imports:
  succeeded with Python 3.14.7, pandas 3.0.5, NumPy 2.5.3,
  scikit-learn 1.7.2, joblib 1.5.3. `pytest` and `streamlit` are absent.
  These are observed environment versions, not yet a validated project lock.

### Blockers and next action

- Required input: first numbered step prompt and any applicable proposal content.
  A text clarification was requested. No step scope was invented.
- No UCI dataset has been downloaded or verified. No dataset definitions,
  respondent grouping assumptions, or question subsets have been asserted.
- No training, validation selection, experiment freeze, or test-set evaluation
  has been performed. No research performance or proposal-target success claimed.
- Next command after receiving step scope: `git status --short`, then execute
  that step's implementation and verification commands. Install missing test
  dependencies when needed and pin versions only after verifying them.

## Repository setup — completed

### Scope and assumptions

- Implemented installable src-layout `diabetes_ai` package and intended CLI.
- Unknown source definitions were initially null. Subsequent real audit below
  populated the target/full feature list while keeping F5/F10/follow-up unset.
- Use the supplied master prompt; proposal attachment remains unavailable.
- Created project `.venv` with `--system-site-packages` to reuse the inspected,
  working scientific installation. Exact inherited/local versions are recorded;
  fresh-machine availability of those inherited builds has not been verified.
- Validation AP selects full reference and each fixed-set family. Training-only
  CV selects hyperparameters and fits calibration; validation selects thresholds
  and routing under declared constraints. Test access requires a later freeze.
- Default engineering recall margin is 0.03 and explicitly labeled as a
  recommendation added to the proposal. It must be frozen before test access.

### Files created or changed

- Created `pyproject.toml`, `requirements.lock`, `README.md`,
  `scripts/record_environment.py`, and `reports/environment.json`.
- Created `src/diabetes_ai/{__init__,__main__,config,stages,data,schema,features,training,policy,metrics,inference,provenance}.py`
  and packaged `resources/question_schema.json`.
- Created `config/experiment.yaml`, `config/freeze_manifest.schema.json`,
  `docs/freeze_manifest.md`, placeholder data/model directories, and
  `app/README.md`. No frontend prediction path was added.
- Created configuration/CLI tests; extended `.gitignore` to preserve existing
  entries and ignore local data, models, environments, caches, builds, secrets.
- Updated this progress report. Existing license, secrets, and skills preserved.

### Commands actually run and outcomes

- Attempted root `AGENTS.md` read first and searched for nested instructions:
  file absent; no repository `AGENTS.md` found.
- `git status --short`, existing-file reads, and package/import inventory:
  inspection succeeded; global Git ignore access warning is unrelated to project
  files. No `.env` contents read.
- `python -m venv .venv --system-site-packages`: succeeded.
- `.\.venv\Scripts\python.exe -m pip install pytest PyYAML --disable-pip-version-check`:
  sandbox network failed with WinError 10013. Required approved escalation retry
  succeeded, installing pytest 9.1.1, PyYAML 6.0.3, iniconfig 2.3.0 locally.
- `.\.venv\Scripts\python.exe -m pip install --no-build-isolation -e '.[test]' --disable-pip-version-check`:
  editable build/install succeeded, diabetes_ai 0.1.0.
- `.\.venv\Scripts\python.exe -m diabetes_ai --help`: succeeded; all seven
  requested commands plus offline `validate-config` listed.
- `.\.venv\Scripts\python.exe -m diabetes_ai validate-config`: succeeded.
  Original setup canonical configuration hash was
  `3350fab1dbe0a64d5f9a13ee501e36dabbce781d020de05c98b7f9eb69d8f300`.
- `.\.venv\Scripts\python.exe scripts/record_environment.py`: recorded 18
  exact runtime/test/build dependency versions and Python/platform metadata.
- `.\.venv\Scripts\python.exe -m pytest -q`: original setup suite passed
  22 tests. Configuration checks reject unknown/duplicate keys, invalid numeric
  values, non-training calibration, invalid nested subsets, and forbidden fields.
  Unimplemented commands are verified to return exit code 2, never mock success.
- Read official PyPA, pytest, scikit-learn AP/calibration documentation via web
  tools; documentation references included in README. No training was run.

### Blockers and next action at setup completion

- Dataset/question audit and split implementation were initially pending; the
  user's next prompt authorized those stages, completed below.
- Remaining research commands remain explicit, non-successful stubs.
- Fresh-machine environment reconstruction remains unverified; this does not
  block the working project environment.

## Step 1 — real dataset audit and split completed

### Scope and assumptions

- Acquired real UCI 891 via its supported API metadata endpoint and the CSV URL
  declared by that metadata. Preserved raw bytes and retrieval provenance.
- Actual shape is 253,680 rows and 23 total columns: `ID`, `Diabetes_binary`, and
  21 model inputs. Binary class counts are 218,334 class 0 and 35,346 class 1.
- Target meaning follows UCI's explicit binary definition: no reported diabetes
  versus reported prediabetes/diabetes. No diagnosis/onset claim is made.
- Reported contradictions: narrative 35 versus actual/structured 21 inputs,
  three-status prose versus binary file, omitted zero-day health codes, and
  unresolved 2014/2015 upstream survey-year linkage.
- UCI `ID` is unique and sequential in this file. Original respondent identities
  and repeated respondents are not independently established. Confirmation stays
  null. Duplicate answers are retained; they do not establish respondent identity.
- No imputation, row filtering, balancing, deduplication, clipping, or rescaling.
  Verified integer-valued feature/label codes are serialized unchanged; stable
  row IDs combine full raw CSV SHA-256 with original zero-based row position.
- Questionnaire has 17 verified candidates. BMI, Fruits, Veggies, and
  HvyAlcoholConsump remain unresolved for human input due to upstream integer
  conversion or aggregation/window uncertainty. Their human wording/mappings/
  actual prompt costs stay null and they are forbidden in F5/F10 until verified.
- Full offline modeling inputs retain all 21 actual derived columns; IDs/target
  are excluded. No questionnaire subset was chosen in this step.

### Files created or changed

- Implemented real `audit`/`split` in `src/diabetes_ai/data.py` and reusable
  provenance, shared schema loading, and explicit answer encoding modules.
- Updated CLI dispatch/help and strict experiment configuration with audited
  target, 21 inputs, and a canonical question-schema path.
- Created `config/questions.yaml` for all verified inputs and
  `config/split_manifest.schema.json`; packaged question JSON Schema describes
  the canonical YAML format and contains no alternate question definitions.
- Created local ignored `data/raw/{uci891_metadata.json,uci891_data.csv,source_manifest.json}`.
- Created ignored cleaned data, `data/processed/audit_manifest.json`,
  `{train,validation,test}_indices.npy`, and `split_manifest.json`.
- Created tracked `reports/data_audit.md`, `reports/data_audit.json`, and
  `reports/split_summary.json`. Updated README, tests, and this report.

### Commands actually run and outcomes

- Python `acquire_uci('data/raw')` probe: initial sandbox access failed with
  WinError 10013; required approved escalation retry downloaded metadata/CSV
  successfully. Subsequent CLI audits use and verify this cached source.
- Local pandas inspection: verified actual columns, shape, label counts, ranges,
  no missing values, 24,206 duplicate observations after first excluding IDs,
  and 25,772 duplicate feature vectors after first excluding IDs/target.
- Inspected official UCI landing/API variable definitions and CDC 2015 codebook/
  calculated-variable documents. Questionnaire citations identify source URLs
  and variables; 2015 codebook context does not resolve the upstream-year conflict.
- `.\.venv\Scripts\python.exe -m diabetes_ai audit`: succeeded on real data,
  253,680 rows/21 inputs; every feature/label domain check passed. Raw hash:
  `9f71fda9d4ae5f4878c99b9233b6a16accfa9a17c194116a6b78100540934964`.
  No data rows or class counts changed.
- `.\.venv\Scripts\python.exe -m diabetes_ai split`: succeeded. Stratified
  seed-42 train/held-out 70/30, then held-out 50/50. Actual partitions:

  | Partition | Rows | Class 0 | Class 1 | Proportion |
  | --- | ---: | ---: | ---: | ---: |
  | Train | 177576 | 152834 | 24742 | 0.70 |
  | Validation | 38052 | 32750 | 5302 | 0.15 |
  | Test | 38052 | 32750 | 5302 | 0.15 |

- `.\.venv\Scripts\python.exe -m pytest -q`: 71 tests passed after adding
  synthetic software checks for illegal labels/codes, known mappings, incomplete
  answers, duplicate retention, stable lineage, disjoint/complete/repeatable splits,
  confirmed-group isolation, immutable-write refusal, tamper detection, and
  source-failure behavior. Fixtures never count as research results.
- Added real-data artifact integrity/replay tests; final
  `.\.venv\Scripts\python.exe -m pytest -q`: **73 passed**, no skips.
  Real tests verify raw/schema/cleaned hashes, labels, forbidden feature exclusion,
  lineage, saved partition coverage, and exact seeded index reproduction. If real
  artifacts are unavailable elsewhere, those tests explicitly skip instead of
  pretending a research audit succeeded.
- `.\.venv\Scripts\python.exe scripts/record_environment.py --check`:
  verified all 18 dependency versions against the saved lock/record.
- Final CLI help and `validate-config`: succeeded; audited canonical config hash
  `55d6a5b5c7986236aead2bd25e0966e3b36e23e394d779f8762930a91ffaa717`.
- `git check-ignore` confirmed raw/processed data, `.venv`, `.env`, and model
  artifacts ignored. Separate placeholder checks returned exit 1 as expected:
  data/model `.gitkeep` files remain trackable. Existing Git global-ignore access
  warning persists and did not affect project checks.
- Replay command captured hashes of raw, metadata, source/audit manifests,
  cleaned data, questions, all three indices, and split manifest; reran CLI audit
  then split with checked exit status. Both succeeded; **all 10 artifact hashes
  unchanged**. Split-manifest SHA-256:
  `ad61795e02987caa44436a01443b6f50deb3051cc542f07607e0e6df6acf58c2`.
- Final `git ls-files --others --exclude-standard` inspection: only source,
  configuration, documentation, tests, reports, and data/model placeholders are
  eligible for version control; raw/processed artifacts and secrets stay ignored.
  Python schema/file probe: all three declared JSON schemas parse successfully,
  question/split schema files exist, audit/progress reports exist, and saved
  split-manifest hash still matches the replay result.

### Unresolved inputs and next command

- No blocker remains for this completed audit/split scope. Four unresolved human
  mappings and upstream survey-year/recipe linkage remain explicitly documented;
  feature selection can use the 17 verified candidates without guessing them.
- `select-features`, `train`, `tune-policy`, `evaluate`, and `predict` are still
  unimplemented and return explicit exit-code-2 errors. No frozen experiment or
  fitted models exist. No test-set predictive performance has been inspected.
- Wait for the next authorized step prompt. Next inspection command is
  `git status --short`; once feature selection is implemented under that prompt,
  run `.\.venv\Scripts\python.exe -m diabetes_ai select-features` and its
  relevant checks. Do not run training or final evaluation in this step.

## Step 2 — training-only feature selection completed

- Scope: use cached audited UCI 891 data and its immutable split. No proposal
  attachment available; supplied requirements govern the build. Greedy forward
  selection used three stratified training folds, a seeded stratified 40,000-row
  training sample, and mean logistic-regression AP. Audited feature order
  breaks ties. Four unresolved human mappings remained ineligible.
- Files: `src/diabetes_ai/{features,partitions,provenance}.py`,
  `config/experiment_train.yaml`, and `reports/core-v1-training/feature_selection.json`.
  Model-side artifacts were written under `models/<experiment-id>/`.
- Commands: `git status --short` showed untracked project files, which were
  preserved; no root or nested `AGENTS.md` was found. Both
  `.\.venv\Scripts\python.exe -m diabetes_ai select-features` (initial config
  before CLI default changed) and
  `.\.venv\Scripts\python.exe -m diabetes_ai select-features --config config/experiment_train.yaml`
  succeeded and agreed on the selected order.
- F5: `GenHlth`, `HighBP`, `HighChol`, `Income`, `DiffWalk`. Follow-up:
  `PhysHlth`, `CholCheck`, `HeartDiseaseorAttack`, `MentHlth`, `Education`.
  Both model families use exactly those nested subsets.
- No blocker. Next command: `.\.venv\Scripts\python.exe -m diabetes_ai train`.

## Step 3 — six fixed models trained

- Scope: trained on all 177,576 original training rows. Five stratified folds
  selected hyperparameters by mean AP. Logistic regression scales in its
  pipeline; random forest uses the audited numeric codes directly. Sigmoid
  calibration uses training out-of-fold scores and refits the chosen estimator
  on training only. No resampling or validation/test fitting.
- Files: `src/diabetes_ai/training.py`, `models/core-v1-training/*.joblib` and
  checkpoint JSON, `reports/core-v1-training/training.json`, CLI and tests.
- Command: `.\.venv\Scripts\python.exe -m diabetes_ai train --config config/experiment_train.yaml`
  succeeded. Train-CV AP (logistic regression / random forest): full
  0.4069 / 0.4259; F5 0.3607 / 0.3616; F10 0.3712 / 0.3740. These are
  hyperparameter search statistics, not held-out performance.
- Core Python/dependency check passed (18 versions). The original pytest
  invocation reported 70 passed and seven setup errors due to an inaccessible
  Windows temp directory; rerun with explicit `--basetemp` is recorded below.
- No training blocker. Next command: `.\.venv\Scripts\python.exe -m diabetes_ai tune-policy`.

## Step 4 — validation completed; adaptive policy infeasible

- Scope: unchanged validation prevalence, 38,052 rows/5,302 positives. Validation
  AP selected random forest for full, F5, and F10. Fit nothing to validation.
  Evaluated all 231 inclusive `[L,U]` grid bands using the fixed thresholds.
  Engineering recall margin stayed 0.03 as a recommendation separate from
  proposal targets.
- Files: `src/diabetes_ai/{policy,routing,scoring,freeze}.py`,
  `reports/core-v1-training/validation.json`, six validation reliability SVGs,
  `reports/core-v1-training/validation_summary.md`, freeze docs and CLI.
- Commands: `.\.venv\Scripts\python.exe -m diabetes_ai train` verified existing
  checkpoints without retraining. `.\.venv\Scripts\python.exe -m diabetes_ai tune-policy`
  ran the validation search and returned exit 2 as intended for infeasibility.
  A Python artifact check verified all six candidates, 231 bands, and six plots.
- Full/F5/F10 validation AP: `0.4224 / 0.3591 / 0.3714`. Best band among
  those meeting recall and question limits: AP `0.3701`, recall `0.7048`,
  mean questions `7.3079`. Required AP: `0.3924`. Maximum across all bands:
  `0.3714`. No target changed and no policy was frozen.
- Blocker: a separately identified experiment needs a feasible validation
  policy before final evaluation. For an explicitly revised config, rerun
  `select-features`, `train`, then `tune-policy` with `--config <new-config>`.
  Keep this run and the untouched test partition.

## Step 5 — freeze guard implemented; no legitimate freeze for this run

- `src/diabetes_ai/freeze.py` writes an immutable manifest only when validation
  is feasible, and checks the local manifest, source/split artifacts, code,
  version lock, validation selection, and all six model hashes when loading.
- The real `tune-policy` command did not produce a freeze because validation
  AP missed its fixed target. `models/core-v1-training/frozen.json` is absent.
  The next command for a separately identified revision is
  `.\.venv\Scripts\python.exe -m diabetes_ai tune-policy --config <new-config>`
  once that run's six training checkpoints exist.

## Step 6 — final evaluation implemented; real run gated

- Files: `src/diabetes_ai/{freeze,metrics}.py`, `tests/test_frozen_workflow.py`,
  and `docs/freeze_manifest.md`. Final evaluation compares all four approaches
  and keeps all six fixed results, reliability plots, count distributions, and
  individual acceptance checks.
- The prerequisite probe
  `.\.venv\Scripts\python.exe -m diabetes_ai evaluate --frozen models/core-v1-training/frozen.json`
  explicitly returned exit 2 before opening test indices or parsing test rows.
  No real test outputs exist.
- A software-only integration test exercised validation freeze, one-shot final
  evaluation, and rejection of a modified frozen threshold before partition access.
- Next command after a feasible new freeze:
  `.\.venv\Scripts\python.exe -m diabetes_ai evaluate --config <new-config> --frozen <manifest>`.

## Shared inference and optional demo — implemented; awaiting a real freeze

- Files: `src/diabetes_ai/inference.py`, `app/{streamlit_app.py,README.md,example_answers.json}`,
  optional `demo` extra in `pyproject.toml`, `requirements-demo.lock`,
  `scripts/record_environment.py`, and `reports/environment-demo.json`.
  Both CLI and Streamlit call the shared predictor. Five or ten questions
  are used, and missing/unsupported required answers never yield a classification.
- Ran `pip install streamlit --disable-pip-version-check` in the project venv,
  installed and pinned Streamlit `1.67.0`, and verified 47 locked demo
  dependencies with `scripts/record_environment.py --demo --check`.
  Rebuilt the editable package with `-e '.[test,demo]' --no-deps`.
- `.\.venv\Scripts\python.exe -m diabetes_ai predict --answers app/example_answers.json`
  correctly rejected the missing freeze. Streamlit's `AppTest` initially
  timed out with its default three-second limit; with a 90-second timeout the
  real app rendered the missing-freeze notice without script exceptions.
- Real prediction and scoring remain blocked by validation infeasibility.
  Next demo command after a feasible freeze:
  `.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false`
  (point `DIABETES_AI_CONFIG` to the new config).
- Final verification: `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp $base`
  (fresh directory under `%LOCALAPPDATA%\Temp\opencode`) passed **79 tests**,
  including real cached-data integrity checks, synthetic evaluation/freeze
  coverage, and a simulated Streamlit ten-question flow. No test-set
  predictive performance came from these software checks.

## Adam follow-up — separate fixed-model comparison

- Added `scripts/adam_experiment.py` and `tests/test_adam_experiment.py`;
  documented the command in README. Original split, feature order, six models,
  and validation artifacts stay unchanged.
- Uses scikit-learn `MLPClassifier`: Adam, ReLU, learning rate 0.001, batches
  of 512, and up to 40 epochs with training-loss stopping. Compares widths
  `(32,)` and `(64, 32)` by five-fold training AP. Scaling and training-only
  out-of-fold sigmoid calibration use the original splits. Validation
  thresholds still maximize precision with the 70% recall floor.
- Started `.\.venv\Scripts\python.exe scripts/adam_experiment.py`. Expected
  outputs: `models/adam-v1/` and `reports/adam-v1/`. The run does not tune
  adaptive routing or open test data. Rerun the same command to verify or
  resume saved checkpoints; changes to code or inputs require a new `--run-id`.
- `scripts/adam_experiment.py --help` succeeded. The core lock check still
  passes for all 18 dependency versions; Adam requires no new package.
- Full pytest suite passed **80 tests**, including calibration, Adam solver
  selection, and joblib model round-trip on a software fixture. NumPy 2.5
  reports a joblib array-shape deprecation; round-trip scores matched.
- Real run completed successfully. On the same 38,052 validation rows, Adam
  AP versus random forest was **0.4247 vs 0.4224** (full),
  **0.3613 vs 0.3591** (F5), and **0.3723 vs 0.3714** (F10). F10 precision
  was 30.25% at 70.97% recall. Differences are descriptive; no uncertainty
  interval was estimated and no adaptive model was evaluated in this run.
- Verified three model artifact hashes, three reliability plots, and absence
  of freeze and test outputs. Detailed results: `reports/adam-v1/validation.json`.
  The next recommended experiment is tree-based question selection under a new
  run ID, not further Adam tuning based on these small validation differences.

## Gradient boosting follow-up — less-intrusive questionnaire comparison

- Added `scripts/boosted_experiment.py`, `tests/test_boosted_experiment.py`,
  and README commands. Original run, split and untouched test set stay intact.
- Predeclared comparison: histogram gradient boosting on original F5/F10,
  training-only tree-selected nested F5/F10 without income, education, or
  mental-health history, plus offline 21-feature, no-BMI, and verified-17
  references. Three stratified training folds on a 20,000-row training sample
  select questions. Five full-training CV folds select between two tree
  configurations by AP; sigmoid calibration uses training-only OOF scores.
  Validation compares AP, precision at recall >= 0.70, and routing feasibility
  without freezing or accessing the test set.
- Started `.\.venv\Scripts\python.exe scripts/boosted_experiment.py`.
  Outputs: `models/boosted-low-intrusion-v1/` and
  `reports/boosted-low-intrusion-v1/`. Same command can verify/reuse checkpoints.
- CLI help and the 18-version environment check passed. Full pytest suite
  passed **82 tests**, including the personal-feature exclusion and nonlinear
  nested-selection fixtures. The 31 warnings are the known joblib/NumPy
  deprecation from the Adam serialization test, not training failures.
- Real training and validation completed. New F5: `GenHlth`, `Age`, `HighBP`,
  `HighChol`, `HeartDiseaseorAttack`. Follow-ups: `NoDocbcCost`, `DiffWalk`,
  `CholCheck`, `PhysActivity`, `Sex`.
- Validation AP on boosted original vs new questions: **0.3624 vs 0.3720**
  (F5), **0.3736 vs 0.3851** (F10). The new F10 raised precision from 30.46%
  to 31.62% and recall from 70.37% to 71.24%; 349 fewer false positives on
  the same validation rows. Offline full AP was 0.4246, without BMI 0.3925,
  and verified-only 0.3886. BMI was not used as a new survey question.
- Routing was infeasible. Best new band meeting both recall checks and the
  question limit: AP 0.3843 versus required 0.3946, recall 71.03%, and mean
  7.46 questions. No freeze or test access. A Python artifact check verified
  seven model hashes, seven reliability plots, and absence of freeze/test
  outputs. Results: `reports/boosted-low-intrusion-v1/validation.json`.
