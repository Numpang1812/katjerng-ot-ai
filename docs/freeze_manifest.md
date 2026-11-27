# Frozen experiment format, version 1.0.0

`config/freeze_manifest.schema.json` defines the JSON shape. Validation creates
a freeze only if a feasible policy exists. All fields are real verified values; null
definitions, placeholder hashes, unresolved questionnaire features, and fixtures
are forbidden. `state` must equal `frozen`.

Every artifact record has `path` (relative to experiment root), `sha256` (64
lowercase hex characters), and `bytes`. Paths cannot escape that root. Verify
byte counts and hashes before opening model files or test partitions. SHA-256
tracks integrity/provenance; it does not establish that an external file is safe.
Only project-created trusted joblib model artifacts may be loaded.

| Field | Contract |
| --- | --- |
| manifest_version, experiment_id, state, frozen_at_utc | Format version, explicit identity, frozen state, ISO-8601 UTC timestamp |
| dataset | UCI 891 identity; original metadata/raw-file/source-manifest hashes and cleaned-data hash; audited target name and source-value mapping |
| split | Split-manifest artifact, row-ID algorithm, train/validation/test index artifacts, intended/actual proportions, group policy |
| configuration | Original YAML artifact and canonical validated configuration SHA-256 |
| code_sha256 | Hash of sorted source-relative paths and corresponding file hashes, including scripts affecting artifacts |
| schema | Questions artifact, version, verified questionnaire feature names, full/F5/F10/follow-up lists with F5=F10[:5], follow_up=F10[5:] |
| models | All six trained pipelines, keyed by family and feature set; pipeline artifacts include preprocessing, model, and calibrator; train-CV selected hyperparameters |
| family_choices | Full reference, fixed-five, fixed-ten, adaptive-initial and adaptive-follow-up model keys; full reference chosen by validation AP |
| calibration | Method, train-only fit partition, CV folds, and grouping strategy |
| fixed_thresholds | Threshold per each of six model keys; validation-only selection and exact objective/tie rules |
| adaptive_policy | L, U, t5, t10; inclusive uncertainty rule; t5/t10 equal selected fixed-five/ten thresholds; exact stops [5,10]; score/decision rules |
| seed, versions | Seed 42, package/Python/dependency versions, version-record and lock hashes |
| acceptance_targets | Recall floor, maximum mean feature questions, AP loss margin, engineering recall margin with origin label |
| validation_selection | Validation report artifact, full-reference metric AP, feasibility result, deterministic selection rules |

Freeze writes exclusively or compares exact bytes for an identical rerun. It
must not overwrite a different existing manifest or input. Test-set predictions,
metrics, or target-informed changes to routing must not appear in the freeze.
The frozen manifest hash is recorded with final evaluation outputs. After freeze,
any changed model, split, code, question schema, threshold, family, version, or
target requires a new experiment identity and explicit record of the change.

The verifier reconstructs the expected manifest from the local audit, split,
training checkpoints, and validation report, and requires exact equality.
It checks runtime versions, nested sets, chosen models, reused thresholds, and
code/data/model hashes before final evaluation. An external manifest is not
accepted in place of the experiment's local freeze.
