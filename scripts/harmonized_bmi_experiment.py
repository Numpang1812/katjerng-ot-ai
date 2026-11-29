"""Build matched UCI/CDC BMI training data and compare pooled versus UCI-only models."""

import argparse
import shutil
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from threadpoolctl import threadpool_limits

from diabetes_ai.config import load_config
from diabetes_ai.data import class_counts
from diabetes_ai.partitions import cv_indices, load_split, read_partition, split_path
from diabetes_ai.provenance import (ArtifactError, artifact_record, checked_artifact, code_hash,
                                    environment_versions, json_bytes, run_directory, verified_json, write_immutable)
from diabetes_ai.scoring import write_plots
from diabetes_ai.training import load_model, probabilities, save_model
from scripts.bmi_experiment import estimator, summarize_validation
from scripts.brfss2019_experiment import (CODEBOOK, DEFAULT_ARCHIVE, MAPPINGS, SOURCE, SOURCE_TARGET_COUNTS,
                                         TARGET, YES_NO)

THREE_CLASS = "data/raw/brfss2015-linked/diabetes_012_health_indicators_BRFSS2015.csv"
THREE_CLASS_URL = ("https://raw.githubusercontent.com/razibdash/Diabetes-Health-Indicators/"
                   "main/diabetes_012_health_indicators_BRFSS2015.csv")
THREE_CLASS_SHA = "a971809d0786d2d7d7f6070f83dfe8af9d860ea33a79e0e2701c8a49f78f9861"
CDC_SHA = "67f64f88ba45faf7c6e73341e75ee392e525c672fcadd5a6618bf5c4fffba304"
NOTEBOOK = "https://www.kaggle.com/code/alexteboul/diabetes-health-indicators-dataset-notebook"
TARGET_COLUMN = "reported_prediabetes_or_diabetes"
UCI_TARGET = {0: 0, 1: 1, 2: 1}
CDC_TARGET = {1: 1, 2: 0, 3: 0, 4: 1}  # Pregnancy-only maps to 0, matching the 2015 recipe.
CDC_INPUTS = {**MAPPINGS, "HighChol": ("TOLDHI2", YES_NO)}
EXPECTED_CROSSWALK = {"0": {"old_label": 0, "rows": 213703}, "1": {"old_label": 0, "rows": 4631},
                      "2": {"old_label": 1, "rows": 35346}}


def code_manifest(mapping):
    """Use string keys for stable ordering before and after JSON round trips."""
    return {str(code): label for code, label in mapping.items()}


def verify_pinned(path, digest, download):
    if not path.is_file():
        raise ArtifactError(f"Missing {path}; download from {download}")
    record = artifact_record(path)
    if record["sha256"] != digest:
        raise ArtifactError(f"Unexpected SHA-256 for {path}; refusing to adopt it")
    return record


def verify_uci_labels(raw, three, features):
    if (list(three.columns) != ["Diabetes_012", *features] or len(raw) != len(three)
            or not raw["ID"].equals(pd.Series(np.arange(len(raw)), name="ID"))
            or not np.array_equal(raw[features].to_numpy(), three[features].to_numpy())):
        raise ArtifactError("Three-class rows do not exactly match ordered UCI IDs/features")
    labels = three["Diabetes_012"]
    if set(labels.unique()) != {0, 1, 2} or not np.array_equal(labels.eq(2), raw["Diabetes_binary"].eq(1)):
        raise ArtifactError("Original binary label is not explained by the expected three-class crosswalk")
    crosswalk = {str(code): {"old_label": int(code == 2), "rows": int(labels.eq(code).sum())}
                 for code in UCI_TARGET}
    return labels.map(UCI_TARGET).astype(np.int8).to_numpy(), crosswalk


def encode_cdc(raw, features):
    encoded = {}
    for name in features:
        if name == "BMI":
            # CDC stores hundredths; match Teboul's pandas rounding, including ties to even.
            bmi = raw["_BMI5"]
            valid = bmi.between(1, 9999) & bmi.mod(1).eq(0)
            rounded = bmi.where(valid).div(100).round(0)
            encoded[name] = rounded.where(rounded.ge(1))
        else:
            column, mapping = CDC_INPUTS[name]
            encoded[name] = raw[column].map(mapping)
    return pd.DataFrame({**encoded, TARGET_COLUMN: raw[TARGET].map(CDC_TARGET)})


def read_cdc(archive, features):
    columns = [TARGET, *("_BMI5" if n == "BMI" else CDC_INPUTS[n][0] for n in features)]
    raw_counts, incomplete = Counter(), Counter()
    rows, chunks = 0, []
    with ZipFile(archive) as bundle, TemporaryDirectory(dir=archive.parent) as directory:
        members = [item for item in bundle.namelist()
                   if PurePosixPath(item).name.rstrip().lower() == "llcp2019.xpt"]
        if len(members) != 1:
            raise ArtifactError("Expected CDC's single LLCP2019.XPT member")
        xpt = Path(directory) / "LLCP2019.XPT"
        with bundle.open(members[0]) as source, xpt.open("xb") as dest:
            shutil.copyfileobj(source, dest, length=1024 * 1024)
        with pd.read_sas(xpt, format="xport", chunksize=10000) as reader:
            for batch in reader:
                codes = batch[TARGET].value_counts(dropna=False)
                raw_counts.update({("blank" if pd.isna(key) else str(int(key))): int(n) for key, n in codes.items()})
                encoded = encode_cdc(batch[columns], features)
                incomplete.update(encoded.isna().sum().to_dict())
                complete = encoded.notna().all(axis=1).to_numpy()
                clean = encoded.loc[complete].astype(np.int16)
                clean.insert(0, "source_row", np.arange(rows, rows + len(batch))[complete])
                chunks.append(clean)
                rows += len(batch)
    if dict(raw_counts) != SOURCE_TARGET_COUNTS or rows != sum(SOURCE_TARGET_COUNTS.values()):
        raise ArtifactError("Raw CDC target counts differ from the official codebook")
    frame = pd.concat(chunks, ignore_index=True)
    frame.insert(0, "source", "cdc_brfss_2019")
    if set(frame[TARGET_COLUMN].unique()) != {0, 1}:
        raise ArtifactError("CDC complete rows must have both classes")
    return frame, {"raw_rows": rows, "raw_target_counts": dict(raw_counts),
                   "excluded_rows": rows - len(frame), "missing_or_unsupported_by_column": dict(incomplete)}


def partition_frame(split, name, corrected, features):
    if name not in ("train", "validation"):
        raise ArtifactError("This experiment cannot read the test partition")
    frame, _, groups = read_partition(split, name)
    if groups is not None:
        raise ArtifactError("Cross-source respondent grouping has not been established")
    indices = np.load(checked_artifact(split["indices"][name], Path.cwd()), allow_pickle=False)
    result = frame[features].copy()
    result[TARGET_COLUMN] = corrected[indices]
    result.insert(0, "source_row", indices)
    result.insert(0, "source", "uci_brfss_2015")
    return result


def prepare(processed, inputs, split, features, archive, three):
    manifest_path = processed / "cleaning_manifest.json"
    if manifest_path.exists():
        manifest = verified_json(manifest_path)
        if manifest["inputs"] != inputs:
            raise ArtifactError("Cleaning inputs changed; preserve this run and use a new run ID")
        frames = {name: pd.read_csv(checked_artifact(manifest["artifacts"][name], Path.cwd()))
                  for name in ("uci_train", "cdc_train", "uci_validation")}
        return frames, manifest
    print("Verifying UCI label alignment against the three-class source", flush=True)
    raw = pd.read_csv(checked_artifact(split["raw"], Path.cwd()))
    corrected, crosswalk = verify_uci_labels(raw, pd.read_csv(three), split["modeling_features"])
    if crosswalk != EXPECTED_CROSSWALK:
        raise ArtifactError("UCI label audit does not reproduce the verified crosswalk")
    print("Cleaning CDC 2019 BMI and questionnaire codes", flush=True)
    cdc, cdc_audit = read_cdc(archive, features)
    frames = {"uci_train": partition_frame(split, "train", corrected, features), "cdc_train": cdc,
              "uci_validation": partition_frame(split, "validation", corrected, features)}
    if set(frames["uci_train"]["source_row"]) & set(frames["uci_validation"]["source_row"]):
        raise ArtifactError("UCI training and validation rows must be disjoint")
    records, counts = {}, {}
    for name, frame in frames.items():
        path = processed / f"{name}.csv"
        if frame.isna().any().any() or frame.duplicated(["source", "source_row"]).any():
            raise ArtifactError(f"Cleaned {name} has incomplete answers or duplicate lineage IDs")
        write_immutable(path, frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))
        records[name] = artifact_record(path)
        counts[name] = {"rows": len(frame), "class_counts": class_counts(frame[TARGET_COLUMN]),
                        "prevalence": float(frame[TARGET_COLUMN].mean())}
    manifest = {"inputs": inputs, "uci_crosswalk": crosswalk, "cdc_audit": cdc_audit,
                "artifacts": records, "counts": counts}
    write_immutable(manifest_path, json_bytes(manifest))
    return frames, manifest


def fit_model(frame, features, settings, params):
    x = frame[features]
    y = frame[TARGET_COLUMN].to_numpy()
    calibration = settings["training"]["calibration"]
    folds = cv_indices(x, y, None, calibration["cv_folds"], settings["seed"])
    return CalibratedClassifierCV(estimator(settings["seed"], params), cv=folds,
                                  method=calibration["method"], ensemble=False).fit(x, y)


def run(config, run_id, archive, three, *, prepare_only=False):
    root, settings = Path.cwd(), config.as_dict()
    split, schema = load_split(config)
    three_record = verify_pinned(three, THREE_CLASS_SHA, THREE_CLASS_URL)
    cdc_record = verify_pinned(archive, CDC_SHA, SOURCE)
    baseline_path = Path(settings["paths"]["reports"]) / "boosted-bmi-v1/validation.json"
    baseline = verified_json(baseline_path)
    entry = baseline["results"]["f10_with_bmi"]["model"]
    features = entry["features"]
    split_record = artifact_record(split_path(settings))
    expected = (set(MAPPINGS) - {"PhysActivity"}) | {"BMI"}
    if (len(features) != 10 or set(features) != expected or baseline["inputs"]["split"] != split_record
            or baseline["inputs"]["canonical_config_sha256"] != config.sha256):
        raise ArtifactError("Expected prior BMI replacement's ten features, configuration and UCI split")
    if run_id in (settings["experiment_id"], baseline["experiment_id"], "uci-brfss2019-f10-v1", "boosted-low-intrusion-v1"):
        raise ArtifactError("Choose a separate harmonized experiment ID")
    params = baseline["inputs"]["parameters"]
    paths = {kind: run_directory({**settings, "experiment_id": run_id}, kind)
             for kind in ("processed", "models", "reports")}
    inputs = {"split": split_record, "uci_raw": split["raw"], "uci_three_class": three_record,
              "uci_three_class_source": THREE_CLASS_URL, "uci_recipe": NOTEBOOK,
              "cdc_source": SOURCE, "cdc_codebook": CODEBOOK, "cdc_archive": cdc_record,
              "configuration": artifact_record(config.path), "baseline_report": artifact_record(baseline_path),
              "features": features, "uci_target": code_manifest(UCI_TARGET), "cdc_target": code_manifest(CDC_TARGET),
              "cdc_feature_codes": {name: [column, code_manifest(mapping)]
                                    for name in features if name != "BMI" for column, mapping in [CDC_INPUTS[name]]},
              "bmi_encoding": "round(_BMI5 / 100, 0), nearest even on ties",
              "model_parameters": params, "seed": settings["seed"], "versions": environment_versions(),
              "code_sha256": code_hash([Path(__file__).resolve(), root / "scripts/bmi_experiment.py",
                                        root / "scripts/brfss2019_experiment.py",
                                        *sorted((root / "src/diabetes_ai").glob("*.py"))])}
    frames, cleaning = prepare(paths["processed"], inputs, split, features, archive.resolve(), three)
    write_immutable(paths["reports"] / "cleaning.json", json_bytes(cleaning))
    counts = cleaning["counts"]
    print("Clean rows:", {key: row["rows"] for key, row in counts.items()}, flush=True)
    if prepare_only:
        return cleaning
    val = frames["uci_validation"]
    pooled = pd.concat([frames["uci_train"], frames["cdc_train"]], ignore_index=True)
    clean_record = artifact_record(paths["processed"] / "cleaning_manifest.json")
    paths["models"].mkdir(parents=True, exist_ok=True)
    results = {}
    with threadpool_limits(limits=1):
        for name, frame in (("uci_only_bmi", frames["uci_train"]), ("uci_plus_cdc2019_bmi", pooled)):
            path = paths["models"] / f"{name}.joblib"
            checkpoint = path.with_suffix(".json")
            if checkpoint.exists():
                record = verified_json(checkpoint)
                if (record["cleaning_manifest"] != clean_record or record["features"] != features
                        or record["training_rows"] != len(frame)):
                    raise ArtifactError(f"Checkpoint does not match cleaned training data: {checkpoint}")
                model = load_model(record, features)
            else:
                if path.exists():
                    raise ArtifactError(f"Model already exists without checkpoint: {path}")
                print(f"Training {name} on {len(frame):,} rows", flush=True)
                model = fit_model(frame, features, settings, params)
                save_model(path, model)
                record = {"artifact": artifact_record(path), "features": features, "cleaning_manifest": clean_record,
                          "parameters": params, "calibration": settings["training"]["calibration"],
                          "training_rows": len(frame), "training_sources": frame["source"].value_counts().to_dict(),
                          "training_class_counts": class_counts(frame[TARGET_COLUMN])}
                write_immutable(checkpoint, json_bytes(record))
            scores = probabilities(model, val, features)
            result = summarize_validation(val[TARGET_COLUMN].to_numpy(), scores, features, schema, settings)
            results[name] = {"model": record, **result}
            m = result["metrics"]
            print(name, " ".join(f"{key}={m[key]:.4f}" for key in
                                 ("average_precision", "precision", "recall", "f1", "accuracy")),
                  f"false_positives={m['confusion']['fp']}", flush=True)
    write_plots(paths["reports"] / "validation_plots", {k: v["metrics"] for k, v in results.items()}, "Corrected UCI validation")
    report = {"experiment_id": run_id, "partition": "corrected UCI validation only", "validation": counts["uci_validation"],
              "target": TARGET_COLUMN, "cleaning_manifest": clean_record, "results": results, "state": "offline_not_frozen"}
    write_immutable(paths["reports"] / "validation.json", json_bytes(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="harmonized-bmi-cdc-v2")
    parser.add_argument("--archive", type=Path, default=Path(DEFAULT_ARCHIVE))
    parser.add_argument("--three-class", type=Path, default=Path(THREE_CLASS))
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    try:
        run(load_config("config/experiment_train.yaml"), args.run_id, args.archive, args.three_class,
            prepare_only=args.prepare_only)
    except (ArtifactError, OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
