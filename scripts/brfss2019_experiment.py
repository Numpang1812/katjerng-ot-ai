"""Compare UCI-only and CDC-augmented training on the same UCI validation split."""

import argparse
import shutil
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from diabetes_ai.config import load_config
from diabetes_ai.data import class_counts
from diabetes_ai.partitions import cv_indices, load_split, read_partition, split_path
from diabetes_ai.policy import pick_threshold
from diabetes_ai.provenance import (ArtifactError, artifact_record, checked_artifact, code_hash,
                                    environment_versions, json_bytes, run_directory, verified_json, write_immutable)
from diabetes_ai.schema import allowed_code
from diabetes_ai.scoring import prompt_cost, summarize, write_plots
from diabetes_ai.training import load_model, probabilities, save_model

SOURCE = "https://www.cdc.gov/brfss/annual_data/2019/files/LLCP2019XPT.zip"
CODEBOOK = "https://www.cdc.gov/brfss/annual_data/2019/pdf/codebook19_llcp-v2-508.HTML"
DEFAULT_ARCHIVE = "data/raw/brfss2019/LLCP2019XPT.zip"
TARGET = "DIABETE4"
TARGET_MAP = {1: 1, 3: 0, 4: 1}
# CDC 2019 unweighted counts; verify the distribution against the release.
SOURCE_TARGET_COUNTS = {"1": 57401, "2": 3782, "3": 347091, "4": 9149, "7": 605, "9": 231, "blank": 9}
YES_NO = {1: 1, 2: 0}
MAPPINGS = {
    "GenHlth": ("GENHLTH", {n: n for n in range(1, 6)}),
    "Age": ("_AGEG5YR", {n: n for n in range(1, 14)}),
    "HighBP": ("_RFHYPE5", {1: 0, 2: 1}),
    "HighChol": ("_RFCHOL2", {1: 0, 2: 1}),
    "HeartDiseaseorAttack": ("_MICHD", YES_NO),
    "NoDocbcCost": ("MEDCOST", YES_NO),
    "DiffWalk": ("DIFFWALK", YES_NO),
    "CholCheck": ("_CHOLCH2", {1: 1, 2: 0, 3: 0}),
    "PhysActivity": ("EXERANY2", YES_NO),
    "Sex": ("SEXVAR", {1: 1, 2: 0}),
}


def encode_cdc(raw, features):
    """Missing, refused, unmapped, and pregnancy-only target codes remain missing."""
    columns = {name: raw[MAPPINGS[name][0]].map(MAPPINGS[name][1]) for name in features}
    return pd.DataFrame({**columns, "target": raw[TARGET].map(TARGET_MAP)})


def audit_cdc(archive, features, schema):
    source_names = [TARGET, *(MAPPINGS[name][0] for name in features)]
    chunks, missing, targets = [], Counter(), Counter()
    rows = 0
    with ZipFile(archive) as bundle, TemporaryDirectory(dir=archive.parent) as directory:
        # CDC's original ZIP member has a trailing space.
        members = [name for name in bundle.namelist() if name.rstrip().lower().endswith(".xpt")]
        if len(members) != 1 or PurePosixPath(members[0]).name.rstrip().lower() != "llcp2019.xpt":
            raise ArtifactError("Expected CDC's single LLCP2019.XPT file")
        xpt = Path(directory) / "LLCP2019.XPT"
        with bundle.open(members[0]) as source, xpt.open("xb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        with pd.read_sas(xpt, format="xport", chunksize=10000) as reader:
            for batch in reader:
                raw = batch[source_names]
                rows += len(raw)
                targets.update({("blank" if pd.isna(key) else str(int(key))): int(value)
                                for key, value in raw[TARGET].value_counts(dropna=False).items()})
                encoded = encode_cdc(raw, features)
                missing.update(encoded.isna().sum().to_dict())
                chunks.append(encoded.dropna().astype(np.int8))
    if dict(targets) != SOURCE_TARGET_COUNTS or rows != sum(SOURCE_TARGET_COUNTS.values()):
        raise ArtifactError(f"CDC target coding/counts differ from the documented 2019 release: {rows}, {targets}")
    complete = pd.concat(chunks, ignore_index=True)
    by_name = {question["feature_name"]: question for question in schema["features"]}
    if any(not all(allowed_code(by_name[name], value) for value in complete[name].unique()) for name in features):
        raise ArtifactError("Harmonized feature codes differ from audited UCI domains")
    counts = class_counts(complete["target"])
    if set(counts) != {"0", "1"}:
        raise ArtifactError("Harmonized data must contain both classes")
    return complete, {"raw_rows": rows, "raw_target_counts": dict(targets), "complete_rows": len(complete),
                      "excluded_rows": rows - len(complete), "unmapped_or_missing_by_field": dict(missing),
                      "complete_class_counts": counts}


def metrics(model, features, frame, labels, schema, settings):
    p = probabilities(model, frame, features)
    threshold = pick_threshold(labels, p, settings["selection"]["fixed_threshold"])
    scores = summarize(labels, p, p >= threshold["threshold"], len(features), prompt_cost(schema, features),
                       settings["evaluation"]["reliability_bins"])
    c = scores["confusion"]
    scores["accuracy"] = (c["tn"] + c["tp"]) / len(labels)
    scores["f1"] = 2 * c["tp"] / max(2 * c["tp"] + c["fp"] + c["fn"], 1)
    return {"threshold": threshold, "metrics": scores}


def run(config, archive, *, audit_only=False):
    settings = config.as_dict()
    base = Path.cwd()
    split, schema = load_split(config)
    baseline_path = Path(settings["paths"]["reports"]) / "boosted-low-intrusion-v1/validation.json"
    baseline = verified_json(baseline_path)
    if (baseline["inputs"]["split"] != artifact_record(split_path(settings))
            or baseline["inputs"]["configuration_sha256"] != config.sha256):
        raise ArtifactError("Baseline must use this configuration and the same immutable UCI split")
    baseline_entry = baseline["models"]["new_f10"]
    features = baseline_entry["features"]
    if len(features) != 10 or set(features) != set(MAPPINGS) or features != baseline["selection"]["f10"]:
        raise ArtifactError("CDC mapping only supports the original boosted run's ordered new F10")
    archive = archive.resolve()
    archive_record = artifact_record(archive)
    identity = {**settings, "experiment_id": "uci-brfss2019-f10-v1"}
    model_dir, report_dir = run_directory(identity), run_directory(identity, "reports")
    inputs = {"uci_split": artifact_record(split_path(settings)), "questions": split["questions"],
              "configuration": artifact_record(config.path), "baseline_report": artifact_record(baseline_path),
              "baseline_model": baseline_entry["artifact"], "cdc_archive": archive_record, "cdc_source": SOURCE,
              "cdc_codebook": CODEBOOK, "mapping": MAPPINGS, "target_mapping": TARGET_MAP,
              "seed": settings["seed"], "versions": environment_versions(),
              "code_sha256": code_hash([Path(__file__).resolve(), *sorted((base / "src/diabetes_ai").glob("*.py"))])}
    print("Auditing CDC 2019 questionnaire and target codes", flush=True)
    cdc, audit = audit_cdc(archive, features, schema)
    write_immutable(report_dir / "cdc_audit.json", json_bytes({"inputs": inputs, **audit}))
    print(f"CDC 2019: {len(cdc):,} usable of {audit['raw_rows']:,} records", flush=True)
    if audit_only:
        return
    model_path = model_dir / "augmented_f10.joblib"
    manifest = model_path.with_suffix(".json")
    params = baseline_entry["winner"]["parameters"]
    uci_train_count = split["partition_counts"]["train"]["rows"]
    if manifest.exists():
        record = verified_json(manifest)
        checked_artifact(record["artifact"], base)
        if json_bytes(record["inputs"]) != json_bytes(inputs):
            raise ArtifactError("Model checkpoint provenance changed")
        model = load_model(record, features)
    else:
        if model_path.exists():
            raise ArtifactError("Refusing to replace an unverified model artifact")
        x, y, groups = read_partition(split, "train")
        if groups is not None:
            raise ArtifactError("Combining confirmed respondent groups across sources is not implemented")
        x = pd.concat([x[features], cdc[features]], ignore_index=True)
        y = np.concatenate([y, cdc["target"].to_numpy()])
        calibration = settings["training"]["calibration"]
        folds = cv_indices(x, y, None, calibration["cv_folds"], settings["seed"])
        core = HistGradientBoostingClassifier(random_state=settings["seed"], early_stopping=False, **params)
        model = CalibratedClassifierCV(core, method=calibration["method"], cv=folds, ensemble=False)
        print(f"Training on {uci_train_count:,} UCI + {len(cdc):,} CDC rows", flush=True)
        with threadpool_limits(limits=1):
            model.fit(x, y)
        model_dir.mkdir(parents=True, exist_ok=True)
        save_model(model_path, model)
        record = {"artifact": artifact_record(model_path), "inputs": inputs, "features": features,
                  "parameters_from_uci_training_cv": params, "calibration": calibration,
                  "uci_training_rows": uci_train_count, "cdc_training_rows": len(cdc)}
        write_immutable(manifest, json_bytes(record))
    x_val, y_val, _ = read_partition(split, "validation")
    results = {}
    with threadpool_limits(limits=1):
        for label, candidate in (("uci_only", load_model(baseline_entry, features)), ("uci_plus_cdc2019", model)):
            result = results[label] = metrics(candidate, features, x_val, y_val, schema, settings)
            print(label, " ".join(f"{key}={result['metrics'][key]:.4f}"
                                  for key in ("average_precision", "precision", "recall", "f1", "accuracy")), flush=True)
    write_plots(report_dir / "validation_plots", {k: v["metrics"] for k, v in results.items()}, "UCI validation")
    report = {"partition": "UCI validation only", "rows": len(y_val), "prevalence": float(y_val.mean()),
              "inputs": inputs, "model": record, "cdc_audit": audit, "results": results, "frozen": False}
    write_immutable(report_dir / "validation.json", json_bytes(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(DEFAULT_ARCHIVE))
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    try:
        if not args.archive.is_file():
            raise ArtifactError(f"Missing {args.archive}. Download the official ZIP from {SOURCE}")
        run(load_config("config/experiment_train.yaml"), args.archive, audit_only=args.audit_only)
    except (ArtifactError, OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
