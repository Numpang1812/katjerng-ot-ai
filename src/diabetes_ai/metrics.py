"""Final evaluation reads held-out rows only after verifying the local freeze."""

from .freeze import load_frozen
from .partitions import read_partition
from .policy import acceptance_checks, adaptive_metrics
from .provenance import (ArtifactError, artifact_record, json_bytes, run_directory, verified_json,
                         write_immutable)
from .scoring import prompt_cost, summarize, write_plots
from .training import load_model, probabilities


def render_test_summary(report):
    lines = ["# Frozen test results", "", "Reported current survey status; not diagnosis or onset prediction.",
             f"Test rows: {report['rows']:,}. Positive prevalence: {report['prevalence']:.4f}.",
             f"Freeze SHA-256: `{report['freeze']['sha256']}`.", "",
             "| Approach | AP | Recall | Precision | FPR | Brier | TN/FP/FN/TP | Mean feature questions | Mean actual prompts |",
             "|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for label, metrics in report["comparison"].items():
        prompts = metrics["actual_prompts"]
        prompts = f"{prompts['mean']:.3f}" if prompts is not None else "Unresolved"
        counts = "/".join(str(metrics["confusion"][key]) for key in ("tn", "fp", "fn", "tp"))
        lines.append(f"| {label} | {metrics['average_precision']:.4f} | {metrics['recall']:.4f} | "
                     f"{metrics['precision']:.4f} | {metrics['false_positive_rate']:.4f} | {metrics['brier_score']:.4f} | "
                     f"{counts} | {metrics['feature_questions']['mean']:.3f} | {prompts} |")
    lines += ["", "## Acceptance on test", ""]
    labels = {
        "proposal_recall": "Proposal: adaptive recall floor",
        "proposal_adaptive_mean_feature_questions": "Proposal: adaptive mean feature-question limit",
        "proposal_ap_vs_full": "Proposal: adaptive AP within configured margin of full reference",
        "engineering_recall_vs_fixed_ten": "Engineering recommendation added to proposal: adaptive recall within configured margin of fixed ten",
    }
    lines.extend(f"- {labels[key]}: **{'PASS' if met else 'FAIL'}**" for key, met in report["acceptance_checks"].items())
    return "\n".join(lines) + "\n"


def evaluate(config, frozen_manifest):
    frozen, split, schema = load_frozen(config, frozen_manifest, for_evaluation=True)
    directory = run_directory(config.as_dict(), "reports")
    result_path = directory / "test.json"
    reference = artifact_record(frozen_manifest)
    if result_path.exists():
        report = verified_json(result_path)
        if report["freeze"] != reference:
            raise ArtifactError("Existing test report belongs to a different freeze")
        print(f"Final evaluation already recorded: {result_path}")
        return report
    frame, labels, _ = read_partition(split, "test", frozen=True)
    sets = frozen["schema"]
    bins = config.as_dict()["evaluation"]["reliability_bins"]
    fixed, scores = {}, {}
    for key, entry in frozen["models"].items():
        features = sets[entry["feature_set"]]
        scores[key] = probabilities(load_model(entry, features), frame, features)
        decision = scores[key] >= frozen["fixed_thresholds"]["values"][key]
        fixed[key] = summarize(labels, scores[key], decision, len(features), prompt_cost(schema, features), bins)
    choices = frozen["family_choices"]
    full, five, ten = (choices[key] for key in ("full_reference", "fixed_five", "fixed_ten"))
    adaptive = adaptive_metrics(labels, scores[five], scores[ten], frozen["adaptive_policy"], schema, sets, bins)
    targets = frozen["acceptance_targets"]
    report = {"partition": "test", "freeze": reference, "rows": len(labels), "prevalence": float(labels.mean()),
              "family_choices": choices, "fixed": fixed, "acceptance_targets": targets,
              "comparison": {"Full reference": fixed[full], "Fixed five": fixed[five], "Fixed ten": fixed[ten],
                             "Adaptive": adaptive},
              "acceptance_checks": acceptance_checks(adaptive["average_precision"], adaptive["recall"],
                                                     adaptive["feature_questions"]["mean"], fixed[full]["average_precision"],
                                                     fixed[ten]["recall"], targets)}
    write_plots(directory / "test_plots", {**fixed, "adaptive": adaptive}, "Test")
    write_immutable(directory / "test.md", render_test_summary(report).encode("utf-8"))
    write_immutable(result_path, json_bytes(report))
    print(render_test_summary(report))
    return report
