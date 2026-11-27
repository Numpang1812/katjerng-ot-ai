"""Choose families, thresholds, and routing exclusively on validation."""

from itertools import combinations_with_replacement

import numpy as np
from sklearn.metrics import average_precision_score

from .partitions import load_split, read_partition
from .provenance import ArtifactError, artifact_record, json_bytes, run_directory, write_immutable
from .routing import apply_route
from .scoring import decision_metrics, prompt_cost, summarize, write_plots
from .training import load_model, load_training, probabilities


def pick_threshold(y, scores, settings):
    candidates = []
    for threshold in np.linspace(0, 1, settings["candidate_count"]):
        metrics = decision_metrics(y, scores >= threshold)
        candidates.append({"threshold": float(threshold), "recall": metrics["recall"],
                           "precision": metrics["precision"]})
    feasible = [row for row in candidates if row["recall"] >= settings["recall_floor"]]
    winner = (max(feasible, key=lambda row: (row["precision"], row["threshold"])) if feasible
              else max(candidates, key=lambda row: (row["recall"], row["precision"], row["threshold"])))
    return {**winner, "recall_floor_met": bool(feasible)}


def acceptance_targets(settings):
    engineering = settings["engineering_recommendation"]
    return {**settings["proposal_targets"],
            "adaptive_recall_margin_vs_fixed_ten": engineering["adaptive_recall_margin_vs_fixed_ten"],
            "recall_margin_origin": engineering["origin"]}


def acceptance_checks(adaptive_ap, adaptive_recall, mean_questions, full_ap, ten_recall, targets):
    return {
        "proposal_recall": adaptive_recall >= targets["minimum_recall"],
        "proposal_adaptive_mean_feature_questions": mean_questions <= targets["maximum_adaptive_mean_feature_questions"],
        "proposal_ap_vs_full": adaptive_ap >= full_ap - targets["maximum_adaptive_ap_loss_vs_full"],
        "engineering_recall_vs_fixed_ten": adaptive_recall >= ten_recall - targets["adaptive_recall_margin_vs_fixed_ten"],
    }


def adaptive_metrics(y, p5, p10, policy, schema, sets, bins):
    score, decision, follow = apply_route(p5, p10, policy)
    return summarize(y, score, decision, np.where(follow, 10, 5),
                     np.where(follow, prompt_cost(schema, sets["f10"]), prompt_cost(schema, sets["f5"])), bins)


def search_routing(y, p5, p10, t5, t10, full_ap, ten_recall, settings):
    options = settings["policy"]
    targets = acceptance_targets(settings)
    candidates = []
    for low, high in combinations_with_replacement(np.linspace(0, 1, options["routing_grid_points"]), 2):
        policy = {"L": float(low), "U": float(high), "t5": t5, "t10": t10}
        score, prediction, follow = apply_route(p5, p10, policy)
        ap = float(average_precision_score(y, score))
        recall = decision_metrics(y, prediction)["recall"]
        questions = 5 + 5 * int(follow.sum()) / len(y)
        candidates.append({"policy": policy, "average_precision": ap, "recall": recall,
                           "mean_feature_questions": questions,
                           "checks": acceptance_checks(ap, recall, questions, full_ap, ten_recall, targets)})
    feasible = [row for row in candidates if all(row["checks"].values())]
    winner = min(feasible, key=lambda row: (-row["average_precision"], row["mean_feature_questions"],
                                            row["policy"]["L"], row["policy"]["U"]), default=None)
    return winner, candidates


def family_choices(fixed, settings):
    priority = settings["selection"]["family_tie_break"]
    full, five, ten = (max((f"{family}/{name}" for family in priority),
                          key=lambda key: fixed[key]["average_precision"]) for name in ("full", "f5", "f10"))
    return {"full_reference": full, "fixed_five": five, "fixed_ten": ten,
            "adaptive_initial": five, "adaptive_follow_up": ten}


def tune_policy(config):
    from .freeze import freeze_run, frozen_path, load_frozen

    settings = config.as_dict()
    if frozen_path(settings).exists():
        manifest, _, _ = load_frozen(config, frozen_path(settings))
        print(f"Verified existing freeze: {frozen_path(settings)}")
        return manifest
    split, schema = load_split(config)
    training, training_path = load_training(config, split, schema)
    frame, labels, _ = read_partition(split, "validation")
    bins = settings["evaluation"]["reliability_bins"]
    sets = training["sets"]
    fixed, thresholds, scores = {}, {}, {}
    for key, entry in training["models"].items():
        features = sets[entry["feature_set"]]
        scores[key] = probabilities(load_model(entry, features), frame, features)
        thresholds[key] = pick_threshold(labels, scores[key], settings["selection"]["fixed_threshold"])
        fixed[key] = summarize(labels, scores[key], scores[key] >= thresholds[key]["threshold"],
                               len(features), prompt_cost(schema, features), bins)
    choices = family_choices(fixed, settings)
    full, five, ten = (choices[key] for key in ("full_reference", "fixed_five", "fixed_ten"))
    winner, candidates = search_routing(labels, scores[five], scores[ten], thresholds[five]["threshold"],
                                       thresholds[ten]["threshold"], fixed[full]["average_precision"],
                                       fixed[ten]["recall"], settings)
    adaptive = adaptive_metrics(labels, scores[five], scores[ten], winner["policy"], schema, sets, bins) if winner else None
    report = {"partition": "validation", "rows": len(labels), "prevalence": float(labels.mean()),
              "training": artifact_record(training_path), "configuration_sha256": config.sha256,
              "fixed": fixed, "thresholds": thresholds, "family_choices": choices,
              "selected_routing": winner, "adaptive": adaptive, "feasible": winner is not None,
              "acceptance_targets": acceptance_targets(settings), "routing_candidates": candidates}
    directory = run_directory(settings, "reports")
    report_path = directory / "validation.json"
    write_immutable(report_path, json_bytes(report))
    write_plots(directory / "validation_plots", {**fixed, **({"adaptive": adaptive} if adaptive else {})}, "Validation")
    if not winner:
        raise ArtifactError(f"No feasible validation routing policy; nothing frozen. See {report_path}")
    manifest = freeze_run(config, split, schema, training, report_path, report)
    print(f"Frozen: {frozen_path(settings)}")
    print(f"Validation adaptive AP={adaptive['average_precision']:.4f}; recall={adaptive['recall']:.4f}; "
          f"mean questions={adaptive['feature_questions']['mean']:.4f}")
    return manifest
