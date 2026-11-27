"""Shared metrics, question costs, and reliability plots."""

from html import escape

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss


def decision_metrics(y, prediction):
    positive = np.asarray(y) == 1
    prediction = np.asarray(prediction, dtype=bool)
    tp = int(np.count_nonzero(positive & prediction))
    fp = int(np.count_nonzero(~positive & prediction))
    fn = int(positive.sum()) - tp
    tn = len(positive) - tp - fp - fn
    return {
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def calibration_bins(y, scores, bins):
    y, scores = np.asarray(y), np.asarray(scores)
    ids = np.minimum((scores * bins).astype(int), bins - 1)
    return [
        {"lower": i / bins, "upper": (i + 1) / bins, "rows": int(mask.sum()),
         "mean_predicted_score": float(scores[mask].mean()) if mask.any() else None,
         "fraction_positive": float(y[mask].mean()) if mask.any() else None}
        for i in range(bins) for mask in (ids == i,)
    ]


def count_summary(values, rows):
    if values is None:
        return None
    counts, frequencies = np.unique(np.broadcast_to(values, (rows,)), return_counts=True)
    return {"mean": float(np.average(counts, weights=frequencies)),
            "histogram": {str(int(n)): int(freq) for n, freq in zip(counts, frequencies)}}


def prompt_cost(schema, features):
    costs = {q["feature_name"]: q["prompt_cost"]["actual_prompts"] for q in schema["features"]}
    selected = [costs[name] for name in features]
    return sum(selected) if None not in selected else None


def summarize(y, scores, prediction, questions, prompts, bins):
    return {
        **decision_metrics(y, prediction),
        "average_precision": float(average_precision_score(y, scores)),
        "brier_score": float(brier_score_loss(y, scores)),
        "feature_questions": count_summary(questions, len(y)),
        "actual_prompts": count_summary(prompts, len(y)),
        "reliability_bins": calibration_bins(y, scores, bins),
    }


def reliability_svg(title, rows):
    points = [(60 + 340 * row["mean_predicted_score"], 385 - 340 * row["fraction_positive"], row["rows"])
              for row in rows if row["rows"]]
    circles = "".join(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="#075e9c"><title>{n} rows</title></circle>'
                      for x, y, n in points)
    line = " ".join(f"{x:.2f},{y:.2f}" for x, y, _ in points)
    ticks = "".join(
        f'<text x="{60 + 68*i}" y="405" text-anchor="middle">{i/5:.1f}</text>'
        f'<text x="48" y="{389 - 68*i}" text-anchor="end">{i/5:.1f}</text>' for i in range(6)
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="435" height="450" viewBox="0 0 435 450">'
        '<rect width="435" height="450" fill="white"/>'
        '<g font-family="sans-serif" font-size="12" fill="#222">'
        f'<text x="230" y="22" text-anchor="middle" font-size="17">{escape(title)}</text>'
        '<path d="M60 45V385H400" fill="none" stroke="#222"/>'
        '<path d="M60 385L400 45" stroke="#999" stroke-dasharray="5 4"/>'
        f'{ticks}<polyline points="{line}" fill="none" stroke="#075e9c"/>{circles}'
        '<text x="230" y="429" text-anchor="middle">Mean predicted score</text>'
        '<text x="-215" y="17" text-anchor="middle" transform="rotate(-90)">Observed fraction positive</text>'
        '</g></svg>\n'
    ).encode("utf-8")


def write_plots(directory, results, partition):
    from .provenance import write_immutable

    for name, metrics in results.items():
        write_immutable(directory / f"reliability_{name.replace('/', '_')}.svg",
                        reliability_svg(f"{partition}: {name}", metrics["reliability_bins"]))
