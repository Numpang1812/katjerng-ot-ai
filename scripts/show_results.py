"""Draw presentation charts from saved aggregate results, without running models."""

import argparse
import json
import webbrowser
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLORS = ("#22658c", "#9b480b")


def load_result(root, relative):
    return json.loads((root / relative).read_text(encoding="utf-8"))


def bar_chart(chart_id, title, subtitle, groups, series, values, maximum, format_value, note):
    """Render a zero-based horizontal bar chart with data labels."""
    left, width = 194, 488
    top = 122
    line = 30
    group_height = len(series) * line + 28
    bottom = top + len(groups) * group_height - 17
    height = bottom + 75
    esc = escape
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="820" height="{height}" viewBox="0 0 820 {height}" '
        f'role="img" aria-labelledby="{chart_id}-title">',
        f'<title id="{chart_id}-title">{esc(title)}</title>',
        f'<rect width="820" height="{height}" rx="14" fill="#fff"/>',
        '<g font-family="system-ui,Segoe UI,sans-serif" fill="#17283c">',
        f'<text x="24" y="40" font-size="27" font-weight="700">{esc(title)}</text>',
        f'<text x="24" y="67" font-size="16">{esc(subtitle)}</text>',
    ]
    if len(series) > 1:
        for index, label in enumerate(series):
            x = 24 + index * 230
            parts.append(f'<rect x="{x}" y="88" width="14" height="14" rx="2" fill="{COLORS[index]}"/>'
                         f'<text x="{x + 22}" y="100" font-size="14">{esc(label)}</text>')
    for step in range(5):
        x = left + width * step / 4
        parts.append(f'<path d="M{x:g} {top - 8}V{bottom}" stroke="#dce4eb"/>'
                     f'<text x="{x:g}" y="{bottom + 20}" text-anchor="middle" font-size="13">'
                     f'{esc(format_value(maximum * step / 4))}</text>')
    for index, group in enumerate(groups):
        y = top + index * group_height
        label_y = y + 16 + (len(series) - 1) * line / 2
        parts.append(f'<text x="24" y="{label_y:g}" font-size="16" font-weight="650">{esc(group)}</text>')
        for series_index, value in enumerate(values[index]):
            bar = width * value / maximum
            pos = y + series_index * line
            parts.append(f'<rect x="{left}" y="{pos}" width="{bar:.2f}" height="21" rx="3" '
                         f'fill="{COLORS[series_index]}"/>'
                         f'<text x="{left + bar + 9:.2f}" y="{pos + 16}" font-size="15">'
                         f'{esc(format_value(value))}</text>')
    parts.append(f'<text x="24" y="{height - 17}" font-size="14">{esc(note)}</text></g></svg>')
    return "\n".join(parts) + "\n"


def chart_specs(root=ROOT):
    final = load_result(root, "reports/harmonized-bmi-cdc-v2/fixed_test.json")
    bmi = load_result(root, "reports/boosted-bmi-v1/validation.json")
    if (final["partition"] != "held-out UCI test" or bmi["partition"] != "UCI validation only"
            or bmi["state"] != "offline_not_frozen"):
        raise ValueError("Expected the saved final-test and historical BMI-validation reports")
    keys = ("uci_only_bmi", "uci_plus_cdc2019_bmi")
    models = [final["results"][key]["metrics"] for key in keys]
    metrics = {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall", "F1": "f1"}
    comparison = [[model[metric] for model in models] for metric in metrics.values()]
    before, after = (bmi["results"][name]["metrics"]["confusion"]["fp"]
                     for name in ("current_f10", "f10_with_bmi"))
    return {
        "final_test_comparison": (
            "final-test", "Final test · fixed ten-input BMI models",
            f'{final["rows"]:,} held-out UCI records · Corrected labels',
            list(metrics), ["UCI + BMI", "UCI + CDC 2019 + BMI"], comparison, 1,
            lambda v: f"{v:.2%}", "Adding CDC rows made little difference. Neither model met both targets.",
        ),
        "bmi_false_positives": (
            "bmi", "BMI cut false alarms in validation",
            f'{bmi["rows"]:,} UCI validation records · Original UCI labels · Not final test',
            ["Without BMI", "With BMI"], ["False positives"], [[before], [after]], 10000,
            lambda v: f"{v:,.0f}", f"{before - after:,} fewer false positives when stored BMI replaced physical activity.",
        ),
    }


def build_charts(root=ROOT):
    return {f"{name}.svg": bar_chart(*spec) for name, spec in chart_specs(root).items()}


def save_matplotlib(output, *, show=False):
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter

    specs = chart_specs()
    figures = []
    for name, (_, title, subtitle, groups, series, values, maximum, fmt, note) in specs.items():
        fig, ax = plt.subplots(figsize=(9, 4.8 if len(groups) > 2 else 3.6), facecolor="white")
        figures.append(fig)
        fig.subplots_adjust(left=.19, right=.94, top=.72 if len(series) > 1 else .65, bottom=.23)
        fig.suptitle(title, x=.06, y=.96, ha="left", fontsize=18, fontweight="bold", color="#17283c")
        fig.text(.06, .85, subtitle, fontsize=10, color="#455b70")
        fig.text(.06, .06, note, fontsize=9, color="#455b70")
        step = .36 if len(series) > 1 else .48
        for index, label in enumerate(series):
            offset = (index - (len(series) - 1) / 2) * step
            bars = ax.barh([i + offset for i in range(len(groups))], [row[index] for row in values],
                           height=step * .9, label=label, color=COLORS[index])
            ax.bar_label(bars, labels=[fmt(row[index]) for row in values], padding=5, fontsize=10)
        ax.set_yticks(range(len(groups)), groups)
        ax.invert_yaxis()
        ax.set_xlim(0, maximum)
        ax.set_xticks([maximum * i / 4 for i in range(5)])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: fmt(value)))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce4eb")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        if len(series) > 1:
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=len(series))
        path = output / f"{name}.png"
        fig.savefig(path, dpi=200)
        print(f"Saved {path.resolve()}")
    if show:
        plt.show()
    for figure in figures:
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/presentation")
    parser.add_argument("--matplotlib", action="store_true", help="Draw Matplotlib figures and save PNG files")
    parser.add_argument("--show", action="store_true", help="Open the charts in a browser or Matplotlib windows")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.matplotlib:
        try:
            save_matplotlib(args.output, show=args.show)
        except ModuleNotFoundError as error:
            if error.name != "matplotlib":
                raise
            parser.exit(2, "Matplotlib is missing. Install it with: python -m pip install matplotlib==3.11.1\n")
        return
    charts = build_charts()
    for name, svg in charts.items():
        (args.output / name).write_text(svg, encoding="utf-8", newline="\n")
    page = args.output / "results.html"
    page.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Diabetes AI Detector charts</title>'
        '<style>body{max-width:900px;margin:36px auto;padding:0 16px;background:#f1f5f9;'
        'font:16px system-ui;color:#17283c}svg{display:block;max-width:100%;height:auto;margin:20px 0}</style>'
        '<h1>Diabetes AI Detector · Results</h1>'
        '<p>Charts from saved reports. No data or models were rerun.</p>'
        + "".join(charts.values()) + "</html>\n",
        encoding="utf-8", newline="\n",
    )
    print(f"Open {page.resolve()}")
    if args.show:
        webbrowser.open(page.resolve().as_uri())


if __name__ == "__main__":
    main()
