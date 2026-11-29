# Run `main.py`

Open PowerShell in the project root and run:

```powershell
.\.venv\Scripts\python.exe main.py
```

This runs the boosted-model validation comparison and reuses saved checkpoints
when available. It does not run the final UCI + CDC + BMI test or start the
Streamlit demo.

Results: [`reports/boosted-low-intrusion-v1/validation.json`](reports/boosted-low-intrusion-v1/validation.json).
If the virtual environment, audited split, or baseline artifacts are missing,
see the setup and stage workflow in [README.md](README.md).

## Show graphs during the presentation

```powershell
.\.venv\Scripts\python.exe scripts/show_results.py --show
```

This opens a browser page with charts for the final fixed-model comparison and
the separate offline BMI experiment. It reads saved reports only; it does not
need the raw dataset or fitted models. Without `--show`, it still saves the
HTML page and both SVG charts to `reports/presentation/`.

For PNGs made with Matplotlib:

```powershell
.\.venv\Scripts\python.exe scripts/show_results.py --matplotlib
```

Add `--show` to open Matplotlib windows. The PNGs are saved in
`reports/presentation/` for easy insertion into slides. If Matplotlib is
missing, install the `plots` extra (`python -m pip install -e '.[plots]'`)
or install the pinned `matplotlib==3.11.1` in the project environment.
