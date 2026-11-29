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
