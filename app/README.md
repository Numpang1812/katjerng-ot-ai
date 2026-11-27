# Local Streamlit demo

Run from the repository root after validation has produced a feasible freeze:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.lock
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

The demo defaults to `config/experiment_train.yaml`. To select another local
experiment, set `DIABETES_AI_CONFIG` to its configuration path before launch.
The demo uses the same schema, routing, and predictor as the CLI. It does not
persist answers. Use example answers only. Results classify reported survey
status, not disease, future onset, or clinical risk.
