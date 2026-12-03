# Week 2 Practical: AI Model -> FastAPI -> Demo UI -> Testing -> Deployment

**Scope:** Teaching-only example using a **synthetic** air-quality dataset. The predictions are **not real-world guidance** and are not an operational pollution alert system.

## Suggested prerequisites

Python 3.11+, virtual environments, basic familiarity with pandas/scikit-learn, and a terminal. Optional: Docker Desktop for local container deployment.

## Steps

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python train_model.py
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive Swagger UI. Try `POST /predict`:

```json
{
  "pm25_today": 65,
  "temperature_c": 27,
  "humidity_pct": 58,
  "wind_kmh": 10,
  "region": "North"
}
```

In a separate terminal, run tests:

```bash
python -m pytest -q
```

Optional interface (while API is running):

```bash
streamlit run streamlit_app.py
```

Optional Docker deployment after `python train_model.py`:

```bash
docker build -t week2-air-quality-demo:1.0 .
docker run --rm -p 8000:8000 week2-air-quality-demo:1.0
```

## Testing and ethics

- Validate missing/invalid inputs. Avoid including names, identifiers or sensitive records in this dataset.
- Never load model artifacts received from unknown or untrusted sources; model serialization formats can be unsafe.
- The sample endpoint is intentionally local and unauthenticated **for demonstration only**. Do not expose it to the public internet as-is. A real deployment needs TLS, authentication, rate limits, monitoring, and access controls.
- Do not mistake an ML probability for a verified public-health risk level. Always evaluate on representative external datasets before practical adoption.
- This project uses a chronological split based on unique dates to avoid training on future days when evaluating a forecasting-style problem.

## Course mapping

- Class 6: Train/save model, implement FastAPI, validate JSON requests, connect Streamlit interface.
- Class 7: Dependencies, Docker, deployment documentation, version and monitoring endpoints.
- Class 8: TestClient functional checks, edge cases, privacy, reliability and feedback.
- Class 9: Analyze errors, plan threshold selection using validation data, compare before/after results.
- Class 10: Demonstrate the API and summarize the technical report and deployment evidence.
