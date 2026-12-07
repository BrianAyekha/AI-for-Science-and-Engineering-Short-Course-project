# Machine Failure Risk Predictor (Streamlit app)

A simple web interface for my trained Random Forest model. Course project: early fault detection in
hospital electromechanical equipment (infant warmer case study). The model is trained on the synthetic
AI4I 2020 Predictive Maintenance Dataset (UCI, id 601), so this is a demonstration only.

## Files
- `app.py` is the Streamlit app.
- `requirements.txt` lists the Python packages Streamlit Cloud installs.
- `failure_model.joblib` is the trained model saved from my notebook (add this file; see below).

## How to use it
Move the sliders (or pick an example), then click **Predict**. The app shows the estimated probability of failure
and a clear Normal / Elevated / Failure risk message.

## Run locally (optional)
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Put `app.py`, `requirements.txt` and `failure_model.joblib` in your course-project GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** (or **New app**), choose your repository and branch, and set **Main file path** to `app.py`
   (or `streamlit_app/app.py` if you kept the folder).
4. Click **Deploy**. After a few minutes you get a public link ending in `.streamlit.app`.

If `failure_model.joblib` is missing, or was saved with a different scikit-learn version, the app trains the same
model from the public UCI dataset on first start-up, so it still works (the first load is slower).
To avoid this, copy the scikit-learn version printed by your notebook (the line "Built with scikit-learn ...")
into `requirements.txt`, for example `scikit-learn==1.6.1`.

## Test log (fill in after deployment)
| Test | Inputs | Result shown | Sensible? |
|---|---|---|---|
| Normal operation | example "Normal operation" | | |
| High load | example "High load" | | |
| Worn tool | example "Worn tool" | | |
| Poor heat dissipation | example "Poor heat dissipation" | | |
| Custom: low torque, new tool | rpm 1800, torque 20, wear 10 | | |
| Threshold change | same input, threshold 0.2 vs 0.8 | | |
