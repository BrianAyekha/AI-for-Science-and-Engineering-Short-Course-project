"""Machine Failure Risk Predictor: a simple Streamlit front end for my trained Random Forest.

Project: early fault detection in hospital electromechanical equipment (infant warmer case study).
Model trained on the AI4I 2020 Predictive Maintenance Dataset (UCI id 601), a synthetic stand-in dataset.
"""
import os

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Machine Failure Risk Predictor", page_icon="🛠️")

MODEL_FILE = "failure_model.joblib"
NUMERIC_COLS = ["Air temperature", "Process temperature", "Rotational speed", "Torque", "Tool wear"]
CATEGORICAL_COLS = ["Type"]
FEATURES = NUMERIC_COLS + CATEGORICAL_COLS

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = os.getcwd()
MODEL_PATH = os.path.join(HERE, MODEL_FILE)


# ---------------------------------------------------------------- model loading
def train_model(save_path):
    """Fallback: train the same pipeline as in my notebook if the saved file cannot be used."""
    import sklearn
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from ucimlrepo import fetch_ucirepo

    data = fetch_ucirepo(id=601)
    df = pd.concat([data.data.features, data.data.targets], axis=1)
    X = df[FEATURES].copy()
    X[NUMERIC_COLS] = X[NUMERIC_COLS].astype(float)
    y = df["Machine failure"]

    model = Pipeline([
        ("prep", ColumnTransformer([("num", StandardScaler(), NUMERIC_COLS),
                                    ("cat", OneHotEncoder(), CATEGORICAL_COLS)])),
        ("model", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)),
    ])
    model.fit(X, y)
    try:
        joblib.dump({"model": model, "sklearn_version": sklearn.__version__, "features": FEATURES},
                    save_path, compress=3)
    except OSError:
        pass  # read-only file system: just keep the model in memory
    return model


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)["model"], "Loaded the saved model file."
        except Exception:
            pass  # for example a scikit-learn version mismatch: retrain below
    return train_model(MODEL_PATH), "Saved model file not usable, so the model was re-trained from the public dataset."


# ---------------------------------------------------------------- example inputs
# Temperatures are entered in degrees C and converted to kelvin, which is the unit the model was trained on.
DEFAULTS = {"air_c": 26.9, "proc_c": 36.9, "rpm": 1500, "torque": 40.0, "wear": 100, "mtype": "M"}
EXAMPLES = {
    "Custom (set your own values)": None,
    "Normal operation": {"air_c": 26.9, "proc_c": 36.9, "rpm": 1500, "torque": 40.0, "wear": 100, "mtype": "M"},
    "High load (high torque, low speed)": {"air_c": 26.9, "proc_c": 36.9, "rpm": 1350, "torque": 65.0, "wear": 200, "mtype": "L"},
    "Worn tool (very high wear)": {"air_c": 26.9, "proc_c": 36.9, "rpm": 1500, "torque": 45.0, "wear": 240, "mtype": "M"},
    "Poor heat dissipation (small temperature gap, low speed)": {"air_c": 31.0, "proc_c": 39.0, "rpm": 1300, "torque": 45.0, "wear": 100, "mtype": "M"},
}

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def apply_example():
    example = EXAMPLES[st.session_state["example"]]
    if example:
        for key, value in example.items():
            st.session_state[key] = value


# ---------------------------------------------------------------- page
st.title("🛠️ Machine Failure Risk Predictor")
st.write(
    "Enter the readings from a machine to get an estimate of its **risk of failure**. "
    "This is a course project on early fault detection for hospital electromechanical equipment, "
    "such as infant warmers."
)
st.warning(
    "**Demonstration only.** The model was trained on a public *synthetic* dataset (AI4I 2020, a milling machine), "
    "not on real infant warmer data. Do not use it to make decisions about real medical equipment."
)

model, model_status = load_model()

st.selectbox("Load an example (optional)", list(EXAMPLES), key="example", on_change=apply_example)

st.subheader("Machine readings")
col1, col2 = st.columns(2)
with col1:
    air_c = st.slider("Air temperature (°C)", 22.0, 31.5, step=0.1, key="air_c",
                      help="Temperature of the surrounding air.")
    proc_c = st.slider("Process temperature (°C)", 32.5, 40.7, step=0.1, key="proc_c",
                       help="Temperature of the process or heater part of the machine.")
    mtype = st.selectbox("Quality type", ["L", "M", "H"], key="mtype",
                         help="Product quality class: L = low, M = medium, H = high.")
with col2:
    rpm = st.slider("Rotational speed (rpm)", 1168, 2886, step=1, key="rpm")
    torque = st.slider("Torque (Nm)", 3.8, 76.6, step=0.1, key="torque")
    wear = st.slider("Tool wear (minutes)", 0, 253, step=1, key="wear",
                     help="How long the tool has been in use.")

with st.expander("Advanced: decision threshold"):
    threshold = st.slider("Flag a failure risk when the probability is at least", 0.05, 0.95, 0.50, 0.05)
    st.caption("A lower threshold catches more failures but gives more false alarms.")

if st.button("Predict", type="primary"):
    new_data = pd.DataFrame([{
        "Air temperature": float(air_c + 273.15),
        "Process temperature": float(proc_c + 273.15),
        "Rotational speed": float(rpm),
        "Torque": float(torque),
        "Tool wear": float(wear),
        "Type": mtype,
    }])[FEATURES]

    probability = float(model.predict_proba(new_data)[0, 1])

    st.subheader("Result")
    st.metric("Estimated probability of failure", f"{probability:.1%}")
    st.progress(min(max(probability, 0.0), 1.0))
    if probability >= threshold:
        st.error("⚠️ **FAILURE RISK**: this machine should be inspected.")
    elif probability >= threshold / 2:
        st.warning("🟡 **Elevated reading**: below the threshold, but worth keeping an eye on.")
    else:
        st.success("✅ **Normal**: no failure risk flagged.")

    with st.expander("Values sent to the model"):
        st.dataframe(new_data)
        st.caption("Temperatures are converted from °C to kelvin (K = °C + 273.15).")

with st.expander("About this tool"):
    st.markdown(
        "- **Model:** Random Forest classifier (scikit-learn), trained to predict `Machine failure`.\n"
        "- **Inputs:** air temperature, process temperature, rotational speed, torque, tool wear and quality type.\n"
        "- **Output:** the estimated probability that the machine fails.\n"
        "- **Data:** AI4I 2020 Predictive Maintenance Dataset (UCI). The data is synthetic.\n"
        "- **Limits:** the failures in the data follow simple rules. Real equipment is more complicated, "
        "and the model may miss failures, so its output is advice for a technician, not a decision."
    )
    st.caption(model_status)
