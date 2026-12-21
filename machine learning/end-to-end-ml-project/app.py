import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Placement predictor", page_icon="🎓")
st.title("Placement predictor")
st.write("Enter a CGPA and IQ score to see what the model predicts.")

path = Path(__file__).parent / "pipeline.pkl"
if not path.exists():
    st.error("pipeline.pkl is missing. Create it in your notebook and put it next to app.py.")
    st.stop()


@st.cache_resource
def load_model():
    with open(path, "rb") as f:
        return pickle.load(f)


model = load_model()
cgpa = st.number_input("CGPA", 0.0, 10.0, 6.0, step=0.1)
iq = st.number_input("IQ", 0, 250, 120)

if st.button("Predict placement"):
    row = pd.DataFrame([[cgpa, iq]], columns=["cgpa", "iq"])
    chance = model.predict_proba(row)[0, 1]
    if model.predict(row)[0] == 1:
        st.success("Prediction: placed")
    else:
        st.warning("Prediction: not placed")
    st.metric("Model's estimated chance of placement", f"{chance:.0%}")

st.caption("A learning project trained on toy data. Don't use it for real decisions.")
