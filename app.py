import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Penguin Species Predictor", page_icon="🐧")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


st.title("🐧 Penguin Species Predictor")
st.write("Enter a penguin's details to predict its species.")

try:
    bundle = load_model()
except FileNotFoundError:
    st.error("The model file is missing. Add model.joblib next to app.py.")
    st.stop()
except Exception:
    st.error("The model could not be loaded. Check that the package versions match requirements.txt.")
    st.stop()

model, features = bundle["model"], bundle["features"]
ranges = bundle["ranges"]

island = st.selectbox("Island", bundle["islands"])
sex = st.radio("Sex", bundle["sexes"], horizontal=True)

values = {"island": island, "sex": sex}
labels = {
    "bill_length_mm": "Bill length (mm)",
    "bill_depth_mm": "Bill depth (mm)",
    "flipper_length_mm": "Flipper length (mm)",
    "body_mass_g": "Body mass (g)",
}
for name, label in labels.items():
    low, high, default = ranges[name]
    values[name] = st.slider(label, low, high, default)

if st.button("Predict", type="primary"):
    try:
        row = pd.DataFrame([values])[features]
        probs = model.predict_proba(row)[0]
    except Exception:
        st.error("A prediction could not be made. Please check the inputs.")
        st.stop()

    best = probs.argmax()
    left, right = st.columns(2)
    left.metric("Predicted species", model.classes_[best])
    right.metric("Model probability", f"{probs[best]:.1%}")
    st.bar_chart(pd.Series(probs, index=model.classes_, name="Probability"))
    st.caption(
        "Random Forest classifier trained on the Palmer Penguins dataset. "
        "This is an educational example, not scientific advice. "
        "Unusual input combinations may give unreliable results."
    )
