import pickle
from pathlib import Path

import streamlit as st  # type: ignore

from preprocess import transform_text

# Folder that contains this file, so the app works from any location
BASE_DIR = Path(__file__).parent


@st.cache_resource  # load the files only once, not on every click
def load_artifacts():
    with open(BASE_DIR / "vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open(BASE_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)
    return tfidf, model


st.set_page_config(page_title="SMS Spam Classifier", page_icon="📩")

tfidf, model = load_artifacts()

st.title("📩 SMS Spam Classifier")
st.write("Type or paste a message to check whether it is spam.")

input_sms = st.text_area("Enter the message", height=150)

if st.button("Predict", type="primary"):
    if not input_sms.strip():
        st.warning("Please enter a message first.")
    else:
        # 1. Preprocess (same steps as in the notebook)
        transformed_sms = transform_text(input_sms)

        # 2. Vectorize
        vector_input = tfidf.transform([transformed_sms])

        # 3. Predict (0 = ham, 1 = spam)
        result = model.predict(vector_input)[0]
        spam_probability = model.predict_proba(vector_input)[0][1]

        # 4. Display
        if result == 1:
            st.error("🚨 Spam")
        else:
            st.success("✅ Not Spam")

        st.caption(f"Model's spam probability: {spam_probability:.1%}")
