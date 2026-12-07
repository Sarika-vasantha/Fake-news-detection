from pathlib import Path
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.joblib"

st.set_page_config(page_title="Fake News Detection", page_icon="📰")
st.title("📰 Fake News Detection")
st.write("A TF-IDF + Logistic Regression text-classification demo.")
st.warning("Educational prototype only. It cannot verify facts or determine truth. Always check reliable sources.")
if not MODEL_PATH.exists():
    st.info("First train the model: `python train.py`")
    st.stop()

model = joblib.load(MODEL_PATH)
article = st.text_area("Paste a news headline or article", height=180,
                       placeholder="Enter the news text you want to examine...")
if st.button("Analyze text", type="primary"):
    if len(article.strip()) < 20:
        st.error("Please enter at least 20 characters.")
    else:
        prediction = model.predict([article])[0]
        probabilities = model.predict_proba([article])[0]
        confidence = float(max(probabilities))
        st.subheader(f"Model prediction: {prediction}")
        st.metric("Model confidence", f"{confidence:.1%}")
        st.caption("Confidence is not a fact-checking score. The demo dataset is small and synthetic.")
