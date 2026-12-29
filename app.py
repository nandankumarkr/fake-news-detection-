import joblib
import streamlit as st

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered",
)


@st.cache_resource
def load_artifacts():
    model = joblib.load("fake_news_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer


model, vectorizer = load_artifacts()

st.title("📰 Fake News Detection System")
st.write("Enter a news headline or article below to get an ML-based prediction.")

news = st.text_area(
    "Enter News Content:",
    height=200,
    placeholder="Paste your news article here...",
)

if st.button("Predict News"):
    if news.strip():
        transformed_news = vectorizer.transform([news])
        prediction = model.predict(transformed_news)[0]

        if prediction == 0:
            st.error("⚠️ Prediction: FAKE NEWS")
        else:
            st.success("✅ Prediction: REAL NEWS")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(transformed_news)[0]
            confidence = max(probabilities) * 100
            st.write(f"Model confidence: {confidence:.2f}%")

        st.caption(
            "This is a machine-learning prediction, "
            "not independent verification of the news."
        )
    else:
        st.warning("Please enter some news content.")
