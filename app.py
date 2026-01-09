import streamlit as st
import pickle
import re

# ----------------------------------------
# Load trained model and vectorizer
# ----------------------------------------
with open("fake_news_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# ----------------------------------------
# Page configuration
# ----------------------------------------
st.set_page_config(
    page_title="Fake News Detection System",
    layout="centered"
)

st.title("📰 Fake News Detection System")
st.write("Paste a news article below to check whether it is **Fake** or **Real**.")

# ----------------------------------------
# Text cleaning function
# ----------------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ----------------------------------------
# User input
# ----------------------------------------
user_input = st.text_area(
    "Enter News Article",
    height=220,
    placeholder="Paste the news article here..."
)

# ----------------------------------------
# Prediction logic (NB CORRECT WAY)
# ----------------------------------------
if st.button("Check News"):

    if user_input.strip() == "":
        st.warning("⚠️ Please enter a news article.")
    else:
        # Clean & vectorize
        cleaned_text = clean_text(user_input)
        vectorized_text = vectorizer.transform([cleaned_text])

        # Predict
        prediction = model.predict(vectorized_text)[0]
        probabilities = model.predict_proba(vectorized_text)[0]

        # Confidence
        confidence = max(probabilities) * 100

        # Label meaning:
        # 1 = FAKE
        # 0 = REAL
        if prediction == 1:
            st.error(f"🛑 FAKE NEWS (Confidence: {confidence:.2f}%)")
        else:
            st.success(f"✅ REAL NEWS (Confidence: {confidence:.2f}%)")

# ----------------------------------------
# Footer
# ----------------------------------------
st.markdown("---")
st.caption("⚙️ Built using Machine Learning (TF-IDF + Multinomial Naive Bayes)")
