import streamlit as st
import pickle
from summarize import summarize_text

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("Fake News Detector for Students")

news_text = st.text_area("Enter News Article")

if st.button("Check News"):
    if news_text.strip() == "":
        st.warning("Please enter text")
    else:
        vector = vectorizer.transform([news_text])
        prediction = model.predict(vector)[0]
        confidence = model.predict_proba(vector).max() * 100

        st.subheader("Result")
        st.write(f"**Prediction:** {prediction}")
        st.write(f"**Confidence:** {confidence:.2f}%")

        if prediction == "REAL":
            st.subheader("Summary")
            st.write(summarize_text(news_text))
