import streamlit as st
import pickle
import re
import string

# Load model + vectorizer
with open("fake_news_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

def clean_text(t):
    t = t.lower()
    t = re.sub(r'\W', ' ', t)
    t = re.sub(r'https?://\S+|www\.\S+', '', t)
    t = re.sub(r'<.*?>+', '', t)
    t = re.sub(r'[%s]' % re.escape(string.punctuation), '', t)
    t = re.sub(r'\n', ' ', t)
    t = re.sub(r'\w*\d\w*', '', t)
    return t

st.title("📰 Fake News Detector")

user_text = st.text_area("Enter news text:")

if st.button("Predict"):
    if user_text.strip() == "":
        st.warning("⚠️ Please enter some text!")
    else:
        cleaned = clean_text(user_text)
        x = vectorizer.transform([cleaned])
        pred = model.predict(x)[0]
        result = "REAL ✅" if pred == 1 else "FAKE ❌"

        if pred == 1:
            st.success(result)
        else:
            st.error(result)
