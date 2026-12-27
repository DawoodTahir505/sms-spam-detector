import pickle
import string
from pathlib import Path

import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

BASE = Path(__file__).parent


@st.cache_resource
def load_resources():
    for name in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(name, quiet=True)
    with open(BASE / "vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open(BASE / "model.pkl", "rb") as f:
        model = pickle.load(f)
    return vectorizer, model, set(stopwords.words("english"))


def transform_text(text, stop_words):
    stemmer = PorterStemmer()
    words = nltk.word_tokenize(text.lower())
    return " ".join(
        stemmer.stem(w) for w in words
        if w.isalnum() and w not in stop_words and w not in string.punctuation
    )


st.set_page_config(page_title="SMS Spam Detector", page_icon="✉️")
st.title("SMS Spam Detector")

vectorizer, model, stop_words = load_resources()
message = st.text_area("Message", height=150, placeholder="Paste an SMS here")

if st.button("Check message", type="primary"):
    if not message.strip():
        st.warning("Enter a message first.")
    else:
        features = vectorizer.transform([transform_text(message, stop_words)])
        if features.nnz == 0:
            st.info("No known words in this message, so it cannot be judged.")
        else:
            spam = model.predict_proba(features)[0][1]
            if model.predict(features)[0] == 1:
                st.error(f"Spam (spam score: {spam:.0%})")
            else:
                st.success(f"Not spam (spam score: {spam:.0%})")