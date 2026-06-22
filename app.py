"""Streamlit sentiment demo.

Independent learning project by Visharth Dhorajiya.
Uses the fine-tuned model in ./model if present, else a public pre-trained pipeline.
Run: streamlit run app.py
"""
import os
import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Sentiment Analysis", page_icon="💬")
st.title("💬 Sentiment Analysis with Transformers")
st.caption("Independent learning project · fine-tuned DistilBERT")


@st.cache_resource
def get_pipe():
    if os.path.isdir("model"):
        return pipeline("sentiment-analysis", model="model", tokenizer="model")
    return pipeline("sentiment-analysis",
                    model="distilbert-base-uncased-finetuned-sst-2-english")


pipe = get_pipe()
text = st.text_area("Enter a review or sentence:", "This movie was an absolute masterpiece!")
if st.button("Analyze") and text.strip():
    out = pipe(text[:512])[0]
    label = out["label"].upper()
    emoji = "😊" if "POS" in label or label == "LABEL_1" else "😞"
    st.subheader(f"{emoji} {label}")
    st.progress(float(out["score"]))
    st.write(f"Confidence: **{out['score']:.2%}**")
