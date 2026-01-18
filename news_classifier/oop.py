import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="News Classifier", page_icon="📰")

@st.cache_resource
def load_pipeline():
    # mapping labels to human-readable names
    return pipeline("text-classification", model="./fine_tuned_bert_news")

pipe = load_pipeline()
mapping = {"LABEL_0": "World", "LABEL_1": "Sports", "LABEL_2": "Business", "LABEL_3": "Sci/Tech"}

st.title("BERT News Topic Classifier")
text = st.text_area("Paste a news headline or short snippet here:", "The local football team won the championship yesterday.")

if st.button("Classify Topic"):
    prediction = pipe(text)[0]
    label_name = mapping[prediction['label']]
    confidence = prediction['score']
    
    st.success(f"Category: **{label_name}**")
    st.info(f"Confidence Score: {confidence:.2%}")