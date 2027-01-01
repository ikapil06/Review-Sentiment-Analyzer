"""Web page for this project.   streamlit run app.py"""
import json

import pandas as pd
import streamlit as st

from insights import Analyzer
from prepare import OUT

st.set_page_config(page_title="Review Sentiment Analyzer", layout="centered")
st.title("Review Sentiment Analyzer")
one, many = st.tabs(["Check a review", "Insights"])


@st.cache_resource
def analyzer():
    return Analyzer()


with one:
    text = st.text_area("Review text", "Sound is great but the battery died in a week")
    if text:
        r = analyzer().analyse(text)
        st.metric("Overall sentiment", r["sentiment"], f"{r['confidence']:.0%} confidence", delta_color="off")
        if r["mixed"]:
            st.info("Mixed opinion: the reviewer likes some things and dislikes others.")
        st.bar_chart(pd.Series(r["scores"], name="probability"), horizontal=True, height=180)
        rows = [{"aspect": a, "sentiment": s, "text": c} for a, hits in r["aspects"].items() for s, c in hits]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)

with many:
    for line in json.loads((OUT / "insights.json").read_text())["summary"]:
        st.markdown(f"- {line}")
    st.image(str(OUT / "aspects.png"))
    st.subheader("Products to check first")
    st.dataframe(pd.read_csv(OUT / "products_to_check.csv"), hide_index=True)
