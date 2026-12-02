import streamlit as st
from search import search_news

st.set_page_config(page_title="TruthLens", page_icon="📰")
st.title("📰 TruthLens")
st.caption("Fake news detection using live evidence")

headline = st.text_input("Enter a news headline:")

if st.button("Check"):
    if not headline.strip():
        st.warning("Please enter a headline.")
    else:
        with st.spinner("Searching live news..."):
            articles = search_news(headline)

        if not articles:
            st.info("No news coverage found. This headline is unverified.")
        else:
            outlets = {a["source"] for a in articles}
            st.success(f"Found {len(articles)} articles from {len(outlets)} outlets.")

            st.subheader("Sources found")
            for a in articles:
                st.markdown(f"- [{a['title']}]({a['url']}) — *{a['source']}*")