import streamlit as st

from ai_judge import judge_headline
from database import get_history, init_db, save_check
from factcheck import check_factcheck
from scoring import compute_score, filter_recent
from search import search_news

init_db()
st.set_page_config(page_title="TruthLens", page_icon="📰")
st.title("📰 TruthLens")
st.caption("Fake news detection using live evidence")


@st.cache_data(ttl=3600, show_spinner=False)
def run_pipeline(headline: str) -> dict:
    found = search_news(headline)
    articles, old = filter_recent(found)
    ai = judge_headline(headline, articles)
    fact = check_factcheck(headline)
    result = compute_score(headline, articles,
                           ai_verdict=ai["verdict"],
                           factcheck_rating=fact["rating"])
    return {"ai": ai, "fact": fact, "result": result, "old_count": len(old)}


tab1, tab2 = st.tabs(["Check headline", "History"])

with tab1:
    headline = st.text_input("Enter a news headline:")
    if st.button("Check"):
        if not headline.strip():
            st.warning("Please enter a headline.")
        else:
            with st.spinner("Searching live news and analysing..."):
                out = run_pipeline(headline.strip())
            res, ai, fact = out["result"], out["ai"], out["fact"]
            save_check(headline.strip(), res["verdict"], res["score"])

            v = res["verdict"]
            if v == "True":
                st.success("✅ Likely TRUE")
            elif v == "False":
                st.error("❌ Likely FALSE")
            elif v == "Misleading":
                st.warning("⚠️ MISLEADING")
            else:
                st.info("❓ UNVERIFIED: not enough evidence found")

            st.metric("Credibility score", f"{res['score']}%")
            st.progress(int(min(max(res["score"], 0), 100)))

            c = res["counts"]
            st.write(
                f"**{c['supporting']}** supporting articles from "
                f"**{c['independent_outlets']}** independent outlets "
                f"(**{c['trusted_outlets']}** trusted), "
                f"**{c['debunking']}** that question the claim."
            )
            if out["old_count"]:
                st.caption(f"{out['old_count']} older articles were ignored.")
            for note in res["notes"]:
                st.write(f"- {note}")

            st.subheader("Why?")
            st.write(ai.get("reasoning", ""))
            if ai.get("red_flags"):
                st.subheader("Red flags")
                for f in ai["red_flags"]:
                    st.write(f"- {f}")

            if fact["reviews"]:
                st.subheader("Existing fact-checks")
                for x in fact["reviews"]:
                    st.markdown(f"- **{x['rating_text']}**: [{x['publisher']}]({x['url']})")

            with st.expander("How the score was calculated"):
                for k, val in res["components"].items():
                    st.write(f"{k}: {'not available' if val is None else val}")

            if res["supporting"]:
                st.subheader("Supporting sources")
                for a in res["supporting"]:
                    st.markdown(f"- [{a['title']}]({a['url']}) — *{a['source']}*")
            if res["debunking"]:
                st.subheader("Articles questioning the claim")
                for a in res["debunking"]:
                    st.markdown(f"- [{a['title']}]({a['url']}) — *{a['source']}*")

with tab2:
    rows = get_history()
    if rows:
        st.dataframe(rows)
    else:
        st.info("No checks yet.")