import html

import streamlit as st

from ai_judge import judge_headline
from database import get_history, init_db, save_check
from factcheck import check_factcheck
from scoring import _domain_matches, compute_score, filter_recent, load_sources
from search import search_news

init_db()
SOURCES = load_sources()
st.set_page_config(page_title="TruthLens", page_icon="🔍", layout="centered")

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root{--ink:#E6F1FF;--muted:#8CA3BF;--line:rgba(34,211,238,.25);--card:rgba(10,20,36,.78);--lens:#22D3EE}
html,body,.stApp{font-family:'IBM Plex Sans',system-ui,sans-serif;color:var(--ink)}
.stApp{background:radial-gradient(900px 500px at 85% -5%,rgba(34,211,238,.20),transparent 70%),radial-gradient(700px 500px at 0% 100%,rgba(99,102,241,.18),transparent 70%),linear-gradient(rgba(34,211,238,.07) 1px,transparent 1px) 0 0/44px 44px,linear-gradient(90deg,rgba(34,211,238,.07) 1px,transparent 1px) 0 0/44px 44px,#050B14!important;background-attachment:fixed!important}
[data-testid="stAppViewContainer"],[data-testid="stMain"],.main{background:transparent!important}
.stApp::after{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;background:repeating-linear-gradient(180deg,rgba(255,255,255,.03) 0 1px,transparent 1px 3px)}
[data-testid="stMain"],[data-testid="stHeader"]{position:relative;z-index:1}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:820px;padding-top:2.5rem;padding-bottom:4rem}
.hero h1{font-family:'Chakra Petch',sans-serif;font-weight:700;font-size:3.1rem;letter-spacing:.01em;margin:0 0 .25rem;padding:0;color:var(--ink);text-shadow:0 0 28px rgba(34,211,238,.45)}
.hero p{color:var(--muted);font-size:1.1rem;max-width:34rem;margin:0 0 1.5rem}
[data-testid="stForm"]{border:0;padding:0}
[data-testid="stTextInput"] input{font-size:1.1rem;padding:.9rem 1rem;border-radius:10px;border:1.5px solid rgba(34,211,238,.35);background:rgba(5,11,20,.85);color:var(--ink)}
[data-testid="stTextInput"] input::placeholder{color:var(--muted)}
[data-testid="stTextInput"] input:focus{border-color:var(--lens);box-shadow:0 0 0 3px rgba(34,211,238,.22),0 0 24px rgba(34,211,238,.25)}
[data-testid="stBaseButton-primaryFormSubmit"]{background:var(--lens);border:0;color:#021018;border-radius:10px;padding:.6rem 1.4rem;font-weight:700}
[data-testid="stBaseButton-primaryFormSubmit"]:hover{background:#67E8F9;box-shadow:0 0 22px rgba(34,211,238,.55)}
[data-testid="stBaseButton-secondary"]{border-radius:999px;border:1px solid var(--line);background:rgba(10,20,36,.7);color:var(--ink);font-size:.85rem}
[data-testid="stBaseButton-secondary"]:hover{border-color:var(--lens);color:var(--lens)}
[data-baseweb="tab"]{color:var(--muted)}
[data-baseweb="tab"][aria-selected="true"]{color:var(--ink)}
.result{background:var(--card);backdrop-filter:blur(8px);border:1px solid var(--line);border-radius:14px;padding:1.5rem 1.75rem;margin:1.5rem 0 1rem;box-shadow:0 0 0 1px rgba(34,211,238,.05),0 20px 50px rgba(0,0,0,.5)}
.result-top{display:flex;gap:1.75rem;align-items:center;flex-wrap:wrap}
.ring{width:150px;height:150px;flex:none;filter:drop-shadow(0 0 14px rgba(34,211,238,.28))}
.ring-num{font:700 38px 'Chakra Petch',sans-serif;fill:var(--ink)}
.ring-sub{font:400 11px 'IBM Plex Sans',sans-serif;fill:var(--muted)}
.arc{animation:draw 1.1s ease-out both}
@keyframes draw{from{stroke-dashoffset:var(--from)}to{stroke-dashoffset:var(--to)}}
.result-text{flex:1;min-width:220px}
.checked{color:var(--muted);font-size:.95rem;margin:0 0 .35rem;overflow-wrap:anywhere}
.result-text h2{font-family:'Chakra Petch',sans-serif;font-size:2.2rem;margin:0;padding:0}
.line{margin:.25rem 0 0;font-size:1.05rem}
.stats{display:flex;flex-wrap:wrap;margin-top:1.4rem;border-top:1px solid var(--line)}
.stat{flex:1 1 25%;min-width:130px;padding:.9rem .75rem 0 0}
.stat b{display:block;font:700 1.6rem 'Chakra Petch',sans-serif;color:var(--ink)}
.stat span{color:var(--muted);font-size:.85rem}
.notes{margin:1rem 0 0;padding-left:1.1rem}
.notes li{margin:.2rem 0}
.group{font-weight:600;margin:1rem 0 .25rem}
.src{display:block;padding:.7rem 0;border-bottom:1px solid var(--line);text-decoration:none}
.src-title{display:block;color:var(--ink);font-weight:500;line-height:1.35}
.src:hover .src-title{text-decoration:underline;color:var(--lens)}
.src-meta{color:var(--muted);font-size:.85rem}
.tag{margin-left:.4rem;padding:.05rem .5rem;border-radius:999px;background:rgba(52,211,153,.14);border:1px solid rgba(52,211,153,.4);color:#34D399;font-size:.75rem;font-weight:600}
.bar-row{margin:.9rem 0}
.bar-label{display:flex;justify-content:space-between;font-size:.92rem;margin-bottom:.3rem}
.bar-track{height:10px;border-radius:99px;background:rgba(148,163,184,.2);overflow:hidden}
.bar-fill{height:100%;border-radius:99px;background:linear-gradient(90deg,#22D3EE,#6366F1)}
.muted{color:var(--muted)}
@media (prefers-reduced-motion:reduce){.arc{animation:none}}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)

VERDICTS = {
    "True": ("Likely true", "#16794C", "Credible outlets are reporting this."),
    "Misleading": ("Misleading", "#B45309", "Partly true, or missing context."),
    "False": ("Likely false", "#B42318", "The evidence does not support this."),
    "Unverified": ("Unverified", "#5B6B7F", "Not enough evidence to decide."),
}
LABELS = {"trusted": "Trusted outlets", "count": "Number of outlets",
          "ai": "AI judgement", "factcheck": "Fact-check"}

# Replace these with fresh headlines before your demo
SAMPLES = [
    "Drinking hot water cures cancer",
    "RBI keeps repo rate unchanged",
    "Aliens landed in Pune yesterday",
]

esc = html.escape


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


def ring(score: float, color: str) -> str:
    c = 339.3
    off = c * (1 - max(0, min(score, 100)) / 100)
    return (
        f'<svg class="ring" viewBox="0 0 140 140" role="img" aria-label="Credibility score {score:.0f} out of 100">'
        f'<circle cx="70" cy="70" r="54" fill="none" stroke="#E3E8EF" stroke-width="12"/>'
        f'<circle class="arc" cx="70" cy="70" r="54" fill="none" stroke="{color}" stroke-width="12" '
        f'stroke-linecap="round" stroke-dasharray="{c}" stroke-dashoffset="{off:.1f}" '
        f'transform="rotate(-90 70 70)" style="--from:{c};--to:{off:.1f}"/>'
        f'<text x="70" y="76" text-anchor="middle" class="ring-num">{score:.0f}</text>'
        f'<text x="70" y="96" text-anchor="middle" class="ring-sub">out of 100</text></svg>'
    )


def source_rows(articles: list) -> str:
    rows = []
    for a in articles:
        trusted = _domain_matches(a.get("domain", ""), SOURCES["trusted_outlets"])
        tag = '<span class="tag">trusted</span>' if trusted else ""
        rows.append(
            f'<a class="src" href="{esc(a.get("url", ""))}" target="_blank" rel="noopener">'
            f'<span class="src-title">{esc(a.get("title", ""))}</span>'
            f'<span class="src-meta">{esc(a.get("source", ""))}{tag}</span></a>'
        )
    return "".join(rows)


def breakdown(components: dict) -> str:
    rows = []
    for key, label in LABELS.items():
        val = components.get(key)
        if val is None:
            rows.append(f'<div class="bar-row"><div class="bar-label"><span>{label}</span>'
                        f'<span class="muted">not available</span></div></div>')
        else:
            rows.append(f'<div class="bar-row"><div class="bar-label"><span>{label}</span>'
                        f'<span>{val:.0f}</span></div><div class="bar-track">'
                        f'<div class="bar-fill" style="width:{val:.0f}%"></div></div></div>')
    return "".join(rows)


def render_result(headline: str, out: dict):
    res, ai, fact = out["result"], out["ai"], out["fact"]
    name, color, line = VERDICTS.get(res["verdict"], VERDICTS["Unverified"])
    c = res["counts"]
    stats = [(c["supporting"], "supporting articles"),
             (c["independent_outlets"], "independent outlets"),
             (c["trusted_outlets"], "trusted outlets"),
             (c["debunking"], "questioning the claim")]
    stat_html = "".join(f'<div class="stat"><b>{n}</b><span>{lab}</span></div>' for n, lab in stats)
    notes = "".join(f"<li>{esc(n)}</li>" for n in res["notes"])
    notes_block = f'<ul class="notes">{notes}</ul>' if notes else ""

    st.markdown(
        f'<section class="result"><div class="result-top">{ring(res["score"], color)}'
        f'<div class="result-text"><p class="checked">{esc(headline)}</p>'
        f'<h2 style="color:{color}">{name}</h2><p class="line">{line}</p></div></div>'
        f'<div class="stats">{stat_html}</div>{notes_block}</section>',
        unsafe_allow_html=True,
    )

    ev_tab, why_tab, calc_tab = st.tabs(["Evidence", "Reasoning", "Score breakdown"])

    with ev_tab:
        if res["supporting"]:
            st.markdown('<p class="group">Supporting sources</p>' + source_rows(res["supporting"]),
                        unsafe_allow_html=True)
        if res["debunking"]:
            st.markdown('<p class="group">Articles questioning the claim</p>' + source_rows(res["debunking"]),
                        unsafe_allow_html=True)
        if not res["supporting"] and not res["debunking"]:
            st.info("No relevant recent articles were found for this headline.")
        if out["old_count"]:
            st.caption(f"{out['old_count']} older articles were ignored.")

    with why_tab:
        st.write(ai.get("reasoning") or "No reasoning available.")
        if ai.get("red_flags"):
            st.markdown("**Red flags**\n" + "\n".join(f"- {f}" for f in ai["red_flags"]))
        if fact["reviews"]:
            st.markdown("**Existing fact-checks**\n" + "\n".join(
                f"- **{x['rating_text']}**: [{x['publisher']}]({x['url']})" for x in fact["reviews"]))

    with calc_tab:
        st.markdown(breakdown(res["components"]), unsafe_allow_html=True)
        st.caption("Each part is weighted. A part that is not available is left out, "
                   "and the other weights are scaled to fit.")


# ---------------- Page ----------------
st.markdown(
    '<div class="hero"><h1>TruthLens</h1>'
    '<p>Paste a news headline. We check it against live news and show you the evidence.</p></div>',
    unsafe_allow_html=True,
)

check_tab, history_tab = st.tabs(["Check a headline", "History"])

with check_tab:
    with st.form("check"):
        headline = st.text_input("Headline", label_visibility="collapsed",
                                 placeholder="Paste a headline here")
        submitted = st.form_submit_button("Check headline", type="primary")

    st.caption("Or try one of these:")
    cols = st.columns(len(SAMPLES))
    picked = None
    for i, (col, s) in enumerate(zip(cols, SAMPLES)):
        if col.button(s, key=f"sample{i}"):
            picked = s

    query = headline.strip() if submitted else picked
    if submitted and not query:
        st.warning("Type a headline first.")
    elif query:
        with st.spinner("Searching live news and checking the evidence..."):
            out = run_pipeline(query)
        save_check(query, out["result"]["verdict"], out["result"]["score"])
        st.session_state["last"] = (query, out)

    if "last" in st.session_state:
        render_result(*st.session_state["last"])

with history_tab:
    rows = get_history()
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.info("Nothing here yet. Check a headline and it will be saved.")

st.caption("Scores are AI-assisted estimates, not facts. Always read the sources.")