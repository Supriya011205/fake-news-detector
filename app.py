import html

import streamlit as st

from database import get_history, init_db, save_check
from pipeline import check_headline
from scoring import _domain_matches, load_sources

init_db()
SOURCES = load_sources()
st.set_page_config(page_title="TruthLens", page_icon="🔍", layout="centered")

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root{--ink:#E6F1FF;--muted:#8CA3BF;--line:rgba(34,211,238,.25);--card:rgba(10,20,36,.78);--lens:#22D3EE}
html,body,.stApp{font-family:'IBM Plex Sans',system-ui,sans-serif;color:var(--ink)}
.stApp{background:#050B14!important}
[data-testid="stAppViewContainer"],[data-testid="stMain"],.main{background:transparent!important}
.stApp::before{content:"";position:fixed;inset:-50px;pointer-events:none;z-index:0;background:linear-gradient(rgba(34,211,238,.09) 1px,transparent 1px) 0 0/44px 44px,linear-gradient(90deg,rgba(34,211,238,.09) 1px,transparent 1px) 0 0/44px 44px;-webkit-mask-image:radial-gradient(ellipse at 50% 30%,#000,transparent 78%);mask-image:radial-gradient(ellipse at 50% 30%,#000,transparent 78%);animation:grid 16s linear infinite}
.stApp::after{content:"";position:fixed;width:60vmax;height:60vmax;left:-12vmax;top:-22vmax;border-radius:50%;z-index:0;pointer-events:none;background:radial-gradient(circle,rgba(34,211,238,.24),transparent 65%);filter:blur(30px);animation:drift1 22s ease-in-out infinite alternate}
[data-testid="stAppViewContainer"]::before{content:"";position:fixed;width:55vmax;height:55vmax;right:-15vmax;bottom:-22vmax;border-radius:50%;z-index:0;pointer-events:none;background:radial-gradient(circle,rgba(99,102,241,.26),transparent 65%);filter:blur(30px);animation:drift2 26s ease-in-out infinite alternate}
@keyframes grid{to{background-position:44px 44px,44px 44px}}
@keyframes drift1{from{transform:translate(0,0) scale(1)}to{transform:translate(18vmax,14vmax) scale(1.15)}}
@keyframes drift2{from{transform:translate(0,0) scale(1)}to{transform:translate(-20vmax,-12vmax) scale(1.2)}}
[data-testid="stMain"],[data-testid="stHeader"]{position:relative;z-index:1}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:820px;padding-top:2.5rem;padding-bottom:4rem}
.hero h1{font-family:'Chakra Petch',sans-serif;font-weight:700;font-size:3.1rem;letter-spacing:.01em;margin:0 0 .25rem;padding:0;color:var(--ink);text-shadow:0 0 28px rgba(34,211,238,.45)}
.hero p{color:var(--muted);font-size:1.1rem;max-width:34rem;margin:0 0 1.25rem}
.cap{color:var(--muted);font-size:.9rem;margin:0 0 .6rem}
.marquee{overflow:hidden;margin:0 0 1.5rem;-webkit-mask-image:linear-gradient(90deg,transparent,#000 8%,#000 92%,transparent);mask-image:linear-gradient(90deg,transparent,#000 8%,#000 92%,transparent)}
.track{display:flex;width:max-content;animation:scroll 45s linear infinite}
.marquee:hover .track{animation-play-state:paused}
.brand{display:flex;align-items:center;gap:.6rem;padding-right:2.2rem;color:var(--ink);font-size:.92rem;white-space:nowrap}
@keyframes scroll{to{transform:translateX(-50%)}}
.logo{position:relative;display:inline-flex;align-items:center;justify-content:center;flex:none;width:var(--s);height:var(--s);border-radius:9px;background:#fff;overflow:hidden}
.logo img{width:68%;height:68%;object-fit:contain;background:#fff}
.logo i{font-style:normal;font-weight:700;color:#0A1424;font-size:calc(var(--s) * .5)}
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
.chips{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:.5rem}
.chip{display:inline-flex;align-items:center;gap:.45rem;padding:.25rem .7rem .25rem .3rem;border-radius:999px;border:1px solid var(--line);background:rgba(5,11,20,.6);font-size:.85rem}
.chip.ok{border-color:rgba(52,211,153,.55)}
.chip b{color:#34D399}
.notes{margin:1rem 0 0;padding-left:1.1rem}
.notes li{margin:.2rem 0}
.group{font-weight:600;margin:1.1rem 0 .25rem}
.src{display:flex;align-items:center;gap:.9rem;padding:.7rem 0;border-bottom:1px solid var(--line);text-decoration:none}
.src-body{display:block;min-width:0}
.src-title{display:block;color:var(--ink);font-weight:500;line-height:1.35}
.src:hover .src-title{text-decoration:underline;color:var(--lens)}
.src-meta{display:block;color:var(--muted);font-size:.85rem;margin-top:.1rem}
.tag{margin-left:.4rem;padding:.05rem .5rem;border-radius:999px;background:rgba(52,211,153,.14);border:1px solid rgba(52,211,153,.4);color:#34D399;font-size:.75rem;font-weight:600}
.bar-row{margin:.9rem 0}
.bar-label{display:flex;justify-content:space-between;font-size:.92rem;margin-bottom:.3rem}
.bar-track{height:10px;border-radius:99px;background:rgba(148,163,184,.2);overflow:hidden}
.bar-fill{height:100%;border-radius:99px;background:linear-gradient(90deg,#22D3EE,#6366F1)}
.muted{color:var(--muted)}
@media (prefers-reduced-motion:reduce){.stApp::before,.stApp::after,[data-testid="stAppViewContainer"]::before,.track,.arc{animation:none}}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)

VERDICTS = {
    "True": ("Likely true", "#34D399", "Credible outlets are reporting this."),
    "Misleading": ("Misleading", "#FBBF24", "Partly true, or missing context."),
    "False": ("Likely false", "#F87171", "The evidence does not support this."),
    "Unverified": ("Unverified", "#94A3B8", "Not enough evidence to decide."),
}
LABELS = {"trusted": "Trusted outlets", "count": "Number of outlets",
          "ai": "AI judgement", "factcheck": "Fact-check"}

NAMES = {
    "thehindu.com": "The Hindu", "indianexpress.com": "The Indian Express",
    "ndtv.com": "NDTV", "hindustantimes.com": "Hindustan Times",
    "timesofindia.indiatimes.com": "Times of India", "ptinews.com": "PTI",
    "pib.gov.in": "PIB", "loksatta.com": "Loksatta", "bbc.com": "BBC",
    "reuters.com": "Reuters", "apnews.com": "Associated Press",
    "aljazeera.com": "Al Jazeera", "theguardian.com": "The Guardian",
}

# Mix of cases for the demo. News ages: before the demo, replace the first two
# with a real headline from the last few days and a changed version of it.
SAMPLES = [
    "RBI raises repo rate by 50 basis points to 6%",
    "ISRO to launch PSLV tomorrow after two successive failures",
    "Drinking hot water cures cancer",
    "Snow fall in Mumbai",
]

esc = html.escape


class _NotCached(Exception):
    """Carries a result whose AI step failed, so it is shown but NOT cached."""
    def __init__(self, out):
        super().__init__("AI step failed")
        self.out = out


@st.cache_data(ttl=3600, show_spinner=False)
def _run_cached(headline: str) -> dict:
    out = check_headline(headline)
    if out["ai"]["error"]:
        raise _NotCached(out)      # exceptions are never cached by Streamlit
    return out


def run_pipeline(headline: str) -> dict:
    try:
        return _run_cached(headline)
    except _NotCached as e:
        return e.out
def logo(domain: str, name: str, size: int = 36) -> str:
    """Outlet logo (the website's icon). Falls back to the first letter."""
    if domain:
        return (f'<span class="logo" style="--s:{size}px"><img loading="lazy" alt="" '
                f'src="https://www.google.com/s2/favicons?domain={esc(domain)}&sz=64"></span>')
    letter = esc((name or "?")[:1].upper())
    return f'<span class="logo" style="--s:{size}px"><i>{letter}</i></span>'


def brand_marquee() -> str:
    items = "".join(
        f'<span class="brand">{logo(d, NAMES.get(d) or d, 32)}{esc(NAMES.get(d) or d)}</span>'
        for d in SOURCES["trusted_outlets"]
    )
    return ('<p class="cap">Cross-checked against trusted outlets</p>'
            f'<div class="marquee"><div class="track">{items}{items}</div></div>')


def ring(score: float, color: str, unverified: bool = False) -> str:
    c = 339.3
    # Unverified has no meaningful score: show an empty ring with "?"
    off = c if unverified else c * (1 - max(0, min(score, 100)) / 100)
    label = "Not enough evidence to give a score" if unverified else f"Credibility score {score:.0f} out of 100"
    big = "?" if unverified else f"{score:.0f}"
    small = "no score" if unverified else "out of 100"
    return (
        f'<svg class="ring" viewBox="0 0 140 140" role="img" aria-label="{label}">'
        f'<circle cx="70" cy="70" r="54" fill="none" stroke="#1B2A44" stroke-width="12"/>'
        f'<circle class="arc" cx="70" cy="70" r="54" fill="none" stroke="{color}" stroke-width="12" '
        f'stroke-linecap="round" stroke-dasharray="{c}" stroke-dashoffset="{off:.1f}" '
        f'transform="rotate(-90 70 70)" style="--from:{c};--to:{off:.1f}"/>'
        f'<text x="70" y="76" text-anchor="middle" class="ring-num">{big}</text>'
        f'<text x="70" y="96" text-anchor="middle" class="ring-sub">{small}</text></svg>'
    )


def trusted(article: dict) -> bool:
    return _domain_matches(article.get("domain", ""), SOURCES["trusted_outlets"])


def outlet_chips(articles: list) -> str:
    seen, chips = set(), []
    for a in articles:
        key = (a.get("domain") or a.get("source", "")).lower()
        if not key or key in seen:
            continue
        seen.add(key)
        ok = trusted(a)
        cls = "chip ok" if ok else "chip"
        mark = "<b>✓</b>" if ok else ""
        chips.append(f'<span class="{cls}">{logo(a.get("domain", ""), a.get("source", ""), 24)}'
                     f'{esc(a.get("source", ""))}{mark}</span>')
    return "".join(chips[:12])


def source_rows(articles: list) -> str:
    rows = []
    for a in articles:
        tag = '<span class="tag">trusted</span>' if trusted(a) else ""
        rows.append(
            f'<a class="src" href="{esc(a.get("url", ""))}" target="_blank" rel="noopener">'
            f'{logo(a.get("domain", ""), a.get("source", ""), 40)}'
            f'<span class="src-body"><span class="src-title">{esc(a.get("title", ""))}</span>'
            f'<span class="src-meta">{esc(a.get("source", ""))}{tag}</span></span></a>'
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
    res, ai, fact = out["result"], out["ai"], out["factcheck"]
    name, color, line = VERDICTS.get(res["verdict"], VERDICTS["Unverified"])
    c = res["counts"]
    stats = [(c["supporting"], "supporting articles"),
             (c["independent_outlets"], "independent outlets"),
             (c["trusted_outlets"], "trusted outlets"),
             (c["debunking"], "questioning the claim")]
    stat_html = "".join(f'<div class="stat"><b>{n}</b><span>{lab}</span></div>' for n, lab in stats)

    chips_block = ""
    for title, arts in (("Reported by", res["supporting"]),
                        ("Questioned by", res["debunking"])):
        chips = outlet_chips(arts)
        if chips:
            chips_block += f'<p class="group">{title}</p><div class="chips">{chips}</div>'
    notes = "".join(f"<li>{esc(n)}</li>" for n in res["notes"])
    notes_block = f'<ul class="notes">{notes}</ul>' if notes else ""

    st.markdown(
        f'<section class="result"><div class="result-top">{ring(res["score"], color, res["verdict"] == "Unverified")}'
        f'<div class="result-text"><p class="checked">{esc(headline)}</p>'
        f'<h2 style="color:{color}">{name}</h2><p class="line">{line}</p></div></div>'
        f'<div class="stats">{stat_html}</div>{chips_block}{notes_block}</section>',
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
        if ai.get("error"):
            st.warning("The AI step failed, so this score uses the other parts only. "
                       f"Details: {ai['error']}")
        if fact.get("error"):
            st.caption(f"Fact-check lookup failed: {fact['error']}")
        st.write(ai.get("reasoning") or "No reasoning available.")
        if ai.get("red_flags"):
            st.markdown("**Red flags**\n" + "\n".join(f"- {f}" for f in ai["red_flags"]))
        if fact["reviews"]:
            st.markdown("**Existing fact-checks**\n" + "\n".join(
                f"- **{x['rating_text']}**: [{x['publisher']}]({x['url']})" for x in fact["reviews"]))

    with calc_tab:
        st.markdown(breakdown(res["components"]), unsafe_allow_html=True)
        st.caption(f"{c['supporting']} article(s) supported this claim and "
                   f"{c['debunking']} questioned it. The first two bars only count supporting articles.")
        st.caption("Each part is weighted. A part that is not available is left out, "
                   "and the other weights are scaled to fit.")


# ---------------- Page ----------------
st.markdown(
    '<div class="hero"><h1>TruthLens</h1>'
    '<p>Paste a news headline. We check it against live news and show you the evidence.</p></div>'
    + brand_marquee(),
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