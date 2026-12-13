"""Offline tests for scoring.py (no internet or API key needed).  Run: python test_scoring.py"""

from scoring import compute_score


def art(title, domain, source="", url=None, snippet=""):
    return {"title": title, "domain": domain, "source": source or domain,
            "url": url or f"https://{domain}/x", "snippet": snippet, "date": ""}


def show(name, r):
    print(f"\n{name}\n  score={r['score']}  verdict={r['verdict']}  "
          f"components={r['components']}\n  counts={r['counts']}")
    for n in r["notes"]:
        print("  note:", n)


H = "RBI cuts repo rate by 25 basis points"

# 1. Genuine news: many outlets, several trusted
real = [art(f"{H}{extra}", d) for d, extra in [
    ("thehindu.com", ""), ("ndtv.com", ": what it means for home loans"),
    ("reuters.com", ", Governor says"), ("livemint.com", " to boost growth"),
    ("example-news.com", " in surprise move"), ("indiatoday.in", " - EMIs to fall")]]
r = compute_score(H, real, ai_verdict="True")
show("1. Real news", r)
assert r["verdict"] == "True" and r["counts"]["independent_outlets"] == 6

# 2. Fake claim debunked by fact-checkers and trusted outlets' fact-check pieces
F = "Government to ban all 500 rupee notes from tomorrow"
fake = [
    art("Fact check: Government to ban 500 rupee notes is false", "boomlive.in",
        url="https://boomlive.in/fact-check/ban"),
    art("Fake news: ban on all 500 rupee notes from tomorrow", "indiatoday.in"),
    art("PIB fact check: no ban on 500 rupee notes", "pib.gov.in",
        url="https://pib.gov.in/factcheck/ban"),
    art("Government ban 500 rupee notes tomorrow viral message", "randomblog.xyz"),
]
r = compute_score(F, fake, ai_verdict="False", factcheck_rating="False")
show("2. Debunked fake", r)
assert r["verdict"] == "False" and r["score"] <= 20

# 3. Debunk articles alone must not make a fake look true (no fact-check API, AI wrong)
r = compute_score(F, fake, ai_verdict="True")
show("3. Debunks only, AI fooled", r)
assert r["verdict"] != "True"

# 4. Nothing found
r = compute_score("Aliens land in Pune", [], ai_verdict="Unverified")
show("4. No articles", r)
assert r["verdict"] == "Unverified"

# 5. Headline that itself contains 'fake' must not be treated as debunk
G = "Fake currency worth 2 crore seized in Mumbai"
news = [art(G, "thehindu.com"), art(G + " police say", "ndtv.com"),
        art(G + ", two arrested", "hindustantimes.com")]
r = compute_score(G, news, ai_verdict="True")
show("5. 'Fake' inside the headline", r)
assert r["counts"]["debunking"] == 0 and r["verdict"] == "True"

# 6. Wire copy (identical title) counts once
wire = [art(H, "thehindu.com"), art(H, "ndtv.com"), art(H, "news18.com")]
r = compute_score(H, wire)
show("6. Same wire title from 3 sites", r)
assert r["counts"]["independent_outlets"] == 1

# 7. Irrelevant articles are ignored
r = compute_score(H, [art("Monsoon arrives early in Kerala", "thehindu.com")])
show("7. Irrelevant article", r)
assert r["counts"]["irrelevant"] == 1

print("\nAll tests passed")


# 8. 'viral video' style debunk words are detected (regex fix)
from scoring import classify_articles, load_sources
src = load_sources()
art8 = [{"title": "Viral video of RBI governor announcing rate cut is fake claim",
         "domain": "randomblog.xyz", "source": "x", "url": "https://randomblog.xyz/a", "snippet": ""}]
g = classify_articles("RBI governor announcing rate cut", art8, src)
assert len(g["debunking"]) == 1
art9 = [{"title": "Viral video of RBI governor announcing rate cut", "domain": "randomblog.xyz",
         "source": "x", "url": "https://randomblog.xyz/b", "snippet": ""}]
assert len(classify_articles("RBI governor announcing rate cut", art9, src)["debunking"]) == 1
print("Viral pattern test passed")


# 9. Gemini's stance label beats the keyword rules; no label -> keyword rules
H9 = "RBI raises repo rate by 100 basis points to 7%"
def a9(title, stance=None, domain="thehindu.com"):
    d = {"title": title, "domain": domain, "source": domain, "url": f"https://{domain}/" + title[:5],
         "snippet": "", "date": ""}
    if stance:
        d["stance"] = stance
    return d
g = classify_articles(H9, [a9("RBI hikes repo rate by 50 bps to 6%", "contradicts"),   # shares only 3 words
                           a9("RBI keeps rates steady in 2024", "unrelated"),
                           a9("RBI raises repo rate by 100 basis points to 7%", "supports", "ndtv.com")], src)
assert (len(g["debunking"]), len(g["irrelevant"]), len(g["supporting"])) == (1, 1, 1)
g = classify_articles(H9, [a9("RBI hikes repo rate by 50 bps to 6%")], src)       # no label: keyword rule
assert len(g["irrelevant"]) == 1
print("Stance classification test passed")


# ---- MIN_DEBUNK: one contradicting article and nothing supporting ----
import scoring as _sc
one_deb = [{"title": "RBI hikes repo rate", "source": "X", "domain": "x.com", "snippet": "",
            "url": "u", "stance": "contradicts"}]
r = compute_score("RBI cuts repo rate", one_deb, ai_verdict="True", factcheck_rating="True")
assert r["score"] == _sc.DEBUNK_CAP, r          # would be higher without the cap
_sc.MIN_DEBUNK = 2
try:
    r2 = compute_score("RBI cuts repo rate", one_deb, ai_verdict="True", factcheck_rating="True")
    assert r2["score"] > _sc.DEBUNK_CAP, r2        # one contradicting article is not enough now
finally:
    _sc.MIN_DEBUNK = 1
print("OK  MIN_DEBUNK setting changes the cap rule")


# ---- impossible claims (AI says physically impossible, nothing supports it) ----
r = compute_score("Snow fall in Mumbai", [], ai_verdict="False", ai_impossible=True)
assert r["verdict"] == "False" and r["score"] <= 10, r
print("OK  impossible claim with no evidence -> False")

r = compute_score("Snow fall in Mumbai", [], ai_verdict="False", ai_impossible=False)
assert r["verdict"] == "Unverified", r
print("OK  same claim without the impossible flag -> Unverified")

r = compute_score("Snow fall in Mumbai", [], ai_verdict="Unverified", ai_impossible=True)
assert r["verdict"] == "False" and r["score"] <= 10, r
print("OK  impossible + AI said Unverified (no articles) -> False")

two = [{"title": "Snow fall in Mumbai says IMD", "source": "NDTV", "domain": "ndtv.com",
        "snippet": "Snow fall in Mumbai", "url": "u1", "stance": "supports"},
       {"title": "Mumbai sees snow fall", "source": "The Hindu", "domain": "thehindu.com",
        "snippet": "Snow fall in Mumbai", "url": "u2", "stance": "supports"}]
r = compute_score("Snow fall in Mumbai", two, ai_verdict="True", ai_impossible=True)
assert r["verdict"] != "False" or r["score"] > 10, r
print("OK  impossible flag does not override real supporting evidence")