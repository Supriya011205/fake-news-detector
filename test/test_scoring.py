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