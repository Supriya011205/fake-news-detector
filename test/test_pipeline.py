"""Offline tests for factcheck.py, filter_recent and pipeline.py.  Run: python test_pipeline.py"""

from datetime import datetime, timedelta, timezone

import factcheck
import pipeline
from scoring import filter_recent, parse_date

# ---- rating words ----
for text, expected in [("False", "False"), ("Not true", "False"), ("Fake", "False"),
                       ("Untrue", "False"), ("Inaccurate", "False"),
                       ("Misleading", "Misleading"), ("Partly true", "Misleading"),
                       ("Missing context", "Misleading"), ("True", "True"),
                       ("Correct", "True"), ("Interesting", None)]:
    assert factcheck.normalize_rating(text) == expected, (text, factcheck.normalize_rating(text))

# ---- parsing an API answer ----
H = "Government to ban all 500 rupee notes from tomorrow"
sample = {"claims": [
    {"text": "Govt will ban all 500 rupee notes from tomorrow",
     "claimReview": [
         {"publisher": {"name": "BOOM"}, "url": "https://boomlive.in/a", "title": "t",
          "textualRating": "False", "reviewDate": "2026-12-01"},
         {"publisher": {"name": "Factly"}, "url": "https://factly.in/b", "title": "t2",
          "textualRating": "Fake", "reviewDate": "2026-12-02"}]},
    {"text": "Cricket match fixed in Mumbai stadium",          # unrelated claim
     "claimReview": [{"publisher": {"name": "X"}, "textualRating": "True"}]},
]}
factcheck.fetch = lambda h: sample
r = factcheck.check_factcheck(H)
assert r["rating"] == "False" and len(r["reviews"]) == 2 and r["error"] is None

# one False among several True ratings is still reported as False (cautious rule)
mixed = [{"rating": "True"}, {"rating": "True"}, {"rating": "False"}]
assert factcheck.overall_rating(mixed) == "False"
assert factcheck.overall_rating([{"rating": "True"}]) == "True"
assert factcheck.overall_rating([]) is None

# ---- no key / API failure never crashes, and the error is reported ----
def boom(h):
    raise RuntimeError("no key")
factcheck.fetch = boom
r = factcheck.check_factcheck(H)
assert r["rating"] is None and "unavailable" in r["error"]

# ---- the key name in .env.example is the one that is read ----
import importlib
import os
importlib.reload(factcheck)          # puts the real fetch() back
os.environ.pop("FACTCHECK_API_KEY", None)
assert "FACTCHECK_API_KEY is missing" in factcheck.check_factcheck(H)["error"]

# ---- dates ----
assert parse_date("2026-12-05T10:00:00+00:00") is not None
assert parse_date("Mon, 07 Dec 2026 10:00:00 GMT") is not None
assert parse_date("garbage") is None and parse_date("") is None

now = datetime(2026, 12, 7, tzinfo=timezone.utc)
arts = [{"date": (now - timedelta(days=3)).isoformat()},
        {"date": (now - timedelta(days=400)).isoformat()},
        {"date": ""}]                                   # unknown date is kept
recent, old = filter_recent(arts, days=30, now=now)
assert len(recent) == 2 and len(old) == 1

# ---- pipeline with everything faked ----
fresh = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
stale = (datetime.now(timezone.utc) - timedelta(days=500)).isoformat()
H2 = "RBI cuts repo rate by 25 basis points"
fake_articles = [
    {"title": f"{H2}{x}", "source": d, "domain": d, "date": fresh, "snippet": "", "url": f"https://{d}/1"}
    for d, x in [("thehindu.com", ""), ("ndtv.com", " says governor"), ("reuters.com", " in surprise move")]
] + [{"title": "RBI hikes repo rate by 50 basis points", "source": "oldsite.com",
      "domain": "oldsite.com", "date": stale, "snippet": "", "url": "https://oldsite.com/1"}]
pipeline.search_news = lambda h: fake_articles
pipeline.check_factcheck = lambda h: {"rating": None, "reviews": [], "error": None}
seen = {}
def fake_judge(h, ev):
    seen["n"] = len(ev)
    return {"verdict": "True", "reasoning": "ok", "red_flags": [], "error": None}
pipeline.judge = fake_judge

out = pipeline.check_headline(H2)
assert out["articles_found"] == 4 and out["articles_recent"] == 3
assert seen["n"] == 3                                   # stale article not shown to AI
assert out["result"]["verdict"] == "True"

# V2-style run: AI off, fact-check off still works
out = pipeline.check_headline(H2, use_ai=False, use_factcheck=False)
assert out["result"]["components"]["ai"] is None

print("All pipeline tests passed")