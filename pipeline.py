"""
Pipeline: runs the whole check for one headline.

Both the website (app.py) and the evaluation (evaluation/evaluate.py) call
check_headline(), so the test results come from exactly the same code.

    search -> recency filter -> fact-check -> AI judge -> score
"""

from ai_judge import judge
from factcheck import check_factcheck
from scoring import (classify_articles, compute_score, filter_recent,
                     load_sources, RECENT_DAYS)
from search import search_news


def check_headline(headline: str, use_ai: bool = True, use_factcheck: bool = True,
                   weights: dict | None = None) -> dict:
    """
    use_ai / use_factcheck let the evaluation run the simpler versions
    (V2 = search + AI, V3 = everything) with the same code.
    """
    sources = load_sources()
    notes = []

    # 1. Search, then keep recent articles only (fall back to old ones if none)
    articles = search_news(headline)
    recent, old = filter_recent(articles)
    if not recent and old:
        recent = old
        notes.append(f"Only articles older than {RECENT_DAYS} days were found.")
    elif old:
        notes.append(f"{len(old)} article(s) older than {RECENT_DAYS} days were ignored.")

    # 2. Fact-check lookup
    fc = check_factcheck(headline) if use_factcheck else \
        {"rating": None, "reviews": [], "error": None}

    # 3. AI judge: shown only the relevant articles (supporting + debunking)
    groups = classify_articles(headline, recent, sources)
    evidence = groups["supporting"] + groups["debunking"]
    ai = judge(headline, evidence) if use_ai else \
        {"verdict": None, "reasoning": "", "red_flags": [], "error": None}

    # 4. Final score
    result = compute_score(headline, recent, ai_verdict=ai["verdict"],
                           factcheck_rating=fc["rating"], weights=weights,
                           sources=sources)
    result["notes"] = notes + result["notes"]

    return {"headline": headline, "result": result, "ai": ai, "factcheck": fc,
            "articles_found": len(articles), "articles_recent": len(recent)}


if __name__ == "__main__":
    # Live test:  python pipeline.py "your headline"
    import json
    import sys

    text = " ".join(sys.argv[1:]) or "RBI cuts repo rate by 25 basis points"
    out = check_headline(text)
    r = out["result"]
    print(f"\nHEADLINE : {text}")
    print(f"VERDICT  : {r['verdict']}   SCORE: {r['score']}")
    print(f"PARTS    : {r['components']}")
    print(f"COUNTS   : {r['counts']}")
    print(f"AI       : {out['ai']['verdict']} - {out['ai']['reasoning']}")
    print(f"FACTCHECK: {out['factcheck']['rating']} ({len(out['factcheck']['reviews'])} reviews)")
    for n in r["notes"]:
        print("NOTE     :", n)
    for key in ("ai", "factcheck"):
        if out[key]["error"]:
            print("ERROR    :", out[key]["error"])
