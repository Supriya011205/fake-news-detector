"""
Pipeline: the one place where a headline is checked.

The website (app.py) and the evaluation (evaluation/evaluate.py) both use the
functions below, so the test results come from the same logic as the website.

    gather()            search + fact-check at the same time, recency filter
    evidence_for_ai()   choose which articles Gemini is shown
    label_articles()    Gemini judges + labels each article (supports/contradicts/unrelated)
    check_headline()    gather -> AI judge -> score  (used by the website)
"""

import time
from concurrent.futures import ThreadPoolExecutor

from ai_judge import MAX_ARTICLES, judge
from factcheck import check_factcheck
from scoring import (_words, compute_score, filter_recent, load_sources,
                     RECENT_DAYS)
from search import search_news

AI_RELEVANCE_MIN = 0.2   # articles sharing fewer headline words than this are not sent

_EMPTY_FACTCHECK = {"rating": None, "reviews": [], "error": None}
_EMPTY_AI = {"verdict": None, "reasoning": "", "red_flags": [], "stances": {},
             "error": None}


def _timed(timings: dict, name: str, fn, *args):
    """Run fn(*args) and record how many seconds it took in timings[name]."""
    start = time.perf_counter()
    try:
        return fn(*args)
    finally:
        timings[name] = round(time.perf_counter() - start, 1)


def gather(headline: str, use_factcheck: bool = True) -> dict:
    """
    Search and fact-check at the same time, then drop old articles.
    Returns: articles (recent, ready for scoring), old_count, notes,
             factcheck, articles_found, timings
    """
    timings, notes, search_errors = {}, [], []

    with ThreadPoolExecutor(max_workers=2) as pool:
        fc_job = (pool.submit(_timed, timings, "factcheck", check_factcheck, headline)
                  if use_factcheck else None)
        found = _timed(timings, "search", search_news, headline, 8, search_errors)
        fc = fc_job.result() if fc_job else dict(_EMPTY_FACTCHECK)

    # Keep recent articles; if everything is old, use the old ones and say so
    recent, old = filter_recent(found)
    if not recent and old:
        recent = old
        notes.append(f"Only articles older than {RECENT_DAYS} days were found.")
    elif old:
        notes.append(f"{len(old)} article(s) older than {RECENT_DAYS} days were ignored.")

    if search_errors:
        notes.append("A news source could not be reached, so some evidence may be missing.")

    return {"articles": recent, "old_count": len(old) if recent is not old else 0,
            "notes": notes, "factcheck": fc, "articles_found": len(found),
            "timings": timings, "search_errors": search_errors}


def _overlap(headline_words: set, article: dict) -> float:
    text = f"{article.get('title', '')} {article.get('snippet', '')}"
    return len(headline_words & _words(text)) / max(len(headline_words), 1)


def evidence_for_ai(headline: str, articles: list, sources: dict | None = None) -> list:
    """
    The articles Gemini is shown: the best-matching ones first, at most
    MAX_ARTICLES. Only clearly off-topic articles are left out here; Gemini,
    not a keyword rule, decides which of the rest support or contradict.
    """
    words = _words(headline)
    sources = sources or load_sources()
    scored = []
    for a in articles:
        o = _overlap(words, a)
        is_checker = any(fc in (a.get("url") or "").lower() for fc in sources["fact_checkers"])
        if o >= AI_RELEVANCE_MIN or is_checker:
            scored.append((o, a))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [a for _, a in scored[:MAX_ARTICLES]]


def label_articles(headline: str, articles: list, sources: dict | None = None):
    """
    Ask Gemini to judge the headline AND label each article it was shown as
    supports / contradicts / unrelated. Returns (ai_result, articles_for_scoring):
    the same articles, with a "stance" added to those Gemini labelled.
    """
    sources = sources or load_sources()
    evidence = evidence_for_ai(headline, articles, sources)
    ai = judge(headline, evidence)

    stances = ai.get("stances") or {}
    labelled_ids = set()
    scored_articles = []
    for number, a in enumerate(evidence, 1):
        copy = dict(a)
        if number in stances:
            copy["stance"] = stances[number]
        scored_articles.append(copy)
        labelled_ids.add(id(a))
    # articles that were not sent to the AI keep going through the keyword rules
    scored_articles += [a for a in articles if id(a) not in labelled_ids]
    return ai, scored_articles


def check_headline(headline: str, use_ai: bool = True, use_factcheck: bool = True,
                   weights: dict | None = None) -> dict:
    """The whole check for one headline (used by the website)."""
    start = time.perf_counter()
    sources = load_sources()

    g = gather(headline, use_factcheck)
    timings = g["timings"]

    if use_ai:
        ai, articles = _timed(timings, "ai_judge", label_articles, headline,
                              g["articles"], sources)
    else:
        ai, articles = dict(_EMPTY_AI), g["articles"]

    result = compute_score(headline, articles, ai_verdict=ai["verdict"],
                           factcheck_rating=g["factcheck"]["rating"],
                           weights=weights, sources=sources,
                           ai_impossible=ai.get("impossible", False))
    result["notes"] = g["notes"] + result["notes"]
    timings["total"] = round(time.perf_counter() - start, 1)

    return {"headline": headline, "result": result, "ai": ai,
            "factcheck": g["factcheck"], "old_count": g["old_count"],
            "articles_found": g["articles_found"],
            "articles_recent": len(g["articles"]), "timings": timings}


if __name__ == "__main__":
    # Live test:  python pipeline.py "your headline"
    import sys

    text = " ".join(sys.argv[1:]) or "RBI cuts repo rate by 25 basis points"
    out = check_headline(text)
    r = out["result"]
    print(f"\nHEADLINE : {text}")
    print(f"VERDICT  : {r['verdict']}   SCORE: {r['score']}")
    print(f"PARTS    : {r['components']}")
    print(f"COUNTS   : {r['counts']}")
    print(f"AI       : {out['ai']['verdict']} - {out['ai']['reasoning']}")
    print(f"IMPOSSIBLE: {out['ai'].get('impossible')}")
    print(f"FACTCHECK: {out['factcheck']['rating']} ({len(out['factcheck']['reviews'])} reviews)")
    for n in r["notes"]:
        print("NOTE     :", n)
    for key in ("ai", "factcheck"):
        if out[key]["error"]:
            print("ERROR    :", out[key]["error"])
    print(f"TIMINGS  : {out['timings']}   (seconds)")